"""Standalone gRPC worker that trains on a client-local CSV dataset."""

from __future__ import annotations

from pathlib import Path
from time import sleep
from typing import Any
import logging
import random

import grpc
import torch
from datasets import Dataset, load_dataset

from aes_fedlora.clients.client import FederatedClient
from aes_fedlora.data.preprocessing import Preprocessor
from aes_fedlora.data.tokenizer import TextTokenizer
from aes_fedlora.distributed.codec import decode_state, encode_update
from aes_fedlora.models.lora_model import ModelFactory
from aes_fedlora.proto import federated_pb2 as pb
from aes_fedlora.proto import federated_pb2_grpc as pb_grpc
from aes_fedlora.utils.config_loader import AESFedLoRAConfig


LOGGER = logging.getLogger(__name__)
MAX_GRPC_MESSAGE_BYTES = 64 * 1024 * 1024


def build_channel_credentials(
    root_certificate: Path | None,
    client_certificate: Path | None,
    client_private_key: Path | None,
) -> grpc.ChannelCredentials | None:
    """Return TLS credentials for server verification and optional mTLS."""

    if (client_certificate is None) != (client_private_key is None):
        raise ValueError("client certificate and private key must be provided together")
    if root_certificate is None:
        if client_certificate is not None:
            raise ValueError("a root CA certificate is required when using a client certificate")
        return None
    return grpc.ssl_channel_credentials(
        root_certificates=root_certificate.read_bytes(),
        private_key=client_private_key.read_bytes() if client_private_key else None,
        certificate_chain=client_certificate.read_bytes() if client_certificate else None,
    )


def load_local_datasets(
    train_path: Path,
    validation_path: Path | None,
    config: AESFedLoRAConfig,
    tokenizer: Any,
    validation_fraction: float,
) -> tuple[Dataset, Dataset]:
    """Load, split, normalize, and tokenize client-owned CSV data."""

    if not train_path.is_file():
        raise FileNotFoundError(f"Client training CSV not found: {train_path}")
    training = load_dataset("csv", data_files=str(train_path), split="train")
    if validation_path is None:
        if not 0 < validation_fraction < 1:
            raise ValueError("validation_fraction must be between zero and one")
        split = training.train_test_split(
            test_size=validation_fraction,
            seed=config.seed,
            shuffle=True,
        )
        training, validation = split["train"], split["test"]
    else:
        if not validation_path.is_file():
            raise FileNotFoundError(f"Client validation CSV not found: {validation_path}")
        validation = load_dataset("csv", data_files=str(validation_path), split="train")

    preprocessor = Preprocessor()
    text_tokenizer = TextTokenizer(config.model, tokenizer=tokenizer)
    prepared = []
    for split in (training, validation):
        if "label" not in split.column_names and "labels" in split.column_names:
            split = split.rename_column("labels", "label")
        normalized = split.map(
            preprocessor.preprocess_classification,
            remove_columns=split.column_names,
            desc="Normalizing client-local data",
        )
        prepared.append(
            text_tokenizer.batch_tokenize(
                normalized,
                task_type="classification",
                remove_columns=normalized.column_names,
            )
        )
    if not len(prepared[0]) or not len(prepared[1]):
        raise ValueError("Client-local training and validation datasets must not be empty")
    return prepared[0], prepared[1]


def run_client(
    config: AESFedLoRAConfig,
    *,
    client_id: int,
    server_address: str,
    train_path: Path,
    validation_path: Path | None = None,
    device: str = "cpu",
    poll_interval: float = 2.0,
    validation_fraction: float = 0.1,
    root_certificate: Path | None = None,
    client_certificate: Path | None = None,
    client_private_key: Path | None = None,
) -> None:
    if client_id < 0 or client_id >= config.federated.num_clients:
        raise ValueError(
            f"client_id must be in [0, {config.federated.num_clients - 1}]"
        )
    if poll_interval <= 0:
        raise ValueError("poll_interval must be greater than zero")

    random.seed(config.seed + client_id)
    torch.manual_seed(config.seed + client_id)
    bundle = ModelFactory(config).create_model()
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {device!r} is unavailable")
    model = bundle.model.to(target_device)
    train_dataset, validation_dataset = load_local_datasets(
        train_path,
        validation_path,
        config,
        bundle.tokenizer,
        validation_fraction,
    )
    client = FederatedClient(
        client_id=client_id,
        dataset=train_dataset,
        validation_dataset=validation_dataset,
        model=model,
        tokenizer=bundle.tokenizer,
        training_config=config.training,
        device=device,
        task_type="classification",
    )
    credentials = build_channel_credentials(
        root_certificate,
        client_certificate,
        client_private_key,
    )
    channel_options = (
        ("grpc.max_receive_message_length", MAX_GRPC_MESSAGE_BYTES),
        ("grpc.max_send_message_length", MAX_GRPC_MESSAGE_BYTES),
    )
    channel = (
        grpc.secure_channel(server_address, credentials, options=channel_options)
        if credentials is not None
        else grpc.insecure_channel(server_address, options=channel_options)
    )
    stub = pb_grpc.FederatedCoordinatorStub(channel)

    known_version = -1
    try:
        while True:
            response = stub.GetGlobalModel(
                pb.ModelRequest(client_id=client_id, known_version=known_version)
            )
            if response.training_complete:
                LOGGER.info("Server reports training complete at version %d", response.version)
                return
            if response.version <= known_version:
                sleep(poll_interval)
                continue

            global_state = decode_state(response.adapters)
            client.reset_state()
            client.receive_global_model(global_state, version=response.version)
            client.train_local()
            update = client.generate_update()
            try:
                acknowledgement = stub.SubmitUpdate(encode_update(update))
            except grpc.RpcError as exc:
                if (
                    exc.code() == grpc.StatusCode.FAILED_PRECONDITION
                    and exc.details() == "stale updates are disabled"
                ):
                    LOGGER.info(
                        "Server rejected stale update from client %d; fetching the latest version",
                        client_id,
                    )
                    continue
                raise
            if not acknowledgement.accepted:
                raise RuntimeError(acknowledgement.error or "server rejected the client update")
            LOGGER.info(
                "Submitted client %d update for version %d; server is at version %d",
                client_id,
                response.version,
                acknowledgement.current_version,
            )
            known_version = response.version
    finally:
        channel.close()
