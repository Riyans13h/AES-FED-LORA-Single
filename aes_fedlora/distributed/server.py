"""gRPC coordinator process for independently running federated clients."""

from __future__ import annotations

from concurrent import futures
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
import logging
import random

import grpc
import torch

from aes_fedlora.clients.updater import ClientUpdate, extract_lora_state
from aes_fedlora.distributed.codec import decode_update, encode_state
from aes_fedlora.models.lora_model import ModelFactory
from aes_fedlora.proto import federated_pb2 as pb
from aes_fedlora.proto import federated_pb2_grpc as pb_grpc
from aes_fedlora.server.aggregation import AsyncAggregator
from aes_fedlora.server.reconstruction import (
    apply_restored_delta_to_model,
    restore_global_adapters,
)
from aes_fedlora.utils.config_loader import AESFedLoRAConfig


LOGGER = logging.getLogger(__name__)
MAX_GRPC_MESSAGE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class ServerOptions:
    bind_address: str
    aggregation_mode: str
    aggregation_reduction: str
    reconstruction_mode: str
    adaptive_rank_svd: bool
    svd_energy_threshold: float
    tls_certificate: Path | None = None
    tls_private_key: Path | None = None
    client_ca_certificate: Path | None = None


class FederatedCoordinator(pb_grpc.FederatedCoordinatorServicer):
    """Own global LoRA state and aggregate client updates as they arrive."""

    def __init__(
        self,
        global_model: torch.nn.Module,
        config: AESFedLoRAConfig,
        options: ServerOptions,
    ) -> None:
        self.global_model = global_model
        self.config = config
        self.options = options
        self.global_version = 0
        self.pending_updates: list[ClientUpdate] = []
        self._lock = RLock()

    def GetGlobalModel(self, request: pb.ModelRequest, context: grpc.ServicerContext) -> pb.ModelResponse:
        if not self._valid_client_id(request.client_id):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "client_id is outside the configured range")

        with self._lock:
            complete = self.global_version >= self.config.federated.global_rounds
            adapters = (
                encode_state(extract_lora_state(self.global_model))
                if request.known_version != self.global_version and not complete
                else []
            )
            return pb.ModelResponse(
                version=self.global_version,
                training_complete=complete,
                adapters=adapters,
            )

    def SubmitUpdate(self, message: pb.ClientUpdate, context: grpc.ServicerContext) -> pb.UpdateResponse:
        if not self._valid_client_id(message.client_id):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "client_id is outside the configured range")

        try:
            update = decode_update(message)
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

        with self._lock:
            try:
                self._validate_update(update)
            except ValueError as exc:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            if self.global_version >= self.config.federated.global_rounds:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "training is already complete")
            if update.version > self.global_version:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "update references a future model version")
            if (
                update.version < self.global_version
                and not self.config.federated.allow_stale_updates
            ):
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "stale updates are disabled")
            if any(item.client_id == update.client_id for item in self.pending_updates):
                context.abort(
                    grpc.StatusCode.ALREADY_EXISTS,
                    "this client already has an update in the aggregation buffer",
                )

            self.pending_updates.append(update)
            LOGGER.info(
                "Received update from client %d at version %d (%d/%d buffered)",
                update.client_id,
                update.version,
                len(self.pending_updates),
                self.config.federated.buffer_size,
            )
            if len(self.pending_updates) >= self.config.federated.buffer_size:
                self._aggregate_pending_updates()

            return pb.UpdateResponse(
                accepted=True,
                current_version=self.global_version,
                training_complete=self.global_version >= self.config.federated.global_rounds,
            )

    def _validate_update(self, update: ClientUpdate) -> None:
        if update.version < 0:
            raise ValueError("update version cannot be negative")
        if not 0 < update.epochs <= self.config.training.local_epochs:
            raise ValueError("update epochs are outside the configured local epoch range")
        if (
            update.accuracy is not None
            and not 0.0 <= update.accuracy <= 1.0
        ):
            raise ValueError("update accuracy must be between zero and one")
        if update.estimated_energy_kwh is not None and update.estimated_energy_kwh < 0:
            raise ValueError("estimated energy cannot be negative")
        global_state = extract_lora_state(self.global_model)
        for label, delta_state in (("A", update.A_delta), ("B", update.B_delta)):
            expected_names = {
                name for name in global_state if f"lora_{label}" in name
            }
            if set(delta_state) != expected_names:
                raise ValueError(f"{label} delta does not contain the complete adapter state")
            for name, delta in delta_state.items():
                expected_marker = f"lora_{label}"
                if expected_marker not in name:
                    raise ValueError(f"{label} delta contains unexpected parameter {name!r}")
                if name not in global_state or delta.shape != global_state[name].shape:
                    raise ValueError(f"delta {name!r} does not match the global adapter")

    def _aggregate_pending_updates(self) -> None:
        aggregator = AsyncAggregator(
            current_version=self.global_version,
            buffer_size=self.config.federated.buffer_size,
            mode=self.options.aggregation_mode,
            reduction=self.options.aggregation_reduction,
            round_number=self.global_version + 1,
        )
        aggregated = aggregator.aggregate(self.pending_updates)
        restored = restore_global_adapters(
            aggregated,
            rank=self.config.lora.lora_rank,
            mode=self.options.reconstruction_mode,
            adaptive_rank=self.options.adaptive_rank_svd,
            energy_threshold=self.options.svd_energy_threshold,
        )

        apply_restored_delta_to_model(
            self.global_model,
            restored.A_restored,
            restored.B_restored,
            scale=self.config.federated.server_learning_rate,
        )
        self.global_version += 1
        LOGGER.info(
            "Completed global round %d with %d client updates",
            self.global_version,
            len(self.pending_updates),
        )
        self.pending_updates.clear()

    def _valid_client_id(self, client_id: int) -> bool:
        return 0 <= client_id < self.config.federated.num_clients


def build_server_credentials(options: ServerOptions) -> grpc.ServerCredentials | None:
    """Return TLS server credentials when a certificate pair is configured."""

    if (options.tls_certificate is None) != (options.tls_private_key is None):
        raise ValueError("TLS certificate and private key must be provided together")
    if options.tls_certificate is None or options.tls_private_key is None:
        if options.client_ca_certificate is not None:
            raise ValueError("client CA certificate requires TLS server credentials")
        return None

    root_certificates = (
        options.client_ca_certificate.read_bytes()
        if options.client_ca_certificate is not None
        else None
    )
    return grpc.ssl_server_credentials(
        ((options.tls_private_key.read_bytes(), options.tls_certificate.read_bytes()),),
        root_certificates=root_certificates,
        require_client_auth=options.client_ca_certificate is not None,
    )


def serve(config: AESFedLoRAConfig, options: ServerOptions, max_workers: int | None = None) -> None:
    """Load the global model and start the gRPC server."""

    random.seed(config.seed)
    torch.manual_seed(config.seed)
    bundle = ModelFactory(config).create_model()
    global_model = bundle.model.to("cpu")
    server = grpc.server(
        futures.ThreadPoolExecutor(
            max_workers=max_workers or config.federated.num_clients + 2
        ),
        options=(
            ("grpc.max_receive_message_length", MAX_GRPC_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_GRPC_MESSAGE_BYTES),
        ),
    )
    pb_grpc.add_FederatedCoordinatorServicer_to_server(
        FederatedCoordinator(global_model, config, options),
        server,
    )

    credentials = build_server_credentials(options)
    if credentials is None:
        bound_port = server.add_insecure_port(options.bind_address)
    else:
        bound_port = server.add_secure_port(options.bind_address, credentials)
    if not bound_port:
        raise RuntimeError(f"Could not bind gRPC server to {options.bind_address}")

    LOGGER.info("Starting AES-FedLoRA gRPC server on %s", options.bind_address)
    server.start()
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=10).wait()
