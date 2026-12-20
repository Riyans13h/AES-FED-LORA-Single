#!/usr/bin/env python3
"""Docker entry point that forwards environment variables as CLI options."""

from __future__ import annotations

import os
import sys


ENV_TO_ARGUMENT = {
    "MODE": "--mode",
    "CONFIG_DIR": "--config-dir",
    "PROFILE": "--profile",
    "OUTPUT_ROOT": "--output-root",
    "MAX_ROUNDS": "--max-rounds",
    "PROJECT_NAME": "--project-name",
    "PROJECT_DESCRIPTION": "--project-description",
    "SEED": "--seed",
    "MODEL_NAME": "--model-name",
    "MODEL_TYPE": "--model-type",
    "DATASET_NAME": "--dataset-name",
    "NUM_LABELS": "--num-labels",
    "MAX_SEQUENCE_LENGTH": "--max-sequence-length",
    "LORA_RANK": "--lora-rank",
    "LORA_ALPHA": "--lora-alpha",
    "LORA_DROPOUT": "--lora-dropout",
    "TARGET_MODULES": "--target-modules",
    "NUM_CLIENTS": "--num-clients",
    "BUFFER_SIZE": "--buffer-size",
    "GLOBAL_ROUNDS": "--global-rounds",
    "CLIENT_FRACTION": "--client-fraction",
    "PARTITION_ALPHA": "--partition-alpha",
    "SERVER_LEARNING_RATE": "--server-learning-rate",
    "ALLOW_STALE_UPDATES": "--allow-stale-updates",
    "AGGREGATION_MODE": "--aggregation-mode",
    "AGGREGATION_REDUCTION": "--aggregation-reduction",
    "LEARNING_RATE": "--learning-rate",
    "BATCH_SIZE": "--batch-size",
    "LOCAL_EPOCHS": "--local-epochs",
    "WEIGHT_DECAY": "--weight-decay",
    "WARMUP_RATIO": "--warmup-ratio",
    "EARLY_STOPPING_EPSILON": "--early-stopping-epsilon",
    "EARLY_STOPPING_PATIENCE": "--early-stopping-patience",
    "GRADIENT_ACCUMULATION_STEPS": "--gradient-accumulation-steps",
    "MAX_GRAD_NORM": "--max-grad-norm",
    "DATASET_FRACTION": "--dataset-fraction",
    "DYNAMIC_BATCH_SIZE": "--dynamic-batch-size",
    "DATALOADER_NUM_WORKERS": "--dataloader-num-workers",
    "CPU_POWER_WATTS": "--cpu-power-watts",
    "MIXED_PRECISION": "--mixed-precision",
    "VALIDATION_SAMPLE_SIZE": "--validation-sample-size",
    "RECONSTRUCTION_MODE": "--reconstruction-mode",
    "ADAPTIVE_RANK_SVD": "--adaptive-rank-svd",
    "SVD_ENERGY_THRESHOLD": "--svd-energy-threshold",
    "CARBON_INTENSITY": "--carbon-intensity",
    "ENABLE_CODECARBON": "--enable-codecarbon",
    "CODECARBON_PROJECT_NAME": "--codecarbon-project-name",
}

SERVICE_ROLES = {"local", "server", "client"}

ROLE_ENV_TO_ARGUMENT = {
    "server": {
        "CONFIG_DIR": "--config-dir",
        "PROFILE": "--profile",
        "SERVER_BIND_ADDRESS": "--bind-address",
        "SERVER_MAX_WORKERS": "--max-workers",
        "AGGREGATION_MODE": "--aggregation-mode",
        "AGGREGATION_REDUCTION": "--aggregation-reduction",
        "RECONSTRUCTION_MODE": "--reconstruction-mode",
        "ADAPTIVE_RANK_SVD": "--adaptive-rank-svd",
        "SVD_ENERGY_THRESHOLD": "--svd-energy-threshold",
        "SERVER_TLS_CERTIFICATE": "--server-tls-certificate",
        "SERVER_TLS_PRIVATE_KEY": "--server-tls-private-key",
        "SERVER_CLIENT_CA_CERTIFICATE": "--server-client-ca-certificate",
    },
    "client": {
        "CONFIG_DIR": "--config-dir",
        "PROFILE": "--profile",
        "CLIENT_ID": "--client-id",
        "SERVER_ADDRESS": "--server-address",
        "CLIENT_DATA_PATH": "--data-path",
        "CLIENT_VALIDATION_PATH": "--validation-data-path",
        "CLIENT_VALIDATION_FRACTION": "--validation-fraction",
        "CLIENT_DEVICE": "--device",
        "CLIENT_POLL_INTERVAL": "--poll-interval",
        "CLIENT_TLS_CA": "--tls-ca",
        "CLIENT_TLS_CERTIFICATE": "--tls-client-certificate",
        "CLIENT_TLS_PRIVATE_KEY": "--tls-client-private-key",
    },
}


def main() -> None:
    role = os.environ.get("SERVICE_ROLE", "local").strip().lower()
    if role not in SERVICE_ROLES:
        raise ValueError(f"Unknown SERVICE_ROLE {role!r}; expected local, server, or client")
    command = [sys.executable, "-m", "aes_fedlora.main"]
    if role != "local":
        command.extend(("--mode", role))

    environment_arguments = (
        ROLE_ENV_TO_ARGUMENT[role]
        if role != "local"
        else ENV_TO_ARGUMENT
    )
    for environment_name, argument_name in environment_arguments.items():
        value = os.environ.get(environment_name)
        if value is not None and value.strip():
            if argument_name == "--adaptive-rank-svd":
                if value.strip().lower() in ("1", "true", "yes", "on"):
                    command.append(argument_name)
            else:
                command.extend((argument_name, value.strip()))

    command.extend(sys.argv[1:])
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
