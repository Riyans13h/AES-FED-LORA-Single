import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import patch


ENTRYPOINT_PATH = Path(__file__).parents[1] / "docker-entrypoint.py"


def _docker_command(environment: dict[str, str]) -> list[str]:
    spec = importlib.util.spec_from_file_location("docker_entrypoint", ENTRYPOINT_PATH)
    assert spec is not None and spec.loader is not None
    entrypoint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entrypoint)
    command: list[str] = []
    with (
        patch.dict(os.environ, environment, clear=True),
        patch.object(sys, "argv", ["docker-entrypoint.py"]),
        patch.object(
            entrypoint.os,
            "execv",
            side_effect=lambda _executable, args: command.extend(args),
        ),
    ):
        entrypoint.main()
    return command


def test_docker_client_role_uses_main_cli_mode() -> None:
    command = _docker_command(
        {
            "SERVICE_ROLE": "client",
            "CLIENT_ID": "4",
            "SERVER_ADDRESS": "server:50051",
            "CLIENT_DATA_PATH": "/client-data/client.csv",
        }
    )

    assert command[1:4] == ["-m", "aes_fedlora.main", "--mode"]
    assert "client" in command
    assert "--client-id" in command and "4" in command
    assert "--server-address" in command and "server:50051" in command
    assert "--data-path" in command and "/client-data/client.csv" in command


def test_docker_server_role_uses_main_cli_mode() -> None:
    command = _docker_command(
        {
            "SERVICE_ROLE": "server",
            "SERVER_BIND_ADDRESS": "0.0.0.0:6000",
            "SERVER_TLS_CERTIFICATE": "/certs/server.crt",
        }
    )

    assert command[1:4] == ["-m", "aes_fedlora.main", "--mode"]
    assert "server" in command
    assert "--bind-address" in command and "0.0.0.0:6000" in command
    assert "--server-tls-certificate" in command and "/certs/server.crt" in command
