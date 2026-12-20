import pytest

from aes_fedlora.main import _parse_args


def test_main_parser_accepts_distributed_server_mode() -> None:
    args = _parse_args(["--mode", "server", "--bind-address", "127.0.0.1:50051"])

    assert args.mode == "server"
    assert args.bind_address == "127.0.0.1:50051"


def test_main_parser_accepts_distributed_client_mode() -> None:
    args = _parse_args(
        [
            "--mode",
            "client",
            "--client-id",
            "3",
            "--server-address",
            "server:50051",
            "--data-path",
            "/data/client.csv",
        ]
    )

    assert args.mode == "client"
    assert args.client_id == 3
    assert args.server_address == "server:50051"
    assert str(args.data_path) == "/data/client.csv"


def test_main_parser_requires_client_connection_settings() -> None:
    with pytest.raises(SystemExit):
        _parse_args(["--mode", "client"])
