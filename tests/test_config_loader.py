from pathlib import Path

from aes_fedlora.utils.config_loader import ConfigLoader


CONFIG_DIR = Path(__file__).parents[1] / "aes_fedlora" / "configs"


def test_profile_preserves_allow_stale_updates_setting() -> None:
    config = ConfigLoader(CONFIG_DIR).load_profile("accuracy_7clients_k5_15round.yaml")

    assert config.federated.allow_stale_updates is False


def test_base_config_defaults_allow_stale_updates() -> None:
    config = ConfigLoader(CONFIG_DIR).load()

    assert config.federated.allow_stale_updates is True
