import pytest

from src.core.config import Settings


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_env == "development"
    assert settings.fast_model == "qwen2.5:3b"
    assert "ecommerce_support" in settings.database_url


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("FAST_MODEL", "qwen2.5:7b")

    settings = Settings(_env_file=None)
    assert settings.app_env == "testing"
    assert settings.fast_model == "qwen2.5:7b"
