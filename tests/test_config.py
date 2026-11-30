import pytest

from trading_bot.config import ConfigError, Settings, load_credentials, load_settings


def test_default_config_loads():
    s = load_settings()
    assert s.mode == "backtest"
    assert s.strategy.name == "ema_crossover"
    assert s.session.square_off_at.hour == 15


def test_invalid_values_rejected(tmp_path):
    bad = tmp_path / "s.yaml"
    bad.write_text("mode: yolo\n")
    with pytest.raises(ConfigError):
        load_settings(bad)
    bad.write_text("risk:\n  unknown_key: 1\n")
    with pytest.raises(ConfigError):
        load_settings(bad)
    with pytest.raises(ConfigError):
        Settings.from_dict({"risk": {"max_daily_loss": -5}})


def test_missing_credentials_names_vars_not_values(tmp_path, monkeypatch):
    for var in ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_MPIN", "ANGEL_TOTP_SECRET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANGEL_API_KEY", "abc")
    empty_env = tmp_path / ".env"
    empty_env.write_text("")
    with pytest.raises(ConfigError) as exc:
        load_credentials(empty_env)
    assert "ANGEL_MPIN" in str(exc.value) and "abc" not in str(exc.value)
