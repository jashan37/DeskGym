from datetime import timedelta

from deskgym import config


def test_sim_now_is_fixed_and_timezone_aware() -> None:
    assert config.SIM_NOW.isoformat() == "2026-11-30T12:00:00+05:30"
    assert config.SIM_NOW.utcoffset() == timedelta(hours=5, minutes=30)


def test_db_url_targets_requested_database() -> None:
    url = config.db_url("ep_abc123")
    assert url.drivername == "postgresql+psycopg"
    assert url.database == "ep_abc123"
    assert url.host == config.PG_HOST
    assert url.port == config.PG_PORT


def test_db_url_escapes_special_characters_in_password(monkeypatch) -> None:
    monkeypatch.setattr(config, "PG_PASSWORD", "p@ss/word:1")
    rendered = config.db_url("x").render_as_string(hide_password=False)
    assert "p%40ss%2Fword%3A1" in rendered


def test_empty_env_value_falls_back_to_default(monkeypatch) -> None:
    monkeypatch.setenv("PGHOST", "")
    assert config._env("PGHOST", "localhost") == "localhost"
