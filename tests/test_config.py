from datetime import timedelta

from psycopg.conninfo import conninfo_to_dict

from deskgym import config


def test_sim_now_is_fixed_and_timezone_aware() -> None:
    assert config.SIM_NOW.isoformat() == "2026-11-30T12:00:00+05:30"
    assert config.SIM_NOW.utcoffset() == timedelta(hours=5, minutes=30)


def test_conninfo_targets_requested_database() -> None:
    parsed = conninfo_to_dict(config.conninfo("ep_abc123"))
    assert parsed["dbname"] == "ep_abc123"
    assert parsed["host"] == config.PG_HOST
    assert parsed["port"] == str(config.PG_PORT)


def test_conninfo_survives_special_characters_in_password(monkeypatch) -> None:
    monkeypatch.setattr(config, "PG_PASSWORD", "p@ss word='x'")
    assert conninfo_to_dict(config.conninfo("x"))["password"] == "p@ss word='x'"


def test_empty_env_value_falls_back_to_default(monkeypatch) -> None:
    monkeypatch.setenv("PGHOST", "")
    assert config._env("PGHOST", "localhost") == "localhost"
