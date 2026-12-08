"""Shared env loading for gotti-visualize.

All config lives in ONE file: E:\\repos\\.env (key names in E:\\repos\\.env.example).
On the host it is found by walking up from this repo; in Docker nothing is found and
the variables injected by the root docker-compose are used. Never overrides real env.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


def load_gotti_env() -> None:
    explicit = os.getenv("GOTTI_ENV_FILE")
    if explicit:
        load_dotenv(explicit, override=False)
        return
    for parent in Path(__file__).resolve().parent.parents:
        if (parent / ".env").is_file():
            load_dotenv(parent / ".env", override=False)
            return


def alpaca_keys(legacy_fallback: bool = False):
    """(key, secret) for this repo's Alpaca account; the VISUALIZE_ prefix wins on the host."""
    key = os.getenv("VISUALIZE_ALPACA_API_KEY") or os.getenv("ALPACA_API_KEY")
    secret = os.getenv("VISUALIZE_ALPACA_API_SECRET") or os.getenv("ALPACA_API_SECRET")
    if legacy_fallback and not (key and secret):
        key, secret = os.getenv("APCA_API_KEY_PAPER"), os.getenv("APCA_API_SECRET_KEY_PAPER")
    return key, secret


def db_params() -> dict:
    """MySQL connection kwargs. DB_PASSWORD has no default: fail with a clear error if unset."""
    password = os.getenv("DB_PASSWORD")
    if password is None:
        raise RuntimeError("DB_PASSWORD is not set (config lives in E:\\repos\\.env)")
    return {
        "host": os.getenv("DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("DB_PORT", "3306")),
        "user": os.getenv("DB_USER") or os.getenv("DB_USERNAME") or "root",
        "password": password,
        "database": os.getenv("DB_NAME") or os.getenv("DB_DATABASE") or "gotti",
    }


load_gotti_env()
