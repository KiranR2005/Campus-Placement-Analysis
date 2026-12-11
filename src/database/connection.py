"""
MySQL connection management for Project 1: Campus Placement Data Analytics.

Reads database credentials exclusively from environment variables / .env file.
Never hardcodes passwords or connection secrets.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

PLACEHOLDER_VALUES = {
    "your_mysql_username",
    "your_mysql_password",
    "changeme",
}


class DatabaseError(RuntimeError):
    """Base exception for MySQL database configuration and runtime errors."""


class DatabaseConfigError(DatabaseError):
    """Raised when required MySQL environment configuration is missing or invalid."""


class DatabaseDriverError(DatabaseError):
    """Raised when mysql-connector-python is not installed."""


class DatabaseConnectionError(DatabaseError):
    """Raised when connecting to MySQL Server fails."""


@dataclass(frozen=True)
class MySQLConfig:
    """Validated MySQL connection settings (password excluded from repr)."""

    host: str
    port: int
    database: str
    user: str
    password: str = ""

    def __repr__(self) -> str:
        return (
            f"MySQLConfig(host={self.host!r}, port={self.port!r}, "
            f"database={self.database!r}, user={self.user!r}, password='***')"
        )


def load_db_config(env_path: Path | None = DEFAULT_ENV_PATH) -> MySQLConfig:
    """
    Load MySQL connection settings from .env and environment variables.

    Raises DatabaseConfigError if required settings are missing or still
    contain template placeholder values.
    """
    if env_path is not None and env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    host = os.getenv("MYSQL_HOST", "localhost").strip()
    port_raw = os.getenv("MYSQL_PORT", "3306").strip()
    database = os.getenv("MYSQL_DATABASE", "campus_placement_db").strip()
    user = os.getenv("MYSQL_USER", "").strip()
    password = os.getenv("MYSQL_PASSWORD", "")

    missing_or_invalid: list[str] = []
    if not host:
        missing_or_invalid.append("MYSQL_HOST")
    if not database:
        missing_or_invalid.append("MYSQL_DATABASE")
    if not user or user in PLACEHOLDER_VALUES:
        missing_or_invalid.append("MYSQL_USER")
    if not password or password in PLACEHOLDER_VALUES:
        missing_or_invalid.append("MYSQL_PASSWORD")

    if missing_or_invalid:
        vars_str = ", ".join(missing_or_invalid)
        raise DatabaseConfigError(
            f"Missing or placeholder MySQL configuration for: {vars_str}. "
            "Copy .env.example to .env and configure your local MySQL credentials."
        )

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise DatabaseConfigError(f"Invalid MYSQL_PORT value: {port_raw!r}") from exc

    return MySQLConfig(
        host=host,
        port=port,
        database=database,
        user=user,
        password=password,
    )


def _import_mysql_connector() -> Any:
    """Import mysql.connector lazily with a clear installation error message."""
    try:
        import mysql.connector  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DatabaseDriverError(
            "mysql-connector-python is not installed. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc
    return mysql.connector


def get_connection(
    config: MySQLConfig | None = None,
    include_database: bool = True,
) -> Any:
    """
    Create and return a MySQL connection using mysql-connector-python.

    Set include_database=False when connecting at the server level before
    the target database has been created.
    """
    cfg = config if config is not None else load_db_config()
    mysql_connector = _import_mysql_connector()

    connect_kwargs: dict[str, Any] = {
        "host": cfg.host,
        "port": cfg.port,
        "user": cfg.user,
        "password": cfg.password,
        "autocommit": False,
    }
    if include_database:
        connect_kwargs["database"] = cfg.database

    try:
        return mysql_connector.connect(**connect_kwargs)
    except Exception as exc:
        target = f"{cfg.host}:{cfg.port}/{cfg.database}" if include_database else f"{cfg.host}:{cfg.port}"
        raise DatabaseConnectionError(
            f"Unable to connect to MySQL at {target}: {exc}"
        ) from exc


@contextmanager
def db_connection_context(
    config: MySQLConfig | None = None,
    include_database: bool = True,
) -> Iterator[Any]:
    """Context manager yielding a MySQL connection with rollback on error."""
    conn = get_connection(config=config, include_database=include_database)
    try:
        yield conn
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        try:
            conn.close()
        except Exception:
            pass


def test_connection(include_database: bool = True) -> tuple[bool, str]:
    """Test MySQL connectivity and return (success, message)."""
    try:
        with db_connection_context(include_database=include_database) as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("SELECT VERSION()")
                version_row = cursor.fetchone()
            finally:
                cursor.close()
        version = version_row[0] if version_row else "unknown"
        return True, f"Connected to MySQL Server version {version}"
    except DatabaseError as exc:
        return False, str(exc)


if __name__ == "__main__":
    ok, msg = test_connection(include_database=False)
    print(f"MySQL server connection check -> success={ok} | {msg}")
    if not ok:
        raise SystemExit(1)
