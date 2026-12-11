"""
SQLite database backup and restore utilities using sqlite3.Connection.backup().
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH, PROJECT_ROOT, SQLiteDatabaseError


DEFAULT_BACKUP_DIR = PROJECT_ROOT / "database" / "backups"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def backup_sqlite_database(
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
    backup_dir: Path = DEFAULT_BACKUP_DIR,
    backup_name: str | None = None,
) -> dict[str, Any]:
    """Create a consistent hot backup of the SQLite database."""
    if not db_path.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {db_path}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    if backup_name is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_name = f"campus_placement_backup_{stamp}.db"
    backup_path = backup_dir / backup_name

    src = sqlite3.connect(str(db_path))
    dst = sqlite3.connect(str(backup_path))
    try:
        src.backup(dst)
    except sqlite3.Error as exc:
        raise SQLiteDatabaseError(f"Backup failed: {exc}") from exc
    finally:
        dst.close()
        src.close()

    return {
        "source_path": str(db_path),
        "backup_path": str(backup_path),
        "size_bytes": backup_path.stat().st_size,
        "sha256": _sha256(backup_path),
    }


def restore_sqlite_database(
    backup_path: Path,
    target_db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> dict[str, Any]:
    """Restore a SQLite database from a verified backup file."""
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")

    target_db_path.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(backup_path))
    dst = sqlite3.connect(str(target_db_path))
    try:
        src.backup(dst)
    except sqlite3.Error as exc:
        raise SQLiteDatabaseError(f"Restore failed: {exc}") from exc
    finally:
        dst.close()
        src.close()

    return {
        "restored_from": str(backup_path),
        "target_path": str(target_db_path),
        "size_bytes": target_db_path.stat().st_size,
        "sha256": _sha256(target_db_path),
    }
