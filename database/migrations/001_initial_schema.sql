-- Migration 001: Initial CampusPlacementAI SQLite Schema
-- Applied idempotently by database.sqlite_connection.initialize_sqlite_database

CREATE TABLE IF NOT EXISTS schema_migrations (
    migration_id TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);
