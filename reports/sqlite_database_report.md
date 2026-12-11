# SQLite Primary Database Report (Phase 2)

**Primary Database:** `data/campus_placement.db` (`SQLite 3.45.3`, `4,182,016` bytes)  
**Schema & Modules:**
- `database/sqlite_schema.sql`
- `database/migrations/001_initial_schema.sql`
- `database/sqlite_connection.py`
- `database/repositories/student_repository.py`
- `database/backup.py`

*(Existing MySQL modules under `database/schema.sql` and `src/database/` remain preserved as an optional secondary backend.)*

---

## 1. Tables Implemented (`PRAGMA foreign_keys = ON`)

| Table | Purpose | Key Constraints |
|---|---|---|
| `dataset_versions` | Tracks uploaded/seeded dataset versions, provenance (`is_synthetic`), quality score, and active flag | `version_id` PK, `UNIQUE (version_label)` |
| `student_records` | Stores all 21 attributes per student record linked to `version_id` | `record_pk` PK, `FOREIGN KEY (version_id)`, `UNIQUE (version_id, student_id)`, `UNIQUE (version_id, record_hash)`, range & NULL salary checks |
| `import_history` | Logs every dataset import attempt, inserted count, skipped duplicates, and status | `import_id` PK, `FOREIGN KEY (version_id)` |
| `analytics_metadata` | Stores computed dataset summary snapshots | `metric_id` PK, `FOREIGN KEY (version_id)` |
| `model_metadata` | Stores classification and regression training run metrics and artifact paths | `run_id` PK, `FOREIGN KEY (dataset_version_id)` |
| `audit_events` | Records database, dataset, search, export, AI, and agent events without secrets | `event_id` PK, indexed on `(category, timestamp_utc)` |
| `schema_migrations` | Tracks applied SQL migration scripts | `migration_id` PK |

**Indexes:** `idx_sr_version_status`, `idx_sr_branch`, `idx_sr_tier`, `idx_sr_role`, `idx_sr_cohort`, `idx_audit_cat_ts`.

---

## 2. Verified Import & Read-Only SQL Lab Results

- **Seeded Version:** `v1_synthetic_9000` (`campus_placement_synthetic_9000.csv`, `is_synthetic = 1`)
- **Total Records in SQLite:** **`9,000`** (`5,497` `Placed`, `3,503` `Not Placed`)
- **Salary NULL Integrity:** `Placed` non-null `salary_lpa` = `5,497` (mean `9.77` LPA); `Not Placed` non-null `salary_lpa` = `0` (`NULL` preserved)
- **Idempotency Check:** Re-importing `v1_synthetic_9000` attempted `9,000` rows, inserted `0`, skipped `9,000` duplicates.
- **Read-Only SQL Lab Security:** Connections open with `?mode=ro` URI mode and enforce single-statement `SELECT`/`WITH`/`PRAGMA` allowlisting; `DROP TABLE student_records` was rejected with `ReadOnlySQLValidationError`.
- **Backup Verification:** `database/backup.py` created hot backup in `database/backups/` (`4,182,016` bytes, SHA-256 verified).
