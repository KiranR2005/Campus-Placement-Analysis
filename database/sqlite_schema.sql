-- CampusPlacementAI - Primary SQLite Database Schema
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dataset_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_label TEXT NOT NULL UNIQUE,
    source_name TEXT NOT NULL,
    is_synthetic INTEGER NOT NULL DEFAULT 0 CHECK (is_synthetic IN (0, 1)),
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    column_count INTEGER NOT NULL CHECK (column_count > 0),
    quality_score REAL NOT NULL DEFAULT 0.0,
    file_hash TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0 CHECK (is_active IN (0, 1)),
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS student_records (
    record_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NOT NULL,
    student_id TEXT NOT NULL,
    gender TEXT NOT NULL,
    branch TEXT NOT NULL,
    college_tier TEXT NOT NULL,
    cgpa REAL NOT NULL CHECK (cgpa >= 0.0 AND cgpa <= 10.0),
    ssc_p REAL NOT NULL CHECK (ssc_p >= 0.0 AND ssc_p <= 100.0),
    hsc_p REAL NOT NULL CHECK (hsc_p >= 0.0 AND hsc_p <= 100.0),
    coding_score REAL NOT NULL CHECK (coding_score >= 0.0 AND coding_score <= 100.0),
    communication_score REAL NOT NULL CHECK (communication_score >= 0.0 AND communication_score <= 100.0),
    aptitude_score REAL NOT NULL CHECK (aptitude_score >= 0.0 AND aptitude_score <= 100.0),
    resume_score REAL NOT NULL CHECK (resume_score >= 0.0 AND resume_score <= 100.0),
    backlogs INTEGER NOT NULL CHECK (backlogs >= 0),
    internships INTEGER NOT NULL CHECK (internships >= 0),
    projects INTEGER NOT NULL CHECK (projects >= 0),
    skills TEXT NOT NULL,
    target_role TEXT NOT NULL,
    placement_status TEXT NOT NULL CHECK (placement_status IN ('Placed', 'Not Placed')),
    company_type TEXT NULL,
    company_name TEXT NULL,
    salary_lpa REAL NULL CHECK (salary_lpa IS NULL OR salary_lpa > 0.0),
    cohort_year INTEGER NOT NULL,
    record_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (version_id) REFERENCES dataset_versions(version_id) ON DELETE CASCADE,
    UNIQUE (version_id, student_id),
    UNIQUE (version_id, record_hash)
);

CREATE TABLE IF NOT EXISTS import_history (
    import_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NOT NULL,
    source_filename TEXT NOT NULL,
    rows_attempted INTEGER NOT NULL,
    rows_inserted INTEGER NOT NULL,
    duplicates_skipped INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED', 'ROLLED_BACK')),
    details TEXT DEFAULT '',
    imported_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (version_id) REFERENCES dataset_versions(version_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS analytics_metadata (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NULL,
    metric_name TEXT NOT NULL,
    metric_value_json TEXT NOT NULL,
    computed_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (version_id) REFERENCES dataset_versions(version_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS model_metadata (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_task TEXT NOT NULL CHECK (model_task IN ('classification', 'regression')),
    model_name TEXT NOT NULL,
    dataset_version_id INTEGER NULL,
    metrics_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    is_default INTEGER NOT NULL DEFAULT 0 CHECK (is_default IN (0, 1)),
    trained_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (dataset_version_id) REFERENCES dataset_versions(version_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL DEFAULT (datetime('now')),
    category TEXT NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'INFO',
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_sr_version_status ON student_records (version_id, placement_status);
CREATE INDEX IF NOT EXISTS idx_sr_branch ON student_records (branch);
CREATE INDEX IF NOT EXISTS idx_sr_tier ON student_records (college_tier);
CREATE INDEX IF NOT EXISTS idx_sr_role ON student_records (target_role);
CREATE INDEX IF NOT EXISTS idx_sr_cohort ON student_records (cohort_year);
CREATE INDEX IF NOT EXISTS idx_audit_cat_ts ON audit_events (category, timestamp_utc);
