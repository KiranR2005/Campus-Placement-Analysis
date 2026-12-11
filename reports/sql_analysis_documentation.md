# SQL Database & Analytics Documentation

**Project:** Project 1 — Campus Placement Data Analytics  
**Target Database:** `campus_placement_db`  
**Source Dataset:** `data/processed/cleaned_placement_data.csv` (`215` rows × `14` columns, unchanged)  
**SQL Scripts:**
- `database/schema.sql`
- `database/analysis_queries.sql`

**Python Modules:**
- `src/database/connection.py`
- `src/database/create_tables.py`
- `src/database/import_data.py`
- `src/analytics/sql_analytics.py`

---

## 1. Database Schema & Table Structure

### Database: `campus_placement_db`
Configured with `utf8mb4` / `utf8mb4_unicode_ci`.

### Table: `student_placements`

The removed raw identifier `sl_no` is **excluded**. Instead, the table uses a deliberately designed auto-increment surrogate primary key (`student_id`) and a deterministic SHA-256 `record_hash` unique constraint to make data imports idempotent and duplicate-safe.

| Column | MySQL Data Type | Nullability / Default | Constraints / Notes |
|---|---|---|---|
| `student_id` | `INT` | `NOT NULL` | `AUTO_INCREMENT PRIMARY KEY` |
| `ssc_p` | `DECIMAL(5, 2)` | `NOT NULL` | `CHECK (ssc_p >= 0.00 AND ssc_p <= 100.00)` |
| `hsc_p` | `DECIMAL(5, 2)` | `NOT NULL` | `CHECK (hsc_p >= 0.00 AND hsc_p <= 100.00)` |
| `degree_p` | `DECIMAL(5, 2)` | `NOT NULL` | `CHECK (degree_p >= 0.00 AND degree_p <= 100.00)` |
| `etest_p` | `DECIMAL(5, 2)` | `NOT NULL` | `CHECK (etest_p >= 0.00 AND etest_p <= 100.00)` |
| `mba_p` | `DECIMAL(5, 2)` | `NOT NULL` | `CHECK (mba_p >= 0.00 AND mba_p <= 100.00)` |
| `gender` | `VARCHAR(10)` | `NOT NULL` | Categorical (`M`, `F`) |
| `ssc_b` | `VARCHAR(20)` | `NOT NULL` | Secondary board (`Central`, `Others`) |
| `hsc_b` | `VARCHAR(20)` | `NOT NULL` | Higher secondary board (`Central`, `Others`) |
| `hsc_s` | `VARCHAR(30)` | `NOT NULL` | Higher secondary stream (`Commerce`, `Science`, `Arts`) |
| `degree_t` | `VARCHAR(30)` | `NOT NULL` | Degree type (`Comm&Mgmt`, `Sci&Tech`, `Others`) |
| `workex` | `VARCHAR(10)` | `NOT NULL` | Work experience (`Yes`, `No`) |
| `specialisation` | `VARCHAR(30)` | `NOT NULL` | MBA specialisation (`Mkt&Fin`, `Mkt&HR`) |
| `status` | `VARCHAR(20)` | `NOT NULL` | `CHECK (status IN ('Placed', 'Not Placed'))` |
| `salary` | `DECIMAL(12, 2)` | `NULL DEFAULT NULL` | `CHECK (salary IS NULL OR salary > 0.00)` — preserves SQL `NULL` for unplaced students |
| `record_hash` | `CHAR(64)` | `NOT NULL` | `UNIQUE (record_hash)` — prevents duplicate CSV re-imports |
| `created_at` | `TIMESTAMP` | `NOT NULL DEFAULT CURRENT_TIMESTAMP` | Row insertion timestamp |

**Indexes:** `idx_student_placements_status`, `idx_student_placements_degree_t`, `idx_student_placements_specialisation`, `idx_student_placements_workex`, `idx_student_placements_gender`.

---

## 2. Analytical SQL Queries (`database/analysis_queries.sql`)

All 16 queries are named via `-- @name: <query_name>` markers and executed via `src/analytics/sql_analytics.py`:

| # | Query Name | Purpose |
|---:|---|---|
| 1 | `total_student_count` | Count total student records in `student_placements` (expected: `215`). |
| 2 | `placed_student_count` | Count students with `status = 'Placed'`. |
| 3 | `not_placed_student_count` | Count students with `status = 'Not Placed'`. |
| 4 | `overall_placement_percentage` | Compute total, placed, not-placed counts and overall placement percentage. |
| 5 | `placement_percentage_by_gender` | Compare placement counts and placement rate across `gender`. |
| 6 | `placement_percentage_by_degree_type` | Compare placement counts and placement rate across undergraduate `degree_t`. |
| 7 | `placement_percentage_by_specialisation` | Compare placement counts and placement rate across MBA `specialisation`. |
| 8 | `work_experience_vs_placement` | Analyze `workex` (`Yes`/`No`) placement rates and average placed salary. |
| 9 | `avg_ssc_by_status` | Compute average, min, and max `ssc_p` grouped by `status`. |
| 10 | `avg_hsc_by_status` | Compute average, min, and max `hsc_p` grouped by `status`. |
| 11 | `avg_degree_by_status` | Compute average, min, and max `degree_p` grouped by `status`. |
| 12 | `avg_etest_by_status` | Compute average, min, and max `etest_p` grouped by `status`. |
| 13 | `avg_mba_by_status` | Compute average, min, and max `mba_p` grouped by `status`. |
| 14 | `avg_salary_placed` | Compute average `salary` strictly among placed students (`WHERE status = 'Placed' AND salary IS NOT NULL`). |
| 15 | `min_max_salary_placed` | Compute minimum and maximum `salary` among placed students (`WHERE status = 'Placed' AND salary IS NOT NULL`). |
| 16 | `salary_distribution_by_specialisation` | Compute placed count, min, average, max, and sample standard deviation of `salary` by `specialisation`. |

---

## 3. Environment Status & Execution Outcomes

> [!IMPORTANT]
> **Live MySQL Execution Pending Local Configuration**  
> During verification in this environment:
> - `.env` was not yet created from `.env.example`.
> - `mysql-connector-python` was not installed in Python (`No module named 'mysql'`).
> - No local MySQL Windows service or `mysql` CLI was detected.
>
> Consistent with project rules, **no query results or database counts have been fabricated** in this document.

### Verified Offline / Module Checks
- **`src/database/connection.py`:** Verified safe failure without exposing passwords when `.env` is unconfigured (`DatabaseConfigError` raised cleanly).
- **`src/database/import_data.py`:** Verified against `data/processed/cleaned_placement_data.csv` that `prepare_insert_rows()` generates `215` parameterized tuples with `215` unique `record_hash` values, `148` positive float salaries (`Placed`), and `67` `None` (SQL `NULL`) salaries (`Not Placed`).
- **`database/schema.sql` & `database/analysis_queries.sql`:** Verified DDL statement parsing and loading of all 16 named analytical queries.

---

## 4. Manual Configuration & Execution Steps (Required Locally)

Once MySQL Server is installed and running locally:

1. **Install the MySQL Python driver** (already listed in `requirements.txt`):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Create `.env` from `.env.example`** and enter your local MySQL credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
   Update `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DATABASE=campus_placement_db`, `MYSQL_USER`, and `MYSQL_PASSWORD`.
3. **Verify connection, create database/tables, import 215 records, and run all 16 SQL queries:**
   ```powershell
   python -m src.database.connection
   python -m src.database.create_tables
   python -m src.database.import_data
   python -m src.analytics.sql_analytics
   ```
4. **Re-run tests (including live MySQL integration check):**
   ```powershell
   python -m unittest tests/test_database_and_sql.py -v
   ```
   After executing against live MySQL, update this documentation with the actual observed query outputs and insights.
