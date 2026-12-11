# CampusPlacementAI — Final Implementation Report

**Project Title:** Campus Placement Analytics, Prediction and Agentic AI System  
**Workspace:** `Campus_Placement_Analytics`  
**Reference Document:** `CAMPUS PLACEMENT ANALYTICS -hvk.pdf`

---

## 1. Executive Summary

The workspace has been developed end-to-end into **CampusPlacementAI**, uniting **Project 1 (Campus Placement Data Analytics, SQLite/SQL Lab, Data Management & Quality, Classification, Salary Regression, Skill Gap Analysis, Custom Builder, Exports, Hugging Face AI Assistant, Agentic AI Workspace, System Monitoring)** and **Project 2 (Mini Search Engine — 107-Article Wikipedia Search + 9,000-Profile Student Search)** inside a unified 16-section Streamlit entry point (`main.py`), while keeping the standalone applications (`dashboard/app.py` and `mini_search_engine/dashboard/app.py`) and the original 215-row Kaggle pipeline completely preserved.

Across the complete workspace test suite (`python -m pytest mini_search_engine/tests/ tests/ -v`), **`82` tests passed and `1` optional live-MySQL test was skipped** (`45.99s`), `compileall` exited `0`, and all 16 sections of `main.py` plus all 9 pages of `dashboard/app.py` and `mini_search_engine/dashboard/app.py` passed automated Streamlit `AppTest` smoke execution.

---

## 2. Technology Stack & Architecture

- **Frontend / UI:** Python `3.12.7`, Streamlit `1.37.1`, Plotly `5.24.1`
- **Primary Database:** SQLite `3.45.3` (`data/campus_placement.db`, `?mode=ro` Read-Only SQL Lab, `sqlite3.Connection.backup()`)
- **Optional Secondary Database:** MySQL (`database/schema.sql`, `src/database/*`, `src/analytics/sql_analytics.py`)
- **Data & Numerics:** Pandas `2.2.2`, NumPy `1.26.4`, SciPy `1.13.1`
- **Machine Learning:** Scikit-learn `1.5.1`, Joblib `1.4.2`
- **Search & NLP:** Pure-Python Hash-Map `InvertedIndex`, `TFIDFRanker`, NLTK `3.9.1`, Requests `2.34.2`, BeautifulSoup4 `4.12.3`
- **Exports & Visualization:** OpenPyXL `3.1.5` (`.xlsx`), Matplotlib `3.9.2` (`PdfPages` PDF + static figures), Seaborn `0.13.2`
- **AI & Agentic Layer:** `huggingface_hub` `1.33.0` (`InferenceClient`), `python-dotenv`, deterministic tool planner & approval gate

---

## 3. Dataset Details & Provenance

1. **Primary Full-Suite Dataset (`data/synthetic/campus_placement_synthetic_9000.csv`):**
   - **Dimensions:** `9,000` records × `21` attributes (`0` duplicates, `9,000` unique `student_id`s).
   - **Provenance:** **Explicitly labeled synthetic** (`seed=42`, `is_synthetic=1` in SQLite `dataset_versions` and `data/schemas/placement_data_dictionary.json`), created because no genuine 9,000-row public institutional dataset with these exact 21 attributes exists locally.
   - **Observed Metrics:** `5,497` `Placed` (`61.08%`), `3,503` `Not Placed` (`38.92%`), mean CGPA `7.34`, mean coding score `59.29`, placed mean salary `9.77 LPA` (`3,503` `Not Placed` salaries preserved strictly as `NaN`/`NULL`).
2. **Preserved Original Kaggle Dataset (`data/raw/Placement_Data_Full_Class.csv` & `data/processed/cleaned_placement_data.csv`):**
   - `215` records × `15` raw (`14` cleaned) columns (`148` Placed, `67` Not Placed), preserved unmodified (SHA-256 verified).
3. **Project 2 Wikipedia Corpus (`mini_search_engine/data/raw/documents.json`):**
   - `107` genuine English Wikipedia articles (`465,885` raw words, `263,592` processed tokens, `17,908` unique terms).

---

## 4. Database Schema (`database/sqlite_schema.sql`)

SQLite (`data/campus_placement.db`, `PRAGMA foreign_keys = ON`) contains 7 tables:
- `dataset_versions`, `student_records` (indexed on status, branch, tier, role, cohort), `import_history`, `analytics_metadata`, `model_metadata`, `audit_events`, and `schema_migrations`.
- Read-Only SQL Lab (`execute_readonly_sql`) enforces URI `?mode=ro`, single-statement validation, and strict keyword rejection (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, etc.).

---

## 5. Machine Learning Results

### A. Extended 9,000-Row Placement Classification (`src/ml/extended_classification.py`)
Split: Stratified 80/20 (`7,200` train / `1,800` test, `random_state=42`); excludes `student_id`, `placement_status`, `company_type`, `company_name`, `salary_lpa`.

| Model | 5-Fold CV Acc | 5-Fold CV F1 | 5-Fold CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** *(Default)* | 0.7247 | 0.7623 | **0.8054** | **0.7289** | **0.8102** | 0.7261 | 0.7658 | **0.8073** |
| **Decision Tree** | 0.6871 | 0.7279 | 0.7557 | 0.6883 | 0.7701 | 0.6979 | 0.7322 | 0.7498 |
| **Random Forest** | 0.7240 | **0.7676** | 0.7936 | 0.7233 | 0.7915 | **0.7425** | **0.7662** | 0.7952 |

### B. Salary Regression (`src/ml/salary_train.py`, `salary_evaluate.py`, `salary_predict.py`)
Trained strictly on Placed rows (`5,497` total) with `TransformedTargetRegressor(log1p / expm1)` and pre-offer attributes only (`company_name` and `company_type` excluded).

| Model | Train $R^2$ | 5-Fold CV $R^2$ | CV MAE (LPA) | CV RMSE (LPA) | Test $R^2$ | Test MAE (LPA) | Test RMSE (LPA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Linear Regression** *(Default)* | 0.4845 | **0.4756** | **2.2841** | **2.9345** | **0.5245** | **2.1572** | **2.8255** |
| **Decision Tree Regressor** | 0.5334 | 0.4015 | 2.4407 | 3.1344 | 0.4394 | 2.3677 | 3.0680 |
| **Random Forest Regressor** | **0.6880** | 0.4557 | 2.3338 | 2.9896 | 0.5018 | 2.2255 | 2.8920 |

### C. Preserved 215-Row Kaggle Classification (`src/ml/train_models.py`, `evaluate_models.py`)
Logistic Regression (default, CV ROC-AUC `0.9386`, Test Acc `0.8605`), Decision Tree (Test Acc `0.7674`), Random Forest (Test Acc `0.8837`).

---

## 6. Skill Gap, Mini Search Engine, AI & Security Controls

- **Skill Gap Analysis (`src/skill_gap/analyzer.py`):** Evaluates candidate skills against 8 target-role taxonomies and placed peer benchmarks using `0.45 * Skill Coverage % + 0.20 * min(100, CGPA * 10) + 0.15 * Coding + 0.10 * Communication + 0.10 * Aptitude`. Empty skills are never invented.
- **Mini Search Engine (`mini_search_engine/`):**
  - Wikipedia Search (`107` articles, `17,908` terms, `0.3408 s` rebuild): Mean Precision@5 = `0.4000`, Mean Recall@5 = `1.0000`, MRR = `1.0000` across labeled benchmark queries.
  - Student-Profile Search (`9,000` profiles, `89` unique tokens, `0.1879 s` build): Compares custom TF-IDF Ranking (DSA II) vs Simple Keyword Match (DSA I) with branch/tier/status filters.
- **AI Assistant & Agentic AI (`src/ai/`):** Grounded strictly in verified SQLite/ML outputs; falls back cleanly without `HUGGINGFACE_API_TOKEN`; sensitive agent tools (`backup_database`, `rollback_dataset_version`, `retrain_models`, `delete_dataset_version`) enforce `requires_approval=True`.
- **Security Controls:** No committed `.env`, regex secret redaction in `system_monitor.py`, 25 MB CSV upload limit, parameterized SQLite queries, and `?mode=ro` SQL Lab blocking DDL/DML.

---

## 7. Known Limitations & Environment Dependencies

1. **Synthetic Primary Dataset:** The 9,000-row dataset is synthetic (`seed=42`); it demonstrates system capabilities and should not be cited as real university placement statistics.
2. **Optional MySQL Server:** Not installed/configured locally (`test_live_mysql_server_connection` skipped).
3. **Optional Hugging Face API Token:** Live `InferenceClient` responses require setting `HUGGINGFACE_API_TOKEN` in `.env` or session UI; tested locally with mocks and grounded fallback.

---

## 8. Launch Commands

- **Full Unified Suite (All 16 Sections):**
  ```powershell
  python -m streamlit run main.py
  ```
- **Standalone Project 1 (215-Row Kaggle Dashboard):**
  ```powershell
  python -m streamlit run dashboard/app.py
  ```
- **Standalone Project 2 (Mini Search Engine):**
  ```powershell
  python -m streamlit run mini_search_engine/dashboard/app.py
  ```
- **Complete Test Suite:**
  ```powershell
  python -m pytest mini_search_engine/tests/ tests/ -v
  ```

---

## 9. Final Acceptance Checklist (20 / 20 Criteria)

| # | Acceptance Criterion | Verification Basis | Status |
|---:|---|---|---|
| 1 | All required modules exist and work | `compileall` exit `0`; `82` pytest cases pass | **Verified** |
| 2 | Dataset management works | Upload, mapping, import, compare, rollback tested | **Verified** |
| 3 | SQLite is primary database | `data/campus_placement.db` seeded (`9,000` rows), `?mode=ro`, backups tested | **Verified** |
| 4 | Data quality analysis works | 0–100 score, IQR outliers, non-destructive clean tested | **Verified** |
| 5 | Placement analytics work | `extended_analytics.py` + `eda.py` tested | **Verified** |
| 6 | Placement classification works | 215-row (`6/6` tests) + 9,000-row (`2/2` tests) verified | **Verified** |
| 7 | Salary regression works | Placed-only regressors (`R2`, `MAE`, `RMSE`, CV) tested | **Verified** |
| 8 | Skill gap analysis works | Readiness, benchmarks, progress tracking tested | **Verified** |
| 9 | Wikipedia search works | `107` docs, `26/26` Project 2 tests + MRR `1.0` verified | **Verified** |
| 10 | Student-profile search works | `9,000` profiles TF-IDF vs Keyword Match tested | **Verified** |
| 11 | Custom dashboard builder works | All 8 chart types + save/load tested | **Verified** |
| 12 | CSV, Excel and PDF exports work | Valid CSV, `PK` `.xlsx`, and `%PDF` outputs tested | **Verified** |
| 13 | Hugging Face assistant works when configured | Grounded fallback + mocked `InferenceClient` tested *(live API needs user token)* | **Verified (Local/Mocked)** |
| 14 | Agentic AI workflows work with approval controls | Planner, safe tools, and unapproved-block verified | **Verified** |
| 15 | System monitoring works | Health snapshot, audit logs, redaction tested | **Verified** |
| 16 | All modules integrated in `main.py` | All 16 sections pass Streamlit `AppTest` | **Verified** |
| 17 | Unit and integration tests pass | `82 passed, 1 skipped` (optional live MySQL) | **Verified** |
| 18 | Documentation accurately describes implementation | All reports match observed code & outputs | **Verified** |
| 19 | No fabricated data or metrics presented | Synthetic data explicitly labeled; real test metrics logged | **Verified** |
| 20 | Known limitations and environment dependencies documented | Synthetic provenance, MySQL, and HF token notes explicit | **Verified** |
