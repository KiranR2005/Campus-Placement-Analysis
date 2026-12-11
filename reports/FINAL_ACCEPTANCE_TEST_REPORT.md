# CampusPlacementAI — Final Real-World Acceptance Test Report

**QA Scope:** End-to-End Real-World Acceptance Testing across all 15 Verification Scenarios  
**Workspace:** `Campus_Placement_Analytics`  
**Automated Test Suite Post-Fix:** `python -m pytest mini_search_engine/tests/ tests/ -v` → **`82 passed, 1 skipped`** (`55.29s`) | `compileall` exit code `0`

---

## 1. Acceptance Summary Counts

Across the **15** QA scenarios requested (plus sub-checks for live external APIs):

| Outcome | Count | Scenarios |
|---|---:|---|
| **PASS** | **14** | Scenarios 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15 |
| **PARTIAL / BLOCKED BY EXTERNAL CREDENTIALS** | **1** | Scenario 11: AI fallback (`local_grounded_fallback`) & invalid-token 401 error handling (`api_error_fallback`) **PASSED**; live valid-token Hugging Face completion is **BLOCKED** (no real `HUGGINGFACE_API_TOKEN` configured in `.env`). *(Optional live MySQL connection test in pytest is also `SKIPPED` for the same local environment reason; primary SQLite is fully operational.)* |
| **FAIL** | **0** | 2 defects discovered during QA were fixed and re-verified as **PASS** |
| **NOT TESTED** | **0** | Every scenario was executed directly |

---

## 2. Defects Discovered & Fixed During QA

1. **Stale Student-Profile Search Cache Across Dataset Version Changes (`mini_search_engine/dashboard/app.py`):**
   - *Observed Defect:* `get_cached_student_engine()` used `@st.cache_resource` with zero arguments, so switching or importing a new dataset version left the search workbench querying the previously cached version (`20` rows vs `9,000` rows).
   - *Fix Applied:* Added `active_version_id: int | None` (resolved via `get_active_version_id()`) as the cache key parameter to `get_cached_student_engine(active_version_id)`.
   - *Re-Verification:* Re-ran Section 10 Student Search UI via `AppTest` on `v1_synthetic_9000`: returned **`383 hits`** in **`4.88 ms` (TF-IDF)** and **`2.96 ms` (Keyword Match)**.
2. **Custom Dashboard Builder Apply/Reset UI Refresh (`dashboard/pages/full_suite_pages.py`):**
   - *Observed Defect:* Clicking `Apply Loaded Config` or `Reset to Default` updated `st.session_state["builder_cfg"]` without immediately triggering `st.rerun()`.
   - *Fix Applied:* Added `st.rerun()` inside both handlers and re-verified via `test_main_py_all_16_sections_render_without_error`.

---

## 3. Detailed Scenario-by-Scenario QA Log

| # | Scenario | Status | Exact Steps Executed | Actual Observed Output / Evidence |
|---:|---|---|---|---|
| **1** | Start unified `main.py` via Streamlit server | **PASS** | Launched `python -m streamlit run main.py --server.headless true --server.port 8502`; queried `/_stcore/health` and `/`. | `health_ok=True`, `http_status=200`. |
| **2** | Load all 16 navigation sections in `main.py` | **PASS** | Ran `AppTest.from_file("main.py")` iterating across all 16 sidebar radio options. | `Sidebar count = 16`; `0` exceptions across all 16 sections. |
| **3** | Test standalone `dashboard/app.py` & `mini_search_engine/dashboard/app.py` | **PASS** | Launched HTTP servers on ports `8503` & `8504` + ran `AppTest` suites (`test_dashboard.py`, `test_evaluation_and_student_search.py`). | Both returned `health_ok=True`, `http_status=200`; all 9 `dashboard/app.py` pages and search UI passed `AppTest`. |
| **4** | CSV upload, mapping, validation, import history & DB persistence | **PASS** | Renamed `branch`→`department`, `salary_lpa`→`package`; ran `parse_uploaded_csv`, `auto_detect_column_mapping`, `apply_column_mapping`, `validate_and_import_mapped_dataset("qa_temp_v2")`; rendered Section 2 UI. | Imported `20` rows (`version_id=2`, quality `99.17/100`), `3` tables rendered in Section 2 (`Dataset Versions`, `Import History`, comparison). |
| **5** | Placement prediction (valid & invalid inputs) | **PASS** | Submitted Section 6 form in `AppTest`; tested leakage (`salary_lpa`) and missing fields on `predict_extended_placement` & `predict_placement`. | Valid: `Prediction: Placed | Placed Prob: 97.44% | Model: Logistic Regression`. Invalid: raised `ValueError` / `PredictionInputError`. |
| **6** | Salary prediction & evaluation metrics | **PASS** | Submitted Section 7 form in `AppTest`; verified `salary_metadata.json` (`LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`). | Rendered `Linear Regression (Trained on 4,397 Placed records; n_test = 1,100)` & `Estimated Package: 16.45 LPA (Range: 14.19 – 18.71 LPA)`. |
| **7** | Skill-gap analysis with sample profiles | **PASS** | Entered `"Python, SQL"` for `Software Engineer (CSE)` in Section 8 `AppTest` and submitted. | `Readiness Score = 56.56 / 100`, `Role Skill Coverage = 28.57%`, `Peer Avg (Software Engineer (CSE)) = 10.46 LPA`. |
| **8** | Wikipedia search & Student search separately | **PASS** | Ran `"hash table time complexity"` in Section 9 and `"aws docker cloud"` (`branch="CSE"`) in Section 10 via `AppTest`. | Wiki: `107` docs, `102` candidates, `5` returned, `5.40 ms`. Student: `383 hits` (`4.88 ms` TF-IDF, `2.96 ms` Keyword). |
| **9** | Custom dashboard creation | **PASS** | Switched chart type to `Pie`, saved `qa_pie_cfg` in Section 12 `AppTest` (then cleaned up temp config). | `Saved configuration qa_pie_cfg.`; all 8 chart types verified in `test_builder_and_exports.py`. |
| **10** | Generate & open CSV, Excel, and PDF exports | **PASS** | Verified all 6 report scopes in Section 15 `AppTest`; wrote CSV, `.xlsx`, `.pdf` to disk and opened via `pandas.read_csv`, `openpyxl.load_workbook`, `pypdf.PdfReader`. | CSV: `50 × 21`; XLSX: sheets `['Summary', 'Students']`, `A1='Report Title'`, `B1='QA Export Report'`; PDF: `2` pages containing `'QA Export Report'`. |
| **11** | AI Assistant fallback & API error handling | **PASS (Fallback & Error) / BLOCKED (Live Valid Token)** | Submitted question in Section 13 `AppTest` without token; called `ask_placement_assistant(..., override_token="hf_invalid_qa_token_123456789")`. | Missing token → `local_grounded_fallback` with real `9,000 × 21` stats. Invalid token → `api_error_fallback` (`401 Unauthorized`), `token leaked: False`. Live valid-token call **BLOCKED** (no `HUGGINGFACE_API_TOKEN` configured). |
| **12** | Agentic AI tools, approval gate, logs & safety | **PASS** | Selected `backup_database` in Section 14 `AppTest` without approval checkbox; clicked `Run Tool`; verified `execute_agent_tool` & `audit_events`. | Blocked with warning: `"Sensitive operation 'backup_database' requires explicit user approval before execution."` Read-only tools succeed and log to `audit_events`. |
| **13** | Monitoring & audit logs | **PASS** | Rendered Section 16 `AppTest` and queried `get_audit_logs`. | Metrics: `SQLite Health = Healthy`, `Student Rows (SQLite) = 9,000`, `Saved ML Pipelines = 9 / 9`, `Hugging Face API = Fallback Mode`; `22` audit rows retrieved cleanly. |
| **14** | SQLite persistence across app/process restart | **PASS** | Imported `qa_temp_v2` in Process 1; exited; started fresh Python Process 2 and queried SQLite; restored `v1_synthetic_9000` (`9,000` rows) & deleted temp version. | Process 2 read `RESTART_ACTIVE_ROWS: 20 VERSIONS: ['qa_temp_v2', 'v1_synthetic_9000']` across restart; restored cleanly to `9,000` rows. |
| **15** | Original 215×15 CSV & 107 Wikipedia docs unchanged | **PASS** | Verified SHA-256 checksums of `Placement_Data_Full_Class.csv`, `cleaned_placement_data.csv`, and `documents.json`. | All 3 SHA-256 digests match pre-QA baseline exactly. *(9,000-row dataset remains explicitly labeled synthetic.)* |

---

## 4. Final Readiness & Manual Actions Required

- **Demonstration Readiness:** **READY for academic demonstration** via `python -m streamlit run main.py`. All 16 sections, SQLite persistence, both ML suites (classification + salary regression), skill gap analysis, both search engines, custom builder, CSV/Excel/PDF exports, grounded AI fallback, Agentic AI with approval controls, and monitoring logs work end-to-end.
- **Manual Actions (Optional External Services Only):**
  1. *(Optional)* Create `.env` from `.env.example` and add a valid `HUGGINGFACE_API_TOKEN` to test live remote Hugging Face LLM responses.
  2. *(Optional)* Install MySQL Server + `mysql-connector-python` and add `MYSQL_*` credentials to `.env` if you also want to demo the optional secondary MySQL backend.
