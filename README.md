# CampusPlacementAI — Campus Placement Analytics, Prediction, Mini Search Engine & Agentic AI System

A modular, test-verified academic platform unifying **Project 1 (Campus Placement Analytics, ML, SQLite/SQL Lab, Skill Gap, Reports, AI & Agentic Workspace)** and **Project 2 (Mini Search Engine — Wikipedia & Student-Profile Search)** under one Streamlit entry point (`main.py`).

---

## Architecture & Modules

```text
Campus_Placement_Analytics/
├── main.py                                      # Unified 16-section Streamlit application
├── requirements.txt                             # Python dependencies
├── .env.example                                 # Template for optional MySQL & Hugging Face tokens
├── data/
│   ├── campus_placement.db                      # Primary SQLite database (9,000 records + versions + audit logs)
│   ├── synthetic/campus_placement_synthetic_9000.csv  # Reproducible 9,000x21 synthetic dataset (seed=42)
│   ├── schemas/placement_data_dictionary.json   # 21-attribute data dictionary & provenance
│   ├── raw/Placement_Data_Full_Class.csv        # Preserved original Kaggle dataset (215x15)
│   └── processed/cleaned_placement_data.csv     # Preserved cleaned Kaggle dataset (215x14)
├── database/
│   ├── sqlite_schema.sql                        # SQLite schema (student_records, dataset_versions, import_history, model_metadata, audit_events)
│   ├── sqlite_connection.py                     # SQLite transactions & ?mode=ro SQL Lab validator
│   ├── repositories/student_repository.py       # Versioned imports, rollback & audit logging
│   ├── backup.py                                # SQLite hot backup & restore
│   ├── schema.sql & analysis_queries.sql        # Optional MySQL schema & 16 queries
│   └── migrations/001_initial_schema.sql
├── src/
│   ├── data_management/                         # dataset_generator.py, manager.py, quality.py
│   ├── preprocessing/                           # Original 215-row pipeline (unchanged)
│   ├── analytics/                               # eda.py (215-row), extended_analytics.py (9,000-row), sql_analytics.py
│   ├── ml/                                      # train_models.py, evaluate_models.py, predict.py, extended_classification.py, salary_*.py
│   ├── skill_gap/analyzer.py                    # Role taxonomy, readiness score & peer benchmarks
│   ├── exports/report_exporter.py               # CSV, Excel (.xlsx) & PDF (PdfPages) export engine
│   ├── ai/                                      # hf_assistant.py & agentic_workspace.py
│   └── monitoring/system_monitor.py             # DB/model/AI health & secret-redacted audit logs
├── mini_search_engine/                          # Independent Project 2 (107 Wikipedia + 9,000 Student search)
│   ├── src/                                     # data_collection.py, preprocessing.py, indexing.py, ranking.py, search.py, student_search.py, evaluation.py
│   ├── dashboard/app.py                         # Standalone Search Engine Streamlit UI
│   └── reports/                                 # dataset_report.md, index_report.md, tfidf_ranking_report.md, performance_report.md, algorithm_analysis.md
├── dashboard/
│   ├── app.py                                   # Standalone 215-row Kaggle Placement Dashboard
│   ├── components/                              # data_loader.py, theme.py, charts.py, custom_builder.py
│   └── pages/                                   # 9 legacy pages + full_suite_pages.py
├── models/                                      # 9 serialized joblib pipelines + metadata JSONs
├── reports/                                     # Audit, foundation, SQLite, EDA, ML, salary, skill gap, AI & final reports
└── tests/                                       # Unit, integration, security & Streamlit AppTest suites
```

---

## Setup & Execution

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Optional environment secrets (`.env`):**
   - Copy `.env.example` to `.env` if you want to enable live **Hugging Face AI Assistant** responses (`HUGGINGFACE_API_TOKEN`) or optional **MySQL** (`MYSQL_*`).
   - Without `.env`, the application runs completely using **SQLite (`data/campus_placement.db`)** and **grounded local AI fallback mode**.
3. **Launch the Unified Application (all 16 sections):**
   ```powershell
   python -m streamlit run main.py
   ```
4. **Or launch individual standalone modules:**
   ```powershell
   python -m streamlit run dashboard/app.py
   python -m streamlit run mini_search_engine/dashboard/app.py
   ```
5. **Run all tests:**
   ```powershell
   python -m pytest mini_search_engine/tests/ tests/ -v
   ```
