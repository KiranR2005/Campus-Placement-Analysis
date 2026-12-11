# CampusPlacementAI — Campus Placement Analytics, Prediction, Mini Search Engine & Agentic AI System

A modular, test-verified academic platform unifying **Project 1 (Campus Placement Analytics, ML, SQLite/SQL Lab, Skill Gap, Reports, AI & Agentic Workspace)** and **Project 2 (Mini Search Engine — Wikipedia & Student-Profile Search)** featuring a modern **React + Vite + FastAPI** web application alongside the preserved legacy **Streamlit** UI (`main.py`).

---

## Architecture & Modules

```text
Campus_Placement_Analytics/
├── backend/                                     # FastAPI REST API wrapping SQLite, ML, Search & AI modules
│   └── app/
│       ├── main.py                              # FastAPI application entrypoint & CORS setup
│       ├── routers/                             # health, dashboard, datasets, predictions, search, sql_lab, ai_agent, reports_monitoring
│       ├── services/                            # Analytics & dataset upload/mapping services
│       ├── dependencies/                        # Cached DB & search index providers
│       └── schemas/                             # Pydantic v2 request schemas
├── frontend/                                    # Primary React + Vite + Recharts + Axios UI
│   ├── package.json                             # React 18, Vite 5, React Router, Recharts, Lucide, Axios, Vitest
│   └── src/
│       ├── pages/                               # Dashboard, Analytics, Dataset & Quality, ML & Skill Gap, DSA Search, SQL Lab, AI & Agent, Reports
│       ├── components/                          # TopNavbar, Common UI, ToastProvider, Recharts components
│       ├── context/ThemeContext.jsx             # Light/Dark theme persistence
│       └── api/client.js                        # Axios REST API client
├── main.py                                      # Preserved legacy unified Streamlit application
├── requirements.txt                             # Python backend & ML dependencies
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

### 1. Primary Full-Stack Application (React + FastAPI)

1. **Install Python backend dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Start the FastAPI REST backend (port 8000):**
   ```powershell
   uvicorn backend.app.main:app --reload --port 8000
   ```
3. **Install & start the React frontend (port 5173):**
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
4. **Open in browser:**
   - Primary React UI: `http://localhost:5173`
   - FastAPI Interactive Docs: `http://127.0.0.1:8000/docs`

### 2. Optional Environment Secrets (`.env`)
- Copy `.env.example` to `.env` if you want to enable live **Hugging Face AI Assistant** responses (`HUGGINGFACE_API_TOKEN`) or optional **MySQL** (`MYSQL_*`).
- Without `.env`, the application runs completely using **SQLite (`data/campus_placement.db`)** and **grounded local AI fallback mode**.

### 3. Legacy Streamlit Interfaces (Preserved)
```powershell
python -m streamlit run main.py
python -m streamlit run dashboard/app.py
python -m streamlit run mini_search_engine/dashboard/app.py
```

### 4. Automated Test Suites
```powershell
python -m pytest mini_search_engine/tests/ tests/ -v
cd frontend; npm test; npm run build
```
