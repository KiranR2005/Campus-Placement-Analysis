# Agentic AI Workspace Documentation (Phase 13)

**Module:** `src/ai/agentic_workspace.py`

## 1. Controlled Tool Registry & Approval Policy

| Tool Name | Purpose | Approval Required |
|---|---|---|
| `dataset_profile` | Active SQLite dataset row/column/branch summary | No (Read-only) |
| `data_quality_check` | 0–100 quality score and IQR outlier diagnostics | No (Read-only) |
| `sql_analytics` | Read-only SQLite `SELECT` analytics (`?mode=ro`) | No (Read-only) |
| `placement_analytics` | Placement KPIs and branch/tier breakdowns | No (Read-only) |
| `model_evaluation` | Classification & salary regression metrics | No (Read-only) |
| `student_search` | TF-IDF student-profile search | No (Read-only) |
| `skill_gap_analysis` | Role competency & peer benchmark readiness check | No (Read-only) |
| `generate_report_summary` | CSV report export preview | No (Read-only) |
| `backup_database` | Creates SQLite hot backup file | **Yes (Explicit Approval)** |
| `rollback_dataset_version` | Switches active dataset version in SQLite | **Yes (Explicit Approval)** |
| `retrain_models` | Retrains and overwrites classification & salary models | **Yes (Explicit Approval)** |
| `delete_dataset_version` | Deletes an inactive dataset version | **Yes (Explicit Approval)** |

## 2. Security Controls
- **No Arbitrary Code / SQL:** The agent can invoke only named handlers in `AGENT_TOOL_REGISTRY`; `sql_analytics` delegates strictly to `execute_readonly_sql()`.
- **Mandatory Approval Gate:** Calling `execute_agent_tool(..., approved=False)` on any sensitive tool returns `PENDING_APPROVAL` and logs `blocked_unapproved:<tool>` in `audit_events`.
- **Full Auditability:** Every execution attempt, outcome, duration, and error is logged to SQLite `audit_events`.
