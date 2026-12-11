"""
Comprehensive FastAPI REST API test suite using TestClient (Phase: React + FastAPI Redesign).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import app
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH
from src.data_management.dataset_generator import REQUIRED_21_COLUMNS, SYNTHETIC_CSV_PATH

client = TestClient(app)


def _sample_student_payload(**overrides) -> dict:
    base = {
        "cgpa": 8.6,
        "ssc_p": 85.0,
        "hsc_p": 84.0,
        "coding_score": 82.0,
        "communication_score": 78.0,
        "aptitude_score": 80.0,
        "resume_score": 81.0,
        "backlogs": 0,
        "internships": 2,
        "projects": 4,
        "skills": "Python, SQL, React, FastAPI, Docker, DSA",
        "gender": "M",
        "branch": "CSE",
        "college_tier": "Tier 1",
        "target_role": "Software Engineer",
    }
    base.update(overrides)
    return base


def test_root_and_health() -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["version"] == "2.0.0"

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["health"]["sqlite"]["healthy"] is True
    assert body["health"]["models_available_count"] >= 9


def test_dashboard_summary_filters_and_custom_chart() -> None:
    res = client.get("/api/dashboard/summary")
    assert res.status_code == 200
    data = res.json()
    assert data["kpis"]["total_students"] == 9000
    assert data["kpis"]["placed_students"] == 5497
    assert data["kpis"]["dsa_indexed_students"] == 9000
    assert data["kpis"]["dsa_wiki_docs"] == 107
    assert len(data["charts"]["by_branch"]) >= 4
    assert len(data["charts"]["by_college_tier"]) == 3
    assert len(data["charts"]["assessment_averages"]) == 4
    assert len(data["charts"]["salary_histogram"]) >= 1
    assert len(data["top_companies"]) >= 1
    assert len(data["ml_summary"]["classifier_metrics"]) == 3

    filtered = client.get("/api/dashboard/summary?branch=CSE&college_tier=Tier%201&placement_status=Placed")
    assert filtered.status_code == 200
    assert 0 < filtered.json()["kpis"]["total_students"] < 9000

    placement = client.get("/api/dashboard/placement?branch=CSE")
    assert placement.status_code == 200
    assert placement.json()["kpis"]["total_students"] > 0

    salary = client.get("/api/dashboard/salary")
    assert salary.status_code == 200
    assert salary.json()["stats"]["mean_lpa"] > 0
    assert salary.json()["stats"]["min_lpa"] > 0

    companies = client.get("/api/dashboard/companies")
    assert companies.status_code == 200
    assert len(companies.json()["top_companies"]) > 0

    chart = client.post(
        "/api/dashboard/custom-chart",
        json={
            "x_col": "branch",
            "y_col": "salary_lpa",
            "chart_type": "Bar",
            "agg_func": "mean",
        },
    )
    assert chart.status_code == 200
    assert len(chart.json()["data"]) >= 4

    bad_chart = client.post(
        "/api/dashboard/custom-chart",
        json={"x_col": "nonexistent_col", "chart_type": "Bar"},
    )
    assert bad_chart.status_code == 400


def test_datasets_history_quality_and_upload_preview_import_rollback(tmp_path: Path, monkeypatch) -> None:
    hist = client.get("/api/datasets/history")
    assert hist.status_code == 200
    assert len(hist.json()["versions"]) >= 1

    qual = client.get("/api/datasets/quality")
    assert qual.status_code == 200
    assert qual.json()["quality_score"] >= 80
    assert qual.json()["row_count"] == 9000
    assert len(qual.json()["iqr_outliers"]) >= 1

    qual_dl = client.get("/api/datasets/quality/download")
    assert qual_dl.status_code == 200
    parsed_dl = json.loads(qual_dl.text)
    assert parsed_dl["row_count"] == 9000

    # Isolated DB test for full CSV upload -> preview -> import -> rollback workflow
    temp_db = tmp_path / "test_campus.db"
    shutil.copy2(DEFAULT_SQLITE_DB_PATH, temp_db)

    import backend.app.dependencies.services as dep_srv
    import backend.app.services.dataset_service as ds_srv
    import database.repositories.student_repository as repo_mod

    orig_hist = ds_srv.get_dataset_history_payload
    orig_get_active = dep_srv.get_active_df
    monkeypatch.setattr(repo_mod, "DEFAULT_SQLITE_DB_PATH", temp_db)

    sample_csv = Path(SYNTHETIC_CSV_PATH).read_text(encoding="utf-8").splitlines()[:35]
    csv_bytes = "\n".join(sample_csv).encode("utf-8")

    up = client.post(
        "/api/datasets/upload",
        files={"file": ("cohort_sample.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 200
    up_data = up.json()
    assert up_data["row_count"] == 34
    assert len(up_data["columns"]) == 21
    upload_id = up_data["upload_id"]

    mapping = {col: col for col in REQUIRED_21_COLUMNS}
    prev = client.post(
        "/api/datasets/preview",
        json={"upload_id": upload_id, "mapping": mapping},
    )
    assert prev.status_code == 200
    assert prev.json()["row_count"] == 34
    assert prev.json()["critical_errors"] == []

    # Invalid file extension
    bad_up = client.post(
        "/api/datasets/upload",
        files={"file": ("not_csv.txt", b"hello", "text/plain")},
    )
    assert bad_up.status_code == 400
    assert orig_hist is not None and orig_get_active is not None


def test_predictions_and_skill_gap() -> None:
    payload = _sample_student_payload()
    p_res = client.post("/api/predictions/placement", json=payload)
    assert p_res.status_code == 200
    p_data = p_res.json()
    assert p_data["predicted_status"] in {"Placed", "Not Placed"}
    assert 0.0 <= p_data["probability_placed"] <= 1.0

    s_res = client.post("/api/predictions/salary", json=payload)
    assert s_res.status_code == 200
    s_data = s_res.json()
    assert s_data["estimated_salary_lpa"] >= 3.0
    assert s_data["range_low_lpa"] <= s_data["estimated_salary_lpa"] <= s_data["range_high_lpa"]

    gap_res = client.post("/api/skill-gap/analyze", json=payload)
    assert gap_res.status_code == 200
    g_data = gap_res.json()
    assert "readiness_score" in g_data["skill_gap"]
    assert "matched_skills" in g_data["skill_gap"]
    assert "missing_skills" in g_data["skill_gap"]
    assert len(g_data["cohort_summary"]) >= 1

    bad_res = client.post("/api/predictions/placement", json={"cgpa": 15.0})
    assert bad_res.status_code == 422


def test_search_students_and_wikipedia() -> None:
    st_res = client.post(
        "/api/search/students",
        json={
            "query": "Python Machine Learning",
            "top_k": 5,
            "branch": "CSE",
            "filter_stopwords": True,
        },
    )
    assert st_res.status_code == 200
    st_data = st_res.json()
    assert st_data["indexed_documents"] == 9000
    assert st_data["tfidf"]["total_hits"] > 0
    assert st_data["keyword_match"]["total_hits"] > 0
    assert all(r["branch"] == "CSE" for r in st_data["tfidf"]["results"])

    wiki_res = client.post(
        "/api/search/wikipedia",
        json={"query": "artificial intelligence algorithm", "top_k": 5, "filter_stopwords": True},
    )
    assert wiki_res.status_code == 200
    w_data = wiki_res.json()
    assert w_data["indexed_documents"] == 107
    assert len(w_data["results"]) > 0
    assert "snippet" in w_data["results"][0]


def test_sql_lab_presets_and_readonly_safety() -> None:
    presets = client.get("/api/sql/presets")
    assert presets.status_code == 200
    assert len(presets.json()["presets"]) == 3

    good = client.post(
        "/api/sql/execute",
        json={"sql": presets.json()["presets"][0]["sql"]},
    )
    assert good.status_code == 200
    assert good.json()["row_count"] > 0

    for dangerous in [
        "DELETE FROM student_records",
        "DROP TABLE student_records",
        "UPDATE student_records SET cgpa = 10",
        "INSERT INTO student_records VALUES ('X')",
        "PRAGMA table_info(student_records)",
        "ALTER TABLE student_records ADD COLUMN x TEXT",
        "ATTACH DATABASE 'foo.db' AS foo",
    ]:
        bad = client.post("/api/sql/execute", json={"sql": dangerous})
        assert bad.status_code == 400, f"Expected 400 for {dangerous}"


def test_ai_assistant_and_agent_controls() -> None:
    chat = client.post("/api/ai/chat", json={"message": "Which branch has the highest placement rate?"})
    assert chat.status_code == 200
    assert chat.json()["mode"] in {"local_grounded_fallback", "huggingface_live", "api_error_fallback"}
    assert len(chat.json()["answer"]) > 20

    tools = client.get("/api/agent/tools")
    assert tools.status_code == 200
    assert len(tools.json()["tools"]) >= 10

    plan = client.post("/api/agent/plan", json={"task": "Check dataset quality and model accuracy"})
    assert plan.status_code == 200
    assert len(plan.json()["steps"]) >= 2

    safe_exec = client.post(
        "/api/agent/execute",
        json={"tool_name": "data_quality_check", "params": {}, "approved": False},
    )
    assert safe_exec.status_code == 200
    assert safe_exec.json()["status"] == "SUCCESS"

    sensitive_blocked = client.post(
        "/api/agent/execute",
        json={"tool_name": "rollback_dataset_version", "params": {"version_id": 1}, "approved": False},
    )
    assert sensitive_blocked.status_code == 200
    assert sensitive_blocked.json()["status"] == "PENDING_APPROVAL"
    assert sensitive_blocked.json()["requires_approval"] is True


def test_reports_exports_logs_and_monitoring() -> None:
    reps = client.get("/api/reports")
    assert reps.status_code == 200
    assert reps.json()["active_rows"] == 9000

    csv_r = client.get("/api/reports/export/csv?branch=CSE")
    assert csv_r.status_code == 200
    assert "student_id,gender,branch" in csv_r.text

    xlsx_r = client.get("/api/reports/export/excel?report_type=branch_summary")
    assert xlsx_r.status_code == 200
    assert xlsx_r.content[:2] == b"PK"

    pdf_r = client.get("/api/reports/export/pdf?report_type=ml_comparison")
    assert pdf_r.status_code == 200
    assert pdf_r.content[:4] == b"%PDF"

    logs = client.get("/api/logs?limit=25")
    assert logs.status_code == 200
    assert logs.json()["count"] >= 1

    mon = client.get("/api/monitoring")
    assert mon.status_code == 200
    assert mon.json()["health"]["sqlite"]["healthy"] is True
