"""
Modular Streamlit page views for CampusPlacementAI unified suite (Phases 3-15).

Reuses backend modules across data_management, analytics, ml, skill_gap, exports,
ai, database, and monitoring without duplicating business logic.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.custom_builder import (
    SUPPORTED_CHART_TYPES,
    build_custom_chart,
    default_builder_config,
    load_saved_configs,
    save_builder_config,
)
from dashboard.components.theme import render_kpi_card, render_page_header
from database.backup import backup_sqlite_database
from database.repositories.student_repository import (
    get_import_history,
    list_dataset_versions,
    log_audit_event,
    rollback_to_version,
)
from database.sqlite_connection import (
    DEFAULT_SQLITE_DB_PATH,
    ReadOnlySQLValidationError,
    SQLiteDatabaseError,
    execute_readonly_sql,
)
from mini_search_engine.src.evaluation import evaluate_wikipedia_search
from src.ai.agentic_workspace import AGENT_TOOL_REGISTRY, execute_agent_tool, plan_agent_workflow
from src.ai.hf_assistant import ask_placement_assistant
from src.analytics.extended_analytics import (
    analyze_technical_skills,
    compute_all_extended_analytics,
    compute_extended_kpis,
    placement_rate_by_dimension,
)
from src.data_management.dataset_generator import TARGET_ROLES
from src.data_management.manager import (
    apply_column_mapping,
    auto_detect_column_mapping,
    compare_dataset_versions,
    detect_column_types,
    parse_uploaded_csv,
    validate_and_import_mapped_dataset,
)
from src.data_management.quality import assess_data_quality, clean_dataset_non_destructive
from src.exports.report_exporter import (
    export_dataframe_csv_bytes,
    export_report_excel_bytes,
    export_report_pdf_bytes,
)
from src.ml.extended_classification import (
    EXTENDED_CLF_METADATA_PATH,
    EXTENDED_CLF_NAMES,
    predict_extended_placement,
)
from src.ml.salary_evaluate import SALARY_METADATA_PATH
from src.ml.salary_predict import predict_salary_package
from src.ml.salary_train import SALARY_MODEL_NAMES
from src.monitoring.system_monitor import (
    get_audit_logs,
    get_model_evaluation_history,
    get_system_health_snapshot,
)
from src.skill_gap.analyzer import (
    analyze_student_skill_gap,
    compute_cohort_skill_gap_summary,
    get_role_taxonomy,
)


def render_overview(df: pd.DataFrame) -> None:
    """1. Unified Project Overview page."""
    kpis = compute_extended_kpis(df)
    versions = list_dataset_versions()
    is_synth = bool(not versions.empty and int(versions.iloc[0]["is_synthetic"]) == 1)

    render_page_header(
        "CampusPlacementAI — Overview",
        "Campus Placement Analytics, Prediction, Mini Search Engine & Agentic AI System.",
        badge="Unified Suite",
    )
    if is_synth:
        st.info(
            "Active dataset in SQLite is the **9,000-record × 21-attribute synthetic dataset** "
            "matching the specification schema. The original 215-row Kaggle dataset remains preserved separately."
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Students", f"{kpis['total_students']:,}", f"Avg CGPA: {kpis['avg_cgpa']}")
    with c2:
        render_kpi_card("Placed Students", f"{kpis['placed_students']:,}", f"Rate: {kpis['placement_rate_pct']}%", variant="placed")
    with c3:
        render_kpi_card("Not Placed", f"{kpis['not_placed_students']:,}", "Salary preserved as NULL", variant="not-placed")
    with c4:
        render_kpi_card("Avg Placed Salary", f"{kpis['avg_salary_lpa']} LPA", f"Median: {kpis['median_salary_lpa']} LPA", variant="accent")

    st.markdown("---")
    analytics = compute_all_extended_analytics(df)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            px.bar(analytics["by_branch"], x="branch", y="placement_rate_pct", color="branch", text="placement_rate_pct", title="Placement Rate by Branch (%)"),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            px.pie(analytics["company_type"], names="company_type", values="hires", hole=0.45, title="Placed Offers by Company Type"),
            use_container_width=True,
        )
    st.subheader("Top Recruiting Companies")
    st.dataframe(analytics["top_companies"], use_container_width=True, hide_index=True)


def render_dataset_management(df: pd.DataFrame) -> None:
    """2. Dataset Upload, Mapping, Versioning & Rollback page."""
    render_page_header(
        "Dataset Management & Versioning",
        "Upload CSV datasets, auto-detect and adjust column mappings, validate quality, import versions, and roll back.",
        badge="Phase 3 • SQLite Versioning",
    )

    uploaded = st.file_uploader("Upload Student Placement CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw_df = parse_uploaded_csv(uploaded.getvalue())
            st.success(f"Parsed `{uploaded.name}`: {raw_df.shape[0]:,} rows × {raw_df.shape[1]} columns.")
            st.dataframe(raw_df.head(10), use_container_width=True)
            with st.expander("Detected Column Types"):
                st.dataframe(detect_column_types(raw_df), use_container_width=True, hide_index=True)

            auto_map = auto_detect_column_mapping(raw_df)
            st.subheader("Column Mapping")
            cols_ui = st.columns(3)
            user_map: dict[str, str | None] = {}
            choices = [None] + list(raw_df.columns)
            for idx, (target, suggested) in enumerate(auto_map.items()):
                with cols_ui[idx % 3]:
                    default_i = choices.index(suggested) if suggested in choices else 0
                    user_map[target] = st.selectbox(target, options=choices, index=default_i, key=f"map_{target}")

            ver_label = st.text_input("New Version Label", value=f"upload_{uploaded.name.rsplit('.', 1)[0]}")
            is_synth = st.checkbox("Mark uploaded dataset as synthetic", value=False)
            if st.button("Preview & Import Version", type="primary"):
                mapped = apply_column_mapping(raw_df, user_map)
                imp_res, qual = validate_and_import_mapped_dataset(
                    mapped, version_label=ver_label, source_name=uploaded.name, is_synthetic=is_synth
                )
                st.success(f"Imported version `{imp_res['version_label']}` ({imp_res['rows_inserted']} inserted, quality {qual['quality_score']}/100).")
        except Exception as exc:
            st.error(f"Upload/Import error: {exc}")

    st.markdown("---")
    versions = list_dataset_versions()
    history = get_import_history()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Dataset Versions")
        st.dataframe(versions, use_container_width=True, hide_index=True)
        if not versions.empty:
            target_vid = st.selectbox("Rollback / Activate Version ID", options=versions["version_id"].tolist())
            if st.button("Activate Selected Version"):
                rb = rollback_to_version(int(target_vid))
                st.success(f"Activated `{rb['version_label']}` ({rb['row_count']:,} rows).")
    with c2:
        st.subheader("Import History")
        st.dataframe(history, use_container_width=True, hide_index=True)

    if len(versions) >= 2:
        st.subheader("Compare Two Dataset Versions")
        va, vb = st.columns(2)
        v1 = va.selectbox("Version A", options=versions["version_id"].tolist(), index=0)
        v2 = vb.selectbox("Version B", options=versions["version_id"].tolist(), index=1)
        st.dataframe(compare_dataset_versions(int(v1), int(v2)), use_container_width=True, hide_index=True)


def render_data_quality(df: pd.DataFrame) -> None:
    """4. Data Quality Analysis & Non-Destructive Cleaning page."""
    render_page_header(
        "Data Quality Analysis",
        "Rule-based 0-100 quality score, missingness checks, duplicates, IQR outlier inspection, and downloadable cleaned CSV.",
        badge="Phase 4 • Quality Engine",
    )
    q = assess_data_quality(df)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Quality Score", f"{q['quality_score']} / 100", f"Grade: {q['grade']}", variant="placed")
    with c2:
        render_kpi_card("Duplicate Rows / IDs", f"{q['duplicate_rows']} / {q['duplicate_ids']}")
    with c3:
        render_kpi_card("Unexpected Nulls", f"{q['unexpected_nulls']}", "Excludes Not Placed salary/company")
    with c4:
        render_kpi_card("IQR Outliers (Retained)", f"{q['total_iqr_outliers']}", "Flagged without silent deletion", variant="accent")

    if q["warnings"]:
        for w in q["warnings"]:
            st.warning(w)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Missing Value & Type Summary")
        st.dataframe(q["missing_summary"], use_container_width=True, hide_index=True)
    with col2:
        st.subheader("IQR Outlier Review")
        st.dataframe(q["iqr_outliers"], use_container_width=True, hide_index=True)

    cleaned_df, comp = clean_dataset_non_destructive(df)
    st.caption(
        f"Before cleaning score: **{comp['before']['quality_score']}** | "
        f"After non-destructive cleaning score: **{comp['after']['quality_score']}**"
    )
    st.download_button(
        "Download Cleaned Dataset (CSV)",
        data=export_dataframe_csv_bytes(cleaned_df),
        file_name="cleaned_campus_placement_active.csv",
        mime="text/csv",
    )


def render_extended_analytics(df: pd.DataFrame) -> None:
    """4/5. Extended 21-Column Placement Analytics page."""
    render_page_header(
        "Placement Analytics (21-Attribute Suite)",
        "Filter across branches, college tiers, target roles, and cohort years.",
        badge="Phase 5 • Extended EDA",
    )
    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        branches = f1.multiselect("Branch", sorted(df["branch"].unique()), default=sorted(df["branch"].unique()))
        tiers = f2.multiselect("College Tier", sorted(df["college_tier"].unique()), default=sorted(df["college_tier"].unique()))
        roles = f3.multiselect("Target Role", sorted(df["target_role"].unique()), default=sorted(df["target_role"].unique()))
        years = f4.multiselect("Cohort Year", sorted(df["cohort_year"].unique()), default=sorted(df["cohort_year"].unique()))

    fdf = df[
        df["branch"].isin(branches)
        & df["college_tier"].isin(tiers)
        & df["target_role"].isin(roles)
        & df["cohort_year"].isin(years)
    ]
    if fdf.empty:
        st.warning("No matching records.")
        return

    analytics = compute_all_extended_analytics(fdf)
    k = analytics["kpis"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{k['total_students']:,}")
    c2.metric("Placement Rate", f"{k['placement_rate_pct']}%")
    c3.metric("Avg Coding", f"{k['avg_coding_score']}")
    c4.metric("Placed Mean Salary", f"{k['avg_salary_lpa']} LPA")

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(px.bar(analytics["by_college_tier"], x="college_tier", y="placement_rate_pct", text="placement_rate_pct", title="Placement Rate by College Tier (%)"), use_container_width=True)
        st.plotly_chart(px.bar(analytics["by_internships"], x="internships", y="placement_rate_pct", text="placement_rate_pct", title="Internships vs Placement Rate (%)"), use_container_width=True)
    with g2:
        st.plotly_chart(px.bar(analytics["by_backlogs"], x="backlogs", y="placement_rate_pct", text="placement_rate_pct", title="Backlogs vs Placement Rate (%)"), use_container_width=True)
        st.plotly_chart(px.line(analytics["by_cohort_year"], x="cohort_year", y="placement_rate_pct", markers=True, title="Placement Trend by Cohort Year"), use_container_width=True)

    st.plotly_chart(px.bar(analytics["skills_summary"], x="skill", y="placement_rate_pct", color="student_count", title="Top Technical Skills — Count & Placement Rate (%)"), use_container_width=True)
    st.plotly_chart(px.histogram(fdf[fdf["placement_status"] == "Placed"], x="salary_lpa", nbins=24, title="Placed Salary Distribution (LPA)"), use_container_width=True)


def render_extended_demographics(df: pd.DataFrame) -> None:
    """5. Student Demographics & Academic Benchmarks page."""
    render_page_header("Student Demographics & Assessments", "Gender, branch, tier, CGPA, and assessment distributions.", badge="Demographics")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.histogram(df, x="cgpa", color="placement_status", barmode="overlay", marginal="box", title="CGPA Distribution by Placement Status"), use_container_width=True)
        st.dataframe(placement_rate_by_dimension(df, "gender"), use_container_width=True, hide_index=True)
    with c2:
        st.plotly_chart(px.box(df, x="branch", y="coding_score", color="placement_status", title="Coding Score by Branch & Status"), use_container_width=True)
        st.dataframe(placement_rate_by_dimension(df, "target_role"), use_container_width=True, hide_index=True)


def render_extended_ml_and_salary(mode: str = "classification") -> None:
    """6/7. Extended Classification or Salary Regression page."""
    if mode == "classification":
        render_page_header("Machine Learning — Placement Classification (9,000-Row Suite)", "Compare Logistic Regression, Decision Tree, and Random Forest and predict placement probability.", badge="Phase 6 • Classification")
        meta = json.loads(EXTENDED_CLF_METADATA_PATH.read_text(encoding="utf-8"))
        mdf = pd.DataFrame(meta["metrics"])
        st.success(f"Selected Default Classifier: **{meta['best_model_name']}** (5-Fold CV ROC-AUC = `{mdf.loc[mdf['model_key']==meta['best_model_key'], 'cv_roc_auc_mean'].iloc[0]:.4f}`)")
        st.dataframe(mdf, use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(mdf, x="model_name", y=["cv_roc_auc_mean", "test_accuracy", "test_f1"], barmode="group", title="Classification Metrics Comparison"), use_container_width=True)
    else:
        render_page_header("Salary Regression & Package Estimation", "Compare Linear Regression, Decision Tree Regressor, and Random Forest Regressor trained strictly on Placed records.", badge="Phase 7 • Regression")
        meta = json.loads(SALARY_METADATA_PATH.read_text(encoding="utf-8"))
        mdf = pd.DataFrame(meta["metrics"])
        st.success(f"Selected Default Regressor: **{meta['best_model_name']}** (Trained on `{meta['train_size']:,}` Placed records; `n_test = {meta['test_size']:,}`)")
        st.dataframe(mdf, use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(mdf, x="model_name", y=["cv_r2_mean", "test_r2"], barmode="group", title="Regression R-Squared Comparison"), use_container_width=True)

    st.markdown("---")
    st.subheader(f"Interactive {'Placement' if mode == 'classification' else 'Salary'} Predictor")
    with st.form(f"ext_{mode}_form"):
        c1, c2, c3 = st.columns(3)
        cgpa = c1.number_input("CGPA (0-10)", 0.0, 10.0, 8.2, 0.1)
        ssc_p = c1.number_input("SSC %", 0.0, 100.0, 84.0, 1.0)
        hsc_p = c1.number_input("HSC %", 0.0, 100.0, 82.0, 1.0)
        coding = c1.number_input("Coding Score", 0.0, 100.0, 80.0, 1.0)
        comm = c1.number_input("Communication Score", 0.0, 100.0, 78.0, 1.0)

        apt = c2.number_input("Aptitude Score", 0.0, 100.0, 85.0, 1.0)
        resume = c2.number_input("Resume Score", 0.0, 100.0, 80.0, 1.0)
        backlogs = c2.number_input("Backlogs", 0, 10, 0, 1)
        internships = c2.number_input("Internships", 0, 10, 2, 1)
        projects = c2.number_input("Projects", 0, 15, 3, 1)

        gender = c3.selectbox("Gender", ["M", "F"])
        branch = c3.selectbox("Branch", ["CSE", "IT", "ECE", "MECH", "CIVIL", "EEE"])
        tier = c3.selectbox("College Tier", ["Tier 1", "Tier 2", "Tier 3"])
        role = c3.selectbox("Target Role", TARGET_ROLES)
        skills = c3.text_input("Skills (comma-separated)", value="Python, SQL, DSA, Git")

        if mode == "classification":
            model_key = st.selectbox("Classifier", list(EXTENDED_CLF_NAMES.keys()), format_func=lambda k: EXTENDED_CLF_NAMES[k])
        else:
            model_key = st.selectbox("Regressor", list(SALARY_MODEL_NAMES.keys()), format_func=lambda k: SALARY_MODEL_NAMES[k])

        submitted = st.form_submit_button("Run Prediction", type="primary")

    if submitted:
        payload = {
            "cgpa": float(cgpa), "ssc_p": float(ssc_p), "hsc_p": float(hsc_p),
            "coding_score": float(coding), "communication_score": float(comm),
            "aptitude_score": float(apt), "resume_score": float(resume),
            "backlogs": int(backlogs), "internships": int(internships), "projects": int(projects),
            "skills": skills, "gender": gender, "branch": branch, "college_tier": tier, "target_role": role,
        }
        if mode == "classification":
            out = predict_extended_placement(payload, model_key=model_key)
            st.success(f"Prediction: **{out['predicted_status']}** | Placed Prob: **{out['probability_placed']*100:.2f}%** | Model: {out['model_name']}")
        else:
            out = predict_salary_package(payload, model_key=model_key)
            st.success(f"Estimated Package: **{out['estimated_salary_lpa']} LPA** (Range: {out['range_low_lpa']} – {out['range_high_lpa']} LPA) | Model: {out['model_name']}")
        st.caption("Disclaimer: Estimates are derived from historical/synthetic patterns and do not guarantee actual placement or compensation.")


def render_skill_gap(df: pd.DataFrame) -> None:
    """8. Skill Gap Analysis & Readiness Benchmarking page."""
    render_page_header("Skill Gap Analysis & Role Readiness", "Compare candidate skills and scores against placed peers in the target role.", badge="Phase 8 • Skill Gap")
    taxonomy = get_role_taxonomy()
    with st.form("skill_gap_form"):
        c1, c2 = st.columns(2)
        role = c1.selectbox("Target Role", options=list(taxonomy.keys()))
        branch = c1.selectbox("Branch", options=["CSE", "IT", "ECE", "MECH", "CIVIL", "EEE"])
        skills_str = c1.text_input("Candidate Skills", value="Python, SQL, DSA, Git")
        cgpa = c2.number_input("CGPA", 0.0, 10.0, 8.1, 0.1)
        coding = c2.number_input("Coding Score", 0.0, 100.0, 78.0, 1.0)
        comm = c2.number_input("Communication Score", 0.0, 100.0, 76.0, 1.0)
        apt = c2.number_input("Aptitude Score", 0.0, 100.0, 82.0, 1.0)
        submitted = st.form_submit_button("Analyze Skill Gap", type="primary")

    if submitted or True:
        res = analyze_student_skill_gap(
            {"target_role": role, "branch": branch, "skills": skills_str, "cgpa": cgpa, "coding_score": coding, "communication_score": comm, "aptitude_score": apt},
            df,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Readiness Score", f"{res['readiness_score']} / 100")
        m2.metric("Role Skill Coverage", f"{res['skill_coverage_pct']}%")
        m3.metric(f"Peer Avg ({res['peer_benchmarks']['scope_label']})", f"{res['peer_benchmarks']['avg_salary_lpa']} LPA")

        st.write(f"**Matched Core Skills:** {', '.join(res['matched_skills']) or 'None'}")
        st.write(f"**Missing Core Skills:** {', '.join(res['missing_skills']) or 'None'}")
        for rec in res["recommendations"]:
            st.info(f"[{rec['priority']}] **{rec['area']}**: {rec['action']}")

    st.subheader("Cohort Skill Coverage Summary Across Target Roles")
    cohort_df = compute_cohort_skill_gap_summary(df)
    st.dataframe(cohort_df, use_container_width=True, hide_index=True)


def render_sql_lab() -> None:
    """11. Read-Only SQLite SQL Lab page."""
    render_page_header("Read-Only SQL Lab (SQLite ?mode=ro)", "Run preset or custom read-only SELECT queries against campus_placement.db.", badge="Phase 2 • SQL Lab")
    presets = {
        "Branch & Tier Placement Summary": (
            "SELECT branch, college_tier, COUNT(*) AS total,\n"
            "       SUM(CASE WHEN placement_status='Placed' THEN 1 ELSE 0 END) AS placed,\n"
            "       ROUND(AVG(salary_lpa), 2) AS avg_lpa\n"
            "FROM student_records\n"
            "GROUP BY branch, college_tier\n"
            "ORDER BY avg_lpa DESC LIMIT 18;"
        ),
        "Top Recruiting Companies": (
            "SELECT company_name, company_type, COUNT(*) AS hires, ROUND(AVG(salary_lpa), 2) AS avg_lpa\n"
            "FROM student_records WHERE placement_status = 'Placed'\n"
            "GROUP BY company_name, company_type ORDER BY hires DESC LIMIT 15;"
        ),
        "Dataset Import History": "SELECT * FROM import_history ORDER BY import_id DESC;",
    }
    preset_choice = st.selectbox("Preset Query", options=list(presets.keys()))
    sql_input = st.text_area("SQL Query (Read-Only SELECT/WITH/PRAGMA)", value=presets[preset_choice], height=140)
    if st.button("Run Read-Only SQL", type="primary"):
        try:
            res_df = execute_readonly_sql(sql_input, db_path=DEFAULT_SQLITE_DB_PATH)
            st.success(f"Returned {len(res_df)} row(s).")
            st.dataframe(res_df, use_container_width=True, hide_index=True)
        except (ReadOnlySQLValidationError, SQLiteDatabaseError) as exc:
            st.error(f"Query rejected: {exc}")


def render_custom_dashboard_builder(df: pd.DataFrame) -> None:
    """12. Dynamic Custom Dashboard Builder page."""
    render_page_header("Custom Dashboard Builder", "Build, save, load, and reset interactive charts dynamically.", badge="Phase 10 • Custom Builder")
    if "builder_cfg" not in st.session_state:
        st.session_state["builder_cfg"] = default_builder_config()

    saved = load_saved_configs()
    col_l, col_r = st.columns([2, 1])
    with col_l:
        if saved:
            load_name = st.selectbox("Load Saved Configuration", options=["-- Current --"] + list(saved.keys()))
            if load_name != "-- Current --" and st.button("Apply Loaded Config"):
                st.session_state["builder_cfg"] = dict(saved[load_name])
                st.rerun()
    with col_r:
        if st.button("Reset to Default"):
            st.session_state["builder_cfg"] = default_builder_config()
            st.rerun()

    cfg = st.session_state["builder_cfg"]
    cols = list(df.columns)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()

    c1, c2, c3, c4, c5 = st.columns(5)
    x_col = c1.selectbox("X Dimension", options=cols, index=cols.index(cfg["x_col"]) if cfg["x_col"] in cols else 0)
    y_col = c2.selectbox("Y Measure", options=num_cols, index=num_cols.index(cfg["y_col"]) if cfg["y_col"] in num_cols else 0)
    chart_type = c3.selectbox("Chart Type", options=SUPPORTED_CHART_TYPES, index=SUPPORTED_CHART_TYPES.index(cfg["chart_type"]))
    agg_func = c4.selectbox("Aggregation", options=["mean", "median", "count", "sum"])
    color_col = c5.selectbox("Color Group", options=["None"] + cols)

    fig, tbl = build_custom_chart(df, x_col=x_col, y_col=y_col, chart_type=chart_type, agg_func=agg_func, color_col=color_col)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    save_name = st.text_input("Save Configuration Name", placeholder="e.g. branch_salary_bar")
    if st.button("Save Dashboard Config") and save_name.strip():
        save_builder_config(
            save_name,
            {"x_col": x_col, "y_col": y_col, "chart_type": chart_type, "agg_func": agg_func, "color_col": color_col},
        )
        st.success(f"Saved configuration `{save_name}`.")


def render_ai_assistant() -> None:
    """13. Hugging Face AI Assistant page."""
    render_page_header("Hugging Face AI Assistant", "Conversational placement insights grounded strictly in verified SQLite & ML outputs.", badge="Phase 12 • AI Assistant")
    if "hf_chat_history" not in st.session_state:
        st.session_state["hf_chat_history"] = []

    session_token = st.text_input("Optional Session Hugging Face Token (never saved to disk)", type="password")
    prompt = st.text_input("Ask a question about placement rates, branches, skills, or ML models", placeholder="e.g. Which branch has the highest placement rate and average salary?")
    if st.button("Ask Assistant", type="primary") and prompt.strip():
        res = ask_placement_assistant(prompt, override_token=session_token or None)
        st.session_state["hf_chat_history"].append({"q": prompt, "a": res["answer"], "mode": res["mode"]})

    for turn in reversed(st.session_state["hf_chat_history"]):
        with st.container(border=True):
            st.markdown(f"**You:** {turn['q']}")
            st.markdown(turn["a"])
            st.caption(f"Response mode: `{turn['mode']}`")


def render_agentic_workspace() -> None:
    """14. Controlled Agentic AI Workspace page."""
    render_page_header("Agentic AI Workspace", "Task planner, controlled tool registry, explicit user approval for sensitive tools, and execution tracking.", badge="Phase 13 • Agentic AI")
    instruction = st.text_input("Enter Agent Task", value="Check dataset quality, placement analytics, and model evaluation")
    if st.button("Generate Plan"):
        st.session_state["agent_plan"] = plan_agent_workflow(instruction)

    plan = st.session_state.get("agent_plan", plan_agent_workflow(instruction))
    st.subheader("Planned Tool Sequence")
    st.dataframe(pd.DataFrame(plan), use_container_width=True, hide_index=True)

    st.subheader("Execute Individual Tool")
    t_names = list(AGENT_TOOL_REGISTRY.keys())
    selected_tool = st.selectbox("Select Tool", options=t_names)
    spec = AGENT_TOOL_REGISTRY[selected_tool]
    st.caption(f"**Description:** {spec.description} | **Requires Explicit Approval:** `{spec.requires_approval}`")

    params: dict[str, Any] = {}
    if "query" in spec.required_params:
        params["query"] = st.text_input("Search Query", value="python machine learning")
    if "version_id" in spec.required_params:
        params["version_id"] = st.number_input("Version ID", min_value=1, value=1, step=1)

    approved = True
    if spec.requires_approval:
        approved = st.checkbox(f"I explicitly approve executing sensitive tool `{selected_tool}`", value=False)

    if st.button("Run Tool", type="primary"):
        out = execute_agent_tool(selected_tool, params=params, approved=approved)
        if out["status"] == "PENDING_APPROVAL":
            st.warning(out["message"])
        elif out["status"] == "SUCCESS":
            st.success(f"Tool `{selected_tool}` succeeded in {out.get('duration_ms', 0)} ms.")
            st.json(out["output"])
        else:
            st.error(out.get("error", "Tool execution failed."))


def render_reports_and_exports(df: pd.DataFrame) -> None:
    """15. CSV, Excel, and PDF Report Generation page."""
    render_page_header("Reports & Exports (CSV / Excel / PDF)", "Export verified analytics, quality, ML, skill gap, and search reports.", badge="Phase 11 • Exports")
    report_type = st.selectbox(
        "Select Report Scope",
        ["Placement Analytics Summary", "Student Records", "Data Quality Report", "ML & Salary Evaluation", "Skill Gap Cohort Summary", "Search Performance Benchmarks"],
    )
    analytics = compute_all_extended_analytics(df)
    summary_metrics = dict(analytics["kpis"])
    export_df = df.head(500)
    chart_series = df["branch"].value_counts()

    if report_type == "Placement Analytics Summary":
        export_df = analytics["by_branch"]
    elif report_type == "Data Quality Report":
        q = assess_data_quality(df)
        summary_metrics = {"Quality Score": q["quality_score"], "Grade": q["grade"], "Duplicates": q["duplicate_rows"], "IQR Outliers": q["total_iqr_outliers"]}
        export_df = q["iqr_outliers"]
    elif report_type == "ML & Salary Evaluation":
        clf = json.loads(EXTENDED_CLF_METADATA_PATH.read_text(encoding="utf-8"))
        sal = json.loads(SALARY_METADATA_PATH.read_text(encoding="utf-8"))
        summary_metrics = {"Best Classifier": clf["best_model_name"], "Best Salary Regressor": sal["best_model_name"]}
        export_df = pd.DataFrame(clf["metrics"])
    elif report_type == "Skill Gap Cohort Summary":
        export_df = compute_cohort_skill_gap_summary(df)
    elif report_type == "Search Performance Benchmarks":
        b = evaluate_wikipedia_search()
        summary_metrics = {"Wikipedia Corpus": b["corpus_size"], "Vocab": b["vocabulary_size"], "MRR": b["mean_reciprocal_rank"]}
        export_df = pd.DataFrame(b["query_benchmarks"])

    c1, c2, c3 = st.columns(3)
    c1.download_button("Download CSV", data=export_dataframe_csv_bytes(export_df), file_name="campus_placement_report.csv", mime="text/csv")
    c2.download_button(
        "Download Excel (.xlsx)",
        data=export_report_excel_bytes(report_type, summary_metrics, {"ReportData": export_df}),
        file_name="campus_placement_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    c3.download_button(
        "Download PDF",
        data=export_report_pdf_bytes(report_type, summary_metrics, table_df=export_df, chart_series=chart_series, chart_title="Branch Counts"),
        file_name="campus_placement_report.pdf",
        mime="application/pdf",
    )
    st.dataframe(export_df, use_container_width=True, hide_index=True)


def render_system_monitoring() -> None:
    """16. System Monitoring & Audit Logs page."""
    render_page_header("System Monitoring & Audit Logs", "Real-time database health, model readiness, import logs, and redacted audit trail.", badge="Phase 14 • Monitoring")
    snap = get_system_health_snapshot()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SQLite Health", "Healthy" if snap["application_healthy"] else "Error")
    c2.metric("Student Rows (SQLite)", f"{snap['sqlite'].get('table_counts', {}).get('student_records', 0):,}")
    c3.metric("Saved ML Pipelines", f"{snap['models_available_count']} / {snap['models_total_expected']}")
    c4.metric("Hugging Face API", "Configured" if snap["huggingface"]["configured"] else "Fallback Mode")

    st.caption(f"Optional MySQL status: `{snap['mysql']['message']}`")
    cat = st.selectbox("Filter Audit Category", options=["All", "database", "dataset", "ml", "search", "ai", "agent", "export"])
    st.subheader("Audit Event Trail (Secrets Redacted)")
    st.dataframe(get_audit_logs(category=cat, limit=100), use_container_width=True, hide_index=True)
    st.subheader("Model Evaluation History")
    st.dataframe(get_model_evaluation_history(), use_container_width=True, hide_index=True)
