"""
Skill Gap Analysis & Role Readiness Benchmarking Module (Phase 8).

Documented Readiness Formula (0-100):
    readiness = 0.45 * skill_coverage_pct
              + 0.20 * min(100, cgpa * 10)
              + 0.15 * coding_score
              + 0.10 * communication_score
              + 0.10 * aptitude_score
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data_management.dataset_generator import ROLE_CORE_SKILLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SKILL_GAP_REPORT_PATH = PROJECT_ROOT / "reports" / "skill_gap_analysis_report.md"


def parse_skills_list(skills_input: str | list[str]) -> list[str]:
    """Normalize comma-separated or list skills into deduplicated clean tokens."""
    if isinstance(skills_input, str):
        raw_items = skills_input.split(",")
    elif isinstance(skills_input, list):
        raw_items = skills_input
    else:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_items:
        s = str(item).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            cleaned.append(s)
    return cleaned


def get_role_taxonomy() -> dict[str, list[str]]:
    """Return the transparent role-to-competency taxonomy."""
    return {role: list(skills) for role, skills in ROLE_CORE_SKILLS.items()}


def compute_peer_benchmarks(
    df: pd.DataFrame,
    target_role: str,
    branch: str | None = None,
) -> dict[str, Any]:
    """Compute peer benchmark averages among Placed students for the target role."""
    placed = df[df["placement_status"] == "Placed"].copy()
    role_peers = placed[placed["target_role"] == target_role]
    if branch and not role_peers[role_peers["branch"] == branch].empty:
        cohort = role_peers[role_peers["branch"] == branch]
        scope_label = f"{target_role} ({branch})"
    elif not role_peers.empty:
        cohort = role_peers
        scope_label = f"{target_role} (All Branches)"
    else:
        cohort = placed
        scope_label = "All Placed Peers"

    return {
        "scope_label": scope_label,
        "peer_count": int(len(cohort)),
        "avg_cgpa": round(float(cohort["cgpa"].mean()), 2) if not cohort.empty else 0.0,
        "avg_coding_score": round(float(cohort["coding_score"].mean()), 2) if not cohort.empty else 0.0,
        "avg_communication_score": round(float(cohort["communication_score"].mean()), 2) if not cohort.empty else 0.0,
        "avg_aptitude_score": round(float(cohort["aptitude_score"].mean()), 2) if not cohort.empty else 0.0,
        "avg_salary_lpa": round(float(cohort["salary_lpa"].mean()), 2) if not cohort.empty else 0.0,
    }


def analyze_student_skill_gap(
    student_profile: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Compare a student profile against role skill taxonomy and placed peer benchmarks.
    Never fabricates skills if student skills are empty.
    """
    target_role = str(student_profile.get("target_role", "Software Engineer")).strip()
    if target_role not in ROLE_CORE_SKILLS:
        raise ValueError(f"Unsupported target_role: {target_role!r}")

    required_skills = ROLE_CORE_SKILLS[target_role]
    candidate_skills = parse_skills_list(student_profile.get("skills", ""))
    candidate_lower = {s.lower(): s for s in candidate_skills}

    matched_skills = [req for req in required_skills if req.lower() in candidate_lower]
    missing_skills = [req for req in required_skills if req.lower() not in candidate_lower]
    coverage_pct = round(len(matched_skills) / len(required_skills) * 100.0, 2)

    cgpa = float(student_profile.get("cgpa", 0.0))
    coding = float(student_profile.get("coding_score", 0.0))
    comm = float(student_profile.get("communication_score", 0.0))
    apt = float(student_profile.get("aptitude_score", 0.0))

    readiness_score = round(
        0.45 * coverage_pct
        + 0.20 * min(100.0, cgpa * 10.0)
        + 0.15 * coding
        + 0.10 * comm
        + 0.10 * apt,
        2,
    )

    branch = student_profile.get("branch")
    benchmarks = compute_peer_benchmarks(df, target_role=target_role, branch=branch)

    metric_deltas = {
        "cgpa_delta": round(cgpa - benchmarks["avg_cgpa"], 2),
        "coding_delta": round(coding - benchmarks["avg_coding_score"], 2),
        "communication_delta": round(comm - benchmarks["avg_communication_score"], 2),
        "aptitude_delta": round(apt - benchmarks["avg_aptitude_score"], 2),
    }

    recommendations: list[dict[str, str]] = []
    if missing_skills:
        recommendations.append(
            {
                "priority": "High",
                "area": "Core Technical Skills",
                "action": f"Learn and build projects using missing {target_role} skills: {', '.join(missing_skills)}.",
            }
        )
    if metric_deltas["coding_delta"] < -5.0:
        recommendations.append(
            {
                "priority": "High",
                "area": "Coding Assessment",
                "action": f"Practice algorithmic coding to raise coding score (+{abs(metric_deltas['coding_delta']):.1f} pts below placed peers).",
            }
        )
    if metric_deltas["communication_delta"] < -5.0:
        recommendations.append(
            {
                "priority": "Medium",
                "area": "Communication",
                "action": f"Complete mock technical/HR interviews (currently {abs(metric_deltas['communication_delta']):.1f} pts below peers).",
            }
        )
    if metric_deltas["aptitude_delta"] < -5.0:
        recommendations.append(
            {
                "priority": "Medium",
                "area": "Aptitude",
                "action": f"Target quantitative & logical practice ({abs(metric_deltas['aptitude_delta']):.1f} pts below peers).",
            }
        )
    if not recommendations:
        recommendations.append(
            {
                "priority": "Low",
                "area": "Portfolio Polish",
                "action": "All core role skills and peer benchmarks are strong; focus on system design and mock interviews.",
            }
        )

    return {
        "target_role": target_role,
        "candidate_skills": candidate_skills,
        "required_skills": required_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "skill_coverage_pct": coverage_pct,
        "readiness_score": readiness_score,
        "peer_benchmarks": benchmarks,
        "metric_deltas": metric_deltas,
        "recommendations": recommendations,
    }


def compute_cohort_skill_gap_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize average skill coverage and top missing skill per target role across the dataset."""
    rows: list[dict[str, Any]] = []
    for role, core_skills in ROLE_CORE_SKILLS.items():
        role_df = df[df["target_role"] == role]
        if role_df.empty:
            continue
        coverages = []
        missing_counts = {s: 0 for s in core_skills}
        for raw_skills in role_df["skills"].fillna(""):
            owned = {tok.strip().lower() for tok in str(raw_skills).split(",") if tok.strip()}
            matched = sum(1 for req in core_skills if req.lower() in owned)
            coverages.append(matched / len(core_skills) * 100.0)
            for req in core_skills:
                if req.lower() not in owned:
                    missing_counts[req] += 1
        top_missing = max(missing_counts.items(), key=lambda kv: kv[1])
        rows.append(
            {
                "target_role": role,
                "student_count": int(len(role_df)),
                "avg_skill_coverage_pct": round(sum(coverages) / len(coverages), 2),
                "most_common_missing_skill": top_missing[0],
                "missing_in_students": top_missing[1],
            }
        )
    return pd.DataFrame(rows).sort_values("avg_skill_coverage_pct", ascending=True).reset_index(drop=True)


def compare_student_progress(
    before_profile: dict[str, Any],
    after_profile: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Track improvement in skill coverage and readiness score between two snapshots."""
    b = analyze_student_skill_gap(before_profile, df)
    a = analyze_student_skill_gap(after_profile, df)
    return {
        "before_readiness": b["readiness_score"],
        "after_readiness": a["readiness_score"],
        "readiness_gain": round(a["readiness_score"] - b["readiness_score"], 2),
        "before_coverage_pct": b["skill_coverage_pct"],
        "after_coverage_pct": a["skill_coverage_pct"],
        "skills_acquired": [s for s in a["matched_skills"] if s not in b["matched_skills"]],
    }


def write_skill_gap_report(
    df: pd.DataFrame,
    report_path: Path = SKILL_GAP_REPORT_PATH,
) -> Path:
    """Generate reports/skill_gap_analysis_report.md from actual cohort coverage."""
    cohort_df = compute_cohort_skill_gap_summary(df)
    lines = [
        "# Skill Gap Analysis Report (Phase 8)",
        "",
        "**Module:** `src/skill_gap/analyzer.py`  ",
        "**Readiness Formula:** `0.45 * Skill Coverage % + 0.20 * min(100, CGPA * 10) + 0.15 * Coding + 0.10 * Communication + 0.10 * Aptitude`",
        "",
        "---",
        "",
        "## 1. Cohort Skill Coverage by Target Role",
        "",
        "| Target Role | Students | Avg Skill Coverage (%) | Most Common Missing Skill | Missing Count |",
        "|---|---:|---:|---|---:|",
    ]
    for _, r in cohort_df.iterrows():
        lines.append(
            f"| {r['target_role']} | {r['student_count']} | {r['avg_skill_coverage_pct']:.2f}% | "
            f"{r['most_common_missing_skill']} | {r['missing_in_students']} |"
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
