"""
Reproducible 9,000-record x 21-attribute synthetic dataset generator for Phase 1.

Strictly labeled as SYNTHETIC DATA created to match the schema specified in
CAMPUS PLACEMENT ANALYTICS -hvk.pdf (9,000 student records, 21 attributes).
Preserves the original 215-record Kaggle dataset separately and untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_CSV_PATH = PROJECT_ROOT / "data" / "synthetic" / "campus_placement_synthetic_9000.csv"
DATA_DICTIONARY_PATH = PROJECT_ROOT / "data" / "schemas" / "placement_data_dictionary.json"
FOUNDATION_REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_foundation_report.md"

BRANCHES = ["CSE", "IT", "ECE", "MECH", "CIVIL", "EEE"]
BRANCH_PROBS = [0.30, 0.20, 0.18, 0.12, 0.10, 0.10]

TIERS = ["Tier 1", "Tier 2", "Tier 3"]
TIER_PROBS = [0.22, 0.45, 0.33]

TARGET_ROLES = [
    "Software Engineer",
    "Data Scientist",
    "Data Analyst",
    "ML Engineer",
    "Web Developer",
    "Cloud Engineer",
    "QA Automation Engineer",
    "Business Analyst",
]

ROLE_CORE_SKILLS: dict[str, list[str]] = {
    "Software Engineer": ["Python", "Java", "DSA", "SQL", "Git", "System Design", "REST API"],
    "Data Scientist": ["Python", "Statistics", "Machine Learning", "Pandas", "SQL", "Scikit-Learn", "Data Visualization"],
    "Data Analyst": ["SQL", "Excel", "Python", "Pandas", "Power BI", "Statistics", "Data Visualization"],
    "ML Engineer": ["Python", "Machine Learning", "Deep Learning", "Scikit-Learn", "Docker", "DSA", "MLOps"],
    "Web Developer": ["JavaScript", "React", "HTML/CSS", "Node.js", "REST API", "SQL", "Git"],
    "Cloud Engineer": ["AWS", "Linux", "Docker", "Kubernetes", "Python", "Networking", "CI/CD"],
    "QA Automation Engineer": ["Python", "Java", "Selenium", "Testing", "SQL", "Git", "CI/CD"],
    "Business Analyst": ["SQL", "Excel", "Power BI", "Communication", "Statistics", "Requirements Analysis", "Python"],
}

COMPANIES_BY_TYPE: dict[str, list[str]] = {
    "Top Tech": ["Amazon", "Microsoft", "Flipkart", "Adobe", "Atlassian"],
    "MNC": ["Wipro", "Deloitte", "Cognizant", "TCS", "Infosys", "Accenture"],
    "Mid-size": ["ZS Associates", "Persistent", "Mindtree", "Mphasis"],
    "Startup": ["Razorpay", "Swiggy", "Cred", "Postman", "Meesho"],
}

REQUIRED_21_COLUMNS: list[str] = [
    "student_id",
    "gender",
    "branch",
    "college_tier",
    "cgpa",
    "ssc_p",
    "hsc_p",
    "coding_score",
    "communication_score",
    "aptitude_score",
    "resume_score",
    "backlogs",
    "internships",
    "projects",
    "skills",
    "target_role",
    "placement_status",
    "company_type",
    "company_name",
    "salary_lpa",
    "cohort_year",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_synthetic_placement_dataset(
    n_records: int = 9000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a reproducible synthetic 9,000-record x 21-attribute student placement DataFrame.

    Every record is strictly synthetic (not genuine student data) and follows realistic
    correlational structure with noise so classification and salary regression models
    learn meaningful patterns without artificial 100% separability.
    """
    rng = np.random.default_rng(seed)

    student_ids = [f"STU{idx:05d}" for idx in range(1, n_records + 1)]
    genders = rng.choice(["M", "F"], size=n_records, p=[0.64, 0.36])
    branches = rng.choice(BRANCHES, size=n_records, p=BRANCH_PROBS)
    tiers = rng.choice(TIERS, size=n_records, p=TIER_PROBS)
    cohort_years = rng.choice([2022, 2023, 2024, 2025], size=n_records, p=[0.22, 0.26, 0.28, 0.24])

    tier_offset = np.where(tiers == "Tier 1", 0.55, np.where(tiers == "Tier 2", 0.05, -0.35))
    cgpa = np.round(np.clip(rng.normal(7.35 + 0.4 * tier_offset, 0.95, n_records), 4.6, 9.92), 2)
    ssc_p = np.round(np.clip(58.0 + 3.2 * (cgpa - 5.0) + rng.normal(0.0, 7.5, n_records), 45.0, 98.5), 2)
    hsc_p = np.round(np.clip(57.0 + 3.3 * (cgpa - 5.0) + rng.normal(0.0, 8.0, n_records), 45.0, 98.5), 2)

    is_tech_branch = np.isin(branches, ["CSE", "IT", "ECE"]).astype(float)
    coding_score = np.round(
        np.clip(45.0 + 3.0 * (cgpa - 5.0) + 10.5 * is_tech_branch + 4.0 * tier_offset + rng.normal(0.0, 11.0, n_records), 18.0, 98.0),
        2,
    )
    communication_score = np.round(
        np.clip(58.0 + 2.1 * (cgpa - 5.0) + 4.0 * tier_offset + rng.normal(0.0, 10.5, n_records), 22.0, 98.0),
        2,
    )
    aptitude_score = np.round(
        np.clip(56.0 + 2.6 * (cgpa - 5.0) + 3.5 * tier_offset + rng.normal(0.0, 11.0, n_records), 22.0, 98.0),
        2,
    )
    resume_score = np.round(
        np.clip(50.0 + 0.25 * coding_score + 0.15 * communication_score + rng.normal(0.0, 8.0, n_records), 28.0, 98.0),
        2,
    )

    backlog_lambda = np.clip(1.3 - 0.35 * (cgpa - 6.5), 0.1, 2.2)
    backlogs = np.clip(rng.poisson(backlog_lambda), 0, 5).astype(int)
    internships = np.clip(
        rng.poisson(np.clip(0.6 + 0.25 * (cgpa - 6.5) + 0.2 * tier_offset, 0.2, 2.2)),
        0,
        4,
    ).astype(int)
    projects = np.clip(
        rng.poisson(np.clip(1.6 + 0.35 * (cgpa - 6.5) + 0.4 * is_tech_branch, 0.5, 4.0)),
        0,
        6,
    ).astype(int)

    # Target role assignment weighted lightly by branch
    target_roles: list[str] = []
    skills_col: list[str] = []
    for br, cg, cod in zip(branches, cgpa, coding_score):
        if br in ("CSE", "IT"):
            role = str(rng.choice(TARGET_ROLES, p=[0.28, 0.14, 0.12, 0.12, 0.14, 0.08, 0.07, 0.05]))
        elif br == "ECE":
            role = str(rng.choice(TARGET_ROLES, p=[0.24, 0.10, 0.16, 0.08, 0.12, 0.10, 0.12, 0.08]))
        else:
            role = str(rng.choice(TARGET_ROLES, p=[0.16, 0.08, 0.22, 0.05, 0.14, 0.08, 0.12, 0.15]))
        target_roles.append(role)

        core = ROLE_CORE_SKILLS[role]
        # Stronger students tend to possess more core role skills (still probabilistic)
        skill_prob = float(np.clip(0.38 + 0.045 * (cg - 6.0) + 0.003 * (cod - 55.0), 0.25, 0.85))
        chosen = [s for s in core if rng.random() < skill_prob]
        if not chosen:
            chosen = [core[int(rng.integers(0, len(core)))]]
        # Occasional secondary skill from Python/SQL/Git
        for extra in ("Python", "SQL", "Git"):
            if extra not in chosen and rng.random() < 0.20:
                chosen.append(extra)
        skills_col.append(", ".join(chosen))

    # Placement probability via realistic noisy logistic score (~63-65% placement rate)
    logit_p = (
        0.15
        + 0.65 * (cgpa - 7.0)
        + 0.035 * (coding_score - 63.0)
        + 0.022 * (communication_score - 63.0)
        + 0.020 * (aptitude_score - 63.0)
        + 0.015 * (resume_score - 63.0)
        + 0.48 * internships
        + 0.22 * projects
        - 0.72 * backlogs
        + 0.50 * tier_offset
        + 0.28 * is_tech_branch
        + rng.normal(0.0, 1.05, n_records)
    )
    probs = _sigmoid(logit_p)
    placed_bool = rng.random(n_records) < probs
    placement_status = np.where(placed_bool, "Placed", "Not Placed")

    company_types: list[str | None] = []
    company_names: list[str | None] = []
    salaries_lpa: list[float | None] = []

    role_premium = {
        "ML Engineer": 2.4,
        "Data Scientist": 2.1,
        "Software Engineer": 1.6,
        "Cloud Engineer": 1.5,
        "Web Developer": 0.6,
        "Data Analyst": 0.4,
        "Business Analyst": 0.3,
        "QA Automation Engineer": 0.0,
    }

    for is_placed, tier, role, cg, cod, comm, intern, proj in zip(
        placed_bool, tiers, target_roles, cgpa, coding_score, communication_score, internships, projects
    ):
        if not is_placed:
            company_types.append(None)
            company_names.append(None)
            salaries_lpa.append(None)
            continue

        # Company type depends probabilistically on tier + coding/CGPA
        quality_idx = 0.5 * (cg - 7.0) + 0.025 * (cod - 65.0) + (0.8 if tier == "Tier 1" else (0.1 if tier == "Tier 2" else -0.5))
        if quality_idx > 1.3 and rng.random() < 0.48:
            ctype = "Top Tech"
        elif quality_idx > 0.4 and rng.random() < 0.35:
            ctype = "Startup"
        elif rng.random() < 0.62:
            ctype = "MNC"
        else:
            ctype = "Mid-size"

        cname_pool = COMPANIES_BY_TYPE[ctype]
        cname = cname_pool[int(rng.integers(0, len(cname_pool)))]

        ctype_base = {"Top Tech": 13.8, "Startup": 9.8, "Mid-size": 7.6, "MNC": 5.9}[ctype]
        tier_bonus = {"Tier 1": 2.2, "Tier 2": 0.5, "Tier 3": -0.7}[tier]
        raw_sal = (
            ctype_base
            + tier_bonus
            + 0.45 * role_premium[role]
            + 0.65 * (cg - 7.0)
            + 0.045 * (cod - 65.0)
            + 0.02 * (comm - 65.0)
            + 0.45 * intern
            + 0.20 * proj
            + rng.normal(0.0, 2.1)
        )
        # Right-skew occasional high package
        if ctype in ("Top Tech", "Startup") and rng.random() < 0.08:
            raw_sal += float(rng.uniform(3.0, 7.5))
        salary = round(float(np.clip(raw_sal, 3.0, 32.0)), 2)

        company_types.append(ctype)
        company_names.append(cname)
        salaries_lpa.append(salary)

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "gender": genders,
            "branch": branches,
            "college_tier": tiers,
            "cgpa": cgpa,
            "ssc_p": ssc_p,
            "hsc_p": hsc_p,
            "coding_score": coding_score,
            "communication_score": communication_score,
            "aptitude_score": aptitude_score,
            "resume_score": resume_score,
            "backlogs": backlogs,
            "internships": internships,
            "projects": projects,
            "skills": skills_col,
            "target_role": target_roles,
            "placement_status": placement_status,
            "company_type": company_types,
            "company_name": company_names,
            "salary_lpa": salaries_lpa,
            "cohort_year": cohort_years,
        }
    )
    return df[REQUIRED_21_COLUMNS]


def build_data_dictionary(df: pd.DataFrame) -> dict[str, Any]:
    """Create structured schema metadata and data dictionary for the 21 attributes."""
    descriptions = {
        "student_id": ("string", "Unique synthetic student identifier (STU00001-STU09000)", False, "Identifier - exclude from ML"),
        "gender": ("categorical", "Student gender (M / F)", False, "Predictor"),
        "branch": ("categorical", "Academic engineering branch (CSE, IT, ECE, MECH, CIVIL, EEE)", False, "Predictor"),
        "college_tier": ("categorical", "Institution tier (Tier 1, Tier 2, Tier 3)", False, "Predictor"),
        "cgpa": ("float", "Cumulative Grade Point Average on 0-10 scale", False, "Predictor"),
        "ssc_p": ("float", "10th grade percentage score (0-100)", False, "Predictor"),
        "hsc_p": ("float", "12th grade percentage score (0-100)", False, "Predictor"),
        "coding_score": ("float", "Technical coding assessment score (0-100)", False, "Predictor"),
        "communication_score": ("float", "Communication assessment score (0-100)", False, "Predictor"),
        "aptitude_score": ("float", "Quantitative/logical aptitude score (0-100)", False, "Predictor"),
        "resume_score": ("float", "Automated resume benchmark score (0-100)", False, "Predictor"),
        "backlogs": ("integer", "Active/historical academic backlogs count (0-5)", False, "Predictor"),
        "internships": ("integer", "Completed internships count (0-4)", False, "Predictor"),
        "projects": ("integer", "Completed technical projects count (0-6)", False, "Predictor"),
        "skills": ("string", "Comma-separated technical skill tags", False, "Predictor / Skill Gap input"),
        "target_role": ("categorical", "Candidate target job role", False, "Predictor / Skill Gap benchmark"),
        "placement_status": ("categorical", "Placement outcome ('Placed' / 'Not Placed')", False, "Classification target"),
        "company_type": ("categorical", "Hiring company category for Placed rows; NULL for Not Placed", True, "Post-placement only (exclude from placement prediction)"),
        "company_name": ("string", "Hiring company name for Placed rows; NULL for Not Placed", True, "Post-placement only (exclude from placement prediction)"),
        "salary_lpa": ("float", "Annual CTC package in LPA for Placed rows; NULL for Not Placed", True, "Regression target (Placed only; leakage for classification)"),
        "cohort_year": ("integer", "Graduating placement cohort year (2022-2025)", False, "Cohort trend dimension"),
    }

    fields = []
    for col in df.columns:
        dtype_kind, desc, nullable, role = descriptions[col]
        fields.append(
            {
                "name": col,
                "pandas_dtype": str(df[col].dtype),
                "logical_type": dtype_kind,
                "nullable": nullable,
                "null_count": int(df[col].isna().sum()),
                "unique_count": int(df[col].nunique(dropna=True)),
                "ml_role": role,
                "description": desc,
            }
        )

    return {
        "dataset_name": "campus_placement_synthetic_9000",
        "is_synthetic": True,
        "provenance_notice": (
            "Reproducible synthetic dataset generated with seed=42 to match the 9,000-row, "
            "21-attribute schema specified in CAMPUS PLACEMENT ANALYTICS -hvk.pdf. "
            "Not genuine student records. Original 215-row Kaggle dataset preserved separately."
        ),
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "placed_count": int((df["placement_status"] == "Placed").sum()),
        "not_placed_count": int((df["placement_status"] == "Not Placed").sum()),
        "fields": fields,
    }


def write_foundation_report(
    df: pd.DataFrame,
    dictionary: dict[str, Any],
    csv_path: Path = SYNTHETIC_CSV_PATH,
    report_path: Path = FOUNDATION_REPORT_PATH,
) -> Path:
    """Write reports/dataset_foundation_report.md with actual verified metrics."""
    placed_sal = df.loc[df["placement_status"] == "Placed", "salary_lpa"]
    lines = [
        "# Dataset Foundation Report (Phase 1)",
        "",
        "**Generated Dataset:** `data/synthetic/campus_placement_synthetic_9000.csv`  ",
        "**Data Dictionary:** `data/schemas/placement_data_dictionary.json`  ",
        "**Preserved Original Kaggle Dataset:** `data/raw/Placement_Data_Full_Class.csv` (`215 × 15`, unchanged)  ",
        "**Provenance Status:** **SYNTHETIC (Reproducible `seed=42`) — Explicitly labeled synthetic; never presented as genuine student records.**",
        "",
        "---",
        "",
        "## 1. Why This Dataset Was Created",
        "",
        "- The official report (`CAMPUS PLACEMENT ANALYTICS -hvk.pdf`, Section 8.2) specifies **9,000 student records across 21 attributes** including `cgpa`, `branch`, `college_tier`, `coding_score`, `communication_score`, `aptitude_score`, `resume_score`, `backlogs`, `internships`, `projects`, `skills`, `target_role`, `company_type`, `company_name`, and `salary_lpa`.",
        "- The original Kaggle dataset (`215 × 15`) lacks CGPA, internships, skills, college tier, role, and company columns and has too few rows (`148` placed) for reliable salary regression or skill-gap benchmarking.",
        "- Both datasets are preserved separately in the workspace: the original 215-record Kaggle CSV remains untouched, while the reproducible 9,000-record synthetic dataset powers the full CampusPlacementAI specification.",
        "",
        "---",
        "",
        "## 2. Verified Dataset Summary",
        "",
        "| Metric | Measured Value |",
        "|---|---:|",
        f"| Total Records | {len(df):,} |",
        f"| Total Attributes | {df.shape[1]} |",
        f"| Duplicate Rows | {int(df.duplicated().sum())} |",
        f"| Unique `student_id`s | {df['student_id'].nunique():,} |",
        f"| Placed Records | {dictionary['placed_count']:,} ({dictionary['placed_count'] / len(df) * 100:.2f}%) |",
        f"| Not Placed Records | {dictionary['not_placed_count']:,} ({dictionary['not_placed_count'] / len(df) * 100:.2f}%) |",
        f"| Average CGPA | {df['cgpa'].mean():.2f} |",
        f"| Average Coding Score | {df['coding_score'].mean():.2f} |",
        f"| Placed Mean / Median Salary (LPA) | {placed_sal.mean():.2f} / {placed_sal.median():.2f} LPA |",
        f"| `salary_lpa` Nulls (Strictly Not Placed) | {int(df['salary_lpa'].isna().sum()):,} |",
        "",
        "---",
        "",
        "## 3. Limitations",
        "",
        "1. Because no genuine 9,000-row public institutional dataset with these exact 21 attributes exists locally, distributions and correlations reflect documented synthetic generation rules (`seed=42`) rather than real university records.",
        "2. Findings and predictive models trained on this dataset demonstrate end-to-end engineering methodology and should not be interpreted as empirical hiring statistics from a real institution.",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def create_and_save_foundation_dataset(
    csv_path: Path = SYNTHETIC_CSV_PATH,
    dict_path: Path = DATA_DICTIONARY_PATH,
    report_path: Path = FOUNDATION_REPORT_PATH,
    n_records: int = 9000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate, validate, and save the 9,000x21 synthetic dataset, schema, and report."""
    df = generate_synthetic_placement_dataset(n_records=n_records, seed=seed)
    assert df.shape == (n_records, 21)
    assert int(df.duplicated().sum()) == 0
    assert int(df.loc[df["placement_status"] == "Placed", "salary_lpa"].isna().sum()) == 0
    assert int(df.loc[df["placement_status"] == "Not Placed", "salary_lpa"].notna().sum()) == 0

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    dictionary = build_data_dictionary(df)
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.write_text(json.dumps(dictionary, indent=2), encoding="utf-8")

    write_foundation_report(df, dictionary, csv_path=csv_path, report_path=report_path)
    return df, dictionary


def main() -> None:
    df, dictionary = create_and_save_foundation_dataset()
    print(f"Generated synthetic dataset: {SYNTHETIC_CSV_PATH} ({df.shape[0]} x {df.shape[1]})")
    print(f"Placed: {dictionary['placed_count']} | Not Placed: {dictionary['not_placed_count']}")


if __name__ == "__main__":
    main()
