"""
ML placement classification, salary LPA estimation, and skill-gap analysis endpoints.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.dependencies.services import get_active_df
from backend.app.schemas.models import StudentPredictionRequest
from src.ml.extended_classification import predict_extended_placement
from src.ml.salary_predict import predict_salary_package
from src.skill_gap.analyzer import analyze_student_skill_gap, compute_cohort_skill_gap_summary

router = APIRouter(prefix="/api", tags=["predictions"])


def _to_student_feature_dict(payload: StudentPredictionRequest) -> dict:
    """Extract only validated pre-placement predictors (excludes salary, company, student_id)."""
    return {
        "cgpa": payload.cgpa,
        "ssc_p": payload.ssc_p,
        "hsc_p": payload.hsc_p,
        "coding_score": payload.coding_score,
        "communication_score": payload.communication_score,
        "aptitude_score": payload.aptitude_score,
        "resume_score": payload.resume_score,
        "backlogs": payload.backlogs,
        "internships": payload.internships,
        "projects": payload.projects,
        "skills": payload.skills,
        "gender": payload.gender,
        "branch": payload.branch,
        "college_tier": payload.college_tier,
        "target_role": payload.target_role,
    }


@router.post("/predictions/placement")
def predict_placement(payload: StudentPredictionRequest) -> dict:
    """Run saved classification pipeline on a student profile."""
    try:
        features = _to_student_feature_dict(payload)
        return predict_extended_placement(features, model_key=payload.classifier_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/predictions/salary")
def predict_salary(payload: StudentPredictionRequest) -> dict:
    """Run saved salary regression pipeline on a student profile."""
    try:
        features = _to_student_feature_dict(payload)
        return predict_salary_package(features, model_key=payload.regressor_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/skill-gap/analyze")
def analyze_skill_gap(payload: StudentPredictionRequest) -> dict:
    """Run placement + salary + role benchmark skill-gap analysis in one call or standalone."""
    try:
        features = _to_student_feature_dict(payload)
        df = get_active_df()
        gap = analyze_student_skill_gap(features, df)
        placement = predict_extended_placement(features, model_key=payload.classifier_key)
        salary = predict_salary_package(features, model_key=payload.regressor_key)
        cohort_roles = compute_cohort_skill_gap_summary(df).to_dict(orient="records") if not df.empty else []
        return {
            "placement": placement,
            "salary": salary,
            "skill_gap": gap,
            "cohort_summary": cohort_roles,
            "disclaimer": (
                "Estimates are derived from the active dataset's historical patterns "
                "(synthetic 9,000-row benchmark cohort) and do not guarantee actual placement or CTC."
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
