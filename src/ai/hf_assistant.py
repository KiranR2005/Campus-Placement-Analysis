"""
Configurable Hugging Face AI Assistant grounded in verified SQLite & ML outputs (Phase 12).

- Reads HUGGINGFACE_API_TOKEN (or HF_TOKEN) and HUGGINGFACE_MODEL from .env / environment.
- Never exposes API tokens in UI, responses, or audit logs.
- Grounds every factual answer in real SQLite analytics and saved ML metadata.
- Falls back gracefully with clear setup instructions when no API key is configured.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from database.repositories.student_repository import get_active_students_df, log_audit_event
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH
from src.analytics.extended_analytics import compute_all_extended_analytics
from src.ml.extended_classification import EXTENDED_CLF_METADATA_PATH
from src.ml.salary_evaluate import SALARY_METADATA_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"

PLACEHOLDER_TOKENS = {"your_huggingface_api_token", "changeme", ""}


def load_huggingface_config(
    env_path: Path | None = DEFAULT_ENV_PATH,
    override_token: str | None = None,
) -> dict[str, Any]:
    """Load Hugging Face API configuration securely without logging secrets."""
    if env_path is not None and env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    token = (
        override_token.strip()
        if override_token and override_token.strip()
        else (os.getenv("HUGGINGFACE_API_TOKEN") or os.getenv("HF_TOKEN") or "").strip()
    )
    model = (os.getenv("HUGGINGFACE_MODEL") or DEFAULT_HF_MODEL).strip()
    configured = bool(token) and token not in PLACEHOLDER_TOKENS
    return {
        "configured": configured,
        "model": model,
        "token": token if configured else None,
    }


def build_verified_analytics_context(
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> dict[str, Any]:
    """Gather actual verified SQLite & ML metrics as ground-truth context."""
    df = get_active_students_df(db_path=db_path)
    if df.empty:
        return {"error": "No active student dataset found in SQLite."}

    analytics = compute_all_extended_analytics(df)
    clf_meta = (
        json.loads(EXTENDED_CLF_METADATA_PATH.read_text(encoding="utf-8"))
        if EXTENDED_CLF_METADATA_PATH.exists()
        else {}
    )
    sal_meta = (
        json.loads(SALARY_METADATA_PATH.read_text(encoding="utf-8"))
        if SALARY_METADATA_PATH.exists()
        else {}
    )

    return {
        "kpis": analytics["kpis"],
        "top_branches": analytics["by_branch"][["branch", "placement_rate_pct", "avg_salary_lpa"]].to_dict(orient="records"),
        "college_tiers": analytics["by_college_tier"][["college_tier", "placement_rate_pct", "avg_salary_lpa"]].to_dict(orient="records"),
        "top_skills": analytics["skills_summary"].head(8)[["skill", "student_count", "placement_rate_pct"]].to_dict(orient="records"),
        "classification_best": clf_meta.get("best_model_name", "N/A"),
        "classification_metrics": clf_meta.get("metrics", []),
        "salary_best": sal_meta.get("best_model_name", "N/A"),
        "salary_metrics": sal_meta.get("metrics", []),
    }


def _build_local_grounded_answer(prompt: str, context: dict[str, Any]) -> str:
    """Produce a factual, deterministic summary from verified analytics when HF API is unconfigured."""
    q = prompt.lower()
    kpis = context.get("kpis", {})
    parts = [
        "**Verified Placement Analytics Summary (Local Grounded Mode — Hugging Face API key not configured):**",
        f"- **Cohort:** {kpis.get('total_students', 0):,} students | "
        f"**Placed:** {kpis.get('placed_students', 0):,} ({kpis.get('placement_rate_pct', 0)}%) | "
        f"**Avg CGPA:** {kpis.get('avg_cgpa', 0)} | "
        f"**Avg Placed Salary:** {kpis.get('avg_salary_lpa', 0)} LPA.",
    ]
    if "branch" in q or "tier" in q:
        parts.append(f"- **By Branch:** {context.get('top_branches', [])}")
        parts.append(f"- **By Tier:** {context.get('college_tiers', [])}")
    if "skill" in q:
        parts.append(f"- **Top Skills:** {context.get('top_skills', [])}")
    if "model" in q or "ml" in q or "accuracy" in q or "salary" in q:
        parts.append(
            f"- **Best Placement Classifier:** {context.get('classification_best')} | "
            f"**Best Salary Regressor:** {context.get('salary_best')}"
        )
    parts.append(
        "\n*Setup Note: Add `HUGGINGFACE_API_TOKEN` to `.env` (see `.env.example`) or enter a session token "
        "in the sidebar to enable live Hugging Face conversational responses.*"
    )
    return "\n".join(parts)


def ask_placement_assistant(
    user_prompt: str,
    override_token: str | None = None,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> dict[str, Any]:
    """
    Answer natural-language placement questions grounded strictly in verified
    SQLite analytics and ML metadata.
    """
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError("Question cannot be empty.")

    cfg = load_huggingface_config(override_token=override_token)
    context = build_verified_analytics_context(db_path=db_path)

    if not cfg["configured"]:
        answer = _build_local_grounded_answer(user_prompt, context)
        mode = "local_grounded_fallback"
        status = "FALLBACK"
        error_msg = "HUGGINGFACE_API_TOKEN not configured."
    else:
        try:
            from huggingface_hub import InferenceClient

            client = InferenceClient(model=cfg["model"], token=cfg["token"])
            system_msg = (
                "You are CampusPlacementAI Assistant. Answer strictly using the verified JSON data provided. "
                "Never invent numbers, records, or model metrics. If a figure is absent, state so clearly.\n"
                f"VERIFIED_ANALYTICS_CONTEXT:\n{json.dumps(context, default=str)}"
            )
            response = client.chat_completion(
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_prompt.strip()},
                ],
                max_tokens=450,
                temperature=0.2,
            )
            answer = response.choices[0].message.content
            mode = "huggingface_live"
            status = "SUCCESS"
            error_msg = None
        except Exception as exc:
            answer = _build_local_grounded_answer(user_prompt, context) + f"\n\n*(API fallback triggered: {type(exc).__name__})*"
            mode = "api_error_fallback"
            status = "ERROR"
            error_msg = str(exc)

    if db_path.exists():
        try:
            log_audit_event(
                "ai",
                "hf_assistant_query",
                {"mode": mode, "model": cfg["model"], "prompt_len": len(user_prompt)},
                status=status,
                db_path=db_path,
            )
        except Exception:
            pass

    return {
        "answer": answer,
        "mode": mode,
        "model": cfg["model"],
        "api_configured": cfg["configured"],
        "error": error_msg,
        "verified_context": context,
    }
