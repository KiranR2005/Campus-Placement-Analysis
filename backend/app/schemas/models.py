"""
Pydantic v2 request and response schemas for the CampusPlacementAI REST API.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CustomChartRequest(BaseModel):
    x_col: str = Field(..., min_length=1)
    y_col: str | None = None
    chart_type: Literal["Bar", "Line", "Pie", "Area"] = "Bar"
    agg_func: Literal["mean", "median", "count", "sum"] = "mean"
    branch: str = "All"
    college_tier: str = "All"
    placement_status: str = "All"


class DatasetPreviewRequest(BaseModel):
    upload_id: str = Field(..., min_length=1)
    mapping: dict[str, str | None]


class DatasetImportRequest(BaseModel):
    upload_id: str = Field(..., min_length=1)
    mapping: dict[str, str | None]
    version_label: str = Field(..., min_length=1, max_length=80)
    is_synthetic: bool = False
    notes: str = ""


class RollbackRequest(BaseModel):
    version_id: int = Field(..., ge=1)


class StudentPredictionRequest(BaseModel):
    cgpa: float = Field(..., ge=0.0, le=10.0)
    ssc_p: float = Field(default=80.0, ge=0.0, le=100.0)
    hsc_p: float = Field(default=80.0, ge=0.0, le=100.0)
    coding_score: float = Field(..., ge=0.0, le=100.0)
    communication_score: float = Field(..., ge=0.0, le=100.0)
    aptitude_score: float = Field(..., ge=0.0, le=100.0)
    resume_score: float = Field(..., ge=0.0, le=100.0)
    backlogs: int = Field(..., ge=0, le=20)
    internships: int = Field(..., ge=0, le=15)
    projects: int = Field(..., ge=0, le=30)
    skills: str = Field(default="")
    gender: Literal["M", "F", "Other"] = "M"
    branch: Literal["CSE", "IT", "ECE", "MECH", "CIVIL", "EEE"] = "CSE"
    college_tier: Literal["Tier 1", "Tier 2", "Tier 3"] = "Tier 2"
    target_role: str = Field(default="Software Engineer", min_length=1)
    classifier_key: Literal["logistic_regression", "decision_tree", "random_forest"] | None = None
    regressor_key: Literal[
        "linear_regression", "decision_tree_regressor", "random_forest_regressor"
    ] | None = None


class StudentSearchRequest(BaseModel):
    query: str = Field(default="", max_length=300)
    top_k: int = Field(default=8, ge=1, le=50)
    branch: str = "All"
    college_tier: str = "All"
    placement_status: str = "All"
    filter_stopwords: bool = True


class WikipediaSearchRequest(BaseModel):
    query: str = Field(default="", max_length=300)
    top_k: int = Field(default=8, ge=1, le=30)
    filter_stopwords: bool = True


class SQLExecuteRequest(BaseModel):
    sql: str = Field(..., min_length=1, max_length=4000)


class AIChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_token: str | None = Field(default=None, max_length=300)


class AgentPlanRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=1000)


class AgentExecuteRequest(BaseModel):
    tool_name: str = Field(..., min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    approved: bool = False
