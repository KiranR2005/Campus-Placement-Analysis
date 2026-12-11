"""
AI Assistant (Hugging Face / Verified Local Fallback) and Controlled Agentic Workspace endpoints.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.schemas.models import AIChatRequest, AgentExecuteRequest, AgentPlanRequest
from src.ai.agentic_workspace import AGENT_TOOL_REGISTRY, execute_agent_tool, plan_agent_workflow
from src.ai.hf_assistant import ask_placement_assistant

router = APIRouter(prefix="/api", tags=["ai_agent"])


@router.post("/ai/chat")
def chat_with_assistant(payload: AIChatRequest) -> dict:
    """Answer placement questions strictly grounded in SQLite analytics or Hugging Face."""
    try:
        return ask_placement_assistant(
            user_prompt=payload.message,
            override_token=payload.session_token or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/agent/tools")
def list_agent_tools() -> dict:
    """List allowlisted tools and whether each requires explicit user approval."""
    return {
        "tools": [
            {
                "name": spec.name,
                "description": spec.description,
                "requires_approval": spec.requires_approval,
                "required_params": list(spec.required_params),
            }
            for spec in AGENT_TOOL_REGISTRY.values()
        ]
    }


@router.post("/agent/plan")
def create_agent_plan(payload: AgentPlanRequest) -> dict:
    """Plan deterministic multi-step tool actions for an instruction without running sensitive writes."""
    try:
        steps = plan_agent_workflow(payload.task)
        enriched = []
        for idx, step in enumerate(steps, start=1):
            spec = AGENT_TOOL_REGISTRY[step["tool"]]
            enriched.append(
                {
                    "step": idx,
                    "tool": step["tool"],
                    "params": step["params"],
                    "description": spec.description,
                    "requires_approval": spec.requires_approval,
                    "required_params": list(spec.required_params),
                }
            )
        return {"task": payload.task, "steps": enriched}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/agent/execute")
def run_agent_tool(payload: AgentExecuteRequest) -> dict:
    """Execute a tool; sensitive operations return PENDING_APPROVAL unless explicitly approved."""
    try:
        return execute_agent_tool(
            tool_name=payload.tool_name,
            params=payload.params,
            approved=payload.approved,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/agent/approve")
def approve_and_run_agent_tool(payload: AgentExecuteRequest) -> dict:
    """Explicit approval endpoint enforcing approved=True for sensitive operations."""
    try:
        return execute_agent_tool(
            tool_name=payload.tool_name,
            params=payload.params,
            approved=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
