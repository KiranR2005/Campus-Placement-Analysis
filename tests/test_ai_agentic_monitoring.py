"""
Tests for Phase 12 (Hugging Face AI Assistant), Phase 13 (Agentic AI Workspace),
and Phase 14 (System Monitoring & Audit Logs).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from database.repositories.student_repository import import_dataset_version
from database.sqlite_connection import initialize_sqlite_database
from src.ai.agentic_workspace import (
    AGENT_TOOL_REGISTRY,
    execute_agent_tool,
    plan_agent_workflow,
)
from src.ai.hf_assistant import ask_placement_assistant, load_huggingface_config
from src.data_management.dataset_generator import SYNTHETIC_CSV_PATH
from src.monitoring.system_monitor import (
    get_audit_logs,
    get_model_evaluation_history,
    get_system_health_snapshot,
    redact_secrets,
)


class TestAIAssistantAndAgenticWorkspace(unittest.TestCase):
    """Test HF assistant fallback/mocked API, agent planning, approval controls, and monitoring."""

    def test_hf_assistant_fallback_and_mocked_live_call(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = load_huggingface_config(env_path=None)
            self.assertFalse(cfg["configured"])

            res = ask_placement_assistant("What is the placement rate by branch?")
            self.assertEqual(res["mode"], "local_grounded_fallback")
            self.assertIn("9,000", res["answer"])

        # Mocked live InferenceClient call
        mock_choice = MagicMock()
        mock_choice.message.content = "Verified placement rate is 61.08% across 9,000 students."
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = mock_resp

        with patch("huggingface_hub.InferenceClient", return_value=mock_client):
            live_res = ask_placement_assistant(
                "Summarize placement metrics",
                override_token="hf_test_dummy_token_123456",
            )
            self.assertEqual(live_res["mode"], "huggingface_live")
            self.assertIn("61.08%", live_res["answer"])

    def test_agent_planner_and_approval_gate_security(self) -> None:
        steps = plan_agent_workflow("Check dataset quality, run sql analytics, and backup database")
        tool_names = [s["tool"] for s in steps]
        self.assertIn("data_quality_check", tool_names)
        self.assertIn("sql_analytics", tool_names)
        self.assertIn("backup_database", tool_names)

        # Safe tool runs without explicit approval flag
        res_safe = execute_agent_tool("dataset_profile", approved=False)
        self.assertEqual(res_safe["status"], "SUCCESS")
        self.assertEqual(res_safe["output"]["rows"], 9000)

        # Sensitive tool MUST block when approved=False
        res_blocked = execute_agent_tool("backup_database", approved=False)
        self.assertEqual(res_blocked["status"], "PENDING_APPROVAL")
        self.assertTrue(res_blocked["requires_approval"])

        # Unknown tool rejected
        with self.assertRaises(ValueError):
            execute_agent_tool("rm_rf_system")

        # Sensitive tool works in isolated DB when explicitly approved=True
        sample_df = pd.read_csv(SYNTHETIC_CSV_PATH).head(20)
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "agent_test.db"
            initialize_sqlite_database(db_path=db_path)
            v1 = import_dataset_version(sample_df, "v1_a", "a.csv", True, db_path=db_path)
            v2 = import_dataset_version(sample_df, "v2_a", "b.csv", True, db_path=db_path)

            unapproved_rb = execute_agent_tool(
                "rollback_dataset_version", {"version_id": v1["version_id"]}, approved=False, db_path=db_path
            )
            self.assertEqual(unapproved_rb["status"], "PENDING_APPROVAL")

            approved_rb = execute_agent_tool(
                "rollback_dataset_version", {"version_id": v1["version_id"]}, approved=True, db_path=db_path
            )
            self.assertEqual(approved_rb["status"], "SUCCESS")

    def test_system_monitoring_and_secret_redaction(self) -> None:
        snap = get_system_health_snapshot()
        self.assertTrue(snap["application_healthy"])
        self.assertEqual(snap["models_available_count"], 9)
        self.assertTrue(snap["wiki_search_index_ready"])

        logs = get_audit_logs(limit=25)
        self.assertGreater(len(logs), 0)

        hist = get_model_evaluation_history()
        self.assertGreaterEqual(len(hist), 6)

        redacted = redact_secrets("token=hf_AbCdEfGhIjKlMnOpQr123 password=mysecretpw")
        self.assertNotIn("hf_AbCdEfGhIjKlMnOpQr123", redacted)
        self.assertNotIn("mysecretpw", redacted)
        self.assertIn("***REDACTED***", redacted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
