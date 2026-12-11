"""
Tests for Phase 10 (Custom Dashboard Builder) and Phase 11 (CSV, Excel, PDF Exports).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from dashboard.components.custom_builder import (
    SUPPORTED_CHART_TYPES,
    build_custom_chart,
    load_saved_configs,
    save_builder_config,
)
from src.data_management.dataset_generator import SYNTHETIC_CSV_PATH
from src.exports.report_exporter import (
    export_dataframe_csv_bytes,
    export_report_excel_bytes,
    export_report_pdf_bytes,
)


class TestCustomBuilderAndExports(unittest.TestCase):
    """Test all 8 custom chart types, config save/load, and CSV/Excel/PDF exports."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = pd.read_csv(SYNTHETIC_CSV_PATH).head(200)

    def test_all_8_custom_chart_types_and_config_persistence(self) -> None:
        for ctype in SUPPORTED_CHART_TYPES:
            fig, table = build_custom_chart(
                self.df,
                x_col="branch",
                y_col="salary_lpa" if ctype != "Scatter" else "cgpa",
                chart_type=ctype,
                agg_func="mean",
                color_col="college_tier",
            )
            self.assertIsInstance(table, pd.DataFrame)
            if ctype == "Table":
                self.assertIsNone(fig)
            else:
                self.assertIsInstance(fig, go.Figure)

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "configs.json"
            save_builder_config("my_view", {"x_col": "branch", "chart_type": "Bar"}, config_path=cfg_path)
            loaded = load_saved_configs(config_path=cfg_path)
            self.assertIn("my_view", loaded)

    def test_csv_excel_and_pdf_exports_valid(self) -> None:
        csv_bytes = export_dataframe_csv_bytes(self.df)
        self.assertIn(b"student_id,gender,branch", csv_bytes)

        xlsx_bytes = export_report_excel_bytes(
            report_title="Placement Test Export",
            summary_metrics={"Total Students": 200, "Avg CGPA": 7.4},
            tables={"Students": self.df.head(20)},
            applied_filters={"branch": "All"},
        )
        # XLSX files are ZIP containers starting with PK
        self.assertTrue(xlsx_bytes.startswith(b"PK"))

        pdf_bytes = export_report_pdf_bytes(
            report_title="Placement Test PDF",
            summary_metrics={"Total Students": 200, "Avg CGPA": 7.4},
            table_df=self.df.head(15),
            chart_series=self.df["branch"].value_counts(),
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
