import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { ThemeProvider } from "../context/ThemeContext";
import { ToastProvider } from "../components/ui/ToastProvider";
import { api } from "../api/client";

vi.spyOn(api, "get").mockImplementation(async (url) => {
  if (url.startsWith("/api/dashboard/summary")) {
    return {
      data: {
        kpis: {
          total_students: 9000,
          placed_students: 5497,
          placement_rate_pct: 61.08,
          avg_cgpa: 7.45,
          avg_coding_score: 68.12,
          avg_salary_lpa: 12.14,
          classifier_accuracy_pct: 77.56,
          salary_r2: 0.72,
          dsa_indexed_students: 9000,
          dsa_wiki_docs: 107,
        },
        charts: {
          by_branch: [{ branch: "CSE", placement_rate_pct: 66.5 }],
          by_college_tier: [{ college_tier: "Tier 1", placement_rate_pct: 74.2 }],
          company_mix: [{ company_type: "Top Tech", hires: 950 }],
          job_roles: [{ target_role: "Software Engineer", total: 2200, placed: 1500 }],
          assessment_averages: [{ metric: "Coding Score", Placed: 74.1, Unplaced: 58.2 }],
          salary_histogram: [{ range: "8-12 LPA", count: 1850 }],
        },
        top_companies: [{ company_name: "TCS", hires: 720, avg_salary_lpa: 9.8, median_salary_lpa: 9.4 }],
        ml_summary: {
          best_classifier: "Logistic Regression",
          best_regressor: "Linear Regression",
          classifier_metrics: [{ model_name: "Logistic Regression", test_accuracy: 0.7756, test_f1: 0.8226, test_roc_auc: 0.8543 }],
          salary_metrics: [{ model_name: "Linear Regression", test_r2: 0.72, test_mae: 1.85, test_rmse: 2.34 }],
        },
        filter_options: {
          branches: ["All", "CSE", "ECE"],
          college_tiers: ["All", "Tier 1", "Tier 2"],
          placement_statuses: ["All", "Placed", "Not Placed"],
          columns: ["branch", "college_tier"],
          numeric_columns: ["salary_lpa", "cgpa"],
        },
      },
    };
  }
  if (url === "/api/datasets/quality") {
    return {
      data: {
        quality_score: 96.4,
        grade: "Excellent",
        row_count: 9000,
        column_count: 21,
        duplicate_rows: 0,
        duplicate_ids: 0,
        unexpected_nulls: 0,
        range_violations: 0,
        categorical_violations: 0,
        missing_skills: 0,
        total_iqr_outliers: 120,
        warnings: [],
        iqr_outliers: [{ column: "salary_lpa", q1: 8.2, q3: 15.1, lower_bound: 0.0, upper_bound: 25.45, outlier_count: 18, outlier_pct: 0.3 }],
      },
    };
  }
  if (url === "/api/datasets/history") {
    return { data: { versions: [{ version_id: 1, version_label: "v1_synthetic_9000", source_name: "synthetic", row_count: 9000, created_at: "2026-01-01", is_active: 1 }], import_history: [] } };
  }
  return { data: {} };
});

vi.spyOn(api, "post").mockResolvedValue({ data: { chart_type: "Bar", data: [{ name: "CSE", value: 12.4 }], y_label: "Mean(salary_lpa)" } });

describe("CampusPlacementAI React App", () => {
  it("renders top navigation and live KPI dashboard cards", async () => {
    render(
      <ThemeProvider>
        <ToastProvider>
          <MemoryRouter initialEntries={["/"]}>
            <AppRoutes />
          </MemoryRouter>
        </ToastProvider>
      </ThemeProvider>
    );

    expect(screen.getByText(/Campus Placement Data Analytics & Mini Search Engine/i)).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getAllByText("9,000").length).toBeGreaterThanOrEqual(2);
      expect(screen.getByText("61.08%")).toBeInTheDocument();
      expect(screen.getByText("TCS")).toBeInTheDocument();
    });
  });

  it("navigates to Dataset & Quality page and displays quality score", async () => {
    render(
      <ThemeProvider>
        <ToastProvider>
          <MemoryRouter initialEntries={["/datasets"]}>
            <AppRoutes />
          </MemoryRouter>
        </ToastProvider>
      </ThemeProvider>
    );

    await waitFor(() => {
      expect(screen.getByText("Rule-Based Data Quality Score")).toBeInTheDocument();
      expect(screen.getByText("96.4")).toBeInTheDocument();
    });
  });
});
