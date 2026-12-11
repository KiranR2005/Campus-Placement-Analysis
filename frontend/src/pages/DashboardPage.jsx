import React, { useCallback, useEffect, useState } from "react";
import {
  Award,
  BarChart2,
  Building2,
  Code2,
  Cpu,
  Download,
  GraduationCap,
  RotateCcw,
  SearchCode,
  Users,
} from "lucide-react";
import { api, extractApiError, getReportDownloadUrl } from "../api/client";
import {
  AssessmentGroupedChart,
  BranchPlacementChart,
  CompanyMixDonut,
  DynamicChartRenderer,
  JobRolesChart,
  SalaryHistogramChart,
  TierPlacementChart,
} from "../components/charts/PlacementCharts";
import { Badge, Button, Card, DataTable, ErrorState, KpiCard, LoadingState } from "../components/ui/Common";
import { useToast } from "../components/ui/ToastProvider";

export function DashboardPage() {
  const { addToast } = useToast();
  const [branch, setBranch] = useState("All");
  const [collegeTier, setCollegeTier] = useState("All");
  const [placementStatus, setPlacementStatus] = useState("All");

  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Custom Dashboard Builder state
  const [xCol, setXCol] = useState("branch");
  const [yCol, setYCol] = useState("salary_lpa");
  const [chartType, setChartType] = useState("Bar");
  const [aggFunc, setAggFunc] = useState("mean");
  const [customChart, setCustomChart] = useState(null);
  const [buildingChart, setBuildingChart] = useState(false);

  const loadSummary = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.get("/api/dashboard/summary", {
        params: {
          branch,
          college_tier: collegeTier,
          placement_status: placementStatus,
        },
      });
      setSummary(res.data);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, [branch, collegeTier, placementStatus]);

  useEffect(() => {
    loadSummary();
  }, [loadSummary]);

  const handleRenderCustomChart = async () => {
    setBuildingChart(true);
    try {
      const res = await api.post("/api/dashboard/custom-chart", {
        x_col: xCol,
        y_col: yCol || null,
        chart_type: chartType,
        agg_func: aggFunc,
        branch,
        college_tier: collegeTier,
        placement_status: placementStatus,
      });
      setCustomChart(res.data);
    } catch (err) {
      addToast(`Chart builder error: ${extractApiError(err)}`, "error");
    } finally {
      setBuildingChart(false);
    }
  };

  useEffect(() => {
    if (summary && !customChart) {
      handleRenderCustomChart();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [summary]);

  const resetFilters = () => {
    setBranch("All");
    setCollegeTier("All");
    setPlacementStatus("All");
  };

  if (loading && !summary) {
    return <LoadingState message="Loading live SQLite analytics & ML summaries..." />;
  }
  if (error) {
    return <ErrorState message={error} onRetry={loadSummary} />;
  }
  if (!summary) return null;

  const { kpis, charts, top_companies, ml_summary, filter_options } = summary;
  const exportParams = { branch, college_tier: collegeTier, placement_status: placementStatus };

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">Placement &amp; DSA Analytics Command Center</h2>
          <p className="page-desc">
            Backed by active SQLite cohort records, saved ML pipelines, and custom Hash-Map TF-IDF search indexes.
          </p>
        </div>
        <Badge tone="amber">Benchmark Cohort: 9,000 Synthetic Student Records</Badge>
      </div>

      {/* 6 KPI Cards matching PDF Page 11 */}
      <div className="kpi-grid-6">
        <KpiCard
          title="Total Students"
          value={kpis.total_students.toLocaleString()}
          subtitle={`${kpis.placed_students.toLocaleString()} placed`}
          icon={Users}
          tone="indigo"
        />
        <KpiCard
          title="Placement Rate"
          value={`${kpis.placement_rate_pct}%`}
          subtitle={`Avg Package: ${kpis.avg_salary_lpa} LPA`}
          icon={Award}
          tone="green"
        />
        <KpiCard
          title="Average CGPA"
          value={kpis.avg_cgpa}
          subtitle="10.0 academic scale"
          icon={GraduationCap}
          tone="blue"
        />
        <KpiCard
          title="Avg Coding Score"
          value={kpis.avg_coding_score}
          subtitle="Technical assessment /100"
          icon={Code2}
          tone="amber"
        />
        <KpiCard
          title="ML Classifier / R²"
          value={`${kpis.classifier_accuracy_pct}%`}
          subtitle={`Salary Test R²: ${kpis.salary_r2}`}
          icon={Cpu}
          tone="violet"
        />
        <KpiCard
          title="DSA Search Index"
          value={kpis.dsa_indexed_students.toLocaleString()}
          subtitle={`${kpis.dsa_wiki_docs} Wiki docs indexed`}
          icon={SearchCode}
          tone="pink"
        />
      </div>

      {/* Global Filters & Quick Exports */}
      <div className="filter-bar">
        <div className="filter-controls">
          <div className="field-group">
            <label className="field-label" htmlFor="filter-branch">Branch</label>
            <select
              id="filter-branch"
              className="select-input"
              value={branch}
              onChange={(e) => setBranch(e.target.value)}
            >
              {(filter_options?.branches || ["All"]).map((b) => (
                <option key={b} value={b}>{b}</option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="filter-tier">College Tier</label>
            <select
              id="filter-tier"
              className="select-input"
              value={collegeTier}
              onChange={(e) => setCollegeTier(e.target.value)}
            >
              {(filter_options?.college_tiers || ["All"]).map((t) => (
                <option key={t} value={t}>{t}</option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="filter-status">Placement Status</label>
            <select
              id="filter-status"
              className="select-input"
              value={placementStatus}
              onChange={(e) => setPlacementStatus(e.target.value)}
            >
              {(filter_options?.placement_statuses || ["All", "Placed", "Not Placed"]).map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>

          <Button variant="secondary" size="sm" onClick={resetFilters}>
            <RotateCcw size={14} />
            <span>Reset</span>
          </Button>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <a
            href={getReportDownloadUrl("csv", exportParams)}
            className="btn btn-secondary btn-sm"
            download
          >
            <Download size={14} /> CSV
          </a>
          <a
            href={getReportDownloadUrl("excel", exportParams)}
            className="btn btn-secondary btn-sm"
            download
          >
            <Download size={14} /> Excel
          </a>
          <a
            href={getReportDownloadUrl("pdf", exportParams)}
            className="btn btn-primary btn-sm"
            download
          >
            <Download size={14} /> PDF Report
          </a>
        </div>
      </div>

      {/* 6 Visualizations Grid */}
      <div className="grid-2">
        <Card title="Placement Rate by Branch" subtitle="Percentage of placed students per academic branch">
          <BranchPlacementChart data={charts.by_branch} />
        </Card>

        <Card title="Placement Rate by College Tier" subtitle="Tier 1, Tier 2, and Tier 3 cohort outcomes">
          <TierPlacementChart data={charts.by_college_tier} />
        </Card>

        <Card title="Company Mix" subtitle="Placed offers segmented by recruiter category">
          <CompanyMixDonut data={charts.company_mix} />
        </Card>

        <Card title="Job Roles Distribution" subtitle="Total applicants vs placed count across target roles">
          <JobRolesChart data={charts.job_roles} />
        </Card>

        <Card title="Assessment Averages (Placed vs Unplaced)" subtitle="Score comparison excluding target leakage fields">
          <AssessmentGroupedChart data={charts.assessment_averages} />
        </Card>

        <Card title="Salary LPA Distribution" subtitle="Placed-student packages only (missing unplaced salaries never zeroed)">
          <SalaryHistogramChart data={charts.salary_histogram} />
        </Card>
      </div>

      {/* Custom Dashboard Builder */}
      <Card
        title={
          <>
            <BarChart2 size={17} color="var(--accent-primary)" />
            <span>Custom Dashboard Builder</span>
          </>
        }
        subtitle="Dynamically aggregate any dataset dimension and render Bar, Line, Pie, or Area visualizations"
        style={{ marginBottom: 18 }}
      >
        <div className="filter-controls" style={{ marginBottom: 14 }}>
          <div className="field-group">
            <label className="field-label">X-Axis Dimension</label>
            <select className="select-input" value={xCol} onChange={(e) => setXCol(e.target.value)}>
              {(filter_options?.columns || ["branch", "college_tier", "target_role", "cohort_year"])
                .filter((c) => !["student_id", "skills"].includes(c))
                .map((col) => (
                  <option key={col} value={col}>{col}</option>
                ))}
            </select>
          </div>

          <div className="field-group">
            <label className="field-label">Y-Axis Metric</label>
            <select className="select-input" value={yCol} onChange={(e) => setYCol(e.target.value)}>
              {(filter_options?.numeric_columns || ["salary_lpa", "cgpa", "coding_score"]).map((col) => (
                <option key={col} value={col}>{col}</option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label className="field-label">Aggregation</label>
            <select className="select-input" value={aggFunc} onChange={(e) => setAggFunc(e.target.value)}>
              <option value="mean">Mean</option>
              <option value="median">Median</option>
              <option value="count">Count</option>
              <option value="sum">Sum</option>
            </select>
          </div>

          <div className="field-group">
            <label className="field-label">Chart Type</label>
            <select className="select-input" value={chartType} onChange={(e) => setChartType(e.target.value)}>
              <option value="Bar">Bar</option>
              <option value="Line">Line</option>
              <option value="Pie">Pie</option>
              <option value="Area">Area</option>
            </select>
          </div>

          <Button onClick={handleRenderCustomChart} disabled={buildingChart}>
            {buildingChart ? "Rendering..." : "Render Chart"}
          </Button>
        </div>

        <DynamicChartRenderer chartResult={customChart} />
      </Card>

      {/* Bottom Row: Top Recruiting Companies & ML Evaluation Summary */}
      <div className="grid-2">
        <Card
          title={
            <>
              <Building2 size={17} color="var(--accent-green)" />
              <span>Top Recruiting Companies</span>
            </>
          }
          subtitle="Ranked by total hires and mean/median LPA"
        >
          <DataTable
            columns={[
              { key: "company_name", label: "Company" },
              { key: "hires", label: "Hires" },
              { key: "avg_salary_lpa", label: "Avg LPA" },
              { key: "median_salary_lpa", label: "Median LPA" },
            ]}
            rows={top_companies}
            maxRows={10}
          />
        </Card>

        <Card
          title={
            <>
              <Cpu size={17} color="var(--accent-primary)" />
              <span>ML Evaluation Summary</span>
            </>
          }
          subtitle={`Selected Default Classifier: ${ml_summary.best_classifier} | Best Regressor: ${ml_summary.best_regressor}`}
        >
          <DataTable
            columns={[
              { key: "model_name", label: "Classifier" },
              { key: "test_accuracy", label: "Accuracy" },
              { key: "test_f1", label: "F1" },
              { key: "test_roc_auc", label: "ROC-AUC" },
            ]}
            rows={ml_summary.classifier_metrics}
          />
          <div style={{ marginTop: 12 }}>
            <DataTable
              columns={[
                { key: "model_name", label: "Salary Regressor" },
                { key: "test_r2", label: "R²" },
                { key: "test_mae", label: "MAE (LPA)" },
                { key: "test_rmse", label: "RMSE (LPA)" },
              ]}
              rows={ml_summary.salary_metrics}
            />
          </div>
        </Card>
      </div>
    </div>
  );
}
