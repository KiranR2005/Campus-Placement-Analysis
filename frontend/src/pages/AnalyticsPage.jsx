import React, { useCallback, useEffect, useState } from "react";
import { BarChart3, IndianRupee, RotateCcw } from "lucide-react";
import { api, extractApiError } from "../api/client";
import {
  AssessmentGroupedChart,
  BranchPlacementChart,
  CompanyMixDonut,
  JobRolesChart,
  SalaryHistogramChart,
  TierPlacementChart,
} from "../components/charts/PlacementCharts";
import { Badge, Button, Card, DataTable, ErrorState, KpiCard, LoadingState } from "../components/ui/Common";

export function AnalyticsPage() {
  const [branch, setBranch] = useState("All");
  const [collegeTier, setCollegeTier] = useState("All");
  const [placement, setPlacement] = useState(null);
  const [salary, setSalary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [pRes, sRes] = await Promise.all([
        api.get("/api/dashboard/placement", {
          params: { branch, college_tier: collegeTier },
        }),
        api.get("/api/dashboard/salary", {
          params: { branch, college_tier: collegeTier },
        }),
      ]);
      setPlacement(pRes.data);
      setSalary(sRes.data);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, [branch, collegeTier]);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  if (loading && !placement) {
    return <LoadingState message="Computing branch, tier, skill, and placed-salary analytics..." />;
  }
  if (error) {
    return <ErrorState message={error} onRetry={loadAnalytics} />;
  }
  if (!placement || !salary) return null;

  const { kpis, charts, filter_options } = placement;
  const s = salary.stats;

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">Placement &amp; Salary Compensation Analytics</h2>
          <p className="page-desc">
            Cohort breakdowns across academic branch, college tier, technical skills, job roles, and placed CTC distributions.
          </p>
        </div>
        <Badge tone="green">Placed-Only Salary Integrity Enforced</Badge>
      </div>

      <div className="filter-bar">
        <div className="filter-controls">
          <div className="field-group">
            <label className="field-label">Branch</label>
            <select className="select-input" value={branch} onChange={(e) => setBranch(e.target.value)}>
              {(filter_options?.branches || ["All"]).map((b) => (
                <option key={b} value={b}>{b}</option>
              ))}
            </select>
          </div>
          <div className="field-group">
            <label className="field-label">College Tier</label>
            <select className="select-input" value={collegeTier} onChange={(e) => setCollegeTier(e.target.value)}>
              {(filter_options?.college_tiers || ["All"]).map((t) => (
                <option key={t} value={t}>{t}</option>
              ))}
            </select>
          </div>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => {
              setBranch("All");
              setCollegeTier("All");
            }}
          >
            <RotateCcw size={14} /> Reset
          </Button>
        </div>
        <span style={{ fontSize: 12.5, color: "var(--text-muted)" }}>
          Cohort Size: <strong>{kpis.total_students.toLocaleString()}</strong> | Placement Rate:{" "}
          <strong>{kpis.placement_rate_pct}%</strong>
        </span>
      </div>

      <div className="kpi-grid-4">
        <KpiCard title="Mean Salary (Placed)" value={`${s.mean_lpa} LPA`} subtitle={`${s.placed_count} placed records`} icon={IndianRupee} tone="indigo" />
        <KpiCard title="Median Salary" value={`${s.median_lpa} LPA`} subtitle={`90th Percentile: ${s.p90_lpa} LPA`} icon={BarChart3} tone="green" />
        <KpiCard title="Minimum Package" value={`${s.min_lpa} LPA`} subtitle="Unplaced missingness excluded" tone="blue" />
        <KpiCard title="Maximum Package" value={`${s.max_lpa} LPA`} subtitle="Top cohort offer" tone="pink" />
      </div>

      <div className="grid-2">
        <Card title="Placement Rate by Branch">
          <BranchPlacementChart data={charts.by_branch} />
        </Card>
        <Card title="Placement Rate by College Tier">
          <TierPlacementChart data={charts.by_college_tier} />
        </Card>
        <Card title="Company Distribution">
          <CompanyMixDonut data={charts.company_mix} />
        </Card>
        <Card title="Job Roles Distribution">
          <JobRolesChart data={charts.job_roles} />
        </Card>
        <Card title="Assessment Averages">
          <AssessmentGroupedChart data={charts.assessment_averages} />
        </Card>
        <Card title="Salary Distribution (LPA)">
          <SalaryHistogramChart data={salary.salary_histogram} />
        </Card>
      </div>

      <div className="grid-2">
        <Card title="Top Technical Skills in Cohort" subtitle="Frequency, placement rate, and average LPA by skill">
          <DataTable
            columns={[
              { key: "skill", label: "Skill" },
              { key: "student_count", label: "Students" },
              { key: "placement_rate_pct", label: "Placement %" },
              { key: "avg_salary_lpa", label: "Avg LPA" },
            ]}
            rows={charts.skills_summary}
          />
        </Card>

        <Card title="Salary Package Breakdown by College Tier" subtitle="Placed student statistics only">
          <DataTable
            columns={[
              { key: "college_tier", label: "Tier" },
              { key: "count", label: "Placed" },
              { key: "mean", label: "Mean LPA" },
              { key: "median", label: "Median LPA" },
              { key: "max", label: "Max LPA" },
            ]}
            rows={salary.by_college_tier}
          />
        </Card>
      </div>
    </div>
  );
}
