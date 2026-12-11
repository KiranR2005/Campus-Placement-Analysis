import React, { useEffect, useState } from "react";
import { AlertTriangle, BrainCircuit, CheckCircle2, Cpu, Sparkles, XCircle } from "lucide-react";
import { api, extractApiError } from "../api/client";
import { Badge, Button, Card, DataTable } from "../components/ui/Common";
import { useToast } from "../components/ui/ToastProvider";

const STRONG_PRESET = {
  cgpa: 8.85,
  ssc_p: 89.0,
  hsc_p: 87.5,
  coding_score: 86.0,
  communication_score: 82.0,
  aptitude_score: 84.0,
  resume_score: 85.0,
  backlogs: 0,
  internships: 2,
  projects: 4,
  skills: "Python, SQL, React, System Design, Git, Docker, DSA",
  gender: "M",
  branch: "CSE",
  college_tier: "Tier 1",
  target_role: "Software Engineer",
};

const BORDERLINE_PRESET = {
  cgpa: 6.45,
  ssc_p: 68.0,
  hsc_p: 66.0,
  coding_score: 48.0,
  communication_score: 56.0,
  aptitude_score: 58.0,
  resume_score: 60.0,
  backlogs: 2,
  internships: 0,
  projects: 1,
  skills: "Python, HTML/CSS",
  gender: "F",
  branch: "ECE",
  college_tier: "Tier 3",
  target_role: "Data Analyst",
};

export function MlSkillGapPage() {
  const { addToast } = useToast();
  const [form, setForm] = useState(STRONG_PRESET);
  const [classifierKey, setClassifierKey] = useState("logistic_regression");
  const [regressorKey, setRegressorKey] = useState("random_forest_regressor");
  const [result, setResult] = useState(null);
  const [mlMeta, setMlMeta] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api
      .get("/api/dashboard/summary")
      .then((res) => setMlMeta(res.data.ml_summary))
      .catch(() => {});
  }, []);

  const handleFieldChange = (field, val) => {
    setForm((prev) => ({ ...prev, [field]: val }));
  };

  const handleAnalyze = async (e) => {
    e?.preventDefault();
    setLoading(true);
    try {
      const res = await api.post("/api/skill-gap/analyze", {
        ...form,
        cgpa: Number(form.cgpa),
        ssc_p: Number(form.ssc_p),
        hsc_p: Number(form.hsc_p),
        coding_score: Number(form.coding_score),
        communication_score: Number(form.communication_score),
        aptitude_score: Number(form.aptitude_score),
        resume_score: Number(form.resume_score),
        backlogs: Number(form.backlogs),
        internships: Number(form.internships),
        projects: Number(form.projects),
        classifier_key: classifierKey,
        regressor_key: regressorKey,
      });
      setResult(res.data);
      addToast("Placement prediction, salary estimate & skill gap completed.", "success");
    } catch (err) {
      addToast(`Prediction error: ${extractApiError(err)}`, "error");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    handleAnalyze();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const gap = result?.skill_gap;
  const placement = result?.placement;
  const salary = result?.salary;

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">ML Placement + Salary LPA Predictor &amp; Skill Gap Analyzer</h2>
          <p className="page-desc">
            Uses saved Scikit-Learn preprocessing and model pipelines (leakage-free: salary &amp; student IDs excluded from placement inputs).
          </p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <Button variant="secondary" size="sm" onClick={() => setForm(STRONG_PRESET)}>
            <Sparkles size={14} /> Strong Profile
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setForm(BORDERLINE_PRESET)}>
            Borderline Profile
          </Button>
        </div>
      </div>

      <div className="grid-asymmetric">
        {/* LEFT: Candidate Profile Form */}
        <Card title="Candidate Academic, Technical & Role Profile" subtitle="All 12+ pre-placement predictors validated on server">
          <form onSubmit={handleAnalyze} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 10 }}>
              <div className="field-group">
                <label className="field-label">Branch</label>
                <select className="select-input" value={form.branch} onChange={(e) => handleFieldChange("branch", e.target.value)}>
                  {["CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"].map((b) => (
                    <option key={b} value={b}>{b}</option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label className="field-label">College Tier</label>
                <select className="select-input" value={form.college_tier} onChange={(e) => handleFieldChange("college_tier", e.target.value)}>
                  {["Tier 1", "Tier 2", "Tier 3"].map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label className="field-label">Gender</label>
                <select className="select-input" value={form.gender} onChange={(e) => handleFieldChange("gender", e.target.value)}>
                  <option value="M">M</option>
                  <option value="F">F</option>
                  <option value="Other">Other</option>
                </select>
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 10 }}>
              <div className="field-group">
                <label className="field-label">CGPA (0–10)</label>
                <input type="number" step="0.05" min="0" max="10" className="text-input" value={form.cgpa} onChange={(e) => handleFieldChange("cgpa", e.target.value)} />
              </div>
              <div className="field-group">
                <label className="field-label">Coding Score</label>
                <input type="number" min="0" max="100" className="text-input" value={form.coding_score} onChange={(e) => handleFieldChange("coding_score", e.target.value)} />
              </div>
              <div className="field-group">
                <label className="field-label">Communication</label>
                <input type="number" min="0" max="100" className="text-input" value={form.communication_score} onChange={(e) => handleFieldChange("communication_score", e.target.value)} />
              </div>
              <div className="field-group">
                <label className="field-label">Aptitude</label>
                <input type="number" min="0" max="100" className="text-input" value={form.aptitude_score} onChange={(e) => handleFieldChange("aptitude_score", e.target.value)} />
              </div>
              <div className="field-group">
                <label className="field-label">Resume Score</label>
                <input type="number" min="0" max="100" className="text-input" value={form.resume_score} onChange={(e) => handleFieldChange("resume_score", e.target.value)} />
              </div>
              <div className="field-group">
                <label className="field-label">Backlogs</label>
                <input type="number" min="0" max="20" className="text-input" value={form.backlogs} onChange={(e) => handleFieldChange("backlogs", e.target.value)} />
              </div>
              <div className="field-group">
                <label className="field-label">Internships</label>
                <input type="number" min="0" max="15" className="text-input" value={form.internships} onChange={(e) => handleFieldChange("internships", e.target.value)} />
              </div>
              <div className="field-group">
                <label className="field-label">Projects</label>
                <input type="number" min="0" max="30" className="text-input" value={form.projects} onChange={(e) => handleFieldChange("projects", e.target.value)} />
              </div>
              <div className="field-group">
                <label className="field-label">Target Role</label>
                <select className="select-input" value={form.target_role} onChange={(e) => handleFieldChange("target_role", e.target.value)}>
                  {["Software Engineer", "Data Analyst", "Data Scientist", "ML Engineer", "Web Developer", "QA Automation", "Cloud Engineer"].map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="field-group">
              <label className="field-label">Candidate Skills (comma-separated)</label>
              <input
                type="text"
                className="text-input"
                value={form.skills}
                onChange={(e) => handleFieldChange("skills", e.target.value)}
                placeholder="e.g. Python, SQL, React, System Design, Git"
              />
            </div>

            <div className="grid-2" style={{ marginBottom: 0 }}>
              <div className="field-group">
                <label className="field-label">Placement Classifier Model</label>
                <select className="select-input" value={classifierKey} onChange={(e) => setClassifierKey(e.target.value)}>
                  <option value="logistic_regression">Logistic Regression (Default Best)</option>
                  <option value="random_forest">Random Forest Classifier</option>
                  <option value="decision_tree">Decision Tree Classifier</option>
                </select>
              </div>
              <div className="field-group">
                <label className="field-label">Salary Estimator Model</label>
                <select className="select-input" value={regressorKey} onChange={(e) => setRegressorKey(e.target.value)}>
                  <option value="random_forest_regressor">Random Forest Regressor</option>
                  <option value="linear_regression">Linear Regression</option>
                  <option value="decision_tree_regressor">Decision Tree Regressor</option>
                </select>
              </div>
            </div>

            <Button type="submit" disabled={loading}>
              <BrainCircuit size={16} />
              <span>{loading ? "Running Pipelines..." : "Predict Placement & Analyze Skill Gap"}</span>
            </Button>
          </form>
        </Card>

        {/* RIGHT: Predictions & Role Benchmark Skill Gap */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          {placement && salary && (
            <Card title="Prediction Output" subtitle={`Classifier: ${placement.model_name} | Regressor: ${salary.model_name}`}>
              <div className="grid-2" style={{ marginBottom: 12 }}>
                <div className="kpi-card tone-indigo">
                  <div className="kpi-top">Placement Outcome</div>
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <span className="kpi-value">{Math.round((placement.probability_placed || 0) * 100)}%</span>
                    <Badge tone={placement.predicted_status === "Placed" ? "green" : "red"}>
                      {placement.predicted_status}
                    </Badge>
                  </div>
                  <div className="kpi-foot">
                    Placed Prob: {(placement.probability_placed * 100).toFixed(1)}% &bull; Not Placed:{" "}
                    {(placement.probability_not_placed * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="kpi-card tone-green">
                  <div className="kpi-top">Estimated Salary Package</div>
                  <div className="kpi-value">{salary.estimated_salary_lpa} LPA</div>
                  <div className="kpi-foot">
                    RMSE Range: {salary.range_low_lpa} – {salary.range_high_lpa} LPA
                  </div>
                </div>
              </div>

              <div className="alert alert-warning" style={{ marginBottom: 0 }}>
                <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                <span style={{ fontSize: 12 }}>{result.disclaimer}</span>
              </div>
            </Card>
          )}

          {gap && (
            <Card
              title={`Role Benchmark Skill Gap: ${gap.target_role}`}
              subtitle={`Benchmark computed across ${gap.placed_peer_count} placed peers in the active dataset`}
              action={<Badge tone={gap.readiness_score >= 70 ? "green" : "amber"}>Readiness: {gap.readiness_score}/100</Badge>}
            >
              <div style={{ marginBottom: 12 }}>
                <div className="field-label" style={{ marginBottom: 6 }}>Matched Core Skills ({gap.matched_skills.length})</div>
                <div className="pill-list">
                  {gap.matched_skills.length > 0 ? (
                    gap.matched_skills.map((s) => (
                      <Badge key={s} tone="green"><CheckCircle2 size={12} /> {s}</Badge>
                    ))
                  ) : (
                    <span style={{ fontSize: 12, color: "var(--text-muted)" }}>No core role skills matched yet.</span>
                  )}
                </div>
              </div>

              <div style={{ marginBottom: 12 }}>
                <div className="field-label" style={{ marginBottom: 6 }}>Missing Core Skills ({gap.missing_skills.length})</div>
                <div className="pill-list">
                  {gap.missing_skills.length > 0 ? (
                    gap.missing_skills.map((s) => (
                      <Badge key={s} tone="red"><XCircle size={12} /> {s}</Badge>
                    ))
                  ) : (
                    <Badge tone="green">All core benchmark skills present</Badge>
                  )}
                </div>
              </div>

              {gap.peer_benchmarks && (
                <DataTable
                  columns={[
                    { key: "metric", label: "Benchmark Metric" },
                    { key: "candidate", label: "Candidate" },
                    { key: "peer_mean", label: "Placed Peer Mean" },
                    { key: "delta", label: "Gap / Delta" },
                  ]}
                  rows={[
                    {
                      metric: "CGPA",
                      candidate: gap.peer_benchmarks.cgpa.candidate,
                      peer_mean: gap.peer_benchmarks.cgpa.placed_mean,
                      delta: gap.peer_benchmarks.cgpa.delta,
                    },
                    {
                      metric: "Coding Score",
                      candidate: gap.peer_benchmarks.coding_score.candidate,
                      peer_mean: gap.peer_benchmarks.coding_score.placed_mean,
                      delta: gap.peer_benchmarks.coding_score.delta,
                    },
                    {
                      metric: "Communication",
                      candidate: gap.peer_benchmarks.communication_score.candidate,
                      peer_mean: gap.peer_benchmarks.communication_score.placed_mean,
                      delta: gap.peer_benchmarks.communication_score.delta,
                    },
                    {
                      metric: "Aptitude",
                      candidate: gap.peer_benchmarks.aptitude_score.candidate,
                      peer_mean: gap.peer_benchmarks.aptitude_score.placed_mean,
                      delta: gap.peer_benchmarks.aptitude_score.delta,
                    },
                  ]}
                />
              )}

              {gap.recommendations?.length > 0 && (
                <div style={{ marginTop: 12 }}>
                  <div className="field-label" style={{ marginBottom: 4 }}>Actionable Recommendations</div>
                  <ul style={{ margin: "4px 0 0 18px", fontSize: 13 }}>
                    {gap.recommendations.map((rec, i) => (
                      <li key={i}>{rec}</li>
                    ))}
                  </ul>
                </div>
              )}
            </Card>
          )}
        </div>
      </div>

      {mlMeta && (
        <Card
          title={
            <>
              <Cpu size={17} color="var(--accent-primary)" />
              <span>Saved Model Evaluation Reference (Test Set Metrics)</span>
            </>
          }
          subtitle={`Selected Best Classifier: ${mlMeta.best_classifier} | Best Regressor: ${mlMeta.best_regressor}`}
        >
          <div className="grid-2" style={{ marginBottom: 0 }}>
            <DataTable
              columns={[
                { key: "model_name", label: "Classifier" },
                { key: "test_accuracy", label: "Accuracy" },
                { key: "test_precision", label: "Precision" },
                { key: "test_recall", label: "Recall" },
                { key: "test_f1", label: "F1" },
                { key: "test_roc_auc", label: "ROC-AUC" },
              ]}
              rows={mlMeta.classifier_metrics}
            />
            <DataTable
              columns={[
                { key: "model_name", label: "Salary Regressor" },
                { key: "test_r2", label: "R²" },
                { key: "test_mae", label: "MAE (LPA)" },
                { key: "test_rmse", label: "RMSE (LPA)" },
              ]}
              rows={mlMeta.salary_metrics}
            />
          </div>
        </Card>
      )}
    </div>
  );
}
