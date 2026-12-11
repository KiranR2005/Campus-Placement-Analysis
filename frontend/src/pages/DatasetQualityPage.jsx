import React, { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  Database,
  Download,
  FileUp,
  History,
  RotateCcw,
  ShieldCheck,
  TriangleAlert,
} from "lucide-react";
import { api, extractApiError, getQualityDownloadUrl } from "../api/client";
import { Badge, Button, Card, DataTable, ErrorState, LoadingState } from "../components/ui/Common";
import { useToast } from "../components/ui/ToastProvider";

export function DatasetQualityPage() {
  const { addToast } = useToast();
  const [history, setHistory] = useState({ versions: [], import_history: [] });
  const [quality, setQuality] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Upload & mapping state
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadSession, setUploadSession] = useState(null);
  const [mapping, setMapping] = useState({});
  const [previewResult, setPreviewResult] = useState(null);
  const [versionLabel, setVersionLabel] = useState("");
  const [isSynthetic, setIsSynthetic] = useState(true);
  const [notes, setNotes] = useState("");
  const [busyAction, setBusyAction] = useState("");

  const loadData = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [hRes, qRes] = await Promise.all([
        api.get("/api/datasets/history"),
        api.get("/api/datasets/quality"),
      ]);
      setHistory(hRes.data);
      setQuality(qRes.data);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleUpload = async () => {
    if (!selectedFile) {
      addToast("Please choose a .csv file first.", "error");
      return;
    }
    setBusyAction("upload");
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const res = await api.post("/api/datasets/upload", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setUploadSession(res.data);
      setMapping(res.data.auto_mapping || {});
      setPreviewResult(null);
      setVersionLabel(`v_upload_${Date.now().toString().slice(-5)}`);
      addToast(`Uploaded ${res.data.filename} (${res.data.row_count} rows).`, "success");
    } catch (err) {
      addToast(`Upload failed: ${extractApiError(err)}`, "error");
    } finally {
      setBusyAction("");
    }
  };

  const handlePreviewMapping = async () => {
    if (!uploadSession) return;
    setBusyAction("preview");
    try {
      const res = await api.post("/api/datasets/preview", {
        upload_id: uploadSession.upload_id,
        mapping,
      });
      setPreviewResult(res.data);
      addToast(`Mapping validated. Preview quality score: ${res.data.quality_score}/100`, "success");
    } catch (err) {
      addToast(`Mapping preview failed: ${extractApiError(err)}`, "error");
    } finally {
      setBusyAction("");
    }
  };

  const handleImportVersion = async () => {
    if (!uploadSession || !versionLabel.trim()) {
      addToast("Provide a version label before importing.", "error");
      return;
    }
    setBusyAction("import");
    try {
      const res = await api.post("/api/datasets/import", {
        upload_id: uploadSession.upload_id,
        mapping,
        version_label: versionLabel.trim(),
        is_synthetic: isSynthetic,
        notes,
      });
      addToast(
        `Imported version ${versionLabel} (${res.data.import_result?.row_count} rows, score ${res.data.quality_score}/100).`,
        "success"
      );
      setUploadSession(null);
      setPreviewResult(null);
      await loadData();
    } catch (err) {
      addToast(`Import failed: ${extractApiError(err)}`, "error");
    } finally {
      setBusyAction("");
    }
  };

  const handleRollback = async (versionId) => {
    setBusyAction(`rollback_${versionId}`);
    try {
      await api.post("/api/datasets/rollback", { version_id: versionId });
      addToast(`Rolled back active dataset to version #${versionId}.`, "success");
      await loadData();
    } catch (err) {
      addToast(`Rollback failed: ${extractApiError(err)}`, "error");
    } finally {
      setBusyAction("");
    }
  };

  if (loading && !quality) {
    return <LoadingState message="Auditing SQLite dataset versions and rule-based quality checks..." />;
  }
  if (error) {
    return <ErrorState message={error} onRetry={loadData} />;
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">Dataset Management &amp; Rule-Based Data Quality</h2>
          <p className="page-desc">
            Upload new CSV cohorts, map attributes, validate schema constraints, manage SQLite versions, and review IQR outliers without silent deletion.
          </p>
        </div>
        <a href={getQualityDownloadUrl()} className="btn btn-secondary btn-sm" download>
          <Download size={14} /> Download Quality Report JSON
        </a>
      </div>

      <div className="grid-asymmetric">
        {/* LEFT PANEL: CSV Upload, Mapping & Import History */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <Card
            title={
              <>
                <FileUp size={17} color="var(--accent-primary)" />
                <span>CSV Upload &amp; Column Mapping</span>
              </>
            }
            subtitle="Auto-detect or manually map CSV columns to the 21-attribute CampusPlacementAI schema"
          >
            <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap", marginBottom: 14 }}>
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                style={{ fontSize: 13 }}
              />
              <Button onClick={handleUpload} disabled={!selectedFile || busyAction === "upload"}>
                {busyAction === "upload" ? "Parsing..." : "Upload CSV"}
              </Button>
            </div>

            {uploadSession && (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div className="alert alert-info" style={{ marginBottom: 0 }}>
                  <span>
                    Loaded <strong>{uploadSession.filename}</strong> ({uploadSession.row_count} rows &times;{" "}
                    {uploadSession.column_count} cols). Map target fields below:
                  </span>
                </div>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(auto-fill, minmax(195px, 1fr))",
                    gap: 8,
                    maxHeight: 260,
                    overflowY: "auto",
                    padding: 4,
                  }}
                >
                  {uploadSession.required_fields.map((field) => (
                    <div key={field} className="field-group">
                      <label className="field-label">{field}</label>
                      <select
                        className="select-input"
                        value={mapping[field] || ""}
                        onChange={(e) =>
                          setMapping((prev) => ({
                            ...prev,
                            [field]: e.target.value || null,
                          }))
                        }
                      >
                        <option value="">-- Unmapped --</option>
                        {uploadSession.columns.map((c) => (
                          <option key={c} value={c}>{c}</option>
                        ))}
                      </select>
                    </div>
                  ))}
                </div>

                <div style={{ display: "flex", gap: 10, alignItems: "flex-end", flexWrap: "wrap" }}>
                  <div className="field-group" style={{ flex: 1, minWidth: 160 }}>
                    <label className="field-label">Version Label</label>
                    <input
                      type="text"
                      className="text-input"
                      value={versionLabel}
                      onChange={(e) => setVersionLabel(e.target.value)}
                      placeholder="e.g. v2_spring_2026"
                    />
                  </div>
                  <div className="field-group" style={{ flex: 1, minWidth: 160 }}>
                    <label className="field-label">Notes</label>
                    <input
                      type="text"
                      className="text-input"
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      placeholder="Optional dataset source notes"
                    />
                  </div>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
                    <input
                      type="checkbox"
                      checked={isSynthetic}
                      onChange={(e) => setIsSynthetic(e.target.checked)}
                    />
                    Mark Synthetic
                  </label>
                </div>

                <div style={{ display: "flex", gap: 8 }}>
                  <Button
                    variant="secondary"
                    onClick={handlePreviewMapping}
                    disabled={busyAction === "preview"}
                  >
                    {busyAction === "preview" ? "Validating..." : "Validate Mapping & Preview"}
                  </Button>
                  <Button onClick={handleImportVersion} disabled={busyAction === "import"}>
                    {busyAction === "import" ? "Importing..." : "Import Version to SQLite"}
                  </Button>
                </div>

                {previewResult && (
                  <div>
                    <div
                      className={`alert ${
                        previewResult.critical_errors.length > 0 ? "alert-danger" : "alert-success"
                      }`}
                    >
                      <div>
                        <strong>Preview Score: {previewResult.quality_score}/100 ({previewResult.grade})</strong>
                        {previewResult.critical_errors.length > 0 && (
                          <ul style={{ margin: "4px 0 0 18px" }}>
                            {previewResult.critical_errors.map((errMsg, i) => (
                              <li key={i}>{errMsg}</li>
                            ))}
                          </ul>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </Card>

          <Card
            title={
              <>
                <History size={17} color="var(--accent-blue)" />
                <span>Import History &amp; Version Rollback</span>
              </>
            }
            subtitle="Switch active cohort version safely inside SQLite"
          >
            <DataTable
              columns={[
                { key: "version_label", label: "Version" },
                { key: "source_name", label: "Source" },
                { key: "row_count", label: "Rows" },
                { key: "created_at", label: "Created (UTC)" },
                {
                  key: "is_active",
                  label: "Status",
                  render: (val) =>
                    val ? <Badge tone="green">Active</Badge> : <Badge tone="indigo">Archived</Badge>,
                },
                {
                  key: "version_id",
                  label: "Action",
                  render: (vid, row) =>
                    row.is_active ? (
                      <span style={{ fontSize: 12, color: "var(--text-muted)" }}>Current</span>
                    ) : (
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={busyAction === `rollback_${vid}`}
                        onClick={() => handleRollback(vid)}
                      >
                        <RotateCcw size={12} /> Activate
                      </Button>
                    ),
                },
              ]}
              rows={history.versions}
            />
          </Card>
        </div>

        {/* RIGHT PANEL: Rule-Based Quality Score & IQR Outlier Review */}
        {quality && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <Card
              title={
                <>
                  <ShieldCheck size={17} color="var(--accent-green)" />
                  <span>Rule-Based Data Quality Score</span>
                </>
              }
              subtitle="Audited on active SQLite dataset"
              action={<Badge tone={quality.quality_score >= 90 ? "green" : "amber"}>{quality.grade}</Badge>}
            >
              <div style={{ display: "flex", alignItems: "baseline", gap: 12, marginBottom: 14 }}>
                <span style={{ fontSize: 38, fontWeight: 800, color: "var(--accent-primary)" }}>
                  {quality.quality_score}
                </span>
                <span style={{ fontSize: 16, color: "var(--text-muted)" }}>/ 100</span>
              </div>

              <div className="grid-2" style={{ gap: 10, marginBottom: 12 }}>
                <div className="alert alert-info" style={{ marginBottom: 0 }}>
                  <Database size={16} />
                  <span>Rows: <strong>{quality.row_count.toLocaleString()}</strong> &times; {quality.column_count} cols</span>
                </div>
                <div className="alert alert-success" style={{ marginBottom: 0 }}>
                  <CheckCircle2 size={16} />
                  <span>Duplicates: <strong>{quality.duplicate_rows}</strong> | Bad IDs: <strong>{quality.duplicate_ids}</strong></span>
                </div>
              </div>

              <DataTable
                columns={[
                  { key: "metric", label: "Validation Check" },
                  { key: "value", label: "Observed Count" },
                ]}
                rows={[
                  { metric: "Unexpected Non-Salary Nulls", value: quality.unexpected_nulls },
                  { metric: "Numerical Range Violations", value: quality.range_violations },
                  { metric: "Categorical Domain Violations", value: quality.categorical_violations },
                  { metric: "Missing Skills Strings", value: quality.missing_skills },
                  { metric: "Total IQR Outliers (Retained)", value: quality.total_iqr_outliers },
                ]}
              />

              {quality.warnings?.length > 0 && (
                <div className="alert alert-warning" style={{ marginTop: 12, marginBottom: 0 }}>
                  <TriangleAlert size={16} />
                  <div>
                    <strong>Quality Notes:</strong>
                    <ul style={{ margin: "4px 0 0 16px" }}>
                      {quality.warnings.map((w, i) => (
                        <li key={i}>{w}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}
            </Card>

            <Card
              title="IQR Outlier Review (Retained Without Deletion)"
              subtitle="All detected statistical outliers remain preserved in SQLite for domain transparency"
            >
              <DataTable
                columns={[
                  { key: "column", label: "Column" },
                  { key: "q1", label: "Q1" },
                  { key: "q3", label: "Q3" },
                  { key: "lower_bound", label: "Lower" },
                  { key: "upper_bound", label: "Upper" },
                  { key: "outlier_count", label: "Outliers" },
                  { key: "outlier_pct", label: "%" },
                ]}
                rows={quality.iqr_outliers}
              />
            </Card>
          </div>
        )}
      </div>
    </div>
  );
}
