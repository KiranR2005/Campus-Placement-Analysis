import React, { useCallback, useEffect, useState } from "react";
import { Activity, Download, FileSpreadsheet, RefreshCw, ShieldCheck } from "lucide-react";
import { api, extractApiError, getReportDownloadUrl } from "../api/client";
import { Badge, Button, Card, DataTable, ErrorState, KpiCard, LoadingState } from "../components/ui/Common";

export function ReportsMonitoringPage() {
  const [reportsInfo, setReportsInfo] = useState(null);
  const [monitoring, setMonitoring] = useState(null);
  const [category, setCategory] = useState("All");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [repRes, monRes] = await Promise.all([
        api.get("/api/reports"),
        api.get("/api/monitoring"),
      ]);
      setReportsInfo(repRes.data);
      setMonitoring(monRes.data);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleFilterLogs = async (nextCategory) => {
    setCategory(nextCategory);
    try {
      const res = await api.get("/api/logs", { params: { category: nextCategory, limit: 150 } });
      setMonitoring((prev) => ({ ...prev, recent_logs: res.data.logs }));
    } catch {
      // keep existing state if refresh fails
    }
  };

  if (loading && !monitoring) {
    return <LoadingState message="Loading report templates, system health, and audit logs..." />;
  }
  if (error) {
    return <ErrorState message={error} onRetry={loadAll} />;
  }

  const health = monitoring?.health || {};
  const reportTypes = reportsInfo?.report_types || [];

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">Report Exports, Monitoring &amp; System Audit Logs</h2>
          <p className="page-desc">
            Download genuine CSV, formatted multi-sheet Excel (.xlsx), and PDF reports, and inspect secret-redacted system audit events.
          </p>
        </div>
        <Button variant="secondary" size="sm" onClick={loadAll}>
          <RefreshCw size={14} /> Refresh Logs &amp; Health
        </Button>
      </div>

      {/* Health KPI Strip */}
      <div className="kpi-grid-4">
        <KpiCard
          title="Application Health"
          value={health.application_healthy ? "Healthy" : "Degraded"}
          subtitle={`Python ${health.python_version || "3.x"}`}
          icon={Activity}
          tone={health.application_healthy ? "green" : "amber"}
        />
        <KpiCard
          title="SQLite Records"
          value={(health.sqlite?.student_count ?? 0).toLocaleString()}
          subtitle="Primary persisted database"
          icon={ShieldCheck}
          tone="indigo"
        />
        <KpiCard
          title="Saved ML Pipelines"
          value={`${health.models_available_count ?? 0} / ${health.models_total_expected ?? 9}`}
          subtitle="Classification + Regression"
          tone="violet"
        />
        <KpiCard
          title="Wikipedia & MySQL"
          value={health.wiki_search_index_ready ? "Index Ready" : "Missing"}
          subtitle={`Optional MySQL: ${health.mysql?.available ? "Connected" : "Offline (Optional)"}`}
          tone="blue"
        />
      </div>

      {/* Report Export Deck */}
      <Card
        title={
          <>
            <FileSpreadsheet size={17} color="var(--accent-primary)" />
            <span>Downloadable Report Center</span>
          </>
        }
        subtitle="Generated live from active SQLite data and ML evaluation metadata"
        style={{ marginBottom: 18 }}
      >
        <DataTable
          columns={[
            { key: "name", label: "Report Template" },
            { key: "id", label: "Identifier" },
            {
              key: "actions",
              label: "Export Formats",
              render: (_, row) => (
                <div style={{ display: "flex", gap: 8 }}>
                  <a href={getReportDownloadUrl("csv", { report_type: row.id })} className="btn btn-secondary btn-sm" download>
                    <Download size={12} /> CSV
                  </a>
                  <a href={getReportDownloadUrl("excel", { report_type: row.id })} className="btn btn-secondary btn-sm" download>
                    <Download size={12} /> Excel (.xlsx)
                  </a>
                  <a href={getReportDownloadUrl("pdf", { report_type: row.id })} className="btn btn-primary btn-sm" download>
                    <Download size={12} /> PDF
                  </a>
                </div>
              ),
            },
          ]}
          rows={reportTypes}
        />
      </Card>

      {/* Audit Logs */}
      <Card
        title="Secret-Redacted System Audit Logs"
        subtitle="Tracks dataset imports, rollbacks, SQL Lab safety blocks, AI/agent runs, search rebuilds, and report exports"
        action={
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <span className="field-label">Category:</span>
            <select className="select-input" value={category} onChange={(e) => handleFilterLogs(e.target.value)}>
              {["All", "database", "ml", "search", "sql_lab", "ai", "agent", "export"].map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
        }
      >
        <DataTable
          columns={[
            { key: "event_id", label: "ID" },
            { key: "timestamp_utc", label: "Timestamp (UTC)" },
            { key: "category", label: "Category" },
            { key: "action", label: "Action" },
            {
              key: "status",
              label: "Status",
              render: (val) => (
                <Badge tone={val === "SUCCESS" ? "green" : val === "BLOCKED" || val === "ERROR" ? "red" : "amber"}>
                  {val}
                </Badge>
              ),
            },
            { key: "details_json", label: "Details (Redacted)" },
          ]}
          rows={monitoring?.recent_logs || []}
          maxRows={60}
        />
      </Card>
    </div>
  );
}
