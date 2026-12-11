import React, { useEffect, useState } from "react";
import { Clock, Play, ShieldAlert, TerminalSquare } from "lucide-react";
import { api, extractApiError } from "../api/client";
import { Badge, Button, Card, DataTable } from "../components/ui/Common";

export function SqlLabPage() {
  const [presets, setPresets] = useState([]);
  const [sql, setSql] = useState(
    "SELECT branch, college_tier, COUNT(*) AS total_students, ROUND(AVG(salary_lpa), 2) AS avg_salary_lpa FROM student_records GROUP BY branch, college_tier ORDER BY branch, college_tier"
  );
  const [result, setResult] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [running, setRunning] = useState(false);

  useEffect(() => {
    api
      .get("/api/sql/presets")
      .then((res) => {
        const list = res.data.presets || [];
        setPresets(list);
        if (list.length > 0) {
          setSql(list[0].sql);
          executeSql(list[0].sql);
        }
      })
      .catch(() => {});
  }, []);

  const executeSql = async (queryText = sql) => {
    setRunning(true);
    setErrorMsg("");
    try {
      const res = await api.post("/api/sql/execute", { sql: queryText });
      setResult(res.data);
    } catch (err) {
      setErrorMsg(extractApiError(err));
      setResult(null);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">Read-Only SQL Lab (DBMS)</h2>
          <p className="page-desc">
            Execute analytical SQL queries directly against SQLite. All DML, DDL, and PRAGMA statements are rejected at the validator layer.
          </p>
        </div>
        <Badge tone="green">Read-Only Mode Enforced</Badge>
      </div>

      <Card
        title={
          <>
            <TerminalSquare size={17} color="var(--accent-primary)" />
            <span>SQLite Query Workbench</span>
          </>
        }
        subtitle="Preset analytical queries & custom SELECT / WITH execution"
        style={{ marginBottom: 18 }}
      >
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 12 }}>
          <span style={{ fontSize: 12, color: "var(--text-muted)", alignSelf: "center" }}>Presets:</span>
          {presets.map((p) => (
            <button
              key={p.id}
              type="button"
              className="chip-btn"
              onClick={() => {
                setSql(p.sql);
                executeSql(p.sql);
              }}
            >
              {p.label}
            </button>
          ))}
        </div>

        <textarea
          className="textarea-input textarea-mono"
          rows={5}
          style={{ width: "100%", marginBottom: 12 }}
          value={sql}
          onChange={(e) => setSql(e.target.value)}
        />

        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
          <Button onClick={() => executeSql(sql)} disabled={running}>
            <Play size={14} />
            <span>{running ? "Executing..." : "Run Read-Only Query"}</span>
          </Button>
          <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Blocked keywords: INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, ATTACH, DETACH, PRAGMA
          </span>
        </div>
      </Card>

      {errorMsg && (
        <div className="alert alert-danger">
          <ShieldAlert size={18} />
          <span>{errorMsg}</span>
        </div>
      )}

      {result && (
        <Card
          title="Query Results"
          subtitle={result.truncated_to_500 ? "Displaying first 500 rows" : "Complete result set"}
          action={
            <div style={{ display: "flex", gap: 8 }}>
              <Badge tone="indigo">{result.row_count} rows</Badge>
              <Badge tone="green"><Clock size={12} /> {result.execution_time_ms} ms</Badge>
            </div>
          }
        >
          <DataTable
            columns={result.columns.map((c) => ({ key: c, label: c }))}
            rows={result.rows}
            maxRows={500}
          />
        </Card>
      )}
    </div>
  );
}
