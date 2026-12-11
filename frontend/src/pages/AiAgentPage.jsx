import React, { useEffect, useState } from "react";
import { Bot, Check, Play, Send, ShieldAlert, Sparkles, Terminal } from "lucide-react";
import { api, extractApiError } from "../api/client";
import { Badge, Button, Card, Modal } from "../components/ui/Common";
import { useToast } from "../components/ui/ToastProvider";

export function AiAgentPage() {
  const { addToast } = useToast();

  // AI Assistant state
  const [question, setQuestion] = useState("Which branch has the highest placement rate and average salary?");
  const [sessionToken, setSessionToken] = useState("");
  const [chatHistory, setChatHistory] = useState([]);
  const [chatBusy, setChatBusy] = useState(false);

  // Agentic Workspace state
  const [tools, setTools] = useState([]);
  const [agentTask, setAgentTask] = useState("Inspect dataset quality and evaluate ML model accuracy");
  const [plannedSteps, setPlannedSteps] = useState([]);
  const [selectedTool, setSelectedTool] = useState("data_quality_check");
  const [paramsJson, setParamsJson] = useState("{}");
  const [execResult, setExecResult] = useState(null);
  const [approvalModal, setApprovalModal] = useState(null);
  const [agentBusy, setAgentBusy] = useState(false);

  useEffect(() => {
    api
      .get("/api/agent/tools")
      .then((res) => setTools(res.data.tools || []))
      .catch(() => {});
  }, []);

  const handleAskAssistant = async (e) => {
    e.preventDefault();
    if (!question.trim()) return;
    setChatBusy(true);
    try {
      const res = await api.post("/api/ai/chat", {
        message: question,
        session_token: sessionToken || null,
      });
      setChatHistory((prev) => [
        {
          id: Date.now(),
          prompt: question,
          ...res.data,
        },
        ...prev,
      ]);
    } catch (err) {
      addToast(`AI Assistant error: ${extractApiError(err)}`, "error");
    } finally {
      setChatBusy(false);
    }
  };

  const handlePlanWorkflow = async () => {
    setAgentBusy(true);
    try {
      const res = await api.post("/api/agent/plan", { task: agentTask });
      setPlannedSteps(res.data.steps || []);
      addToast(`Planned ${res.data.steps.length} tool steps.`, "success");
    } catch (err) {
      addToast(`Plan error: ${extractApiError(err)}`, "error");
    } finally {
      setAgentBusy(false);
    }
  };

  const invokeTool = async (toolName, paramsObj, approved = false) => {
    setAgentBusy(true);
    try {
      const endpoint = approved ? "/api/agent/approve" : "/api/agent/execute";
      const res = await api.post(endpoint, {
        tool_name: toolName,
        params: paramsObj,
        approved,
      });
      if (res.data.status === "PENDING_APPROVAL") {
        setApprovalModal({ toolName, paramsObj, message: res.data.message });
      }
      setExecResult(res.data);
      if (res.data.status === "SUCCESS") {
        addToast(`Agent tool '${toolName}' completed in ${res.data.duration_ms} ms.`, "success");
      }
    } catch (err) {
      addToast(`Tool execution failed: ${extractApiError(err)}`, "error");
    } finally {
      setAgentBusy(false);
    }
  };

  const handleManualExecute = () => {
    let parsed = {};
    try {
      parsed = JSON.parse(paramsJson || "{}");
    } catch {
      addToast("Parameters must be valid JSON.", "error");
      return;
    }
    invokeTool(selectedTool, parsed, false);
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">AI Assistant &amp; Controlled Agentic Workspace</h2>
          <p className="page-desc">
            Grounded conversational analytics assistant + allowlisted agent workflow planner with mandatory approval gating for sensitive operations.
          </p>
        </div>
        <Badge tone="indigo">Audit-Logged Execution</Badge>
      </div>

      <div className="grid-2">
        {/* LEFT: AI Assistant */}
        <Card
          title={
            <>
              <Sparkles size={17} color="var(--accent-primary)" />
              <span>AI Placement Assistant (Hugging Face + Grounded Fallback)</span>
            </>
          }
          subtitle="Automatically grounds answers in verified SQLite metrics; falls back cleanly when API key is unset"
        >
          <form onSubmit={handleAskAssistant} style={{ display: "flex", flexDirection: "column", gap: 10, marginBottom: 14 }}>
            <div className="field-group">
              <label className="field-label">Optional Hugging Face Token (session-only, never persisted)</label>
              <input
                type="password"
                className="text-input"
                value={sessionToken}
                onChange={(e) => setSessionToken(e.target.value)}
                placeholder="hf_... (leave blank to use verified local grounded mode)"
              />
            </div>
            <div className="field-group">
              <label className="field-label">Ask about Placement Data</label>
              <textarea
                rows={3}
                className="textarea-input"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
            </div>
            <Button type="submit" disabled={chatBusy}>
              <Send size={14} />
              <span>{chatBusy ? "Querying Assistant..." : "Ask AI Assistant"}</span>
            </Button>
          </form>

          {chatHistory.length === 0 && (
            <div className="alert alert-info" style={{ marginBottom: 0 }}>
              <span>Submit a question above to inspect either live Hugging Face responses or the verified SQLite local fallback.</span>
            </div>
          )}

          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {chatHistory.map((item) => (
              <div
                key={item.id}
                style={{
                  border: "1px solid var(--border-color)",
                  borderRadius: "var(--radius-md)",
                  padding: 12,
                  background: "var(--bg-surface-subtle)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6, gap: 8, flexWrap: "wrap" }}>
                  <strong style={{ fontSize: 13 }}>{item.prompt}</strong>
                  <Badge tone={item.mode === "huggingface_live" ? "green" : "amber"}>
                    Mode: {item.mode}
                  </Badge>
                </div>
                <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit", fontSize: 13, margin: 0, color: "var(--text-secondary)" }}>
                  {item.answer}
                </pre>
              </div>
            ))}
          </div>
        </Card>

        {/* RIGHT: Controlled Agentic Workspace */}
        <Card
          title={
            <>
              <Bot size={17} color="var(--accent-green)" />
              <span>Controlled Agentic AI Workspace</span>
            </>
          }
          subtitle="All sensitive actions (backup, rollback, delete, retrain) halt for explicit confirmation"
        >
          <div style={{ display: "flex", gap: 8, marginBottom: 12, alignItems: "flex-end" }}>
            <div className="field-group" style={{ flex: 1 }}>
              <label className="field-label">Task Objective for Planner</label>
              <input
                type="text"
                className="text-input"
                value={agentTask}
                onChange={(e) => setAgentTask(e.target.value)}
              />
            </div>
            <Button onClick={handlePlanWorkflow} disabled={agentBusy}>
              Plan Steps
            </Button>
          </div>

          {plannedSteps.length > 0 && (
            <div style={{ marginBottom: 14 }}>
              <div className="field-label" style={{ marginBottom: 6 }}>Planned Steps</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {plannedSteps.map((st) => (
                  <div
                    key={st.step}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      padding: "8px 10px",
                      border: "1px solid var(--border-color)",
                      borderRadius: "var(--radius-sm)",
                    }}
                  >
                    <div>
                      <strong>Step {st.step}: {st.tool}</strong>
                      <div style={{ fontSize: 12, color: "var(--text-muted)" }}>{st.description}</div>
                    </div>
                    <Button
                      size="sm"
                      variant={st.requires_approval ? "secondary" : "primary"}
                      onClick={() => invokeTool(st.tool, st.params, false)}
                      disabled={agentBusy}
                    >
                      <Play size={12} /> Run
                    </Button>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div style={{ borderTop: "1px solid var(--border-color)", paddingTop: 12 }}>
            <div className="field-label" style={{ marginBottom: 8 }}>Direct Tool Execution (Allowlisted Registry)</div>
            <div className="grid-2" style={{ gap: 10, marginBottom: 10 }}>
              <div className="field-group">
                <label className="field-label">Tool</label>
                <select className="select-input" value={selectedTool} onChange={(e) => setSelectedTool(e.target.value)}>
                  {tools.map((t) => (
                    <option key={t.name} value={t.name}>
                      {t.name} {t.requires_approval ? "(Approval Required)" : ""}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field-group">
                <label className="field-label">Parameters (JSON)</label>
                <input
                  type="text"
                  className="text-input textarea-mono"
                  value={paramsJson}
                  onChange={(e) => setParamsJson(e.target.value)}
                />
              </div>
            </div>
            <Button onClick={handleManualExecute} disabled={agentBusy}>
              <Terminal size={14} /> Execute Tool
            </Button>
          </div>

          {execResult && (
            <div style={{ marginTop: 14 }}>
              <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 6 }}>
                <strong>Execution Status:</strong>
                <Badge
                  tone={
                    execResult.status === "SUCCESS"
                      ? "green"
                      : execResult.status === "PENDING_APPROVAL"
                      ? "amber"
                      : "red"
                  }
                >
                  {execResult.status}
                </Badge>
              </div>
              <pre
                className="textarea-input textarea-mono"
                style={{ maxHeight: 220, overflow: "auto", margin: 0, whiteSpace: "pre-wrap" }}
              >
                {JSON.stringify(execResult, null, 2)}
              </pre>
            </div>
          )}
        </Card>
      </div>

      {/* Explicit Approval Modal */}
      <Modal
        open={Boolean(approvalModal)}
        title="Approval Required for Sensitive Tool"
        onClose={() => setApprovalModal(null)}
        footer={
          <>
            <Button variant="secondary" onClick={() => setApprovalModal(null)}>
              Cancel
            </Button>
            <Button
              variant="danger"
              onClick={() => {
                const { toolName, paramsObj } = approvalModal;
                setApprovalModal(null);
                invokeTool(toolName, paramsObj, true);
              }}
            >
              <Check size={14} /> Approve &amp; Execute
            </Button>
          </>
        }
      >
        <div className="alert alert-warning" style={{ marginBottom: 0 }}>
          <ShieldAlert size={18} />
          <div>
            <strong>{approvalModal?.toolName}</strong>
            <p style={{ margin: "4px 0 0" }}>{approvalModal?.message}</p>
          </div>
        </div>
      </Modal>
    </div>
  );
}
