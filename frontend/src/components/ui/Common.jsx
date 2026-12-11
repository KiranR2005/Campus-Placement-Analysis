import React from "react";
import { AlertCircle, Inbox, Loader2, X } from "lucide-react";

export function Card({ title, subtitle, action, children, className = "", style }) {
  return (
    <section className={`card ${className}`} style={style}>
      {(title || action || subtitle) && (
        <div className="card-header">
          <div>
            {title && <h3 className="card-title">{title}</h3>}
            {subtitle && <p className="card-subtitle">{subtitle}</p>}
          </div>
          {action && <div>{action}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function KpiCard({ title, value, subtitle, icon: Icon, tone = "indigo" }) {
  return (
    <div className={`kpi-card tone-${tone}`}>
      <div className="kpi-top">
        <span>{title}</span>
        {Icon && <Icon size={16} />}
      </div>
      <div className="kpi-value">{value}</div>
      {subtitle && <div className="kpi-foot">{subtitle}</div>}
    </div>
  );
}

export function Badge({ children, tone = "indigo" }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export function Button({
  children,
  variant = "primary",
  size = "md",
  onClick,
  disabled = false,
  type = "button",
  className = "",
  ...rest
}) {
  return (
    <button
      type={type}
      disabled={disabled}
      onClick={onClick}
      className={`btn btn-${variant} ${size === "sm" ? "btn-sm" : ""} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

export function DataTable({ columns, rows, emptyText = "No records found.", maxRows = 100 }) {
  if (!rows || rows.length === 0) {
    return <EmptyState title={emptyText} />;
  }
  const visible = rows.slice(0, maxRows);
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            {columns.map((col) => (
              <th key={col.key}>{col.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {visible.map((row, rIdx) => (
            <tr key={row.id ?? row.student_id ?? row.version_id ?? row.event_id ?? rIdx}>
              {columns.map((col) => (
                <td key={col.key}>
                  {col.render ? col.render(row[col.key], row) : row[col.key] ?? "—"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Modal({ open, title, onClose, children, footer }) {
  if (!open) return null;
  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal-panel">
        <div className="card-header" style={{ marginBottom: 10 }}>
          <h3 className="card-title">{title}</h3>
          <button
            type="button"
            onClick={onClose}
            className="btn btn-secondary btn-sm"
            aria-label="Close modal"
          >
            <X size={14} />
          </button>
        </div>
        <div>{children}</div>
        {footer && (
          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 18 }}>
            {footer}
          </div>
        )}
      </div>
    </div>
  );
}

export function LoadingState({ message = "Loading live backend data..." }) {
  return (
    <div className="state-box">
      <Loader2
        size={24}
        style={{
          marginBottom: 8,
          color: "var(--accent-primary)",
          animation: "spin 1s linear infinite",
        }}
      />
      <style>{`@keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }`}</style>
      <div style={{ fontWeight: 500, color: "var(--text-primary)" }}>{message}</div>
    </div>
  );
}

export function ErrorState({ message = "Failed to load data.", onRetry }) {
  return (
    <div className="alert alert-danger" style={{ justifyContent: "space-between", alignItems: "center" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <AlertCircle size={18} />
        <span>{message}</span>
      </div>
      {onRetry && (
        <Button variant="secondary" size="sm" onClick={onRetry}>
          Retry
        </Button>
      )}
    </div>
  );
}

export function EmptyState({ title = "No matching data found.", subtitle }) {
  return (
    <div className="state-box" style={{ padding: "24px 16px" }}>
      <Inbox size={22} style={{ marginBottom: 6, color: "var(--text-muted)" }} />
      <div style={{ fontWeight: 600, color: "var(--text-secondary)" }}>{title}</div>
      {subtitle && <div style={{ fontSize: 12, marginTop: 4 }}>{subtitle}</div>}
    </div>
  );
}
