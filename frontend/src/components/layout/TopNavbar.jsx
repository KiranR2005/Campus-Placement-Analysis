import React, { useState } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Bot,
  BrainCircuit,
  Database,
  FileSpreadsheet,
  GraduationCap,
  LayoutDashboard,
  Moon,
  RefreshCw,
  Search,
  Sun,
  TerminalSquare,
} from "lucide-react";
import { api, extractApiError } from "../../api/client";
import { useTheme } from "../../context/ThemeContext";
import { useToast } from "../ui/ToastProvider";

const NAV_ITEMS = [
  { to: "/", label: "AI Analytics (All)", icon: LayoutDashboard, end: true },
  { to: "/analytics", label: "Analytics", icon: BarChart3 },
  { to: "/datasets", label: "Dataset & Quality", icon: Database },
  { to: "/ml-skill-gap", label: "ML & Skill Gap", icon: BrainCircuit },
  { to: "/search", label: "DSA Search", icon: Search },
  { to: "/sql-lab", label: "SQL Lab", icon: TerminalSquare },
  { to: "/ai-agent", label: "AI & Agent", icon: Bot },
  { to: "/reports", label: "Reports & Logs", icon: FileSpreadsheet },
];

export function TopNavbar() {
  const { theme, toggleTheme } = useTheme();
  const { addToast } = useToast();
  const [rebuilding, setRebuilding] = useState(false);

  const handleRebuildIndex = async () => {
    setRebuilding(true);
    try {
      const res = await api.post("/api/search/rebuild");
      const d = res.data;
      addToast(
        `Rebuilt indexes: ${d.student_profiles_indexed} students, ${d.wikipedia_articles_indexed} wiki docs`,
        "success"
      );
    } catch (err) {
      addToast(`Rebuild failed: ${extractApiError(err)}`, "error");
    } finally {
      setRebuilding(false);
    }
  };

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand-group">
          <div className="brand-icon">
            <GraduationCap size={20} />
          </div>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <h1 className="brand-title">
                Campus Placement Data Analytics &amp; Mini Search Engine
              </h1>
              <span className="version-pill">v2.0</span>
            </div>
            <p className="brand-sub">
              SQLite Analytics &bull; Scikit-Learn ML &bull; Custom Hash-Map TF-IDF Search &bull; Agentic AI
            </p>
          </div>
        </div>

        <div className="topbar-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={toggleTheme}
            title={`Switch to ${theme === "light" ? "Dark" : "Light"} Theme`}
          >
            {theme === "light" ? <Moon size={15} /> : <Sun size={15} />}
            <span>{theme === "light" ? "Dark" : "Light"}</span>
          </button>

          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={handleRebuildIndex}
            disabled={rebuilding}
          >
            <RefreshCw size={14} />
            <span>{rebuilding ? "Rebuilding..." : "Rebuild Index"}</span>
          </button>
        </div>
      </div>

      <nav className="nav-strip" aria-label="Main navigation">
        <div className="nav-strip-inner">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) => `nav-pill ${isActive ? "active" : ""}`}
            >
              <Icon size={15} />
              <span>{label}</span>
            </NavLink>
          ))}
          <span style={{ marginLeft: "auto", display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12, color: "var(--text-muted)" }}>
            <Activity size={13} color="var(--accent-green)" />
            <span>FastAPI + SQLite</span>
          </span>
        </div>
      </nav>
    </header>
  );
}
