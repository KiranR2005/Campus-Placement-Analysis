import React from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export const CHART_COLORS = [
  "#4f46e5",
  "#10b981",
  "#3b82f6",
  "#f59e0b",
  "#ec4899",
  "#8b5cf6",
  "#06b6d4",
];

const TOOLTIP_STYLE = {
  backgroundColor: "var(--bg-surface)",
  border: "1px solid var(--border-strong)",
  borderRadius: "8px",
  fontSize: "12px",
  color: "var(--text-primary)",
};

export function BranchPlacementChart({ data }) {
  return (
    <ResponsiveContainer width="100%" height={255}>
      <BarChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" vertical={false} />
        <XAxis dataKey="branch" tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
        <YAxis domain={[0, 100]} unit="%" tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Bar dataKey="placement_rate_pct" name="Placement Rate (%)" fill="#4f46e5" radius={[6, 6, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function TierPlacementChart({ data }) {
  return (
    <ResponsiveContainer width="100%" height={255}>
      <BarChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" vertical={false} />
        <XAxis dataKey="college_tier" tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
        <YAxis domain={[0, 100]} unit="%" tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Bar dataKey="placement_rate_pct" name="Placement Rate (%)" fill="#10b981" radius={[6, 6, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function CompanyMixDonut({ data }) {
  if (!data || data.length === 0) {
    return <div style={{ color: "var(--text-muted)", fontSize: 13 }}>No placed company data for current filter.</div>;
  }
  return (
    <ResponsiveContainer width="100%" height={255}>
      <PieChart>
        <Pie
          data={data}
          dataKey="hires"
          nameKey="company_type"
          cx="50%"
          cy="50%"
          innerRadius={56}
          outerRadius={90}
          paddingAngle={3}
        >
          {data.map((entry, idx) => (
            <Cell key={entry.company_type || idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
          ))}
        </Pie>
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
      </PieChart>
    </ResponsiveContainer>
  );
}

export function JobRolesChart({ data }) {
  return (
    <ResponsiveContainer width="100%" height={255}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 18, left: 26, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" horizontal={false} />
        <XAxis type="number" tick={{ fill: "var(--text-muted)", fontSize: 11 }} />
        <YAxis
          type="category"
          dataKey="target_role"
          width={122}
          tick={{ fill: "var(--text-muted)", fontSize: 11 }}
        />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Bar dataKey="total" name="Applicants" fill="#3b82f6" radius={[0, 5, 5, 0]} />
        <Bar dataKey="placed" name="Placed" fill="#10b981" radius={[0, 5, 5, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function AssessmentGroupedChart({ data }) {
  return (
    <ResponsiveContainer width="100%" height={255}>
      <BarChart data={data} margin={{ top: 8, right: 12, left: -10, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" vertical={false} />
        <XAxis dataKey="metric" tick={{ fill: "var(--text-muted)", fontSize: 11 }} />
        <YAxis domain={[0, 100]} tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Bar dataKey="Placed" name="Placed Mean" fill="#4f46e5" radius={[5, 5, 0, 0]} />
        <Bar dataKey="Unplaced" name="Unplaced Mean" fill="#f59e0b" radius={[5, 5, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function SalaryHistogramChart({ data }) {
  if (!data || data.length === 0) {
    return <div style={{ color: "var(--text-muted)", fontSize: 13 }}>No placed salary records for current filter.</div>;
  }
  return (
    <ResponsiveContainer width="100%" height={255}>
      <BarChart data={data} margin={{ top: 8, right: 12, left: -10, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" vertical={false} />
        <XAxis dataKey="range" tick={{ fill: "var(--text-muted)", fontSize: 11 }} />
        <YAxis tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Bar dataKey="count" name="Placed Students" fill="#ec4899" radius={[6, 6, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

export function DynamicChartRenderer({ chartResult }) {
  if (!chartResult || !chartResult.data || chartResult.data.length === 0) {
    return <div style={{ color: "var(--text-muted)", fontSize: 13 }}>Select dimensions and click Render Chart.</div>;
  }

  const { chart_type, data, y_label } = chartResult;

  if (chart_type === "Pie") {
    return (
      <ResponsiveContainer width="100%" height={260}>
        <PieChart>
          <Pie data={data} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={92} label>
            {data.map((entry, idx) => (
              <Cell key={entry.name || idx} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
            ))}
          </Pie>
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
        </PieChart>
      </ResponsiveContainer>
    );
  }

  if (chart_type === "Line") {
    return (
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data} margin={{ top: 8, right: 12, left: -8, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" />
          <XAxis dataKey="name" tick={{ fill: "var(--text-muted)", fontSize: 11 }} />
          <YAxis tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Legend />
          <Line type="monotone" dataKey="value" name={y_label} stroke="#4f46e5" strokeWidth={2.5} dot={{ r: 4 }} />
        </LineChart>
      </ResponsiveContainer>
    );
  }

  if (chart_type === "Area") {
    return (
      <ResponsiveContainer width="100%" height={260}>
        <AreaChart data={data} margin={{ top: 8, right: 12, left: -8, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" />
          <XAxis dataKey="name" tick={{ fill: "var(--text-muted)", fontSize: 11 }} />
          <YAxis tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
          <Tooltip contentStyle={TOOLTIP_STYLE} />
          <Legend />
          <Area type="monotone" dataKey="value" name={y_label} stroke="#7c3aed" fill="rgba(124,58,237,0.22)" />
        </AreaChart>
      </ResponsiveContainer>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 8, right: 12, left: -8, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" vertical={false} />
        <XAxis dataKey="name" tick={{ fill: "var(--text-muted)", fontSize: 11 }} />
        <YAxis tick={{ fill: "var(--text-muted)", fontSize: 12 }} />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Legend />
        <Bar dataKey="value" name={y_label} fill="#3b82f6" radius={[6, 6, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
