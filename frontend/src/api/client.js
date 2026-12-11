import axios from "axios";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export const api = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
});

export function extractApiError(err) {
  if (err?.response?.data?.detail) {
    return typeof err.response.data.detail === "string"
      ? err.response.data.detail
      : JSON.stringify(err.response.data.detail);
  }
  return err?.message || "Unexpected API error.";
}

export function getReportDownloadUrl(fmt, params = {}) {
  const sp = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") {
      sp.set(k, String(v));
    }
  });
  const qs = sp.toString();
  return `${API_BASE}/api/reports/export/${fmt}${qs ? `?${qs}` : ""}`;
}

export function getQualityDownloadUrl() {
  return `${API_BASE}/api/datasets/quality/download`;
}
