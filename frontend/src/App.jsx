import React from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { TopNavbar } from "./components/layout/TopNavbar";
import { ToastProvider } from "./components/ui/ToastProvider";
import { ThemeProvider } from "./context/ThemeContext";
import { AiAgentPage } from "./pages/AiAgentPage";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DatasetQualityPage } from "./pages/DatasetQualityPage";
import { MlSkillGapPage } from "./pages/MlSkillGapPage";
import { ReportsMonitoringPage } from "./pages/ReportsMonitoringPage";
import { SearchWorkbenchPage } from "./pages/SearchWorkbenchPage";
import { SqlLabPage } from "./pages/SqlLabPage";

export function AppRoutes() {
  return (
    <div className="app-shell">
      <TopNavbar />
      <main className="main-container">
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
          <Route path="/datasets" element={<DatasetQualityPage />} />
          <Route path="/ml-skill-gap" element={<MlSkillGapPage />} />
          <Route path="/search" element={<SearchWorkbenchPage />} />
          <Route path="/sql-lab" element={<SqlLabPage />} />
          <Route path="/ai-agent" element={<AiAgentPage />} />
          <Route path="/reports" element={<ReportsMonitoringPage />} />
        </Routes>
      </main>
      <footer className="app-footer">
        CampusPlacementAI &amp; Mini Search Engine (v2.0) &bull; Active Cohort: 9,000 Synthetic Student Records &bull; Legacy Kaggle 215-Row Dataset &amp; 107 Wikipedia Corpus Preserved
      </footer>
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <ToastProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </ToastProvider>
    </ThemeProvider>
  );
}
