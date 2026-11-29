import React, { useCallback, useEffect, useState } from "react";
import { fetchExperiments, fetchHealth, fetchModels, fetchRecentAnalyses } from "./api";
import { InvestigatePage } from "./components/InvestigatePage";
import { ModelAndExperimentCenter } from "./components/ModelAndExperimentCenter";
import { OverviewPage } from "./components/OverviewPage";
import { ResultsAndLabs } from "./components/ResultsAndLabs";
import type {
  ExperimentRecord,
  HealthResponse,
  ModelRegistryEntry,
  UnifiedAnalysisResult,
} from "./types";

type NavKey =
  | "overview"
  | "investigate"
  | "results"
  | "restoration"
  | "forensics"
  | "retrieval"
  | "metadata"
  | "models"
  | "experiments"
  | "reports";

const NAV_ITEMS: Array<{ key: NavKey; label: string }> = [
  { key: "overview", label: "Overview" },
  { key: "investigate", label: "New Investigation" },
  { key: "results", label: "Investigation Results" },
  { key: "restoration", label: "Restoration Lab" },
  { key: "forensics", label: "Forensic Lab" },
  { key: "retrieval", label: "Source Matches" },
  { key: "metadata", label: "Metadata Explorer" },
  { key: "models", label: "Model Center" },
  { key: "experiments", label: "Experiment Center" },
  { key: "reports", label: "Reports" },
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavKey>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelRegistryEntry[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [analyses, setAnalyses] = useState<UnifiedAnalysisResult[]>([]);
  const [currentAnalysis, setCurrentAnalysis] = useState<UnifiedAnalysisResult | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [h, m, e, a] = await Promise.all([
        fetchHealth(),
        fetchModels(),
        fetchExperiments(),
        fetchRecentAnalyses(),
      ]);
      setHealth(h);
      setModels(m.models);
      setExperiments(e.experiments);
      setAnalyses(a.analyses);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Backend API unreachable.");
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <h2 className="brand-title">ImageTrace AI</h2>
          <p className="brand-sub">Deep-Learning Image Forensics &amp; 2x Restoration</p>
        </div>
        <nav className="nav-list" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.key}
              type="button"
              className="nav-btn"
              aria-current={activeTab === item.key ? "page" : undefined}
              onClick={() => setActiveTab(item.key)}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </aside>

      <main className="main-content">
        {loadError && (
          <div className="notice-banner" role="status">
            <strong>Backend Connection Notice:</strong> {loadError}
          </div>
        )}

        {activeTab === "overview" && (
          <OverviewPage
            health={health}
            models={models}
            analyses={analyses}
            experiments={experiments}
            onNavigate={(tab) => setActiveTab(tab as NavKey)}
            onSelectAnalysis={(a) => setCurrentAnalysis(a)}
          />
        )}

        {activeTab === "investigate" && (
          <InvestigatePage
            onAnalysisComplete={(res) => {
              setCurrentAnalysis(res);
              setActiveTab("results");
              void refreshAll();
            }}
          />
        )}

        {(activeTab === "results" ||
          activeTab === "restoration" ||
          activeTab === "forensics" ||
          activeTab === "retrieval" ||
          activeTab === "metadata" ||
          activeTab === "reports") && (
          <ResultsAndLabs
            analysis={currentAnalysis}
            section={activeTab}
            onNavigate={(tab) => setActiveTab(tab as NavKey)}
            onDeleted={() => {
              setCurrentAnalysis(null);
              setActiveTab("overview");
              void refreshAll();
            }}
          />
        )}

        {(activeTab === "models" || activeTab === "experiments") && (
          <ModelAndExperimentCenter
            mode={activeTab}
            hardware={health?.hardware ?? null}
            models={models}
            experiments={experiments}
          />
        )}
      </main>
    </div>
  );
};

export default App;
