import React from "react";
import type { ExperimentRecord, HealthResponse, ModelRegistryEntry, UnifiedAnalysisResult } from "../types";

interface OverviewPageProps {
  health: HealthResponse | null;
  models: ModelRegistryEntry[];
  analyses: UnifiedAnalysisResult[];
  experiments: ExperimentRecord[];
  onNavigate: (tab: string) => void;
  onSelectAnalysis: (analysis: UnifiedAnalysisResult) => void;
}

function statusBadgeClass(status: string): string {
  if (status === "ready" || status === "completed") return "badge badge-ok";
  if (status === "not_trained" || status === "partial" || status === "model_unavailable") return "badge badge-warn";
  return "badge badge-danger";
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  health,
  models,
  analyses,
  experiments,
  onNavigate,
  onSelectAnalysis,
}) => {
  const readyCount = models.filter((m) => m.status === "ready").length;
  const datasetEntries = Object.entries(health?.dataset_manifests ?? {});

  return (
    <section aria-labelledby="overview-heading">
      <div className="page-header">
        <div>
          <h1 id="overview-heading">ImageTrace AI — Overview</h1>
          <p className="muted">
            Reproducible deep-learning workbench for 2x restoration estimation, manipulation forensics,
            tampering localization, local similarity retrieval, and metadata inspection.
          </p>
        </div>
        <button type="button" className="btn btn-primary" onClick={() => onNavigate("investigate")}>
          New Investigation
        </button>
      </div>

      <div className="notice-banner">
        Every metric and prediction displayed in this workspace comes from verified model checkpoints
        and live inference. Models without trained weights report an explicit unavailable state.
      </div>

      <div className="grid-cards">
        <div className="card">
          <h3>Active Compute</h3>
          <div className="metric-value">
            {health?.hardware.cuda_available ? "CUDA GPU" : "CPU Fallback"}
          </div>
          <p className="muted">
            {health?.hardware.device_name ?? "No CUDA device detected"}
            {health?.hardware.total_vram_mb ? ` (${health.hardware.total_vram_mb} MiB VRAM)` : ""}
          </p>
        </div>

        <div className="card">
          <h3>Verified Models</h3>
          <div className="metric-value">
            {readyCount} / {models.length}
          </div>
          <p className="muted">Checkpoints verified by SHA-256 registry</p>
        </div>

        <div className="card">
          <h3>Recorded Experiments</h3>
          <div className="metric-value">{experiments.length}</div>
          <p className="muted">Logged training &amp; evaluation runs</p>
        </div>

        <div className="card">
          <h3>Recent Investigations</h3>
          <div className="metric-value">{analyses.length}</div>
          <p className="muted">Persisted local analyses</p>
        </div>
      </div>

      <div className="grid-two">
        <div className="card">
          <h2>Model Availability</h2>
          <div className="table-wrapper" tabIndex={0} role="region" aria-labelledby="models-overview-cap">
            <table>
              <caption id="models-overview-cap" className="muted" style={{ padding: "0.4rem 0.75rem", textAlign: "start" }}>
                Live checkpoint status from Model Registry
              </caption>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Version</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.model_id}>
                    <th>{m.model_name}</th>
                    <td>{m.version}</td>
                    <td>
                      <span className={statusBadgeClass(m.status)}>{m.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h2>Dataset Manifests</h2>
          {datasetEntries.length === 0 ? (
            <p className="muted">No dataset manifest summaries found yet.</p>
          ) : (
            <div className="table-wrapper" tabIndex={0} role="region" aria-labelledby="datasets-overview-cap">
              <table>
                <caption id="datasets-overview-cap" className="muted" style={{ padding: "0.4rem 0.75rem", textAlign: "start" }}>
                  Source-split dataset provenance summaries
                </caption>
                <thead>
                  <tr>
                    <th>Manifest</th>
                    <th>Train / Val / Test</th>
                  </tr>
                </thead>
                <tbody>
                  {datasetEntries.map(([name, info]) => {
                    const s = info?.splits ?? {};
                    return (
                      <tr key={name}>
                        <th>{name}</th>
                        <td>
                          {s.train?.records ?? 0} / {s.val?.records ?? 0} / {s.test?.records ?? 0}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <h2>Recent Investigations</h2>
        {analyses.length === 0 ? (
          <p className="muted">No investigations executed yet. Upload an image in New Investigation to start.</p>
        ) : (
          <div className="table-wrapper" tabIndex={0} role="region" aria-labelledby="recent-analyses-cap">
            <table>
              <caption id="recent-analyses-cap" className="muted" style={{ padding: "0.4rem 0.75rem", textAlign: "start" }}>
                Click Inspect to view restoration, forensic predictions, metadata, and reports
              </caption>
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>Status</th>
                  <th>Dimensions</th>
                  <th>Duration</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {analyses.map((a) => (
                  <tr key={a.analysis_id}>
                    <th>{a.input_image.original_filename}</th>
                    <td>
                      <span className={statusBadgeClass(a.overall_status)}>{a.overall_status}</span>
                    </td>
                    <td>
                      {a.input_image.width} x {a.input_image.height}
                    </td>
                    <td>{a.total_duration_ms.toFixed(0)} ms</td>
                    <td>
                      <button
                        type="button"
                        className="btn"
                        onClick={() => {
                          onSelectAnalysis(a);
                          onNavigate("results");
                        }}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
};
