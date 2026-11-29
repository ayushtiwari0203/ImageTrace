import React from "react";
import type { ExperimentRecord, HardwareStatus, ModelRegistryEntry } from "../types";

interface Props {
  mode: "models" | "experiments";
  hardware: HardwareStatus | null;
  models: ModelRegistryEntry[];
  experiments: ExperimentRecord[];
}

function renderSvgCurve(history: Array<Record<string, any>>, key: string, color: string) {
  const vals = history.map((h) => Number(h[key])).filter((v) => Number.isFinite(v));
  if (vals.length < 2) return null;
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  const span = Math.max(max - min, 1e-6);
  const w = 260;
  const h = 72;
  const pts = vals
    .map((v, idx) => {
      const x = (idx / (vals.length - 1)) * (w - 16) + 8;
      const y = h - 8 - ((v - min) / span) * (h - 16);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-label={`${key} curve`}>
      <polyline fill="none" stroke={color} strokeWidth="2.5" points={pts} />
    </svg>
  );
}

export const ModelAndExperimentCenter: React.FC<Props> = ({ mode, hardware, models, experiments }) => {
  if (mode === "models") {
    return (
      <section aria-labelledby="model-center-heading">
        <div className="page-header">
          <div>
            <h1 id="model-center-heading">Model Center &amp; Hardware Telemetry</h1>
            <p className="muted">Live checkpoint verification, evaluation metrics, and 4GB VRAM GPU telemetry.</p>
          </div>
        </div>

        <div className="grid-cards">
          <div className="card">
            <h3>GPU Device</h3>
            <div className="metric-value">{hardware?.cuda_available ? "RTX CUDA Active" : "CPU Mode"}</div>
            <p className="muted">{hardware?.device_name ?? "CPU Fallback"}</p>
          </div>
          <div className="card">
            <h3>VRAM (Free / Total)</h3>
            <div className="metric-value">
              {hardware?.free_vram_mb ?? 0} / {hardware?.total_vram_mb ?? 0} MiB
            </div>
            <p className="muted">Allocated: {hardware?.allocated_vram_mb ?? 0} MiB | Reserved: {hardware?.reserved_vram_mb ?? 0} MiB</p>
          </div>
        </div>

        {models.map((m) => (
          <div key={m.model_id} className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
              <h2 style={{ margin: 0 }}>{m.model_name}</h2>
              <span className={m.status === "ready" ? "badge badge-ok" : "badge badge-warn"}>{m.status}</span>
            </div>
            <p className="muted">
              <strong>Architecture:</strong> {m.architecture} | <strong>Version:</strong> {m.version} |{" "}
              <strong>Dataset:</strong> {m.dataset_version}
            </p>
            {m.checkpoint_path && (
              <p className="muted">
                <strong>Checkpoint:</strong> <code>{m.checkpoint_path}</code>{" "}
                {m.checkpoint_sha256 ? `(SHA-256 ${m.checkpoint_sha256.slice(0, 14)}...)` : ""}
              </p>
            )}
            {Object.keys(m.evaluation_metrics ?? {}).length > 0 && (
              <div className="table-wrapper" tabIndex={0} role="region" aria-label={`${m.model_name} metrics`}>
                <table>
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>Held-Out Test Value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(m.evaluation_metrics).map(([k, v]) => (
                      <tr key={k}>
                        <th>{k}</th>
                        <td>{typeof v === "object" ? JSON.stringify(v) : String(v)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {m.notes && <p className="muted" style={{ marginTop: "0.5rem" }}>{m.notes}</p>}
          </div>
        ))}
      </section>
    );
  }

  return (
    <section aria-labelledby="exp-center-heading">
      <div className="page-header">
        <div>
          <h1 id="exp-center-heading">Experiment Center</h1>
          <p className="muted">Real training runs, configurations, epoch curves, and held-out test evaluations.</p>
        </div>
      </div>

      {experiments.length === 0 ? (
        <div className="card">
          <p className="muted">No experiments logged yet.</p>
        </div>
      ) : (
        experiments.map((exp) => {
          const firstHist = exp.history[0] ?? {};
          const metricKeys = Object.keys(firstHist).filter((k) => k !== "epoch" && k !== "lr").slice(0, 2);
          return (
            <div key={exp.experiment_id} className="card">
              <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.5rem" }}>
                <h2 style={{ margin: 0 }}>{exp.experiment_id}</h2>
                <span className="badge badge-ok">{exp.status}</span>
              </div>
              <p className="muted">
                Task: <strong>{exp.task}</strong> | Device: <strong>{exp.device}</strong> | Duration: {exp.duration_sec}s | Dataset: {exp.dataset_version}
              </p>
              {metricKeys.length > 0 && (
                <div className="grid-two">
                  {metricKeys.map((k, idx) => (
                    <div key={k} className="card" style={{ marginBottom: 0 }}>
                      <strong style={{ fontSize: "0.85rem" }}>{k} across {exp.history.length} epochs</strong>
                      <div>{renderSvgCurve(exp.history, k, idx === 0 ? "var(--brand)" : "var(--ok)")}</div>
                    </div>
                  ))}
                </div>
              )}
              <div style={{ marginTop: "0.75rem" }}>
                <strong>Test Metrics:</strong> <code>{JSON.stringify(exp.test_metrics)}</code>
              </div>
            </div>
          );
        })
      )}
    </section>
  );
};
