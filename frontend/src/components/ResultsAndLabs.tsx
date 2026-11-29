import React, { useRef, useState } from "react";
import { deleteImage, getReportDownloadUrl } from "../api";
import type { UnifiedAnalysisResult } from "../types";

interface ResultsViewsProps {
  analysis: UnifiedAnalysisResult | null;
  section: "results" | "restoration" | "forensics" | "retrieval" | "metadata" | "reports";
  onDeleted: (imageId: string) => void;
  onNavigate: (tab: string) => void;
}

export const ResultsAndLabs: React.FC<ResultsViewsProps> = ({
  analysis,
  section,
  onDeleted,
  onNavigate,
}) => {
  const [sliderPct, setSliderPct] = useState(50);
  const [showOverlay, setShowOverlay] = useState(true);
  const [zoomPct, setZoomPct] = useState(100);
  const [includeGpsExport, setIncludeGpsExport] = useState(false);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteMsg, setDeleteMsg] = useState<string | null>(null);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  if (!analysis) {
    return (
      <div className="card">
        <h2>No Active Investigation Selected</h2>
        <p className="muted">Upload an image or select an investigation from Overview to inspect results.</p>
        <button type="button" className="btn btn-primary" onClick={() => onNavigate("investigate")}>
          Go to New Investigation
        </button>
      </div>
    );
  }

  const modRest = analysis.modules.restoration;
  const modCls = analysis.modules.classification;
  const modLoc = analysis.modules.localization;
  const modRet = analysis.modules.retrieval;
  const modMeta = analysis.modules.metadata;

  async function confirmDelete() {
    if (!analysis) return;
    try {
      setDeleteBusy(true);
      await deleteImage(analysis.image_id);
      dialogRef.current?.close();
      onDeleted(analysis.image_id);
    } catch (err) {
      setDeleteMsg(err instanceof Error ? err.message : "Delete failed.");
    } finally {
      setDeleteBusy(false);
    }
  }

  return (
    <section>
      <div className="page-header">
        <div>
          <h1>
            {section === "results" && "Investigation Results"}
            {section === "restoration" && "Restoration Lab (2x Super-Resolution)"}
            {section === "forensics" && "Forensic Lab (Classification & Localization)"}
            {section === "retrieval" && "Source Retrieval (Local FAISS Index)"}
            {section === "metadata" && "Metadata Explorer"}
            {section === "reports" && "Analysis Reports"}
          </h1>
          <p className="muted">
            File: <strong>{analysis.input_image.original_filename}</strong> ({analysis.input_image.width} x{" "}
            {analysis.input_image.height}) | Analysis ID: <code>{analysis.analysis_id.slice(0, 12)}...</code>
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <a
            className="btn"
            href={getReportDownloadUrl(analysis.analysis_id, "json", includeGpsExport)}
            target="_blank"
            rel="noreferrer"
          >
            Download JSON
          </a>
          <a
            className="btn btn-primary"
            href={getReportDownloadUrl(analysis.analysis_id, "pdf", includeGpsExport)}
            target="_blank"
            rel="noreferrer"
          >
            Download PDF Report
          </a>
          <button
            type="button"
            className="btn btn-danger"
            onClick={() => dialogRef.current?.showModal()}
          >
            Delete Image &amp; Artifacts
          </button>
        </div>
      </div>

      <div className="notice-banner">{analysis.observations_vs_estimates_notice}</div>
      {deleteMsg && <div className="notice-banner" role="status">{deleteMsg}</div>}

      {section === "results" && (
        <>
          <div className="grid-cards">
            {Object.values(analysis.modules).map((m) => (
              <div key={m.module} className="card">
                <h3 style={{ textTransform: "capitalize" }}>{m.module}</h3>
                <span className={m.status === "completed" ? "badge badge-ok" : "badge badge-warn"}>
                  {m.status}
                </span>
                <p className="muted" style={{ marginTop: "0.5rem" }}>
                  Version: {m.model_version}
                </p>
                <p className="muted">Duration: {m.duration_ms.toFixed(1)} ms</p>
                {m.confidence !== null && m.confidence !== undefined && (
                  <p className="muted">Score / Confidence: {(m.confidence * 100).toFixed(1)}%</p>
                )}
              </div>
            ))}
          </div>
        </>
      )}

      {(section === "results" || section === "restoration") && modRest && (
        <div className="card">
          <h2>Restoration Lab — 2x Super-Resolution (AI-Estimated)</h2>
          <p className="muted">
            Model: {modRest.model_version} | Status: {modRest.status}
          </p>
          {modRest.warnings.map((w, i) => (
            <div key={i} className="notice-banner">{w}</div>
          ))}
          {modRest.output_references.bicubic_url && (
            <>
              <div style={{ marginBottom: "0.75rem" }}>
                <label htmlFor="restore-slider" style={{ fontWeight: 600 }}>
                  Before (Bicubic 2x) / After (CNN 2x Estimate) Comparison: {sliderPct}%
                </label>
                <input
                  id="restore-slider"
                  type="range"
                  min={0}
                  max={100}
                  value={sliderPct}
                  onChange={(e) => setSliderPct(Number(e.target.value))}
                  style={{ width: "100%", maxWidth: "640px", display: "block" }}
                />
              </div>

              {modRest.output_references.cnn_url ? (
                <div className="compare-box">
                  <img src={modRest.output_references.bicubic_url} alt="Bicubic 2x baseline output" />
                  <div
                    className="compare-overlay"
                    style={{ clipPath: `inset(0 ${100 - sliderPct}% 0 0)` }}
                  >
                    <img src={modRest.output_references.cnn_url} alt="AI-estimated ResidualSRNet 2x output" />
                  </div>
                </div>
              ) : (
                <div className="grid-two">
                  <div>
                    <h4>Input Preview</h4>
                    <img src={analysis.input_image.preview_url} alt="Original input" style={{ maxWidth: "100%" }} />
                  </div>
                  <div>
                    <h4>Bicubic 2x Baseline</h4>
                    <img src={modRest.output_references.bicubic_url} alt="Bicubic 2x" style={{ maxWidth: "100%" }} />
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {(section === "results" || section === "forensics") && (
        <div className="grid-two">
          <div className="card">
            <h2>Manipulation Classification (Model Prediction)</h2>
            {!modCls ? (
              <p className="muted">Classification module was not run in this investigation.</p>
            ) : modCls.status !== "completed" ? (
              <div className="notice-banner">{modCls.warnings.join(" ") || "Classifier unavailable."}</div>
            ) : (
              <>
                <p>
                  Predicted Class:{" "}
                  <strong style={{ textTransform: "uppercase" }}>
                    {modCls.findings.predicted_class}
                  </strong>{" "}
                  <span className="badge">{modCls.model_version}</span>
                </p>
                {modCls.findings.probabilities &&
                  Object.entries(modCls.findings.probabilities as Record<string, number>).map(([cls, prob]) => (
                    <div key={cls} style={{ marginBottom: "0.6rem" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.9rem" }}>
                        <span style={{ textTransform: "capitalize" }}>{cls}</span>
                        <strong>{(prob * 100).toFixed(2)}%</strong>
                      </div>
                      <div className="prob-bar-track">
                        <div className="prob-bar-fill" style={{ width: `${Math.round(prob * 100)}%` }} />
                      </div>
                    </div>
                  ))}
                {modCls.warnings.map((w, i) => (
                  <p key={i} className="muted" style={{ fontSize: "0.82rem" }}>{w}</p>
                ))}
              </>
            )}
          </div>

          <div className="card">
            <h2>Tampering Localization (Model-Suspected Regions)</h2>
            {!modLoc ? (
              <p className="muted">Localization module was not run in this investigation.</p>
            ) : modLoc.status !== "completed" ? (
              <div className="notice-banner">{modLoc.warnings.join(" ") || "Localization model unavailable."}</div>
            ) : (
              <>
                <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", flexWrap: "wrap", marginBottom: "0.75rem" }}>
                  <button type="button" className="btn" onClick={() => setShowOverlay((v) => !v)}>
                    {showOverlay ? "Show Heatmap Only" : "Show Blended Overlay"}
                  </button>
                  <label htmlFor="zoom-range">Zoom: {zoomPct}%</label>
                  <input
                    id="zoom-range"
                    type="range"
                    min={100}
                    max={250}
                    step={25}
                    value={zoomPct}
                    onChange={(e) => setZoomPct(Number(e.target.value))}
                  />
                </div>
                <div style={{ overflow: "auto", maxHeight: "360px", border: "1px solid var(--border)", borderRadius: "0.5rem" }}>
                  <img
                    src={showOverlay ? modLoc.output_references.overlay_url : modLoc.output_references.heatmap_url}
                    alt="Model-suspected tampering localization heatmap"
                    style={{ width: `${zoomPct}%`, display: "block" }}
                  />
                </div>
                <p className="muted" style={{ marginTop: "0.5rem" }}>
                  Suspected area ratio: {((modLoc.findings.suspected_area_ratio ?? 0) * 100).toFixed(2)}% | Max probability:{" "}
                  {((modLoc.findings.max_probability ?? 0) * 100).toFixed(1)}%
                </p>
                {modLoc.warnings.map((w, i) => (
                  <p key={i} className="muted" style={{ fontSize: "0.82rem" }}>{w}</p>
                ))}
              </>
            )}
          </div>
        </div>
      )}

      {(section === "results" || section === "retrieval") && modRet && (
        <div className="card">
          <h2>Source Retrieval Candidates (Local Reference Index)</h2>
          {modRet.status !== "completed" ? (
            <div className="notice-banner">{modRet.warnings.join(" ")}</div>
          ) : (
            <>
              <p className="muted">
                Indexed collection size: {modRet.findings.index_size} images | Model: {modRet.model_version}
              </p>
              <div className="grid-cards">
                {(modRet.findings.candidates ?? []).map((c: any) => (
                  <div key={c.ref_id} className="card" style={{ marginBottom: 0 }}>
                    <img
                      src={`/api/v1/reference-image/${encodeURIComponent(c.ref_id)}`}
                      alt={`Candidate ${c.rank}: ${c.ref_id}`}
                      style={{ width: "100%", height: "140px", objectFit: "cover", borderRadius: "0.35rem" }}
                    />
                    <div style={{ marginTop: "0.5rem" }}>
                      <strong>Rank #{c.rank}</strong> — Similarity {(c.similarity_score * 100).toFixed(1)}%
                      <div className="muted" style={{ fontSize: "0.8rem" }}>Source: {c.source_name}</div>
                      <div className="muted" style={{ fontSize: "0.8rem" }}>dHash dist: {c.dhash_distance}</div>
                    </div>
                  </div>
                ))}
              </div>
              {modRet.warnings.map((w, i) => (
                <p key={i} className="muted" style={{ fontSize: "0.82rem", marginTop: "0.5rem" }}>{w}</p>
              ))}
            </>
          )}
        </div>
      )}

      {(section === "results" || section === "metadata") && modMeta && (
        <div className="card">
          <h2>Metadata Explorer (Direct File Observations)</h2>
          {modMeta.warnings.map((w, i) => (
            <p key={i} className="muted" style={{ fontSize: "0.85rem" }}>{w}</p>
          ))}
          <div className="table-wrapper" tabIndex={0} role="region" aria-labelledby="meta-table-cap">
            <table>
              <caption id="meta-table-cap" className="muted" style={{ padding: "0.4rem 0.75rem", textAlign: "start" }}>
                Extracted container properties and EXIF attributes (missing values explicitly marked unavailable)
              </caption>
              <thead>
                <tr>
                  <th>Field</th>
                  <th>Observed Value</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ["Detected Format", modMeta.findings.detected_format],
                  ["Dimensions", `${modMeta.findings.width} x ${modMeta.findings.height}`],
                  ["Color Mode", modMeta.findings.color_mode],
                  ["File Size (bytes)", modMeta.findings.file_size_bytes],
                  ["ICC Profile Present", String(modMeta.findings.has_icc_profile)],
                  ["EXIF Container Present", String(modMeta.findings.has_exif)],
                  ["Camera Make", modMeta.findings.camera_make],
                  ["Camera Model", modMeta.findings.camera_model],
                  ["Software", modMeta.findings.software],
                  ["DateTime Original", modMeta.findings.datetime_original],
                  ["GPS Coordinates", modMeta.findings.gps_present ? `${modMeta.findings.gps_latitude}, ${modMeta.findings.gps_longitude}` : null],
                ].map(([label, val]) => (
                  <tr key={String(label)}>
                    <th>{label}</th>
                    <td>
                      {val === null || val === undefined || val === "" ? (
                        <span className="badge badge-warn">Unavailable (not in file)</span>
                      ) : (
                        String(val)
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {section === "reports" && (
        <div className="card">
          <h2>Consolidated Exportable Reports</h2>
          <p className="muted">
            Reports separate direct file observations from AI predictions and restoration estimates.
            GPS metadata is omitted by default for privacy.
          </p>
          <div className="check-item" style={{ marginBottom: "1rem" }}>
            <input
              id="include-gps-export"
              type="checkbox"
              checked={includeGpsExport}
              onChange={(e) => setIncludeGpsExport(e.target.checked)}
            />
            <label htmlFor="include-gps-export">Include GPS coordinates in exported JSON/PDF (if present in file)</label>
          </div>
          <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
            <a
              className="btn"
              href={getReportDownloadUrl(analysis.analysis_id, "json", includeGpsExport)}
              target="_blank"
              rel="noreferrer"
            >
              Export Structured JSON
            </a>
            <a
              className="btn btn-primary"
              href={getReportDownloadUrl(analysis.analysis_id, "pdf", includeGpsExport)}
              target="_blank"
              rel="noreferrer"
            >
              Export PDF Investigation Report
            </a>
          </div>
        </div>
      )}

      <dialog ref={dialogRef} aria-labelledby="delete-confirm-title">
        <h1 id="delete-confirm-title" style={{ fontSize: "1.2rem", marginTop: 0 }}>
          Delete uploaded image and derived artifacts?
        </h1>
        <p className="muted">
          This permanently removes the immutable original upload, preview, derived restoration/heatmap outputs,
          and PDF report for <strong>{analysis.input_image.original_filename}</strong>.
        </p>
        <div className="dialog-actions">
          <button
            type="button"
            className="btn"
            autoFocus
            onClick={() => dialogRef.current?.close()}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-danger"
            disabled={deleteBusy}
            onClick={() => void confirmDelete()}
          >
            {deleteBusy ? "Deleting..." : "Confirm Delete"}
          </button>
        </div>
      </dialog>
    </section>
  );
};
