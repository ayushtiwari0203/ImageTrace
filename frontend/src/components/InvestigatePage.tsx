import React, { useEffect, useState } from "react";
import { fetchAnalysisResult, fetchJob, startAnalysis, uploadImage } from "../api";
import type { JobStatusResponse, ModuleName, UnifiedAnalysisResult, UploadResponse } from "../types";

interface InvestigatePageProps {
  onAnalysisComplete: (result: UnifiedAnalysisResult) => void;
}

const ACCEPTED_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".webp"]);
const ACCEPTED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/jpg",
  "image/pjpeg",
  "image/png",
  "image/webp",
]);

export function validateClientImageFile(file: File): string | null {
  if (file.size === 0) {
    return "Selected file is empty (0 bytes).";
  }
  const dotIdx = file.name.lastIndexOf(".");
  const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
  if (ext && !ACCEPTED_EXTENSIONS.has(ext)) {
    return `Unsupported file extension '${ext}'. Please choose a .jpg, .jpeg, .png, or .webp image.`;
  }
  const mime = (file.type || "").split(";")[0].trim().toLowerCase();
  if (mime && mime !== "application/octet-stream" && !ACCEPTED_MIME_TYPES.has(mime)) {
    return `Unsupported file type '${mime}'. Please choose a JPG, JPEG, PNG, or WebP image.`;
  }
  if (!ext && !mime) {
    return "Unable to determine image format. Please choose a .jpg, .jpeg, .png, or .webp image.";
  }
  return null;
}

const MODULE_OPTIONS: Array<{ id: ModuleName; label: string; desc: string }> = [
  { id: "metadata", label: "Metadata Inspection", desc: "Direct EXIF, dimensions, ICC, and container inspection" },
  { id: "classification", label: "Manipulation Classification", desc: "ResNet18 probability estimate (authentic vs manipulated)" },
  { id: "localization", label: "Tampering Localization", desc: "Compact U-Net pixel-level probability heatmap & overlay" },
  { id: "retrieval", label: "Source Retrieval", desc: "OpenCLIP + FAISS local reference similarity search" },
  { id: "restoration", label: "2x Super-Resolution", desc: "Bicubic baseline + ResidualSRNet AI estimate" },
];

export const InvestigatePage: React.FC<InvestigatePageProps> = ({ onAnalysisComplete }) => {
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadInfo, setUploadInfo] = useState<UploadResponse | null>(null);
  const [consentChecked, setConsentChecked] = useState(false);
  const [selectedModules, setSelectedModules] = useState<ModuleName[]>([
    "metadata",
    "classification",
    "localization",
    "retrieval",
    "restoration",
  ]);
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!job) return;
    if (job.status !== "queued" && job.status !== "running") return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await fetchJob(job.job_id);
        setJob(updated);
        if (updated.analysis_id && (updated.status === "completed" || updated.status === "partial")) {
          const result = await fetchAnalysisResult(updated.analysis_id);
          setBusy(false);
          onAnalysisComplete(result);
        } else if (updated.status === "failed" || updated.status === "cancelled") {
          setBusy(false);
          if (updated.error) setErrorMsg(updated.error);
        }
      } catch (err) {
        setBusy(false);
        setErrorMsg(err instanceof Error ? err.message : "Failed polling job status.");
      }
    }, 500);
    return () => window.clearInterval(timer);
  }, [job, onAnalysisComplete]);

  async function handleFileSelect(file: File | null) {
    if (!file) return;
    setErrorMsg(null);
    setSelectedFile(file);
    setUploadInfo(null);
    setJob(null);
    const clientError = validateClientImageFile(file);
    if (clientError) {
      setErrorMsg(clientError);
      return;
    }
    try {
      setBusy(true);
      const uploaded = await uploadImage(file);
      setUploadInfo(uploaded);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Image upload validation failed.");
    } finally {
      setBusy(false);
    }
  }

  function toggleModule(mod: ModuleName) {
    setSelectedModules((prev) =>
      prev.includes(mod) ? prev.filter((item) => item !== mod) : [...prev, mod]
    );
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    if (!uploadInfo) {
      setErrorMsg("Please upload a valid image first.");
      return;
    }
    if (!consentChecked) {
      setErrorMsg("Please confirm local processing consent before starting analysis.");
      return;
    }
    if (selectedModules.length === 0) {
      setErrorMsg("Select at least one analysis module.");
      return;
    }
    try {
      setBusy(true);
      const started = await startAnalysis(uploadInfo.image_id, selectedModules);
      setJob(started);
    } catch (err) {
      setBusy(false);
      setErrorMsg(err instanceof Error ? err.message : "Failed to start analysis.");
    }
  }

  return (
    <section aria-labelledby="investigate-heading">
      <div className="page-header">
        <div>
          <h1 id="investigate-heading">New Investigation</h1>
          <p className="muted">
            Upload a JPG, JPEG, PNG, or WebP image (max 20 MiB, 25 MP). Originals stay immutable and can be deleted anytime.
          </p>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="card">
        <div
          className={`dropzone${dragActive ? " active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const f = e.dataTransfer.files?.[0] ?? null;
            void handleFileSelect(f);
          }}
        >
          <label htmlFor="image-file-input" style={{ display: "block", fontWeight: 600, marginBottom: "0.5rem" }}>
            Select or drag-and-drop an image file
          </label>
          <input
            id="image-file-input"
            name="image_file"
            type="file"
            accept=".jpg,.jpeg,.JPG,.JPEG,.png,.PNG,.webp,.WEBP,image/jpeg,image/png,image/webp"
            onChange={(e) => void handleFileSelect(e.target.files?.[0] ?? null)}
          />
          {selectedFile && (
            <p className="muted" style={{ marginTop: "0.5rem" }}>
              Selected: {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KiB)
            </p>
          )}
        </div>

        {errorMsg && (
          <div role="status" aria-live="polite" className="notice-banner" style={{ borderColor: "var(--danger)" }}>
            <strong>Validation / Processing Notice:</strong> {errorMsg}
          </div>
        )}

        {uploadInfo && (
          <div className="grid-two" style={{ alignItems: "center", marginBottom: "1rem" }}>
            <div>
              <img
                src={uploadInfo.preview_url}
                alt={`Uploaded preview of ${uploadInfo.original_filename}`}
                style={{ maxWidth: "100%", maxHeight: "260px", borderRadius: "0.5rem", border: "1px solid var(--border)" }}
              />
            </div>
            <div>
              <h3>Validated Upload</h3>
              <p className="muted">
                <strong>Format:</strong> {uploadInfo.detected_format}
                {uploadInfo.mime_type ? ` (${uploadInfo.mime_type})` : ""}
              </p>
              <p className="muted"><strong>Dimensions:</strong> {uploadInfo.width} x {uploadInfo.height} px</p>
              <p className="muted"><strong>SHA-256:</strong> <code>{uploadInfo.sha256.slice(0, 24)}...</code></p>
              <p className="muted"><strong>Image ID:</strong> <code>{uploadInfo.image_id}</code></p>
            </div>
          </div>
        )}

        <fieldset className="fieldset-modules">
          <legend>Analysis Modules</legend>
          <div className="module-checks">
            {MODULE_OPTIONS.map((opt) => (
              <div key={opt.id} className="check-item">
                <input
                  type="checkbox"
                  id={`mod-${opt.id}`}
                  name={`module_${opt.id}`}
                  checked={selectedModules.includes(opt.id)}
                  onChange={() => toggleModule(opt.id)}
                />
                <label htmlFor={`mod-${opt.id}`}>
                  <strong>{opt.label}</strong>
                  <div className="muted" style={{ fontSize: "0.78rem" }}>{opt.desc}</div>
                </label>
              </div>
            ))}
          </div>
        </fieldset>

        <div className="check-item" style={{ marginBottom: "1rem" }}>
          <input
            type="checkbox"
            id="consent-check"
            name="consent"
            checked={consentChecked}
            onChange={(e) => setConsentChecked(e.target.checked)}
          />
          <label htmlFor="consent-check">
            I confirm this image is permitted for local analysis. Files are stored locally (24h retention) and never published externally.
          </label>
        </div>

        <button type="submit" className="btn btn-primary" disabled={busy || !uploadInfo}>
          {busy ? "Running Investigation..." : "Run Investigation"}
        </button>
      </form>

      {job && (
        <div className="card" role="status" aria-live="polite">
          <h2>Execution Progress — {job.status.toUpperCase()}</h2>
          <div className="grid-cards">
            {Object.entries(job.module_statuses).map(([mod, st]) => (
              <div key={mod} className="card" style={{ marginBottom: 0 }}>
                <strong style={{ textTransform: "capitalize" }}>{mod}</strong>
                <div style={{ marginTop: "0.35rem" }}>
                  <span className={st === "completed" ? "badge badge-ok" : "badge badge-warn"}>{st}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
};
