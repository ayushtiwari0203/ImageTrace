import type {
  ExperimentRecord,
  HealthResponse,
  JobStatusResponse,
  ModelRegistryEntry,
  ModuleName,
  UnifiedAnalysisResult,
  UploadResponse,
} from "./types";

const API_BASE = "/api/v1";

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail?.message) msg = err.detail.message;
      else if (typeof err?.detail === "string") msg = err.detail;
    } catch {
      // keep default HTTP message
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return parseJson(await fetch(`${API_BASE}/health`));
}

export async function fetchModels(): Promise<{ hardware: HealthResponse["hardware"]; models: ModelRegistryEntry[] }> {
  return parseJson(await fetch(`${API_BASE}/models`));
}

export async function fetchExperiments(): Promise<{ count: number; experiments: ExperimentRecord[] }> {
  return parseJson(await fetch(`${API_BASE}/experiments`));
}

export async function fetchDatasets(): Promise<{ datasets: Record<string, any> }> {
  return parseJson(await fetch(`${API_BASE}/datasets`));
}

export async function fetchRecentAnalyses(): Promise<{ count: number; analyses: UnifiedAnalysisResult[] }> {
  return parseJson(await fetch(`${API_BASE}/analyses?limit=20`));
}

export async function uploadImage(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  return parseJson(await fetch(`${API_BASE}/images/upload`, { method: "POST", body: form }));
}

export async function startAnalysis(
  imageId: string,
  modules: ModuleName[],
  topK = 5
): Promise<JobStatusResponse> {
  return parseJson(
    await fetch(`${API_BASE}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: imageId, modules, top_k: topK }),
    })
  );
}

export async function fetchJob(jobId: string): Promise<JobStatusResponse> {
  return parseJson(await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`));
}

export async function fetchAnalysisResult(analysisId: string): Promise<UnifiedAnalysisResult> {
  return parseJson(await fetch(`${API_BASE}/results/${encodeURIComponent(analysisId)}`));
}

export async function deleteImage(imageId: string): Promise<{ deleted_image_id: string; deleted_analyses: string[] }> {
  return parseJson(await fetch(`${API_BASE}/images/${encodeURIComponent(imageId)}`, { method: "DELETE" }));
}

export function getReportDownloadUrl(analysisId: string, format: "json" | "pdf", includeGps = false): string {
  return `${API_BASE}/report/${encodeURIComponent(analysisId)}?format=${format}&include_gps=${includeGps}`;
}
