export type ModuleName = "metadata" | "classification" | "localization" | "retrieval" | "restoration";

export interface HardwareStatus {
  cuda_available: boolean;
  device_name?: string | null;
  total_vram_mb?: number | null;
  free_vram_mb?: number | null;
  allocated_vram_mb?: number | null;
  reserved_vram_mb?: number | null;
  active_device: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  hardware: HardwareStatus;
  models: Record<string, string>;
  dataset_manifests: Record<string, any>;
}

export interface UploadResponse {
  image_id: string;
  original_filename: string;
  detected_format: string;
  mime_type?: string;
  width: number;
  height: number;
  file_size_bytes: number;
  sha256: string;
  preview_url: string;
}

export interface JobStatusResponse {
  job_id: string;
  image_id: string;
  status: "queued" | "running" | "completed" | "partial" | "failed" | "cancelled";
  requested_modules: string[];
  module_statuses: Record<string, string>;
  analysis_id?: string | null;
  error?: string | null;
  created_at_utc: string;
  updated_at_utc: string;
}

export interface ModuleOutcome {
  module: string;
  status: "pending" | "running" | "completed" | "failed" | "model_unavailable";
  model_version: string;
  duration_ms: number;
  output_references: Record<string, string>;
  findings: Record<string, any>;
  confidence?: number | null;
  warnings: string[];
}

export interface UnifiedAnalysisResult {
  analysis_id: string;
  image_id: string;
  created_at_utc: string;
  overall_status: "queued" | "running" | "completed" | "partial" | "failed";
  total_duration_ms: number;
  input_image: {
    image_id: string;
    original_filename: string;
    detected_format: string;
    mime_type?: string;
    width: number;
    height: number;
    file_size_bytes: number;
    sha256: string;
    preview_url: string;
  };
  modules: Record<string, ModuleOutcome>;
  observations_vs_estimates_notice: string;
  warnings: string[];
}

export interface ModelRegistryEntry {
  model_id: string;
  model_name: string;
  task: string;
  architecture: string;
  version: string;
  dataset_version: string;
  training_config: Record<string, any>;
  checkpoint_path?: string | null;
  checkpoint_sha256?: string | null;
  evaluation_metrics: Record<string, any>;
  trained_at_utc?: string | null;
  status: "not_trained" | "ready" | "corrupted" | "unavailable";
  notes?: string | null;
}

export interface ExperimentRecord {
  experiment_id: string;
  task: string;
  model_id: string;
  version: string;
  dataset_version: string;
  device: string;
  config: Record<string, any>;
  history: Array<Record<string, any>>;
  test_metrics: Record<string, any>;
  checkpoint_path?: string | null;
  duration_sec: number;
  status: string;
  created_at_utc: string;
}
