export type PipelineMode = 'mlops' | 'llmops';
export type DeployTarget = 'ghcr' | 'azure' | 'aws' | 'gcp';
export type CloudProvider = 'azure' | 'aws' | 'gcp';
export type StageId =
  | 'ingest'
  | 'refactor'
  | 'validate'
  | 'repair'
  | 'judge'
  | 'sandbox'
  | 'debug'
  | 'package'
  | 'ci_cd'
  | 'done';

export type StageState = 'pending' | 'active' | 'done' | 'failed';

export interface StageMeta {
  id: StageId;
  label: string;
  short: string;
  desc: string;
  position: [number, number, number];
  geometry: 'octa' | 'box' | 'ico' | 'torus' | 'diamond' | 'sphere' | 'hex';
}

export interface JudgeCheck {
  id: number | string;
  name: string;
  passed: boolean;
  detail?: string;
}

export interface DebugHistoryEntry {
  attempt: number;
  source?: string;
  error_type: string;
  summary?: string;
  patched_files?: string[];
  resolved?: boolean;
}

export interface DiffReport {
  job_id: string;
  pipeline_mode: PipelineMode;
  removed_magics: string[];
  rewritten_paths: Record<string, string>;
  inferred_dependencies: string[];
  warnings: string[];
  repair_attempts: number;
  debug_attempts: number;
  debug_history: DebugHistoryEntry[];
  validation_passed: boolean;
  judge_approved: boolean;
  judge_score: number;
  judge_feedback: string[];
  judge_checks: JudgeCheck[];
  sandbox_executed: boolean;
  sandbox_passed: boolean | null;
  sandbox_output: string | null;
}

export interface CISummaryItem {
  name: string;
  status: string;
  conclusion: string | null;
}

export interface JobSummary {
  job_id: string;
  notebook_name: string;
  pipeline_mode: PipelineMode;
  status: string;
  current_stage: string;
  updated_at: string;
  judge_score: number | null;
  ci_status: string | null;
  owner_id: string | null;
}

export interface JobStatusResponse {
  job_id: string;
  pipeline_mode: PipelineMode;
  status: string;
  current_stage: string;
  notebook_name: string | null;
  error: string | null;
  stage_logs: string[];
  warnings: string[];
  generated_files: string[];
  file_previews: Record<string, string>;
  diff_report: DiffReport | null;
  pr_url: string | null;
  pr_number: number | null;
  branch_name: string | null;
  head_sha: string | null;
  ci_status: string | null;
  ci_summary: CISummaryItem[];
  ci_run_url: string | null;
  ci_gate_active: boolean;
  target_repo?: string | null;
}

export interface PipelineConfig {
  app_name?: string;
  version?: string;
  auth_mode?: string;
  allow_self_signup?: boolean;
  authenticated?: boolean;
  tenant_id?: string | null;
  display_name?: string | null;
  llm_provider?: string;
  llm_model?: string;
  llm_configured?: boolean;
  llm_source?: string | null;
  github_configured: boolean;
  github_repo?: string | null;
  github_base_branch?: string | null;
  github_login?: string | null;
  github_source?: string | null;
  sandbox_default?: boolean;
  sandbox_image?: string;
  max_upload_mb?: number;
  max_debug_retries?: number;
  db_backend?: string;
  storage_backend?: string;
  queue_backend?: string;
  secrets_mode?: string;
  role?: string | null;
  github_sso_enabled?: boolean;
  retention_days?: number;
}

export interface CloudAccountInfo {
  provider: CloudProvider;
  connected: boolean;
  summary: Record<string, string>;
}

export interface MonitoringSummary {
  mlops?: Record<string, number>;
  llmops?: Record<string, number>;
  llm_telemetry?: {
    calls?: number;
    prompt_tokens?: number;
    completion_tokens?: number;
    avg_latency_ms?: number;
    estimated_cost_usd?: number;
    recent_traces?: Array<{
      model: string;
      prompt_tokens: number;
      completion_tokens: number;
      latency_ms: number;
      estimated_cost_usd: number;
      status: string;
    }>;
  };
  persisted_jobs?: {
    mlops_total: number;
    llmops_total: number;
    mlops_deployed: number;
    llmops_deployed: number;
  };
}

export interface AuditEvent {
  event_id: string;
  tenant_id: string;
  actor: string;
  action: string;
  resource: string;
  status: string;
  request_id?: string | null;
  created_at: string;
}

export interface BillingUsage {
  tenant_id: string;
  plan: string;
  period: string;
  limits: {
    jobs_per_month: number;
    ci_debug_per_month: number;
    cloud_syncs_per_month: number;
  };
  usage: {
    jobs_per_month: number;
    ci_debug_per_month: number;
    cloud_syncs_per_month: number;
  };
}

export interface ScopedKeyInfo {
  key_id: string;
  display_name: string;
  role: string;
  scopes: string[];
  created_at: string;
}

export interface ToastItem {
  id: number;
  message: string;
  kind: 'info' | 'ok' | 'err';
}

export interface FilePreviewResponse {
  path: string;
  content: string;
  bytes: number;
  is_binary: boolean;
}
