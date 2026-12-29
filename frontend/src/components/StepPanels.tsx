import { useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Box,
  Check,
  Cloud,
  Copy,
  Download,
  ExternalLink,
  FileCode2,
  GitPullRequest,
  Loader2,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Upload,
  Wrench,
  X,
} from 'lucide-react';

import {
  BADGE_LABELS,
  STAGES,
  extTag,
  formatBytes,
} from '@/lib/constants';
import { highlightLines } from '@/lib/highlight';
import type {
  DeployTarget,
  JobStatusResponse,
  PipelineConfig,
  PipelineMode,
  StageId,
  StageState,
} from '@/types';

const DEPLOY_OPTIONS: Array<{ id: DeployTarget; label: string }> = [
  { id: 'ghcr', label: 'GHCR' },
  { id: 'azure', label: 'Azure' },
  { id: 'aws', label: 'AWS' },
  { id: 'gcp', label: 'GCP' },
];

export function JudgeGauge({ score }: { score: number }) {
  const clamped = Math.max(0, Math.min(1, Number(score) || 0));
  const r = 19;
  const circ = 2 * Math.PI * r;
  const stroke = clamped >= 1 ? '#10b981' : clamped >= 0.7 ? '#f59e0b' : '#ef4444';
  return (
    <svg viewBox="0 0 48 48" width="46" height="46" aria-hidden="true">
      <circle cx="24" cy="24" r={r} fill="none" stroke="rgba(148,163,184,0.16)" strokeWidth="5" />
      <circle
        cx="24"
        cy="24"
        r={r}
        fill="none"
        stroke={stroke}
        strokeWidth="5"
        strokeLinecap="round"
        strokeDasharray={circ}
        strokeDashoffset={circ * (1 - clamped)}
        transform="rotate(-90 24 24)"
        style={{ transition: 'stroke-dashoffset 450ms ease-out' }}
      />
    </svg>
  );
}

/* ─── Step 1: Upload & Target ─── */
export function StepUpload({
  mode,
  setMode,
  selectedFile,
  setSelectedFile,
  appName,
  setAppName,
  selectedTargets,
  toggleTarget,
  enableSandbox,
  setEnableSandbox,
  uploading,
  config,
  onLaunch,
  onOpenLlm,
}: {
  mode: PipelineMode;
  setMode: (m: PipelineMode) => void;
  selectedFile: File | null;
  setSelectedFile: (f: File | null) => void;
  appName: string;
  setAppName: (v: string) => void;
  selectedTargets: Set<DeployTarget>;
  toggleTarget: (t: DeployTarget) => void;
  enableSandbox: boolean;
  setEnableSandbox: (v: boolean) => void;
  uploading: boolean;
  config: PipelineConfig;
  onLaunch: () => void;
  onOpenLlm: () => void;
}) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const accept = mode === 'llmops' ? '.ipynb,.py,.zip,.pkl' : '.ipynb,.pkl,.zip';

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) setSelectedFile(f);
  };

  return (
    <section className="hud-panel" aria-label="Upload and target configuration">
      <div className="panel-head">
        <div>
          <h1 className="panel-title">Launch a 3D {mode === 'llmops' ? 'LLMOps' : 'MLOps'} Pipeline</h1>
          <p className="panel-sub">
            Drop an artifact to refactor, validate via the 14-check Judge, sandbox-test, and ship across clouds with OIDC.
          </p>
        </div>
        {!config.llm_configured && (
          <button type="button" className="btn sm" onClick={onOpenLlm}>
            <Sparkles size={14} /> Connect LLM Key
          </button>
        )}
      </div>

      <div className="mode-grid">
        <button
          type="button"
          className={`mode-card${mode === 'mlops' ? ' active' : ''}`}
          onClick={() => setMode('mlops')}
        >
          <span className="mode-card-title">
            <Box size={15} color="#22d3ee" /> MLOps Pipeline
          </span>
          <span className="mode-card-desc">
            MLflow tracking, FastAPI serving, z-score drift monitor, DVC, pytest smoke suite &amp; multi-cloud OIDC.
          </span>
        </button>
        <button
          type="button"
          className={`mode-card${mode === 'llmops' ? ' active' : ''}`}
          onClick={() => setMode('llmops')}
        >
          <span className="mode-card-title">
            <Sparkles size={15} color="#a78bfa" /> LLMOps Pipeline
          </span>
          <span className="mode-card-desc">
            Prompt registry, PII/injection guardrails, eval gate, token/cost telemetry &amp; Prometheus alerts.
          </span>
        </button>
      </div>

      <div className="upload-grid">
        <label
          htmlFor="artifact-file-input"
          className={`dropzone${dragging ? ' drag' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
        >
          <input
            id="artifact-file-input"
            name="file"
            ref={inputRef}
            type="file"
            accept={accept}
            onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
          />
          <Upload size={26} color="var(--accent)" />
          <div style={{ fontWeight: 700, fontSize: 14 }}>
            {selectedFile ? selectedFile.name : `Drop ${accept} here`}
          </div>
          <div className="muted" style={{ fontSize: 12 }}>
            {selectedFile
              ? `${formatBytes(selectedFile.size)} · Ready for safe static ingestion`
              : `Never executes untrusted code on the control plane · max ${config.max_upload_mb ?? 25} MB`}
          </div>
        </label>

        <div>
          <label className="field" htmlFor="service-name-input">
            Service Name
            <input
              id="service-name-input"
              name="app_name"
              type="text"
              value={appName}
              onChange={(e) => setAppName(e.target.value)}
              placeholder={mode === 'llmops' ? 'rag-assistant-api' : 'stock-predictor-api'}
              maxLength={48}
            />
          </label>

          <div className="field" style={{ marginBottom: 6 }}>
            <span>Deploy Targets (OIDC Federated)</span>
          </div>
          <div className="target-row">
            {DEPLOY_OPTIONS.map((opt) => {
              const active = selectedTargets.has(opt.id);
              return (
                <button
                  key={opt.id}
                  type="button"
                  className={`target-pill${active ? ' active' : ''}`}
                  onClick={() => toggleTarget(opt.id)}
                >
                  {active && <Check size={13} />}
                  {opt.label}
                </button>
              );
            })}
          </div>

          <label className="check-row">
            <input
              type="checkbox"
              checked={enableSandbox}
              onChange={(e) => setEnableSandbox(e.target.checked)}
            />
            Run local Docker sandbox (also runs automatically in GitHub Actions PR CI)
          </label>

          <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
            <button
              type="button"
              className="btn primary"
              style={{ flex: 1 }}
              disabled={uploading || !selectedFile}
              onClick={onLaunch}
            >
              {uploading ? <Loader2 size={15} className="spin" /> : <ArrowRight size={15} />}
              {uploading ? 'Launching 3D Run…' : `Start ${mode === 'llmops' ? 'LLMOps' : 'MLOps'} Run`}
            </button>
          </div>
        </div>
      </div>

      <div className="faint" style={{ marginTop: 10, fontSize: 11, display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
        <span>
          DB: {config.db_backend || 'sqlite'} · Storage: {config.storage_backend || 'local'} · Queue:{' '}
          {config.queue_backend || 'thread'} · Vault: {config.secrets_mode === 'encrypted_db' ? 'Fernet encrypted' : 'memory'}
        </span>
        <span>Drag the 3D scene anytime to orbit · Click any node to inspect</span>
      </div>
    </section>
  );
}

/* ─── Step 2: Live 3D Build Dock ─── */
export function StepBuildDock({
  jobData,
  stageStates,
  pct,
  elapsed,
  selectedStage,
  onSelectStage,
  onNextStep,
}: {
  jobData: JobStatusResponse | null;
  stageStates: Record<StageId, StageState>;
  pct: number;
  elapsed: string;
  selectedStage: StageId;
  onSelectStage: (id: StageId) => void;
  onNextStep: () => void;
}) {
  const meta = STAGES.find((s) => s.id === selectedStage) || STAGES[0];
  const logs = jobData?.stage_logs || [];
  const stageLogs = logs.filter((l) => {
    const trimmed = String(l).trim();
    if (trimmed.startsWith(`${meta.id}:`)) return true;
    return meta.id === 'refactor' && trimmed.startsWith('llm:');
  });
  const status = jobData?.status || 'queued';
  const badgeText = BADGE_LABELS[status] || status;
  const canInspect = jobData && !['queued', 'running', 'failed'].includes(status);

  return (
    <section className="hud-panel dock" aria-label="Live LangGraph execution dock">
      <div className="dock-grid">
        <div>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Activity size={15} color="var(--accent)" />
              <strong style={{ fontSize: 14 }}>
                {jobData ? `Job ${jobData.job_id}` : 'Awaiting Run'}
              </strong>
              <span className={`badge ${status}`}>{badgeText}</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <span className="muted tabular" style={{ fontSize: 12, fontFamily: 'var(--mono)' }}>
                {elapsed} · {pct}%
              </span>
              {canInspect && (
                <button type="button" className="btn primary sm" onClick={onNextStep}>
                  Judge &amp; Code <ArrowRight size={13} />
                </button>
              )}
            </div>
          </div>

          <div className="progress-bar">
            <div
              className={`progress-fill${status === 'running' || status === 'queued' ? ' shimmer' : status === 'failed' ? ' fail' : ''}`}
              style={{ width: `${pct}%` }}
            />
          </div>

          <div className="stage-strip">
            {STAGES.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`stage-chip ${stageStates[s.id]}${selectedStage === s.id ? ' selected' : ''}`}
                onClick={() => onSelectStage(s.id)}
              >
                {s.label}
              </button>
            ))}
          </div>

          {jobData?.error && (
            <div className="err-box" style={{ marginTop: 8 }}>
              {jobData.error}
            </div>
          )}
        </div>

        <div>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
            <strong style={{ fontSize: 13 }}>{meta.label} stage inspector</strong>
            <span className={`badge ${stageStates[meta.id] === 'done' ? 'completed' : stageStates[meta.id] === 'active' ? 'running' : stageStates[meta.id] === 'failed' ? 'failed' : ''}`}>
              {stageStates[meta.id]}
            </span>
          </div>
          <p className="muted" style={{ fontSize: 12, margin: '4px 0 0' }}>{meta.desc}</p>
          <pre className="log-box">
            {stageLogs.length
              ? stageLogs.join('\n')
              : logs.length && stageStates[meta.id] === 'pending'
                ? 'This stage has not run yet. Latest: ' + logs[logs.length - 1]
                : 'No logs emitted for this stage yet.'}
          </pre>
        </div>
      </div>
    </section>
  );
}

/* ─── Step 3: Judge & Code Preview ─── */
export function StepJudgeCode({
  jobData,
  fileNames,
  activeFile,
  fileContent,
  fileMeta,
  fileBinary,
  fileLoading,
  onSelectFile,
  onDownload,
  onNextStep,
  onCopyFile,
  onDownloadSingle,
}: {
  jobData: JobStatusResponse;
  fileNames: string[];
  activeFile: string | null;
  fileContent: string;
  fileMeta: string;
  fileBinary: boolean;
  fileLoading: boolean;
  onSelectFile: (path: string) => void;
  onDownload: () => void;
  onNextStep: () => void;
  onCopyFile: () => void;
  onDownloadSingle: () => void;
}) {
  const [search, setSearch] = useState('');
  const [showChecks, setShowChecks] = useState(true);
  const dr = jobData.diff_report;
  const filtered = fileNames.filter((n) => !search.trim() || n.toLowerCase().includes(search.toLowerCase()));
  const gated = Boolean(jobData.ci_gate_active && jobData.ci_status !== 'passed' && jobData.status !== 'deployed');
  const lineCount = fileContent ? fileContent.split('\n').length : 0;

  return (
    <section className="hud-panel wide" aria-label="Judge report and code preview">
      <div className="panel-head">
        <div>
          <h2 className="panel-title">Judge Audit &amp; Generated Codebase</h2>
          <p className="panel-sub">
            Review every generated file and security check before opening a GitHub PR or downloading.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button type="button" className="btn sm" disabled={gated} onClick={onDownload}>
            <Download size={14} /> {gated ? 'Locked (CI)' : 'Download .zip'}
          </button>
          <button type="button" className="btn primary sm" onClick={onNextStep}>
            CI/CD &amp; Ship <ArrowRight size={14} />
          </button>
        </div>
      </div>

      {dr && (
        <>
          <div className="kpi-grid">
            <div className={`kpi-card ${dr.validation_passed ? 'pass' : 'fail'}`}>
              <div>
                <div className="kpi-k">AST &amp; Security Lint</div>
                <div className="kpi-v">{dr.validation_passed ? 'PASS' : 'FAIL'}</div>
              </div>
              <ShieldCheck size={20} color={dr.validation_passed ? '#10b981' : '#ef4444'} />
            </div>
            <div className={`kpi-card ${dr.judge_approved ? 'pass' : 'warn'}`}>
              <div>
                <div className="kpi-k">14-Check Judge Gate</div>
                <div className="kpi-v tabular">
                  {Math.round((Number(dr.judge_score) || 0) * 100)}% {dr.judge_approved ? 'OK' : 'REV'}
                </div>
              </div>
              <JudgeGauge score={dr.judge_score} />
            </div>
            <div
              className={`kpi-card ${
                dr.sandbox_executed
                  ? dr.sandbox_passed
                    ? 'pass'
                    : 'fail'
                  : jobData.ci_status === 'passed' || jobData.status === 'deployed'
                    ? 'pass'
                    : jobData.ci_status === 'failed'
                      ? 'fail'
                      : jobData.ci_status === 'pending' || jobData.ci_status === 'deploying'
                        ? 'warn'
                        : ''
              }`}
            >
              <div>
                <div className="kpi-k">Docker Sandbox</div>
                <div className="kpi-v">
                  {dr.sandbox_executed
                    ? dr.sandbox_passed
                      ? 'PASS'
                      : 'FAIL'
                    : jobData.ci_status === 'passed' || jobData.status === 'deployed'
                      ? 'CI PASS'
                      : jobData.ci_status === 'failed'
                        ? 'CI FAIL'
                        : jobData.ci_status === 'pending' || jobData.ci_status === 'deploying'
                          ? 'CI RUN'
                          : 'CI READY'}
                </div>
              </div>
              <Box
                size={19}
                color={
                  (dr.sandbox_executed && dr.sandbox_passed) ||
                  jobData.ci_status === 'passed' ||
                  jobData.status === 'deployed'
                    ? '#10b981'
                    : '#64748b'
                }
              />
            </div>
            <div
              className={`kpi-card ${
                jobData.ci_status === 'passed'
                  ? 'pass'
                  : jobData.ci_status === 'failed'
                    ? 'fail'
                    : jobData.ci_status === 'pending' || jobData.ci_status === 'deploying'
                      ? 'warn'
                      : ''
              }`}
            >
              <div>
                <div className="kpi-k">GitHub CI/CD Gate</div>
                <div className="kpi-v">{jobData.ci_status ? jobData.ci_status.toUpperCase() : 'READY'}</div>
              </div>
              <GitPullRequest size={19} color="var(--accent)" />
            </div>
          </div>

          {(dr.judge_checks || []).length > 0 && (
            <div style={{ marginBottom: 10 }}>
              <button
                type="button"
                className="btn sm"
                style={{ marginBottom: 8 }}
                onClick={() => setShowChecks((v) => !v)}
              >
                <ShieldCheck size={13} /> {showChecks ? 'Hide' : 'Show'} {dr.judge_checks.length} Judge Checks
              </button>
              {showChecks && (
                <div className="judge-grid">
                  {dr.judge_checks.map((chk) => (
                    <div key={String(chk.id)} className={`judge-item ${chk.passed ? 'pass' : 'fail'}`}>
                      {chk.passed ? (
                        <Check size={14} color="#10b981" style={{ flexShrink: 0, marginTop: 2 }} />
                      ) : (
                        <X size={14} color="#ef4444" style={{ flexShrink: 0, marginTop: 2 }} />
                      )}
                      <div>
                        <strong>
                          {chk.id}. {chk.name}
                        </strong>
                        {chk.detail && <span>{chk.detail}</span>}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}

      <div className="ide-grid">
        <aside className="file-rail">
          <input
            className="file-search"
            placeholder="Filter files…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <div className="file-list">
            {filtered.map((name) => {
              const tag = extTag(name);
              return (
                <button
                  key={name}
                  type="button"
                  className={`file-btn${activeFile === name ? ' active' : ''}`}
                  onClick={() => onSelectFile(name)}
                >
                  <span className={`ext-tag ${tag.tone}`}>{tag.label}</span>
                  <span className="fpath">{name}</span>
                </button>
              );
            })}
          </div>
        </aside>

        <div className="code-pane">
          <div className="code-bar">
            <span style={{ display: 'flex', alignItems: 'center', gap: 6, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              <FileCode2 size={14} /> {fileMeta || activeFile || 'Select a file'}
            </span>
            <div style={{ display: 'flex', gap: 6 }}>
              <button type="button" className="btn sm" disabled={fileBinary || !activeFile} onClick={onCopyFile}>
                <Copy size={12} /> Copy
              </button>
              <button type="button" className="btn sm" disabled={fileBinary || !activeFile} onClick={onDownloadSingle}>
                <Download size={12} /> File
              </button>
            </div>
          </div>
          <div className="code-scroll">
            <div className="line-nums tabular">
              {fileLoading
                ? '…'
                : Array.from({ length: Math.max(1, lineCount) }, (_, i) => i + 1).join('\n')}
            </div>
            <pre className="code-pre">
              {fileLoading
                ? 'Loading file preview…'
                : fileBinary || !activeFile
                  ? fileContent
                  : highlightLines(activeFile, fileContent)}
            </pre>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ─── Step 4: CI/CD & Ship ─── */
export function StepRelease({
  jobData,
  config,
  deployBusy,
  debugBusy,
  mergeBusy,
  onOpenGithub,
  onOpenClouds,
  onPushPr,
  onRefreshCi,
  onAutoDebug,
  onDeployDebug,
  onMergeDeploy,
  onDownload,
}: {
  jobData: JobStatusResponse;
  config: PipelineConfig;
  deployBusy: boolean;
  debugBusy: boolean;
  mergeBusy: boolean;
  onOpenGithub: () => void;
  onOpenClouds: () => void;
  onPushPr: (opts: {
    branch: string;
    title: string;
    gateOnCi: boolean;
    autoDebug: boolean;
    autoMergeDeploy: boolean;
    syncCloud: boolean;
    createNewRepo: boolean;
    newRepoName: string;
    newRepoPrivate: boolean;
  }) => void;
  onRefreshCi: () => void;
  onAutoDebug: () => void;
  onDeployDebug: () => void;
  onMergeDeploy: () => void;
  onDownload: () => void;
}) {
  const [branch, setBranch] = useState(`mlops/job-${jobData.job_id}`);
  const [title, setTitle] = useState(`chore(${jobData.pipeline_mode}): scaffold service for job ${jobData.job_id}`);
  const [gateOnCi, setGateOnCi] = useState(true);
  const [autoDebug, setAutoDebug] = useState(true);
  const [autoMergeDeploy, setAutoMergeDeploy] = useState(true);
  const [syncCloud, setSyncCloud] = useState(false);
  const [createNewRepo, setCreateNewRepo] = useState(false);
  const [newRepoName, setNewRepoName] = useState(`mlops-service-${jobData.job_id}`);
  const [newRepoPrivate, setNewRepoPrivate] = useState(true);
  const [confirmPush, setConfirmPush] = useState(false);

  const hasPr = Boolean(jobData.pr_url);
  const maxDbg = Number(config.max_debug_retries ?? 2);
  const usedDbg = Number(jobData.diff_report?.debug_attempts ?? 0);
  const dbgHist = jobData.diff_report?.debug_history || [];
  const gated = Boolean(jobData.ci_gate_active && jobData.ci_status !== 'passed' && jobData.status !== 'deployed');

  const p1 = hasPr ? 'done' : 'active';
  const p2 =
    jobData.status === 'ci_passed' || jobData.status === 'deploying' || jobData.status === 'deployed'
      ? 'done'
      : jobData.status === 'ci_failed'
        ? 'failed'
        : hasPr
          ? 'active'
          : '';
  const p3 =
    jobData.status === 'deployed'
      ? 'done'
      : jobData.status === 'deploy_failed'
        ? 'failed'
        : jobData.status === 'ci_passed' || jobData.status === 'deploying'
          ? 'active'
          : '';

  return (
    <section className="hud-panel wide" aria-label="CI/CD and cloud deployment">
      <div className="panel-head">
        <div>
          <h2 className="panel-title">CI/CD Gate &amp; Multi-Cloud Deployment</h2>
          <p className="panel-sub">
            Push to GitHub, run automated checks with self-healing CI debugging, then merge to deploy via OIDC.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button type="button" className="btn sm" onClick={onOpenClouds}>
            <Cloud size={14} /> Cloud Accounts
          </button>
          <button type="button" className="btn sm" disabled={gated} onClick={onDownload}>
            <Download size={14} /> {gated ? 'Locked (CI)' : 'Download .zip'}
          </button>
        </div>
      </div>

      <div className="rel-grid">
        {/* Phase 1 */}
        <div className={`rel-card ${p1}`}>
          <div className="rel-num">Phase 1 · Open PR</div>
          {!config.github_configured && !hasPr ? (
            <>
              <p className="muted" style={{ fontSize: 12.5, margin: 0 }}>
                Connect your GitHub repository with a scoped PAT to open PRs and sync OIDC cloud secrets securely.
              </p>
              <button type="button" className="btn primary sm" onClick={onOpenGithub}>
                <GitPullRequest size={14} /> Connect GitHub
              </button>
            </>
          ) : !hasPr ? (
            <>
              <div className="tabs" style={{ marginBottom: 6 }}>
                <button
                  type="button"
                  className={`tab-btn${!createNewRepo ? ' active' : ''}`}
                  style={{ flex: 1, minHeight: 32, padding: '0 8px' }}
                  onClick={() => setCreateNewRepo(false)}
                >
                  Existing Repo
                </button>
                <button
                  type="button"
                  className={`tab-btn${createNewRepo ? ' active' : ''}`}
                  style={{ flex: 1, minHeight: 32, padding: '0 8px' }}
                  onClick={() => setCreateNewRepo(true)}
                >
                  Create New Repo
                </button>
              </div>
              {createNewRepo && (
                <>
                  <label className="field" style={{ marginBottom: 4 }}>
                    New Repo Name
                    <input
                      value={newRepoName}
                      onChange={(e) => setNewRepoName(e.target.value)}
                      placeholder="my-ml-service"
                    />
                  </label>
                  <label className="check-row" style={{ marginBottom: 4 }}>
                    <input
                      type="checkbox"
                      checked={newRepoPrivate}
                      onChange={(e) => setNewRepoPrivate(e.target.checked)}
                    />
                    Create as private repository
                  </label>
                  <div className="faint" style={{ fontSize: 10.5, marginBottom: 4 }}>
                    Tests, hardened docker-sandbox &amp; GHCR run immediately. Cloud deploy requires OIDC trust for the new repo.
                  </div>
                </>
              )}
              <label className="field" style={{ marginBottom: 4 }}>
                Branch
                <input value={branch} onChange={(e) => setBranch(e.target.value)} />
              </label>
              <label className="field" style={{ marginBottom: 4 }}>
                PR Title
                <input value={title} onChange={(e) => setTitle(e.target.value)} />
              </label>
              <label className="check-row" style={{ marginBottom: 2 }}>
                <input type="checkbox" checked={gateOnCi} onChange={(e) => setGateOnCi(e.target.checked)} />
                Gate download until CI passes
              </label>
              <label className="check-row" style={{ marginBottom: 2 }}>
                <input type="checkbox" checked={autoDebug} onChange={(e) => setAutoDebug(e.target.checked)} />
                Auto-debug failing CI checks
              </label>
              <label className="check-row" style={{ marginBottom: 2 }}>
                <input type="checkbox" checked={autoMergeDeploy} onChange={(e) => setAutoMergeDeploy(e.target.checked)} />
                Auto-merge &amp; deploy once CI passes
              </label>
              <label className="check-row" style={{ marginBottom: 4 }}>
                <input type="checkbox" checked={syncCloud} onChange={(e) => setSyncCloud(e.target.checked)} />
                Sync linked cloud OIDC config
              </label>
              <label className="check-row">
                <input type="checkbox" checked={confirmPush} onChange={(e) => setConfirmPush(e.target.checked)} />
                Confirm push to {createNewRepo ? (newRepoName.trim() || 'new repo') : config.github_repo}
              </label>
              <button
                type="button"
                className="btn primary sm"
                disabled={deployBusy || !confirmPush || (createNewRepo && !newRepoName.trim())}
                onClick={() =>
                  onPushPr({
                    branch,
                    title,
                    gateOnCi,
                    autoDebug,
                    autoMergeDeploy,
                    syncCloud,
                    createNewRepo,
                    newRepoName,
                    newRepoPrivate,
                  })
                }
              >
                {deployBusy ? <Loader2 size={14} className="spin" /> : <GitPullRequest size={14} />}
                {createNewRepo ? 'Create Repo & Open PR' : 'Push & Open PR'}
              </button>
            </>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ fontSize: 13 }}>
                PR <strong>{jobData.pr_number ? `#${jobData.pr_number}` : 'Open'}</strong> on{' '}
                <code>{jobData.target_repo || config.github_repo}</code> · <code>{jobData.branch_name}</code>
              </div>
              <a className="btn sm" href={jobData.pr_url || '#'} target="_blank" rel="noopener noreferrer">
                <ExternalLink size={13} /> View Pull Request
              </a>
            </div>
          )}
        </div>

        {/* Phase 2 */}
        <div className={`rel-card ${p2}`}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div className="rel-num">Phase 2 · Watch CI</div>
            {jobData.branch_name && jobData.status !== 'deployed' && (
              <button type="button" className="btn sm" onClick={onRefreshCi}>
                <RefreshCw size={12} /> Refresh
              </button>
            )}
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            {(jobData.ci_summary || []).length > 0 ? (
              jobData.ci_summary.map((chk, idx) => (
                <div key={`${chk.name}-${idx}`} className="ci-row">
                  <span style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                    {!chk.conclusion ? (
                      <Loader2 size={13} className="spin" color="var(--accent)" />
                    ) : chk.conclusion === 'success' ? (
                      <Check size={13} color="#10b981" />
                    ) : (
                      <X size={13} color="#ef4444" />
                    )}
                    {chk.name}
                  </span>
                  <span className="muted" style={{ fontSize: 11 }}>
                    {chk.conclusion || chk.status}
                  </span>
                </div>
              ))
            ) : (
              <p className="muted" style={{ fontSize: 12, margin: 0 }}>
                {hasPr ? 'Waiting for GitHub Actions run…' : 'Open a PR in Phase 1 to trigger workflow checks.'}
              </p>
            )}
          </div>
          {jobData.ci_run_url && (
            <a className="btn sm" href={jobData.ci_run_url} target="_blank" rel="noopener noreferrer">
              <ExternalLink size={13} /> Open Actions Run
            </a>
          )}
          {jobData.status === 'ci_failed' && jobData.branch_name && usedDbg < maxDbg && (
            <button type="button" className="btn primary sm" disabled={debugBusy} onClick={onAutoDebug}>
              {debugBusy ? <Loader2 size={13} className="spin" /> : <Wrench size={13} />}
              Auto-Debug Failed CI ({usedDbg}/{maxDbg})
            </button>
          )}
          {dbgHist.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              {dbgHist.slice(-3).map((entry, idx) => (
                <div key={idx} className="ci-row" style={{ fontSize: 11 }}>
                  <span>
                    {entry.source === 'github_ci' ? 'CI' : entry.source === 'github_deploy' ? 'DEP' : 'SBX'} #{entry.attempt} · {entry.error_type}
                  </span>
                  <span className={entry.resolved ? '' : 'muted'} style={entry.resolved ? { color: '#6ee7b7' } : undefined}>
                    {entry.resolved ? 'RESOLVED' : 'PATCHED'}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Phase 3 */}
        <div className={`rel-card ${p3}`}>
          <div className="rel-num">Phase 3 · Merge &amp; Deploy</div>
          <p className="muted" style={{ fontSize: 12.5, margin: 0 }}>
            {jobData.status === 'deployed'
              ? 'Main deployment workflow succeeded and live health checks passed.'
              : jobData.status === 'deploying'
                ? 'PR merged — monitoring post-merge container build & cloud deploy…'
                : jobData.status === 'ci_passed'
                  ? 'All PR checks passed! Merge & trigger your cloud OIDC deployment.'
                  : jobData.status === 'deploy_failed'
                    ? 'Post-merge deployment workflow failed — retry to auto-fix permissions, sync cloud config, patch code, and re-deploy.'
                    : 'Merge unlocks once every GitHub Actions check passes.'}
          </p>
          {jobData.status === 'ci_passed' && jobData.pr_number && (
            <button type="button" className="btn primary sm" disabled={mergeBusy} onClick={onMergeDeploy}>
              {mergeBusy ? <Loader2 size={13} className="spin" /> : <Cloud size={13} />}
              Merge PR &amp; Deploy
            </button>
          )}
          {jobData.status === 'deploy_failed' && usedDbg < maxDbg && (
            <button type="button" className="btn primary sm" disabled={debugBusy} onClick={onDeployDebug}>
              {debugBusy ? <Loader2 size={13} className="spin" /> : <Wrench size={13} />}
              Retry &amp; Auto-Fix Deploy ({usedDbg}/{maxDbg})
            </button>
          )}
          <span
            className={`badge ${
              ['awaiting_ci', 'ci_passed', 'ci_failed', 'deploying', 'deployed', 'deploy_failed'].includes(jobData.status)
                ? jobData.status
                : ''
            }`}
            style={{ alignSelf: 'flex-start' }}
          >
            {['awaiting_ci', 'ci_passed', 'ci_failed', 'deploying', 'deployed', 'deploy_failed'].includes(jobData.status)
              ? BADGE_LABELS[jobData.status] || jobData.status
              : 'not deployed'}
          </span>
        </div>
      </div>
    </section>
  );
}

/* ─── Step 5: Done ─── */
export function StepDone({
  jobData,
  onDownload,
  onNewRun,
}: {
  jobData: JobStatusResponse;
  onDownload: () => void;
  onNewRun: () => void;
}) {
  const gated = Boolean(jobData.ci_gate_active && jobData.ci_status !== 'passed' && jobData.status !== 'deployed');
  const score = Math.round((Number(jobData.diff_report?.judge_score) || 0) * 100);
  return (
    <section className="hud-panel" style={{ maxWidth: 680, textAlign: 'center' }}>
      <div style={{ display: 'inline-grid', placeItems: 'center', width: 52, height: 52, borderRadius: 16, background: 'rgba(16,185,129,0.16)', border: '1px solid rgba(16,185,129,0.45)', marginBottom: 10 }}>
        <Check size={24} color="#10b981" />
      </div>
      <h2 className="panel-title">
        {jobData.status === 'deployed' ? 'Live Cloud Deployment Complete' : 'Production Repository Packaged'}
      </h2>
      <p className="panel-sub" style={{ maxWidth: 500, margin: '6px auto 16px' }}>
        Job <code>{jobData.job_id}</code> ({jobData.pipeline_mode.toUpperCase()}) generated{' '}
        <strong>{jobData.generated_files.length}</strong> files with a Judge score of <strong>{score}%</strong>.
      </p>
      <div style={{ display: 'flex', gap: 10, justifyContent: 'center', flexWrap: 'wrap' }}>
        <button type="button" className="btn primary" disabled={gated} onClick={onDownload}>
          <Download size={15} /> {gated ? 'Download Locked (Awaiting CI)' : 'Download .zip Archive'}
        </button>
        {jobData.pr_url && (
          <a className="btn" href={jobData.pr_url} target="_blank" rel="noopener noreferrer">
            <ExternalLink size={14} /> View PR
          </a>
        )}
        <button type="button" className="btn" onClick={onNewRun}>
          <RotateCcw size={14} /> New Pipeline Run
        </button>
      </div>
    </section>
  );
}
