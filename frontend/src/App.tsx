import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Box,
  Check,
  Cloud,
  Compass,
  Eye,
  EyeOff,
  FlaskConical,
  FolderKanban,
  GitPullRequest,
  KeyRound,
  RotateCcw,
  Sparkles,
} from 'lucide-react';

import {
  AuthModal,
  CloudModal,
  GithubModal,
  JobsDrawer,
  LlmModal,
  MonitoringModal,
  VerifyModal,
} from '@/components/Modals';
import { PipelineProgressBar } from '@/components/PipelineProgressBar';
import {
  StepBuildDock,
  StepDone,
  StepJudgeCode,
  StepRelease,
  StepUpload,
} from '@/components/StepPanels';
import { apiJson, deleteJson, postJson } from '@/lib/api';
import {
  PREVIEWABLE_STATUSES,
  STEPS,
  computeStageStates,
  formatBytes,
} from '@/lib/constants';
import type {
  CloudAccountInfo,
  DeployTarget,
  FilePreviewResponse,
  JobStatusResponse,
  JobSummary,
  PipelineConfig,
  PipelineMode,
  StageId,
  ToastItem,
} from '@/types';

const DEFAULT_CONFIG: PipelineConfig = { github_configured: false };
const PipelineScene3D = lazy(() =>
  import('@/scene/PipelineScene3D').then((m) => ({ default: m.PipelineScene3D })),
);

export default function App() {
  const [config, setConfig] = useState<PipelineConfig>(DEFAULT_CONFIG);
  const [cloudAccounts, setCloudAccounts] = useState<CloudAccountInfo[]>([]);
  const [jobs, setJobs] = useState<JobSummary[]>([]);

  const [mode, setMode] = useState<PipelineMode>('mlops');
  const [currentStep, setCurrentStep] = useState<number>(1);
  const [maxUnlockedStep, setMaxUnlockedStep] = useState<number>(1);
  const [hudHidden, setHudHidden] = useState<boolean>(false);
  const [cameraResetKey, setCameraResetKey] = useState<number>(0);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [appName, setAppName] = useState<string>('');
  const [selectedTargets, setSelectedTargets] = useState<Set<DeployTarget>>(
    () => new Set(['ghcr', 'azure']),
  );
  const [enableSandbox, setEnableSandbox] = useState<boolean>(true);
  const [uploading, setUploading] = useState<boolean>(false);

  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobData, setJobData] = useState<JobStatusResponse | null>(null);
  const [selectedStage, setSelectedStage] = useState<StageId>('ingest');
  const [elapsed, setElapsed] = useState<string>('00:00');
  const startedAtRef = useRef<number | null>(null);
  const sseRef = useRef<EventSource | null>(null);
  const jobPollRef = useRef<number | null>(null);
  const ciPollRef = useRef<number | null>(null);

  const [activeFile, setActiveFile] = useState<string | null>(null);
  const [fileContent, setFileContent] = useState<string>('');
  const [fileMeta, setFileMeta] = useState<string>('');
  const [fileBinary, setFileBinary] = useState<boolean>(false);
  const [fileLoading, setFileLoading] = useState<boolean>(false);

  const [deployBusy, setDeployBusy] = useState(false);
  const [debugBusy, setDebugBusy] = useState(false);
  const [mergeBusy, setMergeBusy] = useState(false);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [llmOpen, setLlmOpen] = useState(false);
  const [ghOpen, setGhOpen] = useState(false);
  const [cloudOpen, setCloudOpen] = useState(false);
  const [authOpen, setAuthOpen] = useState(false);
  const [monOpen, setMonOpen] = useState(false);
  const [verifyOpen, setVerifyOpen] = useState(false);

  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const toastSeq = useRef(0);

  const notify = useCallback((message: string, kind: 'info' | 'ok' | 'err' = 'info') => {
    const id = ++toastSeq.current;
    setToasts((prev) => [...prev.slice(-3), { id, message, kind }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3400);
  }, []);

  const stopSse = useCallback(() => {
    if (sseRef.current) {
      sseRef.current.close();
      sseRef.current = null;
    }
    if (jobPollRef.current !== null) {
      window.clearInterval(jobPollRef.current);
      jobPollRef.current = null;
    }
  }, []);

  const stopCiPoll = useCallback(() => {
    if (ciPollRef.current !== null) {
      window.clearInterval(ciPollRef.current);
      ciPollRef.current = null;
    }
  }, []);

  useEffect(() => {
    document.documentElement.dataset.mode = mode;
  }, [mode]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setDrawerOpen(false);
        setLlmOpen(false);
        setGhOpen(false);
        setCloudOpen(false);
        setAuthOpen(false);
        setMonOpen(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // Elapsed build timer
  useEffect(() => {
    if (!jobData || !['queued', 'running'].includes(jobData.status)) {
      return;
    }
    if (!startedAtRef.current) startedAtRef.current = Date.now();
    const id = window.setInterval(() => {
      const secs = Math.max(0, Math.floor((Date.now() - (startedAtRef.current || Date.now())) / 1000));
      const m = String(Math.floor(secs / 60)).padStart(2, '0');
      const s = String(secs % 60).padStart(2, '0');
      setElapsed(`${m}:${s}`);
    }, 1000);
    return () => window.clearInterval(id);
  }, [jobData?.status]);

  const refreshConfigAndData = useCallback(async () => {
    try {
      const cfg = await apiJson<PipelineConfig>('/api/v1/pipeline/config');
      setConfig(cfg);
      if (cfg.sandbox_default !== undefined) setEnableSandbox(Boolean(cfg.sandbox_default));
    } catch {
      // ignore initial error
    }
    try {
      const list = await apiJson<JobSummary[]>('/api/v1/pipeline/jobs');
      setJobs(list);
    } catch {
      setJobs([]);
    }
    try {
      const cl = await apiJson<{ accounts: CloudAccountInfo[] }>('/api/v1/cloud/accounts');
      setCloudAccounts(cl.accounts || []);
    } catch {
      setCloudAccounts([]);
    }
  }, []);

  useEffect(() => {
    void refreshConfigAndData();
    return () => {
      stopSse();
      stopCiPoll();
    };
  }, [refreshConfigAndData, stopSse, stopCiPoll]);

  const loadFile = useCallback(async (jobId: string, path: string) => {
    setActiveFile(path);
    setFileLoading(true);
    try {
      const encoded = path.split('/').map(encodeURIComponent).join('/');
      const data = await apiJson<FilePreviewResponse>(`/api/v1/pipeline/jobs/${encodeURIComponent(jobId)}/files/${encoded}`);
      setFileContent(data.content);
      setFileBinary(Boolean(data.is_binary));
      const lines = data.content.split('\n').length;
      setFileMeta(`${path} · ${lines} lines · ${formatBytes(data.bytes)}${data.is_binary ? ' (binary)' : ''}`);
    } catch (e) {
      setFileContent(e instanceof Error ? e.message : 'Failed to load file.');
      setFileBinary(true);
      setFileMeta(`${path} · error`);
    } finally {
      setFileLoading(false);
    }
  }, []);

  const syncJobState = useCallback(
    async (jobId: string, jumpToNaturalStep = false) => {
      const data = await apiJson<JobStatusResponse>(`/api/v1/pipeline/jobs/${encodeURIComponent(jobId)}`);
      setJobData(data);
      setMode(data.pipeline_mode === 'llmops' ? 'llmops' : 'mlops');
      if (data.current_stage) {
        const s = data.current_stage as StageId;
        if (['ingest', 'refactor', 'validate', 'repair', 'judge', 'sandbox', 'debug', 'package', 'ci_cd', 'done'].includes(s)) {
          setSelectedStage(s);
        }
      }
      if (PREVIEWABLE_STATUSES.has(data.status)) {
        setMaxUnlockedStep(5);
        if (data.generated_files.length > 0 && !activeFile) {
          const preferred =
            data.generated_files.find((f) => f === 'app/main.py') ||
            data.generated_files.find((f) => f.endsWith('.py')) ||
            data.generated_files[0];
          void loadFile(jobId, preferred);
        }
      } else {
        setMaxUnlockedStep((prev) => Math.max(prev, 2));
      }
      if (jumpToNaturalStep) {
        if (data.status === 'deployed') setCurrentStep(5);
        else if (['awaiting_ci', 'ci_passed', 'ci_failed', 'deploying', 'deploy_failed'].includes(data.status)) setCurrentStep(4);
        else if (PREVIEWABLE_STATUSES.has(data.status)) setCurrentStep(3);
        else setCurrentStep(2);
      }
      return data;
    },
    [activeFile, loadFile],
  );

  const watchCiStatus = useCallback(
    (jobId: string, intervalMs = 5000) => {
      stopCiPoll();
      const finishIfDone = (data: JobStatusResponse) => {
        if (!['awaiting_ci', 'deploying', 'deploy_failed'].includes(data.status)) {
          stopCiPoll();
          if (data.status === 'ci_passed') notify('All GitHub Actions checks passed!', 'ok');
          else if (data.status === 'deployed') {
            notify('Live cloud deployment verified!', 'ok');
            setCurrentStep(5);
          } else if (data.status === 'ci_failed') {
            notify('CI check failed — Auto-Debug available.', 'err');
          }
          return true;
        }
        return false;
      };
      ciPollRef.current = window.setInterval(async () => {
        try {
          await apiJson(`/api/v1/pipeline/jobs/${encodeURIComponent(jobId)}/ci-status`);
          const next = await syncJobState(jobId, false);
          finishIfDone(next);
        } catch {
          // keep polling briefly
        }
      }, intervalMs);
    },
    [notify, stopCiPoll, syncJobState],
  );

  const openJob = useCallback(
    async (jobId: string) => {
      stopSse();
      stopCiPoll();
      setActiveJobId(jobId);
      setActiveFile(null);
      setFileContent('');
      setHudHidden(false);
      try {
        const data = await syncJobState(jobId, true);
        if (['queued', 'running'].includes(data.status)) {
          startedAtRef.current = Date.now();
          let finishing = false;
          const handleFinished = async () => {
            if (finishing) return;
            finishing = true;
            stopSse();
            const latest = await syncJobState(jobId, false);
            void refreshConfigAndData();
            if (PREVIEWABLE_STATUSES.has(latest.status)) {
              const scorePct = Math.round((Number(latest.diff_report?.judge_score) || 0) * 100);
              notify(`Build complete — Judge ${scorePct}% (${latest.generated_files.length} files).`, 'ok');
              setCurrentStep(3);
            } else if (latest.status === 'failed') {
              notify(`Build failed: ${latest.error || 'see logs'}`, 'err');
            }
          };

          const applyLiveUpdate = (evt: Event) => {
            try {
              const raw = (evt as MessageEvent).data;
              if (!raw) return;
              const payload = JSON.parse(raw) as {
                status?: string;
                current_stage?: string;
                stage_logs?: string[];
                error?: string | null;
              };
              setJobData((prev) =>
                prev && prev.job_id === jobId
                  ? {
                      ...prev,
                      status: payload.status || prev.status,
                      current_stage: payload.current_stage || prev.current_stage,
                      stage_logs: payload.stage_logs || prev.stage_logs,
                      error: payload.error ?? prev.error,
                    }
                  : prev,
              );
              if (payload.current_stage) {
                const st = payload.current_stage as StageId;
                if (['ingest', 'refactor', 'validate', 'repair', 'judge', 'sandbox', 'debug', 'package', 'ci_cd', 'done'].includes(st)) {
                  setSelectedStage(st);
                }
              }
              if (payload.status && !['queued', 'running'].includes(payload.status)) {
                void handleFinished();
              }
            } catch {
              void syncJobState(jobId, false).then((latest) => {
                if (!['queued', 'running'].includes(latest.status)) void handleFinished();
              });
            }
          };

          const es = new EventSource(`/api/v1/pipeline/jobs/${encodeURIComponent(jobId)}/events`);
          sseRef.current = es;
          es.addEventListener('update', applyLiveUpdate);
          es.addEventListener('stage', applyLiveUpdate);
          es.addEventListener('complete', () => {
            void handleFinished();
          });
          es.onmessage = applyLiveUpdate;
          es.onerror = () => {
            es.close();
            sseRef.current = null;
          };

          // Safety fallback poll in case SSE is buffered/interrupted by proxy
          jobPollRef.current = window.setInterval(() => {
            void syncJobState(jobId, false).then((latest) => {
              if (!['queued', 'running'].includes(latest.status)) {
                void handleFinished();
              }
            });
          }, 1500);
        } else if (['awaiting_ci', 'ci_failed', 'deploying', 'deploy_failed'].includes(data.status)) {
          // Immediately reconcile with live GitHub Actions (picks up manual re-runs on GitHub).
          void apiJson(`/api/v1/pipeline/jobs/${encodeURIComponent(jobId)}/ci-status`)
            .then(() => syncJobState(jobId, false))
            .then((latest) => {
              if (latest.status === 'deployed') {
                notify('Live cloud deployment verified!', 'ok');
                setCurrentStep(5);
              } else if (['awaiting_ci', 'deploying'].includes(latest.status)) {
                watchCiStatus(jobId, 5000);
              } else if (latest.status === 'deploy_failed') {
                watchCiStatus(jobId, 15000);
              }
            })
            .catch(() => {
              if (['awaiting_ci', 'deploying'].includes(data.status)) watchCiStatus(jobId, 5000);
            });
        }
      } catch (e) {
        notify(e instanceof Error ? e.message : 'Failed to load job', 'err');
      }
    },
    [notify, refreshConfigAndData, stopCiPoll, stopSse, syncJobState, watchCiStatus],
  );

  const toggleTarget = useCallback((t: DeployTarget) => {
    setSelectedTargets((prev) => {
      const next = new Set(prev);
      if (next.has(t)) {
        if (next.size > 1) next.delete(t);
      } else {
        next.add(t);
      }
      return next;
    });
  }, []);

  const launchRun = async () => {
    if (!selectedFile) return;
    if (config.auth_mode === 'required' && !config.authenticated) {
      setAuthOpen(true);
      notify('Please sign in first.', 'info');
      return;
    }
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append('file', selectedFile);
      if (appName.trim()) fd.append('app_name', appName.trim());
      fd.append('pipeline_mode', mode);
      fd.append('deploy_targets', Array.from(selectedTargets).join(','));
      fd.append('enable_sandbox', enableSandbox ? 'true' : 'false');
      const res = await fetch('/api/v1/pipeline/upload', { method: 'POST', body: fd });
      if (!res.ok) {
        let msg = `HTTP ${res.status}`;
        try {
          const b = (await res.json()) as { detail?: string };
          if (b?.detail) msg = b.detail;
        } catch {
          // ignore
        }
        throw new Error(msg);
      }
      const created = (await res.json()) as { job_id: string };
      notify(`Started ${mode.toUpperCase()} job ${created.job_id}`, 'ok');
      setElapsed('00:00');
      startedAtRef.current = Date.now();
      await openJob(created.job_id);
      void refreshConfigAndData();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Upload failed', 'err');
    } finally {
      setUploading(false);
    }
  };

  const deleteJob = async (jobId: string) => {
    try {
      await deleteJson(`/api/v1/pipeline/jobs/${encodeURIComponent(jobId)}`);
      setJobs((prev) => prev.filter((j) => j.job_id !== jobId));
      if (activeJobId === jobId) {
        stopSse();
        stopCiPoll();
        setActiveJobId(null);
        setJobData(null);
        setCurrentStep(1);
        setMaxUnlockedStep(1);
      }
      notify(`Deleted job ${jobId}`, 'info');
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Delete failed', 'err');
    }
  };

  const downloadZip = () => {
    if (!activeJobId) return;
    window.location.href = `/api/v1/pipeline/jobs/${encodeURIComponent(activeJobId)}/download`;
  };

  const copyActiveFile = async () => {
    if (!fileContent) return;
    await navigator.clipboard.writeText(fileContent);
    notify('Copied file to clipboard.', 'ok');
  };

  const downloadSingleFile = () => {
    if (!activeFile || !fileContent) return;
    const blob = new Blob([fileContent], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.split('/').pop() || 'file.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  const pushPr = async (opts: {
    branch: string;
    title: string;
    gateOnCi: boolean;
    autoDebug: boolean;
    autoMergeDeploy: boolean;
    syncCloud: boolean;
    createNewRepo: boolean;
    newRepoName: string;
    newRepoPrivate: boolean;
  }) => {
    if (!activeJobId) return;
    setDeployBusy(true);
    try {
      const res = await postJson<{ target_repo?: string; message?: string }>(
        `/api/v1/pipeline/jobs/${encodeURIComponent(activeJobId)}/deploy`,
        {
          confirm: true,
          branch_name: opts.branch,
          pr_title: opts.title,
          gate_on_ci: opts.gateOnCi,
          auto_debug: opts.autoDebug,
          auto_merge_deploy: opts.autoMergeDeploy,
          sync_cloud_config: opts.syncCloud,
          create_new_repo: opts.createNewRepo,
          new_repo_name: opts.createNewRepo ? opts.newRepoName.trim() : undefined,
          new_repo_private: opts.newRepoPrivate,
        },
      );
      notify(res.message || `PR created on ${res.target_repo || 'GitHub'} — watching Actions!`, 'ok');
      await syncJobState(activeJobId, false);
      watchCiStatus(activeJobId);
    } catch (e) {
      notify(e instanceof Error ? e.message : 'PR deploy failed', 'err');
    } finally {
      setDeployBusy(false);
    }
  };

  const refreshCi = async () => {
    if (!activeJobId) return;
    try {
      await apiJson(`/api/v1/pipeline/jobs/${encodeURIComponent(activeJobId)}/ci-status`);
      await syncJobState(activeJobId, false);
    } catch (e) {
      notify(e instanceof Error ? e.message : 'CI refresh failed', 'err');
    }
  };

  const autoDebugCi = async () => {
    if (!activeJobId) return;
    setDebugBusy(true);
    try {
      const res = await postJson<{ message: string }>(`/api/v1/pipeline/jobs/${encodeURIComponent(activeJobId)}/ci-debug`, {});
      notify(res.message || 'Auto-debug patch pushed.', 'ok');
      await syncJobState(activeJobId, false);
      watchCiStatus(activeJobId);
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Auto-debug failed', 'err');
    } finally {
      setDebugBusy(false);
    }
  };

  const retryAndDebugDeploy = async () => {
    if (!activeJobId) return;
    setDebugBusy(true);
    try {
      const res = await postJson<{ status?: string; message: string }>(
        `/api/v1/pipeline/jobs/${encodeURIComponent(activeJobId)}/deploy-debug`,
        {},
      );
      notify(res.message || 'Deploy retry started.', res.status === 'deploy_failed' ? 'err' : 'ok');
      await syncJobState(activeJobId, false);
      if (res.status !== 'deploy_failed') {
        watchCiStatus(activeJobId);
      }
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Deploy auto-fix failed', 'err');
    } finally {
      setDebugBusy(false);
    }
  };

  const mergeAndDeploy = async () => {
    if (!activeJobId) return;
    setMergeBusy(true);
    try {
      await postJson(`/api/v1/pipeline/jobs/${encodeURIComponent(activeJobId)}/complete`, {
        confirm: true,
        merge_pr: true,
      });
      notify('PR merged — tracking cloud deployment!', 'ok');
      await syncJobState(activeJobId, false);
      watchCiStatus(activeJobId);
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Merge failed', 'err');
    } finally {
      setMergeBusy(false);
    }
  };

  const resetNewRun = () => {
    stopSse();
    stopCiPoll();
    setActiveJobId(null);
    setJobData(null);
    setSelectedFile(null);
    setActiveFile(null);
    setFileContent('');
    setCurrentStep(1);
    setMaxUnlockedStep(1);
    setHudHidden(false);
  };

  const { states: stageStates, pct } = useMemo(
    () =>
      computeStageStates(
        jobData?.current_stage || 'ingest',
        jobData?.stage_logs || [],
        jobData?.ci_status,
        jobData?.status,
      ),
    [jobData?.current_stage, jobData?.stage_logs, jobData?.ci_status, jobData?.status],
  );

  const linkedClouds = cloudAccounts.filter((a) => a.connected).length;
  const stepperPct = ((Math.max(currentStep, 1) - 1) / (STEPS.length - 1)) * 100;

  return (
    <div className="app-shell" data-mode={mode}>
      {/* Live Interactive 3D WebGL LangGraph Pipeline (lazy-loaded so HUD is instant) */}
      <Suspense fallback={<div className={`scene-fallback ${mode}`} aria-hidden="true" />}>
        <PipelineScene3D
          mode={mode}
          stageStates={stageStates}
          selectedStage={selectedStage}
          currentStep={currentStep}
          hudHidden={hudHidden}
          cameraResetKey={cameraResetKey}
          onSelectStage={(id) => {
            setSelectedStage(id);
            if (currentStep === 1 && jobData) {
              setCurrentStep(2);
            }
          }}
        />
      </Suspense>

      {/* Floating Glass Control Plane HUD */}
      <div className="hud-layer">
        <header className="hud-top">
          <div className="command-bar">
            <div className="brand-cluster">
              <div className="brand-mark" aria-hidden="true">
                {mode === 'llmops' ? <Sparkles size={17} /> : <Box size={17} />}
              </div>
              <div style={{ minWidth: 0 }}>
                <div className="brand-title">
                  ipynb-to-mlops-agent
                  <span className="mode-chip">{mode === 'llmops' ? 'LLMOps 3D' : 'MLOps 3D'}</span>
                </div>
                <div className="brand-sub">Autonomous AI Refactoring, Self-Healing Sandbox &amp; Multi-Cloud OIDC Control Plane</div>
              </div>
            </div>

            <div className="pill-strip">
              <button type="button" className="pill-btn" onClick={() => setDrawerOpen(true)}>
                <FolderKanban size={13} /> Jobs ({jobs.length})
              </button>
              <button
                type="button"
                className={`pill-btn${config.llm_configured ? ' connected' : ''}`}
                title={config.llm_configured ? `LLM: ${config.llm_model}` : 'Configure LLM'}
                onClick={() => setLlmOpen(true)}
              >
                <span className={`dot-live${config.llm_configured ? ' ok' : ' warn'}`} />
                <span className="pill-text">
                  {config.llm_configured ? `${config.llm_model}` : 'Configure LLM'}
                </span>
              </button>
              <button
                type="button"
                className={`pill-btn${config.github_configured ? ' connected' : ''}`}
                title={config.github_configured ? (config.github_repo || 'GitHub') : 'Connect GitHub'}
                onClick={() => setGhOpen(true)}
              >
                <GitPullRequest size={13} />
                <span className="pill-text">
                  {config.github_configured
                    ? (config.github_repo || '').split('/').pop() || config.github_repo
                    : 'GitHub'}
                </span>
              </button>
              <button
                type="button"
                className={`pill-btn${linkedClouds ? ' connected' : ''}`}
                onClick={() => setCloudOpen(true)}
              >
                <Cloud size={13} />
                {linkedClouds ? `Clouds (${linkedClouds})` : 'Clouds'}
              </button>
              <button type="button" className="pill-btn" onClick={() => setMonOpen(true)}>
                <Activity size={13} /> Monitoring
              </button>
              <button type="button" className="pill-btn" onClick={() => setVerifyOpen(true)}>
                <FlaskConical size={13} /> Verify
              </button>
              {(config.auth_mode === 'required' || config.tenant_id) && (
                <button
                  type="button"
                  className={`pill-btn${config.authenticated ? ' connected' : ''}`}
                  onClick={() => setAuthOpen(true)}
                >
                  <KeyRound size={13} />
                  {config.authenticated ? `@${config.display_name || config.tenant_id}` : 'Sign In'}
                </button>
              )}
              <a className="pill-link" href="/docs" target="_blank" rel="noopener noreferrer">
                API
              </a>
            </div>
          </div>

          <nav className="stepper-shell" aria-label="Pipeline steps">
            <div className="stepper-track">
              <div className="stepper-fill" style={{ width: `${stepperPct}%` }} />
            </div>
            {STEPS.map((step) => {
              const disabled = step.id > maxUnlockedStep;
              const isActive = currentStep === step.id && !hudHidden;
              const isDone =
                (step.id === 1 && Boolean(activeJobId)) ||
                (step.id === 2 && Boolean(jobData && PREVIEWABLE_STATUSES.has(jobData.status))) ||
                (step.id === 4 && jobData?.status === 'deployed');
              return (
                <button
                  key={step.id}
                  type="button"
                  disabled={disabled}
                  className={`step-tab${isActive ? ' active' : ''}${isDone && !isActive ? ' done' : ''}`}
                  onClick={() => {
                    setHudHidden(false);
                    setCurrentStep(step.id);
                  }}
                >
                  <span className="step-orb">
                    {isDone && !isActive ? <Check size={13} /> : step.id}
                  </span>
                  <span className="step-label">{step.title}</span>
                  <span className="step-sub">{step.sub}</span>
                </button>
              );
            })}
          </nav>

          <PipelineProgressBar
            jobData={jobData}
            stageStates={stageStates}
            elapsed={elapsed}
            enableSandbox={enableSandbox}
            onSelectStage={(id) => {
              setSelectedStage(id);
              if (jobData) {
                setHudHidden(false);
                setCurrentStep(2);
              }
            }}
          />
        </header>

        {!hudHidden && (
          <main className={`hud-stage${currentStep === 2 ? ' step2' : ''}`}>
            {currentStep === 1 && (
              <StepUpload
                mode={mode}
                setMode={setMode}
                selectedFile={selectedFile}
                setSelectedFile={setSelectedFile}
                appName={appName}
                setAppName={setAppName}
                selectedTargets={selectedTargets}
                toggleTarget={toggleTarget}
                enableSandbox={enableSandbox}
                setEnableSandbox={setEnableSandbox}
                uploading={uploading}
                config={config}
                onLaunch={() => void launchRun()}
                onOpenLlm={() => setLlmOpen(true)}
              />
            )}

            {currentStep === 2 && (
              <StepBuildDock
                jobData={jobData}
                stageStates={stageStates}
                pct={pct}
                elapsed={elapsed}
                selectedStage={selectedStage}
                onSelectStage={setSelectedStage}
                onNextStep={() => setCurrentStep(3)}
              />
            )}

            {currentStep === 3 && jobData && (
              <StepJudgeCode
                jobData={jobData}
                fileNames={jobData.generated_files}
                activeFile={activeFile}
                fileContent={fileContent}
                fileMeta={fileMeta}
                fileBinary={fileBinary}
                fileLoading={fileLoading}
                onSelectFile={(p) => activeJobId && void loadFile(activeJobId, p)}
                onDownload={downloadZip}
                onNextStep={() => setCurrentStep(4)}
                onCopyFile={() => void copyActiveFile()}
                onDownloadSingle={downloadSingleFile}
              />
            )}

            {currentStep === 4 && jobData && (
              <StepRelease
                jobData={jobData}
                config={config}
                deployBusy={deployBusy}
                debugBusy={debugBusy}
                mergeBusy={mergeBusy}
                onOpenGithub={() => setGhOpen(true)}
                onOpenClouds={() => setCloudOpen(true)}
                onPushPr={(opts) => void pushPr(opts)}
                onRefreshCi={() => void refreshCi()}
                onAutoDebug={() => void autoDebugCi()}
                onDeployDebug={() => void retryAndDebugDeploy()}
                onMergeDeploy={() => void mergeAndDeploy()}
                onDownload={downloadZip}
              />
            )}

            {currentStep === 5 && jobData && (
              <StepDone jobData={jobData} onDownload={downloadZip} onNewRun={resetNewRun} />
            )}
          </main>
        )}
      </div>

      {/* Floating 3D Controls */}
      <div className="hud-floating-actions">
        <button
          type="button"
          className="pill-btn accent"
          onClick={() => setHudHidden((v) => !v)}
          title={hudHidden ? 'Show Studio HUD' : 'Explore full-screen 3D pipeline'}
        >
          {hudHidden ? <Eye size={14} /> : <EyeOff size={14} />}
          {hudHidden ? 'Show HUD' : '3D Canvas'}
        </button>
        <button
          type="button"
          className="pill-btn"
          onClick={() => setCameraResetKey((k) => k + 1)}
          title="Reset 3D camera"
        >
          <Compass size={14} /> Reset View
        </button>
        {activeJobId && currentStep > 1 && (
          <button type="button" className="pill-btn" onClick={resetNewRun} title="New run">
            <RotateCcw size={13} />
          </button>
        )}
      </div>

      {/* Drawers & Modals */}
      <JobsDrawer
        open={drawerOpen}
        jobs={jobs}
        activeJobId={activeJobId}
        onClose={() => setDrawerOpen(false)}
        onSelect={(id) => void openJob(id)}
        onDelete={(id) => void deleteJob(id)}
        onRefresh={() => void refreshConfigAndData()}
      />
      <LlmModal
        open={llmOpen}
        config={config}
        onClose={() => setLlmOpen(false)}
        onChanged={() => void refreshConfigAndData()}
        notify={notify}
      />
      <GithubModal
        open={ghOpen}
        config={config}
        onClose={() => setGhOpen(false)}
        onChanged={() => void refreshConfigAndData()}
        notify={notify}
      />
      <CloudModal
        open={cloudOpen}
        accounts={cloudAccounts}
        config={config}
        onClose={() => setCloudOpen(false)}
        onChanged={() => void refreshConfigAndData()}
        notify={notify}
      />
      <AuthModal
        open={authOpen}
        config={config}
        onClose={() => setAuthOpen(false)}
        onChanged={() => void refreshConfigAndData()}
        notify={notify}
      />
      <MonitoringModal open={monOpen} onClose={() => setMonOpen(false)} notify={notify} />
      <VerifyModal open={verifyOpen} onClose={() => setVerifyOpen(false)} notify={notify} />

      {/* Toasts */}
      <div className="toast-host" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.kind}`}>
            {t.message}
          </div>
        ))}
      </div>
    </div>
  );
}
