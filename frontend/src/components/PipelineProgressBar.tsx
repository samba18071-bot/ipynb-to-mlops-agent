import type { JobStatusResponse, StageId, StageState } from '@/types';

const BAR_SEGMENTS: Array<{ id: StageId; label: string; weight: number }> = [
  { id: 'ingest', label: 'Ingest', weight: 6 },
  { id: 'refactor', label: 'Refactor', weight: 28 },
  { id: 'validate', label: 'Validate', weight: 8 },
  { id: 'judge', label: 'Judge', weight: 10 },
  { id: 'sandbox', label: 'Sandbox', weight: 12 },
  { id: 'package', label: 'Package', weight: 6 },
  { id: 'ci_cd', label: 'CI/CD', weight: 15 },
  { id: 'done', label: 'Deploy', weight: 15 },
];

function computeOverallProgress(
  jobData: JobStatusResponse | null,
  stageStates: Record<StageId, StageState>,
  enableSandbox: boolean,
): { pct: number; label: string; eta: string; tone: 'idle' | 'running' | 'ok' | 'warn' | 'err' } {
  if (!jobData) {
    return {
      pct: 0,
      label: 'Pipeline Ready',
      eta: enableSandbox ? 'est. ~45–90s to .zip · ~3–5 min to cloud' : 'est. ~20–60s to .zip · ~3–5 min to cloud',
      tone: 'idle',
    };
  }

  const st = jobData.status;
  if (st === 'deployed') {
    return { pct: 100, label: 'Deployed Live', eta: 'Complete', tone: 'ok' };
  }
  if (st === 'deploying') {
    return { pct: 95, label: 'Deploying to Cloud', eta: 'est. ~1.5–2 min left', tone: 'running' };
  }
  if (st === 'deploy_failed') {
    return { pct: 92, label: 'Deploy Failed', eta: 'Check Actions logs', tone: 'err' };
  }
  if (st === 'ci_passed') {
    return { pct: 88, label: 'PR Checks Passed', eta: 'Ready to merge & deploy', tone: 'ok' };
  }
  if (st === 'awaiting_ci') {
    return { pct: 82, label: 'GitHub Actions Running', eta: 'est. ~45–65s left', tone: 'running' };
  }
  if (st === 'ci_failed') {
    return { pct: 80, label: 'CI Check Failed', eta: 'Auto-Debug available', tone: 'err' };
  }
  if (st === 'completed' || st === 'completed_with_warnings') {
    return {
      pct: 70,
      label: st === 'completed' ? 'Package Ready (.zip)' : 'Ready with Warnings',
      eta: 'est. ~2–3 min for CI/CD + cloud deploy',
      tone: st === 'completed' ? 'ok' : 'warn',
    };
  }
  if (st === 'failed') {
    const partial = BAR_SEGMENTS.reduce((sum, seg) => (stageStates[seg.id] === 'done' ? sum + seg.weight : sum), 0);
    return {
      pct: Math.max(8, Math.min(68, partial)),
      label: `Failed at ${jobData.current_stage}`,
      eta: 'Stopped',
      tone: 'err',
    };
  }

  let pct = 0;
  for (const seg of BAR_SEGMENTS) {
    const s = stageStates[seg.id];
    if (s === 'done') pct += seg.weight;
    else if (s === 'active') pct += Math.round(seg.weight * 0.55);
  }
  pct = Math.max(5, Math.min(68, pct));

  const stage = jobData.current_stage || 'ingest';
  const etaMap: Record<string, string> = {
    queued: enableSandbox ? 'est. ~45–90s to .zip' : 'est. ~20–60s to .zip',
    ingest: 'est. ~25–45s left',
    refactor: 'est. ~15–35s left',
    validate: 'est. ~10–25s left',
    repair: 'est. ~20–45s (self-repair)',
    judge: 'est. ~5–20s left',
    sandbox: 'est. ~15–50s left',
    debug: 'est. ~30–60s (auto-debug)',
    package: 'est. < 5s left',
  };

  return {
    pct,
    label: `Running: ${stage}`,
    eta: etaMap[stage] || 'Processing…',
    tone: 'running',
  };
}

export function PipelineProgressBar({
  jobData,
  stageStates,
  elapsed,
  enableSandbox,
  onSelectStage,
}: {
  jobData: JobStatusResponse | null;
  stageStates: Record<StageId, StageState>;
  elapsed: string;
  enableSandbox: boolean;
  onSelectStage: (id: StageId) => void;
}) {
  const { pct, label, eta, tone } = computeOverallProgress(jobData, stageStates, enableSandbox);

  return (
    <div className={`global-progress ${tone}`} role="region" aria-label="Overall pipeline progress">
      <div className="gp-top">
        <div className="gp-left">
          <span className={`gp-dot ${tone}`} aria-hidden="true" />
          <span className="gp-label">{label}</span>
          {jobData && (
            <span className="gp-elapsed tabular">{elapsed}</span>
          )}
        </div>
        <div className="gp-right">
          <span className="gp-eta">{eta}</span>
          <span className="gp-pct tabular">{pct}%</span>
        </div>
      </div>

      <div
        className="gp-track"
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-label={label}
      >
        <div
          className={`gp-fill ${tone}`}
          style={{ width: `${pct}%` }}
        />
      </div>

      <div className="gp-segments">
        {BAR_SEGMENTS.map((seg) => {
          let state: StageState = stageStates[seg.id];
          if (seg.id === 'sandbox' && jobData?.diff_report && !jobData.diff_report.sandbox_executed) state = 'pending';
          else if (jobData?.status === 'deployed') state = 'done';
          else if (seg.id === 'ci_cd' && jobData?.status === 'ci_passed') state = 'done';
          else if (seg.id === 'ci_cd' && jobData?.status === 'awaiting_ci') state = 'active';
          else if (seg.id === 'ci_cd' && jobData?.status === 'ci_failed') state = 'failed';
          else if (seg.id === 'done' && jobData?.status === 'deploying') state = 'active';
          else if (seg.id === 'done' && jobData?.status === 'deploy_failed') state = 'failed';
          return (
            <button
              key={seg.id}
              type="button"
              className={`gp-seg ${state}`}
              style={{ flex: seg.weight }}
              onClick={() => onSelectStage(seg.id)}
              title={`Inspect ${seg.label} stage`}
            >
              {seg.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
