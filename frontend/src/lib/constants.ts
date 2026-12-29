import type { StageId, StageMeta } from '@/types';

export const STEPS = [
  { id: 1, title: 'Upload & Target', sub: 'Artifact & clouds' },
  { id: 2, title: 'Live Build', sub: '3D LangGraph' },
  { id: 3, title: 'Judge & Code', sub: 'Review & verify' },
  { id: 4, title: 'CI/CD & Ship', sub: 'PR & deploy' },
  { id: 5, title: 'Done', sub: 'Summary & zip' },
] as const;

export const STAGES: StageMeta[] = [
  {
    id: 'ingest',
    label: 'ingest',
    short: 'ING',
    desc: 'Parses .ipynb, .pkl (static pickletools), .py, or .zip safely into NotebookIR without executing untrusted code.',
    position: [-7.0, 0.25, 0.35],
    geometry: 'octa',
  },
  {
    id: 'refactor',
    label: 'refactor',
    short: 'REF',
    desc: 'Synthesizes modular FastAPI, training/serving, evaluation, and pytest modules using the configured LLM.',
    position: [-4.8, 1.15, -0.45],
    geometry: 'ico',
  },
  {
    id: 'validate',
    label: 'validate',
    short: 'VAL',
    desc: 'Runs AST syntax validation, import hygiene, secret scanning, and blocked-pattern security rules.',
    position: [-2.55, 0.1, 0.5],
    geometry: 'box',
  },
  {
    id: 'repair',
    label: 'repair',
    short: 'REP',
    desc: 'Bounded self-repair loop (max 3): feeds targeted AST, lint, or Judge feedback back to the LLM.',
    position: [-2.55, -2.05, 1.35],
    geometry: 'torus',
  },
  {
    id: 'judge',
    label: 'judge',
    short: 'JDG',
    desc: '14-check AST/YAML Judge verifying routes, MLflow/LLMOps observability, Docker hardening, and OIDC CI/CD.',
    position: [-0.15, 1.25, -0.5],
    geometry: 'diamond',
  },
  {
    id: 'sandbox',
    label: 'sandbox',
    short: 'SBX',
    desc: 'Executes pytest smoke tests inside an isolated read-only, no-network Docker container.',
    position: [2.25, 0.15, 0.5],
    geometry: 'hex',
  },
  {
    id: 'debug',
    label: 'debug',
    short: 'DBG',
    desc: 'Self-healing debugger: parses tracebacks, patches only failing .py files, re-validates via Judge, and re-tests.',
    position: [2.25, -2.05, 1.35],
    geometry: 'torus',
  },
  {
    id: 'package',
    label: 'package',
    short: 'PKG',
    desc: 'Writes the isolated workspace, diff_report.json, and downloadable .zip archive to object storage.',
    position: [4.55, 1.05, -0.4],
    geometry: 'box',
  },
  {
    id: 'ci_cd',
    label: 'ci_cd',
    short: 'CI',
    desc: 'Orchestrates GitHub Actions PR checks, optional CI auto-debugging, and multi-cloud OIDC deployment workflows.',
    position: [6.45, 0.1, 0.35],
    geometry: 'ico',
  },
  {
    id: 'done',
    label: 'done',
    short: 'LIVE',
    desc: 'All stages finished — download the archive or manage your live deployed service.',
    position: [8.15, 0.85, -0.2],
    geometry: 'sphere',
  },
];

export const STAGE_IDS: StageId[] = STAGES.map((s) => s.id);

export const PIPELINE_EDGES: Array<{ from: StageId; to: StageId; kind: 'main' | 'repair' | 'debug' }> = [
  { from: 'ingest', to: 'refactor', kind: 'main' },
  { from: 'refactor', to: 'validate', kind: 'main' },
  { from: 'validate', to: 'judge', kind: 'main' },
  { from: 'validate', to: 'repair', kind: 'repair' },
  { from: 'repair', to: 'validate', kind: 'repair' },
  { from: 'judge', to: 'sandbox', kind: 'main' },
  { from: 'judge', to: 'repair', kind: 'repair' },
  { from: 'sandbox', to: 'package', kind: 'main' },
  { from: 'sandbox', to: 'debug', kind: 'debug' },
  { from: 'debug', to: 'sandbox', kind: 'debug' },
  { from: 'package', to: 'ci_cd', kind: 'main' },
  { from: 'ci_cd', to: 'done', kind: 'main' },
];

export const PREVIEWABLE_STATUSES = new Set([
  'completed',
  'completed_with_warnings',
  'awaiting_ci',
  'ci_passed',
  'ci_failed',
  'deploying',
  'deployed',
  'deploy_failed',
]);

export const BADGE_LABELS: Record<string, string> = {
  completed_with_warnings: 'warnings',
  awaiting_ci: 'awaiting ci',
  ci_passed: 'ci passed',
  ci_failed: 'ci failed',
  deploying: 'deploying',
  deployed: 'deployed',
  deploy_failed: 'deploy failed',
};

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

export function extTag(path: string): { label: string; tone: 'py' | 'yml' | 'dkr' | 'json' | 'bin' | 'txt' } {
  const lower = path.toLowerCase();
  if (lower.endsWith('dockerfile')) return { label: 'DKR', tone: 'dkr' };
  if (lower.endsWith('.yml') || lower.endsWith('.yaml')) return { label: 'YML', tone: 'yml' };
  if (lower.endsWith('.py')) return { label: 'PY', tone: 'py' };
  if (lower.endsWith('.json')) return { label: 'JSON', tone: 'json' };
  if (lower.endsWith('.pkl')) return { label: 'BIN', tone: 'bin' };
  return { label: 'TXT', tone: 'txt' };
}

export function computeStageStates(
  currentStage: string,
  stageLogs: string[],
  ciStatus: string | null | undefined,
  statusOverride: string | null | undefined,
): { states: Record<StageId, 'pending' | 'active' | 'done' | 'failed'>; pct: number } {
  const seen = new Set<StageId>();
  for (const line of stageLogs || []) {
    const prefix = String(line).split(':')[0].trim() as StageId;
    if (STAGE_IDS.includes(prefix)) seen.add(prefix);
  }
  const isComplete = ['completed', 'completed_with_warnings', 'ci_passed', 'deployed'].includes(statusOverride || '');
  const isFailed = statusOverride === 'failed';

  const states = {} as Record<StageId, 'pending' | 'active' | 'done' | 'failed'>;
  let doneCount = 0;

  for (const stage of STAGES) {
    let state: 'pending' | 'active' | 'done' | 'failed' = 'pending';
    if (stage.id === 'ci_cd') {
      if (ciStatus === 'failed') state = 'failed';
      else if (ciStatus === 'passed' || statusOverride === 'deployed') state = 'done';
      else if (
        ciStatus === 'pending' ||
        ciStatus === 'deploying' ||
        currentStage === 'ci_cd' ||
        currentStage === 'deploy'
      ) {
        state = 'active';
      }
    } else if (stage.id === 'done') {
      if (statusOverride === 'deployed' || (isComplete && ciStatus !== 'pending' && ciStatus !== 'failed')) {
        state = 'done';
      }
    } else if (isFailed && stage.id === currentStage) {
      state = 'failed';
    } else if (stage.id === currentStage && !isComplete) {
      state = 'active';
    } else if (seen.has(stage.id) || isComplete || currentStage === 'done' || currentStage === 'ci_passed') {
      state = 'done';
    }
    states[stage.id] = state;
    if (state === 'done') doneCount += 1;
  }

  return { states, pct: Math.min(100, Math.round((doneCount / STAGES.length) * 100)) };
}
