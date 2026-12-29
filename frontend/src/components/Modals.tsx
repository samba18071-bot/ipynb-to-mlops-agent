import { useEffect, useState } from 'react';
import {
  Activity,
  Cloud,
  Download,
  FlaskConical,
  GitPullRequest,
  KeyRound,
  LogOut,
  RefreshCw,
  Shield,
  Trash2,
  X,
} from 'lucide-react';

import { apiJson, deleteJson, postJson } from '@/lib/api';
import { BADGE_LABELS } from '@/lib/constants';
import type {
  AuditEvent,
  BillingUsage,
  CloudAccountInfo,
  CloudProvider,
  JobSummary,
  MonitoringSummary,
  PipelineConfig,
  ScopedKeyInfo,
} from '@/types';

/* ─── Jobs Drawer ─── */
export function JobsDrawer({
  open,
  jobs,
  activeJobId,
  onClose,
  onSelect,
  onDelete,
  onRefresh,
}: {
  open: boolean;
  jobs: JobSummary[];
  activeJobId: string | null;
  onClose: () => void;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
  onRefresh: () => void;
}) {
  if (!open) return null;
  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer" aria-label="Workspace jobs">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
          <strong style={{ fontSize: 15 }}>Workspace Jobs ({jobs.length})</strong>
          <div style={{ display: 'flex', gap: 6 }}>
            <button type="button" className="btn sm" onClick={onRefresh} aria-label="Refresh jobs">
              <RefreshCw size={13} />
            </button>
            <button type="button" className="btn sm" onClick={onClose} aria-label="Close drawer">
              <X size={14} />
            </button>
          </div>
        </div>
        <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 8 }}>
          {jobs.length === 0 ? (
            <p className="muted" style={{ fontSize: 13 }}>No jobs yet. Upload an artifact to start your first 3D run.</p>
          ) : (
            jobs.map((j) => (
              <div
                key={j.job_id}
                className="rel-card"
                style={{
                  padding: 11,
                  cursor: 'pointer',
                  borderColor: j.job_id === activeJobId ? 'var(--accent)' : undefined,
                }}
                onClick={() => {
                  onSelect(j.job_id);
                  onClose();
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'center' }}>
                  <strong style={{ fontSize: 12.5, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {j.notebook_name}
                  </strong>
                  <button
                    type="button"
                    className="btn sm danger"
                    style={{ minHeight: 28, padding: '0 7px' }}
                    aria-label={`Delete job ${j.job_id}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onDelete(j.job_id);
                    }}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                  <span className={`badge ${j.status}`}>{BADGE_LABELS[j.status] || j.status}</span>
                  <span className="faint" style={{ fontSize: 10.5, fontFamily: 'var(--mono)' }}>
                    {j.pipeline_mode.toUpperCase()} · {j.job_id}
                  </span>
                </div>
              </div>
            ))
          )}
        </div>
      </aside>
    </>
  );
}

/* ─── LLM BYOK Modal ─── */
export function LlmModal({
  open,
  config,
  onClose,
  onChanged,
  notify,
}: {
  open: boolean;
  config: PipelineConfig;
  onClose: () => void;
  onChanged: () => void;
  notify: (msg: string, kind?: 'info' | 'ok' | 'err') => void;
}) {
  const [apiKey, setApiKey] = useState('');
  const [baseUrl, setBaseUrl] = useState('https://api.groq.com/openai/v1');
  const [model, setModel] = useState(config.llm_model || 'openai/gpt-oss-120b');
  const [busy, setBusy] = useState(false);

  if (!open) return null;

  const save = async () => {
    setBusy(true);
    try {
      await postJson('/api/v1/auth/llm/connect', {
        api_key: apiKey,
        base_url: baseUrl,
        model,
        provider: 'openai-compatible',
      });
      setApiKey('');
      notify('LLM key saved to encrypted workspace vault.', 'ok');
      onChanged();
      onClose();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Failed to save LLM key', 'err');
    } finally {
      setBusy(false);
    }
  };

  const disconnect = async () => {
    setBusy(true);
    try {
      await postJson('/api/v1/auth/llm/disconnect', {});
      notify('LLM key removed.', 'info');
      onChanged();
      onClose();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Disconnect failed', 'err');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="panel-head" style={{ marginBottom: 10 }}>
          <div>
            <h3 className="panel-title" style={{ fontSize: 17 }}>LLM Provider Vault (BYOK)</h3>
            <p className="panel-sub">OpenAI-compatible endpoint (Groq, OpenAI, Azure OpenAI, Ollama).</p>
          </div>
          <button type="button" className="btn sm" onClick={onClose}><X size={14} /></button>
        </div>
        <div className="tabs">
          <button type="button" className="tab-btn" onClick={() => { setBaseUrl('https://api.groq.com/openai/v1'); setModel('openai/gpt-oss-120b'); }}>Groq</button>
          <button type="button" className="tab-btn" onClick={() => { setBaseUrl('https://api.openai.com/v1'); setModel('gpt-4o-mini'); }}>OpenAI</button>
          <button type="button" className="tab-btn" onClick={() => { setBaseUrl('http://localhost:11434/v1'); setModel('qwen2.5-coder:14b'); }}>Ollama</button>
        </div>
        <label className="field">API Key <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder="sk-… or gsk_…" /></label>
        <label className="field">Base URL <input value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} /></label>
        <label className="field">Model <input value={model} onChange={(e) => setModel(e.target.value)} /></label>
        <div style={{ display: 'flex', gap: 8, marginTop: 12, justifyContent: 'flex-end' }}>
          {config.llm_source === 'byok' && (
            <button type="button" className="btn danger sm" disabled={busy} onClick={disconnect}>Disconnect</button>
          )}
          <button type="button" className="btn primary sm" disabled={busy || !apiKey.trim()} onClick={save}>Save Key</button>
        </div>
      </div>
    </div>
  );
}

/* ─── GitHub Connect Modal ─── */
export function GithubModal({
  open,
  config,
  onClose,
  onChanged,
  notify,
}: {
  open: boolean;
  config: PipelineConfig;
  onClose: () => void;
  onChanged: () => void;
  notify: (msg: string, kind?: 'info' | 'ok' | 'err') => void;
}) {
  const [token, setToken] = useState('');
  const [repo, setRepo] = useState(config.github_repo || '');
  const [baseBranch, setBaseBranch] = useState(config.github_base_branch || 'main');
  const [busy, setBusy] = useState(false);

  if (!open) return null;

  const connect = async () => {
    setBusy(true);
    try {
      await postJson('/api/v1/pipeline/github/connect', {
        github_token: token,
        github_repo: repo,
        github_base_branch: baseBranch,
      });
      setToken('');
      notify('GitHub repository connected.', 'ok');
      onChanged();
      onClose();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'GitHub connect failed', 'err');
    } finally {
      setBusy(false);
    }
  };

  const disconnect = async () => {
    setBusy(true);
    try {
      await postJson('/api/v1/pipeline/github/disconnect', {});
      notify('GitHub disconnected.', 'info');
      onChanged();
      onClose();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Disconnect failed', 'err');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="panel-head" style={{ marginBottom: 10 }}>
          <div>
            <h3 className="panel-title" style={{ fontSize: 17 }}>
              <GitPullRequest size={16} style={{ verticalAlign: -2, marginRight: 6 }} />
              Connect GitHub Repository
            </h3>
            <p className="panel-sub">Scoped PAT (Contents, Pull requests, Workflows, Actions).</p>
          </div>
          <button type="button" className="btn sm" onClick={onClose}><X size={14} /></button>
        </div>
        <label className="field">Fine-grained PAT <input type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder="github_pat_…" /></label>
        <label className="field">Repository (owner/repo) <input value={repo} onChange={(e) => setRepo(e.target.value)} placeholder="acme/my-mlops-service" /></label>
        <label className="field">Base Branch <input value={baseBranch} onChange={(e) => setBaseBranch(e.target.value)} /></label>
        <div style={{ display: 'flex', gap: 8, marginTop: 12, justifyContent: 'flex-end' }}>
          {config.github_configured && (
            <button type="button" className="btn danger sm" disabled={busy} onClick={disconnect}>Disconnect</button>
          )}
          <button type="button" className="btn primary sm" disabled={busy || !token.trim() || !repo.trim()} onClick={connect}>Verify &amp; Save</button>
        </div>
      </div>
    </div>
  );
}

/* ─── Multi-Cloud OIDC Accounts Modal ─── */
export function CloudModal({
  open,
  accounts,
  config,
  onClose,
  onChanged,
  notify,
}: {
  open: boolean;
  accounts: CloudAccountInfo[];
  config: PipelineConfig;
  onClose: () => void;
  onChanged: () => void;
  notify: (msg: string, kind?: 'info' | 'ok' | 'err') => void;
}) {
  const [tab, setTab] = useState<CloudProvider>('azure');
  const [busy, setBusy] = useState(false);

  const [az, setAz] = useState({ tenant_id: '', subscription_id: '', client_id: '', acr_name: '', container_app_name: '', resource_group: '', location: 'centralindia' });
  const [aws, setAws] = useState({ role_arn: '', region: 'us-east-1', ecr_repository: '', apprunner_service_arn: '' });
  const [gcp, setGcp] = useState({ project_id: '', region: 'us-central1', workload_identity_provider: '', service_account_email: '', artifact_registry_repo: 'mlops-repo', cloud_run_service: 'mlops-service' });

  if (!open) return null;

  const info = accounts.find((a) => a.provider === tab);

  const link = async () => {
    setBusy(true);
    try {
      const payload = tab === 'azure' ? az : tab === 'aws' ? aws : gcp;
      await postJson(`/api/v1/cloud/accounts/${tab}`, payload);
      notify(`${tab.toUpperCase()} OIDC account linked.`, 'ok');
      onChanged();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Failed to link cloud account', 'err');
    } finally {
      setBusy(false);
    }
  };

  const syncGh = async () => {
    setBusy(true);
    try {
      await postJson(`/api/v1/cloud/accounts/${tab}/sync-github`, {});
      notify(`${tab.toUpperCase()} OIDC values synced to GitHub Actions.`, 'ok');
    } catch (e) {
      notify(e instanceof Error ? e.message : 'GitHub sync failed', 'err');
    } finally {
      setBusy(false);
    }
  };

  const unlink = async () => {
    setBusy(true);
    try {
      await deleteJson(`/api/v1/cloud/accounts/${tab}`);
      notify(`${tab.toUpperCase()} unlinked.`, 'info');
      onChanged();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Unlink failed', 'err');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="backdrop" onClick={onClose}>
      <div className="modal-card cloud" onClick={(e) => e.stopPropagation()}>
        <div className="panel-head" style={{ marginBottom: 10 }}>
          <div>
            <h3 className="panel-title" style={{ fontSize: 17 }}>
              <Cloud size={16} style={{ verticalAlign: -2, marginRight: 6 }} />
              Commercial Multi-Cloud OIDC Accounts
            </h3>
            <p className="panel-sub">Link Azure, AWS, or GCP via federated identity — zero static cloud keys stored.</p>
          </div>
          <button type="button" className="btn sm" onClick={onClose}><X size={14} /></button>
        </div>

        <div className="tabs">
          {(['azure', 'aws', 'gcp'] as CloudProvider[]).map((p) => {
            const linked = accounts.some((a) => a.provider === p && a.connected);
            return (
              <button key={p} type="button" className={`tab-btn${tab === p ? ' active' : ''}`} onClick={() => setTab(p)}>
                {p.toUpperCase()} {linked ? '●' : ''}
              </button>
            );
          })}
        </div>

        {info?.connected && (
          <div className="ci-row" style={{ marginBottom: 12, borderColor: 'rgba(16,185,129,0.4)' }}>
            <span style={{ color: '#6ee7b7', fontSize: 12 }}>
              Connected · {Object.entries(info.summary || {}).slice(0, 3).map(([k, v]) => `${k}: ${v}`).join(' · ')}
            </span>
            <div style={{ display: 'flex', gap: 6 }}>
              {config.github_configured && (
                <button type="button" className="btn sm primary" disabled={busy} onClick={syncGh}>Sync to GitHub</button>
              )}
              <button type="button" className="btn sm danger" disabled={busy} onClick={unlink}>Unlink</button>
            </div>
          </div>
        )}

        {tab === 'azure' && (
          <div className="upload-grid">
            <label className="field">Tenant ID <input value={az.tenant_id} onChange={(e) => setAz({ ...az, tenant_id: e.target.value })} placeholder="UUID" /></label>
            <label className="field">Subscription ID <input value={az.subscription_id} onChange={(e) => setAz({ ...az, subscription_id: e.target.value })} placeholder="UUID" /></label>
            <label className="field">Client ID <input value={az.client_id} onChange={(e) => setAz({ ...az, client_id: e.target.value })} placeholder="UUID" /></label>
            <label className="field">ACR Name <input value={az.acr_name} onChange={(e) => setAz({ ...az, acr_name: e.target.value })} placeholder="myacr2026" /></label>
            <label className="field">Container App <input value={az.container_app_name} onChange={(e) => setAz({ ...az, container_app_name: e.target.value })} /></label>
            <label className="field">Resource Group <input value={az.resource_group} onChange={(e) => setAz({ ...az, resource_group: e.target.value })} /></label>
          </div>
        )}
        {tab === 'aws' && (
          <div className="upload-grid">
            <label className="field" style={{ gridColumn: '1 / -1' }}>IAM Role ARN <input value={aws.role_arn} onChange={(e) => setAws({ ...aws, role_arn: e.target.value })} placeholder="arn:aws:iam::123456789012:role/github-oidc" /></label>
            <label className="field">Region <input value={aws.region} onChange={(e) => setAws({ ...aws, region: e.target.value })} /></label>
            <label className="field">ECR Repository <input value={aws.ecr_repository} onChange={(e) => setAws({ ...aws, ecr_repository: e.target.value })} /></label>
            <label className="field" style={{ gridColumn: '1 / -1' }}>App Runner ARN (optional) <input value={aws.apprunner_service_arn} onChange={(e) => setAws({ ...aws, apprunner_service_arn: e.target.value })} /></label>
          </div>
        )}
        {tab === 'gcp' && (
          <div className="upload-grid">
            <label className="field">Project ID <input value={gcp.project_id} onChange={(e) => setGcp({ ...gcp, project_id: e.target.value })} /></label>
            <label className="field">Region <input value={gcp.region} onChange={(e) => setGcp({ ...gcp, region: e.target.value })} /></label>
            <label className="field" style={{ gridColumn: '1 / -1' }}>WIF Provider <input value={gcp.workload_identity_provider} onChange={(e) => setGcp({ ...gcp, workload_identity_provider: e.target.value })} placeholder="projects/…/providers/…" /></label>
            <label className="field" style={{ gridColumn: '1 / -1' }}>Service Account Email <input value={gcp.service_account_email} onChange={(e) => setGcp({ ...gcp, service_account_email: e.target.value })} /></label>
            <label className="field">Artifact Registry Repo <input value={gcp.artifact_registry_repo} onChange={(e) => setGcp({ ...gcp, artifact_registry_repo: e.target.value })} /></label>
            <label className="field">Cloud Run Service <input value={gcp.cloud_run_service} onChange={(e) => setGcp({ ...gcp, cloud_run_service: e.target.value })} /></label>
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 10 }}>
          <button type="button" className="btn primary sm" disabled={busy} onClick={link}>
            Save {tab.toUpperCase()} OIDC Account
          </button>
        </div>
      </div>
    </div>
  );
}

/* ─── Auth & SSO Modal ─── */
export function AuthModal({
  open,
  config,
  onClose,
  onChanged,
  notify,
}: {
  open: boolean;
  config: PipelineConfig;
  onClose: () => void;
  onChanged: () => void;
  notify: (msg: string, kind?: 'info' | 'ok' | 'err') => void;
}) {
  const [tab, setTab] = useState<'login' | 'register'>('login');
  const [apiKey, setApiKey] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [issuedKey, setIssuedKey] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (!open) return null;

  const login = async () => {
    setBusy(true);
    try {
      await postJson('/api/v1/auth/login', { api_key: apiKey });
      setApiKey('');
      notify('Signed in successfully.', 'ok');
      onChanged();
      onClose();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Sign in failed', 'err');
    } finally {
      setBusy(false);
    }
  };

  const register = async () => {
    setBusy(true);
    try {
      const res = await postJson<{ api_key?: string }>('/api/v1/auth/register', { display_name: displayName });
      setIssuedKey(res.api_key || null);
      notify('Workspace created! Save your API key.', 'ok');
      onChanged();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Registration failed', 'err');
    } finally {
      setBusy(false);
    }
  };

  const logout = async () => {
    setBusy(true);
    try {
      await postJson('/api/v1/auth/logout', {});
      notify('Signed out.', 'info');
      onChanged();
      onClose();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="panel-head" style={{ marginBottom: 10 }}>
          <div>
            <h3 className="panel-title" style={{ fontSize: 17 }}>
              <KeyRound size={16} style={{ verticalAlign: -2, marginRight: 6 }} />
              Workspace Access
            </h3>
            <p className="panel-sub">
              {config.authenticated
                ? `Signed in as @${config.display_name || config.tenant_id} (${config.role || 'owner'})`
                : 'Sign in with an API key, GitHub SSO, or create a workspace.'}
            </p>
          </div>
          <button type="button" className="btn sm" onClick={onClose}><X size={14} /></button>
        </div>

        {config.authenticated && (
          <div className="ci-row" style={{ marginBottom: 12 }}>
            <span style={{ fontSize: 12 }}>Role: <strong>{(config.role || 'owner').toUpperCase()}</strong></span>
            <button type="button" className="btn danger sm" disabled={busy} onClick={logout}>
              <LogOut size={13} /> Sign Out
            </button>
          </div>
        )}

        <div className="tabs">
          <button type="button" className={`tab-btn${tab === 'login' ? ' active' : ''}`} onClick={() => setTab('login')}>Sign In</button>
          <button type="button" className={`tab-btn${tab === 'register' ? ' active' : ''}`} onClick={() => setTab('register')}>Create Workspace</button>
        </div>

        {tab === 'login' ? (
          <>
            <label className="field">API Key <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder="mlops_…" /></label>
            <div style={{ display: 'flex', gap: 8, marginTop: 10, justifyContent: 'space-between', flexWrap: 'wrap' }}>
              <a className="btn sm" href="/api/v1/auth/oauth/github/start">Sign in with GitHub SSO</a>
              <button type="button" className="btn primary sm" disabled={busy || !apiKey.trim()} onClick={login}>Sign In</button>
            </div>
          </>
        ) : (
          <>
            <label className="field">Workspace Name <input value={displayName} onChange={(e) => setDisplayName(e.target.value)} placeholder="acme-ml-team" maxLength={60} /></label>
            {issuedKey && (
              <div className="ci-row" style={{ flexDirection: 'column', alignItems: 'flex-start', borderColor: 'rgba(16,185,129,0.5)', marginBottom: 8 }}>
                <span style={{ fontSize: 11, color: '#6ee7b7' }}>Save this API key now — shown once:</span>
                <code style={{ fontSize: 11, wordBreak: 'break-all' }}>{issuedKey}</code>
              </div>
            )}
            <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 10 }}>
              <button type="button" className="btn primary sm" disabled={busy || !displayName.trim()} onClick={register}>Create Workspace</button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

/* ─── Monitoring, Audit Log & RBAC/Billing Modal ─── */
export function MonitoringModal({
  open,
  onClose,
  notify,
}: {
  open: boolean;
  onClose: () => void;
  notify: (msg: string, kind?: 'info' | 'ok' | 'err') => void;
}) {
  const [tab, setTab] = useState<'health' | 'audit' | 'billing'>('health');
  const [summary, setSummary] = useState<MonitoringSummary | null>(null);
  const [auditEvents, setAuditEvents] = useState<AuditEvent[]>([]);
  const [billing, setBilling] = useState<BillingUsage | null>(null);
  const [keys, setKeys] = useState<ScopedKeyInfo[]>([]);
  const [newKeyName, setNewKeyName] = useState('');
  const [newKeyRole, setNewKeyRole] = useState<'viewer' | 'developer' | 'admin'>('developer');
  const [issuedScopedKey, setIssuedScopedKey] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      const m = await apiJson<MonitoringSummary>('/api/v1/monitoring/summary');
      setSummary(m);
    } catch {
      // non-fatal
    }
    try {
      const a = await apiJson<{ events: AuditEvent[] }>('/api/v1/audit/logs?limit=50');
      setAuditEvents(a.events || []);
    } catch {
      setAuditEvents([]);
    }
    try {
      const b = await apiJson<BillingUsage>('/api/v1/billing/usage');
      setBilling(b);
    } catch {
      setBilling(null);
    }
    try {
      const k = await apiJson<{ keys: ScopedKeyInfo[] }>('/api/v1/auth/keys');
      setKeys(k.keys || []);
    } catch {
      setKeys([]);
    }
  };

  useEffect(() => {
    if (!open) return;
    void loadAll();
  }, [open]);

  if (!open) return null;

  const createKey = async () => {
    try {
      const res = await postJson<{ api_key: string }>('/api/v1/auth/keys', {
        display_name: newKeyName,
        role: newKeyRole,
      });
      setIssuedScopedKey(res.api_key);
      setNewKeyName('');
      notify('Scoped RBAC key issued.', 'ok');
      void loadAll();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Key creation failed', 'err');
    }
  };

  const revokeKey = async (keyId: string) => {
    try {
      await deleteJson(`/api/v1/auth/keys/${encodeURIComponent(keyId)}`);
      notify('Key revoked.', 'info');
      void loadAll();
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Revoke failed', 'err');
    }
  };

  const tel = summary?.llm_telemetry;
  const pTok = Number(tel?.prompt_tokens || 0);
  const cTok = Number(tel?.completion_tokens || 0);
  const totTok = Math.max(1, pTok + cTok);

  return (
    <div className="backdrop" onClick={onClose}>
      <div className="modal-card wide" onClick={(e) => e.stopPropagation()}>
        <div className="panel-head" style={{ marginBottom: 10 }}>
          <div>
            <h3 className="panel-title" style={{ fontSize: 18 }}>
              <Activity size={17} style={{ verticalAlign: -2, marginRight: 6, color: 'var(--accent)' }} />
              Monitoring, Audit &amp; Governance
            </h3>
            <p className="panel-sub">Real-time MLOps/LLMOps telemetry, immutable audit trail, billing quotas, and RBAC keys.</p>
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            <button type="button" className="btn sm" onClick={() => void loadAll()}><RefreshCw size={13} /> Refresh</button>
            <a className="btn sm" href="/metrics" target="_blank" rel="noopener noreferrer">Prometheus</a>
            <button type="button" className="btn sm" onClick={onClose}><X size={14} /></button>
          </div>
        </div>

        <div className="tabs">
          <button type="button" className={`tab-btn${tab === 'health' ? ' active' : ''}`} onClick={() => setTab('health')}>Health &amp; Telemetry</button>
          <button type="button" className={`tab-btn${tab === 'audit' ? ' active' : ''}`} onClick={() => setTab('audit')}>Audit Log</button>
          <button type="button" className={`tab-btn${tab === 'billing' ? ' active' : ''}`} onClick={() => setTab('billing')}>Usage &amp; RBAC Keys</button>
        </div>

        {tab === 'health' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="upload-grid">
              <div className="rel-card">
                <div className="rel-num">MLOps Pipeline Health</div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                  <div className="kpi-card"><div><div className="kpi-k">Total Runs</div><div className="kpi-v tabular">{summary?.persisted_jobs?.mlops_total ?? 0}</div></div></div>
                  <div className="kpi-card pass"><div><div className="kpi-k">Deployed</div><div className="kpi-v tabular">{summary?.persisted_jobs?.mlops_deployed ?? 0}</div></div></div>
                </div>
              </div>
              <div className="rel-card" style={{ borderColor: 'rgba(167,139,250,0.4)' }}>
                <div className="rel-num" style={{ color: '#c4b5fd' }}>LLMOps Pipeline Health</div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                  <div className="kpi-card"><div><div className="kpi-k">Total Runs</div><div className="kpi-v tabular">{summary?.persisted_jobs?.llmops_total ?? 0}</div></div></div>
                  <div className="kpi-card pass"><div><div className="kpi-k">Deployed</div><div className="kpi-v tabular">{summary?.persisted_jobs?.llmops_deployed ?? 0}</div></div></div>
                </div>
              </div>
            </div>

            <div className="rel-card">
              <div className="rel-num" style={{ color: '#c4b5fd' }}>LLM Token Usage, Latency &amp; Cost Telemetry</div>
              <div className="kpi-grid" style={{ marginBottom: 4 }}>
                <div className="kpi-card"><div><div className="kpi-k">LLM Calls</div><div className="kpi-v tabular">{tel?.calls ?? 0}</div></div></div>
                <div className="kpi-card"><div><div className="kpi-k">Prompt / Comp</div><div className="kpi-v tabular">{pTok} / {cTok}</div></div></div>
                <div className="kpi-card"><div><div className="kpi-k">Avg Latency</div><div className="kpi-v tabular">{Math.round(tel?.avg_latency_ms ?? 0)}ms</div></div></div>
                <div className="kpi-card"><div><div className="kpi-k">Est. Cost</div><div className="kpi-v tabular">${(tel?.estimated_cost_usd ?? 0).toFixed(4)}</div></div></div>
              </div>
              <div className="token-bar">
                <div className="token-in" style={{ width: `${(pTok / totTok) * 100}%` }} />
                <div className="token-out" style={{ width: `${(cTok / totTok) * 100}%` }} />
              </div>
            </div>

            <div className="rel-card" style={{ overflowX: 'auto' }}>
              <div className="rel-num">Recent LLM Traces</div>
              <table className="data-table">
                <thead><tr><th>Model</th><th>Prompt</th><th>Completion</th><th>Latency</th><th>Cost</th><th>Status</th></tr></thead>
                <tbody>
                  {(tel?.recent_traces || []).length === 0 ? (
                    <tr><td colSpan={6} className="muted">No LLM traces recorded yet.</td></tr>
                  ) : (
                    (tel?.recent_traces || []).map((tr, i) => (
                      <tr key={i}>
                        <td>{tr.model}</td>
                        <td className="tabular">{tr.prompt_tokens}</td>
                        <td className="tabular">{tr.completion_tokens}</td>
                        <td className="tabular">{tr.latency_ms}ms</td>
                        <td className="tabular">${Number(tr.estimated_cost_usd || 0).toFixed(4)}</td>
                        <td>{tr.status}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === 'audit' && (
          <div className="rel-card" style={{ overflowX: 'auto' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div className="rel-num"><Shield size={12} style={{ verticalAlign: -1, marginRight: 5 }} />Immutable Audit Trail</div>
              <a className="btn sm" href="/api/v1/audit/logs?format=csv"><Download size={12} /> Export CSV</a>
            </div>
            <table className="data-table">
              <thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Resource</th><th>Status</th></tr></thead>
              <tbody>
                {auditEvents.length === 0 ? (
                  <tr><td colSpan={5} className="muted">Sign in with owner/admin role to inspect audit logs.</td></tr>
                ) : (
                  auditEvents.map((ev) => (
                    <tr key={ev.event_id}>
                      <td className="tabular">{ev.created_at.slice(0, 19).replace('T', ' ')}</td>
                      <td>{ev.actor}</td>
                      <td><code>{ev.action}</code></td>
                      <td>{ev.resource}</td>
                      <td>{ev.status}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        )}

        {tab === 'billing' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="upload-grid">
              <div className="rel-card">
                <div className="rel-num">Plan &amp; Monthly Quotas</div>
                <div style={{ fontSize: 20, fontWeight: 700, textTransform: 'uppercase' }}>{billing?.plan || 'FREE'}</div>
                {billing && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {(
                      [
                        ['Jobs / month', billing.usage.jobs_per_month, billing.limits.jobs_per_month],
                        ['CI Debugs / month', billing.usage.ci_debug_per_month, billing.limits.ci_debug_per_month],
                        ['Cloud Syncs / month', billing.usage.cloud_syncs_per_month, billing.limits.cloud_syncs_per_month],
                      ] as Array<[string, number, number]>
                    ).map(([label, used, lim]) => (
                      <div key={label}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                          <span className="muted">{label}</span>
                          <span className="tabular">{used} / {lim}</span>
                        </div>
                        <div className="progress-bar" style={{ margin: '4px 0' }}>
                          <div className="progress-fill" style={{ width: `${Math.min(100, (used / Math.max(1, lim)) * 100)}%` }} />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="rel-card">
                <div className="rel-num">Issue Scoped RBAC API Key</div>
                <label className="field" style={{ marginBottom: 4 }}>Key Name <input value={newKeyName} onChange={(e) => setNewKeyName(e.target.value)} placeholder="ci-viewer" /></label>
                <label className="field" style={{ marginBottom: 6 }}>
                  Role
                  <select value={newKeyRole} onChange={(e) => setNewKeyRole(e.target.value as 'viewer' | 'developer' | 'admin')}>
                    <option value="viewer">viewer (read-only)</option>
                    <option value="developer">developer (run &amp; debug)</option>
                    <option value="admin">admin (full workspace)</option>
                  </select>
                </label>
                <button type="button" className="btn primary sm" disabled={!newKeyName.trim()} onClick={createKey}>Create Key</button>
                {issuedScopedKey && <code style={{ fontSize: 11, color: '#6ee7b7', wordBreak: 'break-all' }}>{issuedScopedKey}</code>}
              </div>
            </div>

            <div className="rel-card" style={{ overflowX: 'auto' }}>
              <div className="rel-num">Active Workspace Keys</div>
              <table className="data-table">
                <thead><tr><th>Key ID</th><th>Name</th><th>Role</th><th>Action</th></tr></thead>
                <tbody>
                  {keys.length === 0 ? (
                    <tr><td colSpan={4} className="muted">No keys loaded.</td></tr>
                  ) : (
                    keys.map((k) => (
                      <tr key={k.key_id}>
                        <td><code>{k.key_id}</code></td>
                        <td>{k.display_name}</td>
                        <td>{k.role}</td>
                        <td>
                          <button type="button" className="btn sm danger" onClick={() => revokeKey(k.key_id)}>Revoke</button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

/* ─── Refactor Verifier Modal ─── */
interface VerifierStageView {
  stage: string;
  status: string;
  details: string;
  notebook_cell?: number | null;
  refactored_location?: string | null;
  likely_cause?: string | null;
}

interface VerifierApiResponse {
  verify_id: string;
  json_url: string;
  html_url: string;
  report: {
    verdict: 'MATCH' | 'MISMATCH' | 'INCONCLUSIVE';
    deterministic: boolean;
    reason: string;
    stages: VerifierStageView[];
    first_divergence?: VerifierStageView | null;
  };
}

export function VerifyModal({
  open,
  onClose,
  notify,
}: {
  open: boolean;
  onClose: () => void;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}) {
  const [nbFile, setNbFile] = useState<File | null>(null);
  const [refFile, setRefFile] = useState<File | null>(null);
  const [dsFile, setDsFile] = useState<File | null>(null);
  const [cfgFile, setCfgFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<VerifierApiResponse | null>(null);

  if (!open) return null;

  const runVerify = async () => {
    if (!nbFile || !refFile || !dsFile) {
      notify('Select notebook (.ipynb), refactored (.zip), and dataset (.csv).', 'err');
      return;
    }
    setBusy(true);
    try {
      const form = new FormData();
      form.append('notebook', nbFile);
      form.append('refactored', refFile);
      form.append('dataset', dsFile);
      if (cfgFile) form.append('config', cfgFile);
      const res = await fetch('/api/v1/pipeline/verify', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      setResult(data as VerifierApiResponse);
      notify(`Verifier verdict: ${data.report?.verdict || 'DONE'}`, data.report?.verdict === 'MATCH' ? 'ok' : data.report?.verdict === 'MISMATCH' ? 'err' : 'info');
    } catch (e) {
      notify(e instanceof Error ? e.message : 'Verification failed', 'err');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="backdrop" onClick={onClose}>
      <div className="modal-card wide" onClick={(e) => e.stopPropagation()}>
        <div className="panel-head" style={{ marginBottom: 10 }}>
          <div>
            <h3 className="panel-title" style={{ fontSize: 17 }}>
              <FlaskConical size={16} style={{ verticalAlign: -2, marginRight: 6 }} />
              Refactor Verifier (Docker Sandbox)
            </h3>
            <p className="panel-sub">Compare original .ipynb vs refactored .zip across 7 stages in an isolated no-network container.</p>
          </div>
          <button type="button" className="btn sm" onClick={onClose}><X size={14} /></button>
        </div>

        <div className="rel-grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', marginBottom: 12 }}>
          <label className="field">Original Notebook (.ipynb)<input type="file" accept=".ipynb" onChange={(e) => setNbFile(e.target.files?.[0] || null)} /></label>
          <label className="field">Refactored Repo (.zip)<input type="file" accept=".zip" onChange={(e) => setRefFile(e.target.files?.[0] || null)} /></label>
          <label className="field">Dataset (.csv)<input type="file" accept=".csv" onChange={(e) => setDsFile(e.target.files?.[0] || null)} /></label>
          <label className="field">Config (optional .yaml/.json)<input type="file" accept=".yaml,.yml,.json" onChange={(e) => setCfgFile(e.target.files?.[0] || null)} /></label>
        </div>

        <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 12, flexWrap: 'wrap' }}>
          <button type="button" className="btn primary sm" disabled={busy || !nbFile || !refFile || !dsFile} onClick={runVerify}>
            {busy ? 'Running 3 Isolated Sandbox Passes…' : 'Verify Refactor'}
          </button>
          {result && (
            <>
              <span className={`badge ${result.report.verdict === 'MATCH' ? 'completed' : result.report.verdict === 'MISMATCH' ? 'failed' : 'awaiting_ci'}`}>
                {result.report.verdict}
              </span>
              <a className="btn sm" href={result.html_url} target="_blank" rel="noopener noreferrer">Open HTML Report</a>
              <a className="btn sm" href={result.json_url} target="_blank" rel="noopener noreferrer"><Download size={13} /> JSON</a>
            </>
          )}
        </div>

        {result && (
          <div className="rel-card" style={{ overflowX: 'auto' }}>
            <div style={{ fontSize: 12.5, marginBottom: 8 }}>{result.report.reason}</div>
            <table className="data-table">
              <thead><tr><th>Stage</th><th>Status</th><th>Details</th><th>Cause</th></tr></thead>
              <tbody>
                {result.report.stages.map((s) => (
                  <tr key={s.stage}>
                    <td><code>{s.stage}</code></td>
                    <td>{s.status}</td>
                    <td>{s.details}</td>
                    <td className="muted">{s.likely_cause || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
