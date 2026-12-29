import base64
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import SecretStr

REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SAFE_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]{1,100}$")


@dataclass
class GitHubPublishResult:
    branch_name: str
    pr_url: str
    pr_number: int = 0
    head_sha: str = ""


@dataclass
class GitHubConnectionInfo:
    repo: str
    base_branch: str
    login: str
    can_push: bool


@dataclass
class CIStatusResult:
    ci_status: str  # "pending" | "passed" | "failed"
    summary: list[dict[str, str]] = field(default_factory=list)
    run_url: str | None = None


def _is_valid_branch(branch: str) -> bool:
    return (
        bool(BRANCH_RE.match(branch))
        and ".." not in branch
        and "//" not in branch
        and not branch.startswith("/")
        and not branch.endswith("/")
    )


def validate_repo_and_branch(github_repo: str, branch: str) -> None:
    owner_repo = github_repo.split("/")
    if not REPO_RE.match(github_repo) or any(part in {".", ".."} for part in owner_repo):
        raise ValueError(f"Invalid GITHUB_REPO format (expected owner/repo): {github_repo!r}")
    if not _is_valid_branch(branch):
        raise ValueError(f"Invalid branch name: {branch!r}")


def _headers(github_token: SecretStr | str) -> dict[str, str]:
    token_value = (
        github_token.get_secret_value()
        if isinstance(github_token, SecretStr)
        else github_token
    )
    return {
        "Authorization": f"Bearer {token_value.strip()}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def verify_github_connection(
    github_token: SecretStr | str,
    github_repo: str,
    base_branch: str = "main",
) -> GitHubConnectionInfo:
    """Verify token validity, target repository access, and base branch existence."""
    validate_repo_and_branch(github_repo, base_branch)
    api_base = f"https://api.github.com/repos/{github_repo}"

    with httpx.Client(timeout=20.0, headers=_headers(github_token)) as client:
        user_resp = client.get("https://api.github.com/user")
        user_resp.raise_for_status()
        login = str(user_resp.json().get("login", "unknown"))

        repo_resp = client.get(api_base)
        repo_resp.raise_for_status()
        repo_data = repo_resp.json()
        perms = repo_data.get("permissions") or {}
        can_push = bool(perms.get("push", False))

        ref_resp = client.get(f"{api_base}/git/ref/heads/{quote(base_branch, safe='/')}")
        ref_resp.raise_for_status()

    return GitHubConnectionInfo(
        repo=github_repo,
        base_branch=base_branch,
        login=login,
        can_push=can_push,
    )


def create_github_repository(
    github_token: SecretStr | str,
    repo_name: str,
    private: bool = True,
    description: str = "Generated MLOps/LLMOps service by ipynb-to-mlops-agent",
) -> GitHubConnectionInfo:
    """Create a new GitHub repository for a job (or reuse it if already owned & pushable)."""
    import time

    clean_name = repo_name.strip()
    if not SAFE_REPO_NAME_RE.match(clean_name) or ".." in clean_name:
        raise ValueError(
            "Invalid repository name. Use letters, numbers, '.', '-', or '_' (no spaces or slashes)."
        )

    with httpx.Client(timeout=25.0, headers=_headers(github_token)) as client:
        user_resp = client.get("https://api.github.com/user")
        user_resp.raise_for_status()
        login = str(user_resp.json()["login"])
        full_repo = f"{login}/{clean_name}"

        create_resp = client.post(
            "https://api.github.com/user/repos",
            json={
                "name": clean_name,
                "private": private,
                "description": description[:200],
                "auto_init": True,
            },
        )
        if create_resp.status_code == 422:
            repo_resp = client.get(f"https://api.github.com/repos/{full_repo}")
            repo_resp.raise_for_status()
            repo_data = repo_resp.json()
            perms = repo_data.get("permissions") or {}
            if not perms.get("push", False):
                raise ValueError(f"Repository '{full_repo}' exists and is not writable by @{login}.")
            default_branch = str(repo_data.get("default_branch") or "main")
        else:
            create_resp.raise_for_status()
            repo_data = create_resp.json()
            default_branch = str(repo_data.get("default_branch") or "main")

        # Wait briefly for GitHub's initial auto_init commit to appear on default_branch
        for _ in range(8):
            ref_resp = client.get(
                f"https://api.github.com/repos/{full_repo}/git/ref/heads/{quote(default_branch, safe='/')}"
            )
            if ref_resp.status_code == 200:
                break
            time.sleep(0.6)

        # Best-effort: enable Actions write permission so GHCR publish works out of the box
        try:
            client.put(
                f"https://api.github.com/repos/{full_repo}/actions/permissions/workflow",
                json={"default_workflow_permissions": "write", "can_approve_pull_request_reviews": False},
            )
        except Exception:
            pass

    return GitHubConnectionInfo(
        repo=full_repo,
        base_branch=default_branch,
        login=login,
        can_push=True,
    )


def publish_workspace_to_github(
    project_dir: Path,
    github_token: SecretStr | str,
    github_repo: str,
    base_branch: str,
    branch_name: str,
    pr_title: str,
) -> GitHubPublishResult:
    """Push generated files to a new GitHub branch and open a pull request."""
    validate_repo_and_branch(github_repo, branch_name)
    validate_repo_and_branch(github_repo, base_branch)

    api_base = f"https://api.github.com/repos/{github_repo}"
    head_sha = ""

    with httpx.Client(timeout=30.0, headers=_headers(github_token)) as client:
        ref_resp = client.get(f"{api_base}/git/ref/heads/{quote(base_branch, safe='/')}")
        ref_resp.raise_for_status()
        base_sha = ref_resp.json()["object"]["sha"]
        head_sha = base_sha

        create_ref_resp = client.post(
            f"{api_base}/git/refs",
            json={"ref": f"refs/heads/{branch_name}", "sha": base_sha},
        )
        if create_ref_resp.status_code == 422:
            if branch_name in {base_branch, "main", "master"}:
                raise ValueError(f"Refusing to overwrite protected branch '{branch_name}'.")
            existing_ref = client.get(f"{api_base}/git/ref/heads/{quote(branch_name, safe='/')}")
            if existing_ref.status_code != 200:
                raise ValueError(f"Branch '{branch_name}' already exists or ref is invalid.")
            existing_sha = (existing_ref.json().get("object") or {}).get("sha")
            if existing_sha:
                head_sha = str(existing_sha)
        else:
            create_ref_resp.raise_for_status()

        skip_parts = {"__pycache__", ".pytest_cache", "mlruns"}
        for file_path in sorted(project_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(project_dir)
            if any(part in skip_parts for part in rel.parts) or file_path.suffix == ".pyc":
                continue
            rel_path = rel.as_posix()
            raw_bytes = file_path.read_bytes()
            encoded = base64.b64encode(raw_bytes).decode("ascii")

            put_payload: dict[str, str] = {
                "message": f"chore(mlops): update {rel_path}",
                "content": encoded,
                "branch": branch_name,
            }
            existing_file = client.get(
                f"{api_base}/contents/{quote(rel_path, safe='/')}",
                params={"ref": branch_name},
            )
            if existing_file.status_code == 200:
                existing_data = existing_file.json()
                existing_file_sha = existing_data.get("sha")
                if isinstance(existing_file_sha, str) and existing_file_sha:
                    # Skip unchanged files using Git blob SHA (faster + cleaner diff)
                    import hashlib

                    local_blob_sha = hashlib.sha1(  # nosec B324 - Git blob SHA-1 object ID format
                        f"blob {len(raw_bytes)}\0".encode("ascii") + raw_bytes,
                        usedforsecurity=False,
                    ).hexdigest()
                    if existing_file_sha == local_blob_sha:
                        continue
                    put_payload["sha"] = existing_file_sha

            put_resp = client.put(
                f"{api_base}/contents/{quote(rel_path, safe='/')}",
                json=put_payload,
            )
            put_resp.raise_for_status()
            commit_info = put_resp.json().get("commit") or {}
            if commit_info.get("sha"):
                head_sha = str(commit_info["sha"])

        pr_resp = client.post(
            f"{api_base}/pulls",
            json={
                "title": pr_title,
                "head": branch_name,
                "base": base_branch,
                "body": "Automated MLOps refactoring generated by ipynb-to-mlops-agent.",
            },
        )
        if pr_resp.status_code == 422:
            owner = github_repo.split("/", 1)[0]
            existing_prs = client.get(
                f"{api_base}/pulls",
                params={"head": f"{owner}:{branch_name}", "state": "open"},
            )
            existing_prs.raise_for_status()
            pr_list = existing_prs.json()
            if isinstance(pr_list, list) and pr_list:
                pr_data = pr_list[0]
            else:
                pr_resp.raise_for_status()
                raise RuntimeError("Failed to create or locate pull request.")
        else:
            pr_resp.raise_for_status()
            pr_data = pr_resp.json()
        pr_url = pr_data["html_url"]
        pr_number = int(pr_data.get("number", 0))
        pr_head = pr_data.get("head") or {}
        if pr_head.get("sha"):
            head_sha = str(pr_head["sha"])

    return GitHubPublishResult(
        branch_name=branch_name,
        pr_url=pr_url,
        pr_number=pr_number,
        head_sha=head_sha,
    )


def get_branch_ci_status(
    github_token: SecretStr | str,
    github_repo: str,
    branch_name: str,
    head_sha: str | None = None,
    event: str | None = None,
) -> CIStatusResult:
    """Fetch GitHub Actions workflow runs and check runs for a PR branch/commit."""
    validate_repo_and_branch(github_repo, branch_name)
    api_base = f"https://api.github.com/repos/{github_repo}"
    summary: list[dict[str, str]] = []
    run_url: str | None = None

    params: dict[str, Any] = {"branch": branch_name, "per_page": 10}
    if event:
        params["event"] = event

    with httpx.Client(timeout=20.0, headers=_headers(github_token)) as client:
        runs_resp = client.get(
            f"{api_base}/actions/runs",
            params=params,
        )
        runs_resp.raise_for_status()
        runs = runs_resp.json().get("workflow_runs") or []
        if head_sha:
            sha_runs = [r for r in runs if r.get("head_sha") == head_sha]
            if sha_runs:
                runs = sha_runs
        # Keep only the newest run per workflow so re-runs/newer commits supersede old failures.
        latest_by_wf: dict[str, dict[str, Any]] = {}
        for run in sorted(runs, key=lambda r: int(r.get("id") or 0), reverse=True):
            wf_key = str(run.get("workflow_id") or run.get("name") or "workflow")
            if wf_key not in latest_by_wf:
                latest_by_wf[wf_key] = run
        runs = list(latest_by_wf.values())

        for run in runs:
            status = str(run.get("status") or "queued")
            conclusion = str(run.get("conclusion") or "")
            summary.append(
                {
                    "name": str(run.get("name") or "workflow"),
                    "status": status,
                    "conclusion": conclusion,
                    "url": str(run.get("html_url") or ""),
                }
            )
            if run_url is None and run.get("html_url"):
                run_url = str(run["html_url"])

        if not summary and head_sha:
            checks_resp = client.get(f"{api_base}/commits/{quote(head_sha, safe='')}/check-runs")
            if checks_resp.status_code == 200:
                for chk in checks_resp.json().get("check_runs") or []:
                    summary.append(
                        {
                            "name": str(chk.get("name") or "check"),
                            "status": str(chk.get("status") or "queued"),
                            "conclusion": str(chk.get("conclusion") or ""),
                            "url": str(chk.get("html_url") or ""),
                        }
                    )
                    if run_url is None and chk.get("html_url"):
                        run_url = str(chk["html_url"])

    if not summary:
        return CIStatusResult(ci_status="pending", summary=[], run_url=run_url)

    fail_conclusions = {"failure", "cancelled", "timed_out", "action_required", "startup_failure"}
    if any(item["status"] != "completed" for item in summary):
        return CIStatusResult(ci_status="pending", summary=summary, run_url=run_url)
    if any(item["conclusion"] in fail_conclusions for item in summary):
        return CIStatusResult(ci_status="failed", summary=summary, run_url=run_url)
    if all(item["conclusion"] in {"success", "neutral", "skipped"} for item in summary):
        return CIStatusResult(ci_status="passed", summary=summary, run_url=run_url)
    return CIStatusResult(ci_status="pending", summary=summary, run_url=run_url)


def get_latest_main_deploy_status(
    github_token: SecretStr | str,
    github_repo: str,
    base_branch: str = "main",
    merge_sha: str | None = None,
) -> CIStatusResult:
    """Fetch the latest push/workflow_dispatch deploy run and its live job list on base_branch."""
    validate_repo_and_branch(github_repo, base_branch)
    api_base = f"https://api.github.com/repos/{github_repo}"
    fail_conclusions = {"failure", "cancelled", "timed_out", "action_required", "startup_failure"}

    with httpx.Client(timeout=20.0, headers=_headers(github_token)) as client:
        runs_resp = client.get(
            f"{api_base}/actions/runs",
            params={"branch": base_branch, "per_page": 15},
        )
        runs_resp.raise_for_status()
        all_runs = [
            r for r in (runs_resp.json().get("workflow_runs") or [])
            if str(r.get("event") or "") in {"push", "workflow_dispatch"}
        ]
        if merge_sha:
            matched = [r for r in all_runs if r.get("head_sha") == merge_sha]
            if not matched:
                return CIStatusResult(ci_status="pending", summary=[], run_url=None)
            all_runs = matched
        if not all_runs:
            return CIStatusResult(ci_status="pending", summary=[], run_url=None)

        latest = max(all_runs, key=lambda r: int(r.get("id") or 0))
        run_id = int(latest["id"])
        run_status = str(latest.get("status") or "queued")
        run_conclusion = str(latest.get("conclusion") or "")
        run_url = str(latest.get("html_url") or "") or None

        summary: list[dict[str, str]] = []
        jobs_resp = client.get(f"{api_base}/actions/runs/{run_id}/jobs")
        if jobs_resp.status_code == 200:
            for j in jobs_resp.json().get("jobs") or []:
                summary.append(
                    {
                        "name": str(j.get("name") or "job"),
                        "status": str(j.get("status") or "queued"),
                        "conclusion": str(j.get("conclusion") or ""),
                        "url": str(j.get("html_url") or run_url or ""),
                    }
                )
        if not summary:
            summary.append(
                {
                    "name": str(latest.get("name") or "deploy"),
                    "status": run_status,
                    "conclusion": run_conclusion,
                    "url": run_url or "",
                }
            )

    if run_status != "completed":
        return CIStatusResult(ci_status="pending", summary=summary, run_url=run_url)
    failed_jobs = [item for item in summary if item["conclusion"] in fail_conclusions]
    deploy_succeeded = any(
        item["name"].lower() == "deploy" and item["conclusion"] == "success" for item in summary
    )
    optional_only = bool(failed_jobs) and all(
        item["name"].lower() == "publish-ghcr" for item in failed_jobs
    )
    if run_conclusion in fail_conclusions or failed_jobs:
        # A failed optional GHCR publish does not undo a successful cloud deploy.
        if optional_only and deploy_succeeded:
            return CIStatusResult(ci_status="passed", summary=summary, run_url=run_url)
        return CIStatusResult(ci_status="failed", summary=summary, run_url=run_url)
    if run_conclusion in {"success", "neutral", "skipped"}:
        return CIStatusResult(ci_status="passed", summary=summary, run_url=run_url)
    return CIStatusResult(ci_status="pending", summary=summary, run_url=run_url)


def merge_pull_request(
    github_token: SecretStr | str,
    github_repo: str,
    pr_number: int,
    commit_title: str | None = None,
) -> dict[str, Any]:
    """Squash-merge a passing pull request on GitHub."""
    if pr_number <= 0:
        raise ValueError("Invalid pull request number.")
    api_base = f"https://api.github.com/repos/{github_repo}"
    payload: dict[str, Any] = {"merge_method": "squash"}
    if commit_title:
        payload["commit_title"] = commit_title
    with httpx.Client(timeout=20.0, headers=_headers(github_token)) as client:
        resp = client.put(f"{api_base}/pulls/{pr_number}/merge", json=payload)
        resp.raise_for_status()
        return resp.json()


def fetch_failed_ci_logs(
    github_token: SecretStr | str,
    github_repo: str,
    branch_name: str,
    head_sha: str | None = None,
    event: str | None = None,
) -> tuple[str, str]:
    """Download the scrubbed tail of the latest failed GitHub Actions job log for a branch."""
    validate_repo_and_branch(github_repo, branch_name)
    api_base = f"https://api.github.com/repos/{github_repo}"
    fail_conclusions = {"failure", "cancelled", "timed_out", "action_required", "startup_failure"}

    with httpx.Client(timeout=25.0, headers=_headers(github_token), follow_redirects=True) as client:
        params: dict[str, Any] = {"branch": branch_name, "per_page": 10}
        if event:
            params["event"] = event
        runs_resp = client.get(f"{api_base}/actions/runs", params=params)
        runs_resp.raise_for_status()
        runs = runs_resp.json().get("workflow_runs") or []
        if head_sha:
            sha_runs = [r for r in runs if r.get("head_sha") == head_sha]
            if sha_runs:
                runs = sha_runs
        # Keep only the newest run per workflow so re-runs/newer commits supersede old failures.
        latest_by_wf: dict[str, dict[str, Any]] = {}
        for run in sorted(runs, key=lambda r: int(r.get("id") or 0), reverse=True):
            wf_key = str(run.get("workflow_id") or run.get("name") or "workflow")
            if wf_key not in latest_by_wf:
                latest_by_wf[wf_key] = run
        runs = list(latest_by_wf.values())
        failed_run = next((r for r in runs if r.get("conclusion") in fail_conclusions), None)
        if failed_run is None and event and not head_sha:
            fallback_resp = client.get(
                f"{api_base}/actions/runs",
                params={"branch": branch_name, "per_page": 10},
            )
            fallback_resp.raise_for_status()
            fb_runs = fallback_resp.json().get("workflow_runs") or []
            failed_run = next((r for r in fb_runs if r.get("conclusion") in fail_conclusions), None)
        if failed_run is None:
            return ("unknown", "")

        run_id = failed_run["id"]
        jobs_resp = client.get(f"{api_base}/actions/runs/{run_id}/jobs")
        jobs_resp.raise_for_status()
        jobs = jobs_resp.json().get("jobs") or []
        failed_job = next((j for j in jobs if j.get("conclusion") in fail_conclusions), None)
        if failed_job is None:
            return (str(failed_run.get("name") or "workflow"), "")

        job_id = failed_job["id"]
        job_name = str(failed_job.get("name") or "job")
        log_resp = client.get(f"{api_base}/actions/jobs/{job_id}/logs")
        if log_resp.status_code != 200:
            return (job_name, f"Failed job '{job_name}' returned HTTP {log_resp.status_code} for logs.")
        lines = log_resp.text.splitlines()
        tail = "\n".join(lines[-180:])
        return (job_name, tail[-6000:] if len(tail) > 6000 else tail)


def enable_actions_workflow_write(
    github_token: SecretStr | str,
    github_repo: str,
) -> bool:
    """Best-effort enable Actions default write permissions so GHCR publishing succeeds."""
    validate_repo_and_branch(github_repo, "main")
    api_base = f"https://api.github.com/repos/{github_repo}"
    with httpx.Client(timeout=20.0, headers=_headers(github_token)) as client:
        resp = client.put(
            f"{api_base}/actions/permissions/workflow",
            json={"default_workflow_permissions": "write", "can_approve_pull_request_reviews": False},
        )
        return resp.status_code in {200, 204}


def rerun_failed_workflow_jobs(
    github_token: SecretStr | str,
    github_repo: str,
    branch_name: str = "main",
    event: str | None = "push",
) -> tuple[int | None, str | None, str | None]:
    """Re-run failed jobs (or full run) for the latest failed Actions run on branch_name."""
    validate_repo_and_branch(github_repo, branch_name)
    api_base = f"https://api.github.com/repos/{github_repo}"
    fail_conclusions = {"failure", "cancelled", "timed_out", "action_required", "startup_failure"}

    with httpx.Client(timeout=20.0, headers=_headers(github_token)) as client:
        params: dict[str, Any] = {"branch": branch_name, "per_page": 10}
        if event:
            params["event"] = event
        runs_resp = client.get(f"{api_base}/actions/runs", params=params)
        runs_resp.raise_for_status()
        runs = runs_resp.json().get("workflow_runs") or []
        failed_run = next((r for r in runs if r.get("conclusion") in fail_conclusions), None)
        if failed_run is None and event:
            fb_resp = client.get(
                f"{api_base}/actions/runs",
                params={"branch": branch_name, "per_page": 10},
            )
            fb_resp.raise_for_status()
            fb_runs = fb_resp.json().get("workflow_runs") or []
            failed_run = next((r for r in fb_runs if r.get("conclusion") in fail_conclusions), None)
        if failed_run is None:
            return (None, None, None)

        run_id = int(failed_run["id"])
        run_url = str(failed_run.get("html_url") or "") or None
        run_sha = str(failed_run.get("head_sha") or "") or None
        rerun_resp = client.post(f"{api_base}/actions/runs/{run_id}/rerun-failed-jobs")
        if rerun_resp.status_code in {404, 409, 422}:
            rerun_resp = client.post(f"{api_base}/actions/runs/{run_id}/rerun")
        rerun_resp.raise_for_status()
        return (run_id, run_url, run_sha)


def open_fix_branch_pr(
    github_token: SecretStr | str,
    github_repo: str,
    base_branch: str,
    branch_name: str,
    files: dict[str, str],
    commit_message: str,
    pr_title: str,
) -> tuple[str, int, str]:
    """Create/reuse a fix branch off base_branch, commit patched files, and open/reuse a PR."""
    validate_repo_and_branch(github_repo, branch_name)
    if branch_name in {"main", "master"}:
        raise ValueError("Refusing to open a fix PR from main/master.")
    if not files:
        raise ValueError("No patched files provided to commit.")

    api_base = f"https://api.github.com/repos/{github_repo}"
    with httpx.Client(timeout=25.0, headers=_headers(github_token)) as client:
        base_resp = client.get(f"{api_base}/git/ref/heads/{quote(base_branch, safe='/')}")
        base_resp.raise_for_status()
        base_sha = str(base_resp.json()["object"]["sha"])

        branch_resp = client.get(f"{api_base}/git/ref/heads/{quote(branch_name, safe='/')}")
        if branch_resp.status_code == 404:
            create_ref = client.post(
                f"{api_base}/git/refs",
                json={"ref": f"refs/heads/{branch_name}", "sha": base_sha},
            )
            create_ref.raise_for_status()
        elif branch_resp.status_code != 200:
            branch_resp.raise_for_status()

    head_sha = commit_files_to_branch(
        github_token=github_token,
        github_repo=github_repo,
        branch_name=branch_name,
        files=files,
        commit_message=commit_message,
    )

    with httpx.Client(timeout=25.0, headers=_headers(github_token)) as client:
        owner = github_repo.split("/", 1)[0]
        pr_resp = client.post(
            f"{api_base}/pulls",
            json={
                "title": pr_title,
                "head": branch_name,
                "base": base_branch,
                "body": "Automated post-merge deployment fix verified by Judge checks. Auto-merges and re-deploys once CI passes.",
            },
        )
        if pr_resp.status_code == 422:
            list_resp = client.get(
                f"{api_base}/pulls",
                params={"head": f"{owner}:{branch_name}", "state": "open"},
            )
            list_resp.raise_for_status()
            existing = list_resp.json() or []
            if existing:
                return (head_sha, int(existing[0]["number"]), str(existing[0]["html_url"]))
            pr_resp.raise_for_status()
        pr_resp.raise_for_status()
        pr_data = pr_resp.json()
        return (head_sha, int(pr_data["number"]), str(pr_data["html_url"]))


def commit_files_to_branch(
    github_token: SecretStr | str,
    github_repo: str,
    branch_name: str,
    files: dict[str, str],
    commit_message: str,
) -> str:
    """Update patched files on an existing PR branch via GitHub Contents API (never main/master)."""
    validate_repo_and_branch(github_repo, branch_name)
    if branch_name in {"main", "master"}:
        raise ValueError("Refusing to auto-commit debug patches directly to main/master.")
    if not files:
        raise ValueError("No patched files provided to commit.")

    api_base = f"https://api.github.com/repos/{github_repo}"
    latest_sha = ""
    with httpx.Client(timeout=25.0, headers=_headers(github_token)) as client:
        for rel_path, content in sorted(files.items()):
            clean_path = rel_path.lstrip("/")
            if ".." in clean_path.split("/"):
                raise ValueError(f"Unsafe patch path: {rel_path!r}")
            existing_sha: str | None = None
            get_resp = client.get(
                f"{api_base}/contents/{quote(clean_path, safe='/')}",
                params={"ref": branch_name},
            )
            if get_resp.status_code == 200:
                existing_sha = get_resp.json().get("sha")
            elif get_resp.status_code != 404:
                get_resp.raise_for_status()

            payload: dict[str, Any] = {
                "message": commit_message,
                "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
                "branch": branch_name,
            }
            if existing_sha:
                payload["sha"] = existing_sha
            put_resp = client.put(
                f"{api_base}/contents/{quote(clean_path, safe='/')}",
                json=payload,
            )
            put_resp.raise_for_status()
            commit_info = put_resp.json().get("commit") or {}
            if commit_info.get("sha"):
                latest_sha = str(commit_info["sha"])
    return latest_sha


def _encrypt_github_secret(public_key_b64: str, secret_value: str) -> str:
    import importlib

    enc_mod = importlib.import_module("nacl.encoding")
    pub_mod = importlib.import_module("nacl.public")
    pub_key = pub_mod.PublicKey(public_key_b64.encode("utf-8"), enc_mod.Base64Encoder())
    sealed_box = pub_mod.SealedBox(pub_key)
    encrypted = sealed_box.encrypt(secret_value.encode("utf-8"))
    return base64.b64encode(encrypted).decode("utf-8")


def sync_cloud_config_to_github(
    github_token: SecretStr | str,
    github_repo: str,
    secrets_map: dict[str, str],
    variables_map: dict[str, str],
) -> dict[str, list[str]]:
    """Encrypt and upload OIDC secrets + repository variables to a linked GitHub repository."""
    validate_repo_and_branch(github_repo, "main")
    api_base = f"https://api.github.com/repos/{github_repo}"
    synced_secrets: list[str] = []
    synced_vars: list[str] = []

    with httpx.Client(timeout=20.0, headers=_headers(github_token)) as client:
        if secrets_map:
            pk_resp = client.get(f"{api_base}/actions/secrets/public-key")
            pk_resp.raise_for_status()
            pk_data = pk_resp.json()
            key_id = str(pk_data["key_id"])
            key_b64 = str(pk_data["key"])
            for name, val in sorted(secrets_map.items()):
                if not val:
                    continue
                encrypted_value = _encrypt_github_secret(key_b64, val)
                put_resp = client.put(
                    f"{api_base}/actions/secrets/{quote(name, safe='')}",
                    json={"encrypted_value": encrypted_value, "key_id": key_id},
                )
                put_resp.raise_for_status()
                synced_secrets.append(name)

        for name, val in sorted(variables_map.items()):
            if not val:
                continue
            post_resp = client.post(
                f"{api_base}/actions/variables",
                json={"name": name, "value": val},
            )
            if post_resp.status_code == 409:
                patch_resp = client.patch(
                    f"{api_base}/actions/variables/{quote(name, safe='')}",
                    json={"name": name, "value": val},
                )
                patch_resp.raise_for_status()
            else:
                post_resp.raise_for_status()
            synced_vars.append(name)

    return {"secrets_synced": synced_secrets, "variables_synced": synced_vars}
