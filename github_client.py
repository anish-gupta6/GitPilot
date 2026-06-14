import hashlib
import hmac
import logging
import os
from typing import Any, Dict, List, Tuple

import httpx

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ─── Config ──────────────────────────────────────────────────────────────────
 
WEBHOOK_SECRET  = os.getenv("GITHUB_WEBHOOK_SECRET")
APP_PUBLIC_URL  = os.getenv("APP_PUBLIC_URL")   # e.g. https://abc.ngrok-free.app
 
# Events we want GitHub to fire at us
WEBHOOK_EVENTS = [
    "push",
    "pull_request",
    "pull_request_review",
    "pull_request_review_comment",
    "create",           # branch / tag created
    "delete",           # branch / tag deleted
    "issues",
    "issue_comment",
    "release",
]
 
GH_HEADERS = lambda token: {
    "Authorization":        f"Bearer {token}",
    "Accept":               "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
 
 
# ─── Signature verification ───────────────────────────────────────────────────
 
def verify_webhook_signature(payload_bytes: bytes, signature_header: str) -> bool:
    """
    Verify the X-Hub-Signature-256 header GitHub sends with every webhook.
    Returns True only if the HMAC matches. Always returns False if secret is empty.
    """
    if not WEBHOOK_SECRET or not signature_header:
        return False
    if not signature_header.startswith("sha256="):
        return False
    expected_sig = hmac.new(
        WEBHOOK_SECRET.encode("utf-8"),
        payload_bytes,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(f"sha256={expected_sig}", signature_header)
 
 
# ─── GitHub REST API calls ────────────────────────────────────────────────────
 
async def get_user_repos(access_token: str) -> List[Dict[str, Any]]:
    """
    Fetch every repo the authenticated user owns or is a member of.
    Handles pagination automatically (up to 1000 repos).
    """
    all_repos: List[Dict[str, Any]] = []
    page = 1
 
    async with httpx.AsyncClient(timeout=15) as client:
        while True:
            resp = await client.get(
                "https://api.github.com/user/repos",
                headers=GH_HEADERS(access_token),
                params={
                    "per_page":  100,
                    "page":      page,
                    "sort":      "updated",
                    "direction": "desc",
                    "affiliation": "owner,collaborator,organization_member",
                },
            )
            if resp.status_code != 200:
                logger.error(f"GitHub /user/repos failed: {resp.status_code} {resp.text}")
                break
 
            data = resp.json()
            if not data:
                break
 
            all_repos.extend(data)
            page += 1
 
            # Stop if we got a full page worth — prevents runaway
            if len(data) < 100:
                break
 
    logger.info(f"Fetched {len(all_repos)} repos from GitHub API")
    return all_repos
 
 
async def register_webhook(
    access_token: str,
    owner: str,
    repo: str,
) -> Tuple[bool, str]:
    """
    Register a webhook on a GitHub repository.
 
    Returns:
        (True, "created")   — new webhook was registered
        (False, "exists")   — webhook already registered, skipped
        (False, "error:...") — GitHub API error (e.g. no admin access)
    """
    if not APP_PUBLIC_URL:
        return False, "error: APP_PUBLIC_URL not set in .env"
 
    webhook_url = f"{APP_PUBLIC_URL}/webhooks/github"
 
    async with httpx.AsyncClient(timeout=15) as client:
        # List existing hooks to avoid duplicates
        list_resp = await client.get(
            f"https://api.github.com/repos/{owner}/{repo}/hooks",
            headers=GH_HEADERS(access_token),
        )
 
        if list_resp.status_code == 404:
            return False, "error: repo not found or no admin access"
 
        if list_resp.status_code == 200:
            for hook in list_resp.json():
                if isinstance(hook, dict):
                    if hook.get("config", {}).get("url") == webhook_url:
                        logger.debug(f"Webhook already exists on {owner}/{repo}")
                        return False, "exists"
 
        # Create the webhook
        create_resp = await client.post(
            f"https://api.github.com/repos/{owner}/{repo}/hooks",
            headers=GH_HEADERS(access_token),
            json={
                "name":   "web",
                "active": True,
                "events": WEBHOOK_EVENTS,
                "config": {
                    "url":          webhook_url,
                    "content_type": "json",
                    "secret":       WEBHOOK_SECRET,
                    "insecure_ssl": "0",
                },
            },
        )
 
    if create_resp.status_code == 201:
        logger.info(f"Webhook registered on {owner}/{repo}")
        return True, "created"
 
    error_msg = create_resp.json().get("message", create_resp.text)
    logger.warning(f"Failed to register webhook on {owner}/{repo}: {error_msg}")
    return False, f"error: {error_msg}"
 
 
async def delete_webhook(access_token: str, owner: str, repo: str) -> bool:
    """Remove the standup bot webhook from a repo (used when user untracks)."""
    webhook_url = f"{APP_PUBLIC_URL}/webhooks/github"
 
    async with httpx.AsyncClient(timeout=15) as client:
        list_resp = await client.get(
            f"https://api.github.com/repos/{owner}/{repo}/hooks",
            headers=GH_HEADERS(access_token),
        )
        if list_resp.status_code != 200:
            return False
 
        for hook in list_resp.json():
            if isinstance(hook, dict) and hook.get("config", {}).get("url") == webhook_url:
                hook_id = hook["id"]
                del_resp = await client.delete(
                    f"https://api.github.com/repos/{owner}/{repo}/hooks/{hook_id}",
                    headers=GH_HEADERS(access_token),
                )
                return del_resp.status_code == 204
 
    return False
 
 
# ─── Historical backfill ──────────────────────────────────────────────────────
 
async def fetch_commits_history(
    access_token: str,
    owner: str,
    repo: str,
    max_pages: int = 10,
) -> List[Dict[str, Any]]:
    """
    Fetch all commits for a repo from GitHub REST API, paginated.
    Returns a flat list of raw commit objects.
    max_pages × 100 = max 1000 commits fetched per repo.
    """
    commits = []
    page    = 1
 
    async with httpx.AsyncClient(timeout=20) as client:
        while page <= max_pages:
            resp = await client.get(
                f"https://api.github.com/repos/{owner}/{repo}/commits",
                headers=GH_HEADERS(access_token),
                params={"per_page": 100, "page": page},
            )
            if resp.status_code == 409:
                # 409 = empty repo, no commits yet
                break
            if resp.status_code != 200:
                logger.warning(
                    f"Commits fetch failed for {owner}/{repo} "
                    f"page={page}: {resp.status_code}"
                )
                break
            data = resp.json()
            if not data:
                break
            commits.extend(data)
            if len(data) < 100:
                break
            page += 1
 
    logger.info(f"Fetched {len(commits)} historical commits for {owner}/{repo}")
    return commits
 
 
async def fetch_pulls_history(
    access_token: str,
    owner: str,
    repo: str,
    max_pages: int = 10,
) -> List[Dict[str, Any]]:
    """
    Fetch all pull requests (open + closed) for a repo, paginated.
    Returns a flat list of raw PR objects.
    """
    pulls = []
    page  = 1
 
    async with httpx.AsyncClient(timeout=20) as client:
        while page <= max_pages:
            resp = await client.get(
                f"https://api.github.com/repos/{owner}/{repo}/pulls",
                headers=GH_HEADERS(access_token),
                params={"state": "all", "per_page": 100, "page": page},
            )
            if resp.status_code != 200:
                logger.warning(
                    f"PRs fetch failed for {owner}/{repo} "
                    f"page={page}: {resp.status_code}"
                )
                break
            data = resp.json()
            if not data:
                break
            pulls.extend(data)
            if len(data) < 100:
                break
            page += 1
 
    logger.info(f"Fetched {len(pulls)} historical PRs for {owner}/{repo}")
    return pulls
 
 
async def fetch_releases_history(
    access_token: str,
    owner: str,
    repo: str,
    max_pages: int = 5,
) -> List[Dict[str, Any]]:
    """
    Fetch all releases for a repo, paginated.
    Returns a flat list of raw release objects.
    """
    releases = []
    page     = 1
 
    async with httpx.AsyncClient(timeout=20) as client:
        while page <= max_pages:
            resp = await client.get(
                f"https://api.github.com/repos/{owner}/{repo}/releases",
                headers=GH_HEADERS(access_token),
                params={"per_page": 100, "page": page},
            )
            if resp.status_code != 200:
                logger.warning(
                    f"Releases fetch failed for {owner}/{repo} "
                    f"page={page}: {resp.status_code}"
                )
                break
            data = resp.json()
            if not data:
                break
            releases.extend(data)
            if len(data) < 100:
                break
            page += 1
 
    logger.info(f"Fetched {len(releases)} historical releases for {owner}/{repo}")
    return releases
 
 
async def backfill_repo_history(
    access_token: str,
    owner: str,
    repo: str,
    repo_id: int,
    repo_full_name: str,
) -> Dict[str, int]:
    """
    Fetch the full historical activity for a repo (commits, PRs, releases)
    and return them as a structured dict ready for bulk insertion into MongoDB.
 
    Returns:
        {
          "commits":  [...normalised event dicts...],
          "pulls":    [...],
          "releases": [...],
        }
 
    The caller is responsible for inserting into MongoDB and deduplicating
    via the github_delivery_id field (format: "backfill-{sha/pr_number}").
    """
    from dateutil import parser as dtparser
 
    def parse_dt(s: str):
        """Parse ISO 8601 timestamp from GitHub into a timezone-aware datetime."""
        if not s:
            return None
        try:
            return dtparser.parse(s)
        except Exception:
            return None
 
    result = {"commits": [], "pulls": [], "releases": []}
 
    # ── Commits ──────────────────────────────────────────────────────────────
    raw_commits = await fetch_commits_history(access_token, owner, repo)
    for c in raw_commits:
        sha       = (c.get("sha") or "")[:12]
        commit    = c.get("commit") or {}
        author    = (
            (c.get("author") or {}).get("login")
            or (commit.get("author") or {}).get("name")
            or "unknown"
        )
        message   = (commit.get("message") or "")[:500]
        committed = parse_dt((commit.get("author") or {}).get("date"))
        result["commits"].append({
            "repo_id":            repo_id,
            "repo_full_name":     repo_full_name,
            "author_github":      author,
            "event_type":         "commit",
            "ref_identity":       sha,
            "summary_text":       message,
            "raw_payload":        c,
            "github_delivery_id": f"backfill-commit-{c.get('sha', sha)}",
            "created_at":         committed,
        })
 
    # ── Pull Requests ─────────────────────────────────────────────────────────
    raw_pulls = await fetch_pulls_history(access_token, owner, repo)
    for pr in raw_pulls:
        number  = pr.get("number", "?")
        author  = (pr.get("user") or {}).get("login", "unknown")
        title   = pr.get("title", "")
        body    = (pr.get("body") or "")[:300]
        state   = pr.get("state", "").upper()
        merged  = pr.get("merged_at") is not None
        action  = "MERGED" if merged else state
        created = parse_dt(pr.get("created_at"))
        result["pulls"].append({
            "repo_id":            repo_id,
            "repo_full_name":     repo_full_name,
            "author_github":      author,
            "event_type":         "pull_request",
            "ref_identity":       f"PR#{number}",
            "summary_text":       f"[{action}] {title} — {body}",
            "raw_payload":        pr,
            "github_delivery_id": f"backfill-pr-{repo_id}-{number}",
            "created_at":         created,
        })
 
    # ── Releases ──────────────────────────────────────────────────────────────
    raw_releases = await fetch_releases_history(access_token, owner, repo)
    for rel in raw_releases:
        author  = (rel.get("author") or {}).get("login", "unknown")
        tag     = rel.get("tag_name", "?")
        name    = rel.get("name") or tag
        body    = (rel.get("body") or "")[:300]
        created = parse_dt(rel.get("created_at"))
        result["releases"].append({
            "repo_id":            repo_id,
            "repo_full_name":     repo_full_name,
            "author_github":      author,
            "event_type":         "release",
            "ref_identity":       tag,
            "summary_text":       f"[RELEASE] {name} — {body}",
            "raw_payload":        rel,
            "github_delivery_id": f"backfill-release-{repo_id}-{tag}",
            "created_at":         created,
        })
 
    logger.info(
        f"Backfill prepared for {repo_full_name}: "
        f"{len(result['commits'])} commits, "
        f"{len(result['pulls'])} PRs, "
        f"{len(result['releases'])} releases"
    )
    return result
 
 
# ─── Repository file tree ─────────────────────────────────────────────────────
 
async def fetch_repo_file_tree(
    access_token: str,
    owner: str,
    repo: str,
    max_files: int = 500,
) -> str:
    """
    Fetch the full recursive file tree of a repo using the Git Trees API.
    Returns a formatted string like:
        src/
          auth/
            auth.py
            jwt.py
          models/
            user.py
        main.py
        requirements.txt
 
    Falls back to a flat list if the tree is truncated by GitHub.
    Returns an empty string if the repo is empty or the API fails.
    """
    async with httpx.AsyncClient(timeout=20) as client:
        # First get the default branch HEAD sha
        repo_resp = await client.get(
            f"https://api.github.com/repos/{owner}/{repo}",
            headers=GH_HEADERS(access_token),
        )
        if repo_resp.status_code != 200:
            logger.warning(f"Could not fetch repo metadata for {owner}/{repo}")
            return ""
 
        default_branch = repo_resp.json().get("default_branch", "main")
 
        # Get the recursive tree for the default branch
        tree_resp = await client.get(
            f"https://api.github.com/repos/{owner}/{repo}/git/trees/{default_branch}",
            headers=GH_HEADERS(access_token),
            params={"recursive": "1"},
        )
 
    if tree_resp.status_code == 409:
        return ""  # empty repo
 
    if tree_resp.status_code != 200:
        logger.warning(
            f"File tree fetch failed for {owner}/{repo}: {tree_resp.status_code}"
        )
        return ""
 
    data  = tree_resp.json()
    items = data.get("tree", [])
 
    # Filter to files only (blobs), skip .git internals, limit total count
    files = [
        item["path"] for item in items
        if item.get("type") == "blob"
        and not item["path"].startswith(".git")
    ][:max_files]
 
    if not files:
        return ""
 
    truncated = data.get("truncated", False)
 
    # Build an indented tree string
    tree_lines = _build_tree_string(files)
 
    suffix = "\n... (tree truncated, showing first entries)" if truncated else ""
    return tree_lines + suffix
 
 
def _build_tree_string(file_paths: list) -> str:
    """
    Convert a flat list of file paths into an indented tree display.
    e.g. ["src/auth/auth.py", "src/models/user.py", "main.py"]
    becomes:
        src/
          auth/
            auth.py
          models/
            user.py
        main.py
    """
    # Build a nested dict tree
    tree: dict = {}
    for path in sorted(file_paths):
        parts = path.split("/")
        node  = tree
        for part in parts:
            node = node.setdefault(part, {})
 
    lines: list = []
 
    def render(node: dict, indent: int = 0):
        prefix = "  " * indent
        # Sort: directories first, then files
        dirs  = [(k, v) for k, v in node.items() if v]
        files = [(k, v) for k, v in node.items() if not v]
        for name, children in sorted(dirs):
            lines.append(f"{prefix}{name}/")
            render(children, indent + 1)
        for name, _ in sorted(files):
            lines.append(f"{prefix}{name}")
 
    render(tree)
    return "\n".join(lines)
