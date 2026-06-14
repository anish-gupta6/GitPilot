import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from dotenv import load_dotenv
load_dotenv()

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from agent import answer_question, check_ollama_health, generate_summary
from auth import get_current_user, router as auth_router
from database import close_database, get_motor_client, init_database
from github_client import (
    backfill_repo_history,
    delete_webhook,
    fetch_repo_file_tree,
    get_user_repos,
    register_webhook,
    verify_webhook_signature,
)
from models import GitEventDocument, RepositoryDocument, UserDocument
from schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    RepositoriesListResponse,
    RepositoryOut,
    RepoSyncResponse,
    SummaryResponse,
    WebhookResponse,
)

#  Logging 

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

#  App 

app = FastAPI(
    title="GitPilot AI Standup Bot",
    description="GitHub OAuth + webhook ingestion + AI-powered daily standups",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register auth routes (/auth/login, /auth/callback, /auth/me, /auth/logout)
app.include_router(auth_router)


#  Lifecycle 

@app.on_event("startup")
async def startup():
    await init_database()
    logger.info("Application startup complete.")


@app.on_event("shutdown")
async def shutdown():
    await close_database()
    logger.info("Application shutdown complete.")


#  Webhook payload parser 

def _extract_events_from_payload(
    event_type_header: str,
    payload: Dict[str, Any],
) -> List[dict]:
    """
    Normalise a raw GitHub webhook payload into a flat list of event dicts.
    Handles: push, pull_request, pull_request_review,
             pull_request_review_comment, create, delete,
             issues, issue_comment, release, ping.
    """
    events = []
    repo      = payload.get("repository", {})
    repo_id   = repo.get("id", 0)
    repo_name = repo.get("name", "unknown")
    repo_org  = (repo.get("owner") or {}).get("login", "unknown")
    repo_full = repo.get("full_name", f"{repo_org}/{repo_name}")

    def base(author: str, etype: str, ref_id: str, summary: str) -> dict:
        return {
            "repo_id":        repo_id,
            "repo_full_name": repo_full,
            "author_github":  author or "unknown",
            "event_type":     etype,
            "ref_identity":   ref_id,
            "summary_text":   summary[:600],
        }

    sender = (payload.get("sender") or {}).get("login", "unknown")

    if event_type_header == "ping":
        # GitHub sends a ping when the webhook is first registered — just acknowledge
        return []

    elif event_type_header == "push":
        commits = payload.get("commits", [])
        ref     = payload.get("ref", "").replace("refs/heads/", "")
        for commit in commits:
            author = (
                (commit.get("author") or {}).get("username")
                or (commit.get("author") or {}).get("name")
                or sender
            )
            events.append(base(
                author,
                "commit",
                commit.get("id", "")[:12],
                f"[{ref}] {commit.get('message', '')}",
            ))

    elif event_type_header == "pull_request":
        pr     = payload.get("pull_request", {})
        action = payload.get("action", "")
        author = (pr.get("user") or {}).get("login", sender)
        events.append(base(
            author,
            "pull_request",
            f"PR#{pr.get('number', '?')}",
            f"[{action.upper()}] {pr.get('title', '')} — {(pr.get('body') or '')[:300]}",
        ))

    elif event_type_header == "pull_request_review":
        review = payload.get("review", {})
        pr     = payload.get("pull_request", {})
        author = (review.get("user") or {}).get("login", sender)
        state  = review.get("state", "reviewed").upper()
        events.append(base(
            author,
            "review",
            f"PR#{pr.get('number', '?')}-review",
            f"[{state}] on '{pr.get('title', '')}' — {(review.get('body') or 'No comment')[:300]}",
        ))

    elif event_type_header == "pull_request_review_comment":
        comment = payload.get("comment", {})
        pr      = payload.get("pull_request", {})
        author  = (comment.get("user") or {}).get("login", sender)
        events.append(base(
            author,
            "review_comment",
            f"PR#{pr.get('number', '?')}-comment",
            f"[REVIEW COMMENT] on '{pr.get('title', '')}' — {comment.get('body', '')[:300]}",
        ))

    elif event_type_header == "create":
        ref_type = payload.get("ref_type", "")   # 'branch' or 'tag'
        ref      = payload.get("ref", "")
        events.append(base(
            sender, "create", ref,
            f"[CREATED {ref_type.upper()}] {ref}",
        ))

    elif event_type_header == "delete":
        ref_type = payload.get("ref_type", "")
        ref      = payload.get("ref", "")
        events.append(base(
            sender, "delete", ref,
            f"[DELETED {ref_type.upper()}] {ref}",
        ))

    elif event_type_header == "issues":
        issue  = payload.get("issue", {})
        action = payload.get("action", "")
        author = (issue.get("user") or {}).get("login", sender)
        events.append(base(
            author,
            "issue",
            f"issue#{issue.get('number', '?')}",
            f"[ISSUE {action.upper()}] {issue.get('title', '')} — {(issue.get('body') or '')[:300]}",
        ))

    elif event_type_header == "issue_comment":
        comment = payload.get("comment", {})
        issue   = payload.get("issue", {})
        author  = (comment.get("user") or {}).get("login", sender)
        events.append(base(
            author,
            "issue_comment",
            f"issue#{issue.get('number', '?')}-comment",
            f"[ISSUE COMMENT] on '{issue.get('title', '')}' — {comment.get('body', '')[:300]}",
        ))

    elif event_type_header == "release":
        release = payload.get("release", {})
        action  = payload.get("action", "")
        events.append(base(
            sender,
            "release",
            release.get("tag_name", "?"),
            f"[RELEASE {action.upper()}] {release.get('name', '')} — {(release.get('body') or '')[:300]}",
        ))

    return events


async def _process_webhook(
    event_type_header: str,
    delivery_id: str,
    payload: Dict[str, Any],
):
    """
    Background task: parse the webhook payload, upsert repo+author,
    and persist each extracted event as a GitEventDocument.
    The delivery_id unique index prevents duplicate processing.
    """
    try:
        repo_raw = payload.get("repository", {})
        if not repo_raw:
            logger.warning(f"Webhook '{event_type_header}' missing repository key, skipping.")
            return

        repo_id   = repo_raw.get("id", 0)
        repo_name = repo_raw.get("name", "unknown")
        repo_org  = (repo_raw.get("owner") or {}).get("login", "unknown")
        repo_full = repo_raw.get("full_name", f"{repo_org}/{repo_name}")

        # Upsert repository document
        existing_repo = await RepositoryDocument.find_one(
            RepositoryDocument.github_repo_id == repo_id
        )
        if existing_repo:
            existing_repo.updated_at = datetime.now(timezone.utc)
            await existing_repo.save()
        else:
            await RepositoryDocument(
                github_repo_id = repo_id,
                name           = repo_name,
                organization   = repo_org,
                full_name      = repo_full,
                private        = repo_raw.get("private", False),
                html_url       = repo_raw.get("html_url"),
                description    = repo_raw.get("description"),
            ).insert()
            logger.info(f"New repository auto-registered from webhook: {repo_full}")

        # Extract normalised events from payload
        events = _extract_events_from_payload(event_type_header, payload)
        if not events:
            logger.info(f"Event '{event_type_header}' produced no storable records.")
            return

        stored = 0
        for idx, ev in enumerate(events):
            # Per-commit delivery IDs: append index to make them unique
            per_event_delivery = f"{delivery_id}-{idx}" if delivery_id else None

            # Auto-upsert the event author as a lightweight user record
            existing_user = await UserDocument.find_one(
                UserDocument.github_username == ev["author_github"]
            )
            if not existing_user:
                await UserDocument(github_username=ev["author_github"]).insert()

            # Persist the event (delivery_id sparse-unique index prevents duplicates)
            try:
                await GitEventDocument(
                    repo_id            = ev["repo_id"],
                    repo_full_name     = ev["repo_full_name"],
                    author_github      = ev["author_github"],
                    event_type         = ev["event_type"],
                    ref_identity       = ev["ref_identity"],
                    summary_text       = ev["summary_text"],
                    raw_payload        = payload,
                    github_delivery_id = per_event_delivery,
                ).insert()
                stored += 1
            except Exception as dup_exc:
                logger.debug(f"Duplicate event skipped ({per_event_delivery}): {dup_exc}")

        logger.info(f"Stored {stored}/{len(events)} event(s) for {repo_full} [{event_type_header}]")

    except Exception as exc:
        logger.error(f"Webhook background processing failed: {exc}", exc_info=True)


#  System 

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Liveness + readiness probe — checks MongoDB and Ollama."""
    db_status = "ok"
    try:
        client = get_motor_client()
        await client.admin.command("ping")
    except Exception:
        db_status = "unreachable"

    ollama_status = await check_ollama_health()

    return HealthResponse(
        status    = "ok" if db_status == "ok" else "degraded",
        database  = db_status,
        ollama    = ollama_status,
        timestamp = datetime.now(timezone.utc),
    )


#  Webhook ingestion 

@app.post(
    "/webhooks/github",
    response_model=WebhookResponse,
    status_code=status.HTTP_200_OK,
    tags=["Webhooks"],
)
async def receive_github_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
):
    """
    Receive GitHub webhook events.
    - Verifies HMAC-SHA256 signature before processing anything.
    - Responds 200 immediately; all DB work runs in a BackgroundTask.
    """
    payload_bytes   = await request.body()
    signature       = request.headers.get("X-Hub-Signature-256", "")
    event_type      = request.headers.get("X-GitHub-Event", "unknown")
    delivery_id     = request.headers.get("X-GitHub-Delivery", "")

    # Reject requests with invalid or missing signatures
    if not verify_webhook_signature(payload_bytes, signature):
        logger.warning(f"Rejected webhook with invalid signature. Event: {event_type}")
        raise HTTPException(status_code=401, detail="Invalid webhook signature.")

    try:
        payload: Dict[str, Any] = json.loads(payload_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    background_tasks.add_task(_process_webhook, event_type, delivery_id, payload)
    return WebhookResponse(
        status  = "accepted",
        message = f"Event '{event_type}' queued for processing.",
    )


#  Repositories 

@app.post(
    "/api/user/repos/sync",
    response_model=RepoSyncResponse,
    tags=["Repositories"],
)
async def sync_user_repos(
    request: Request,
    background_tasks: BackgroundTasks,
):
    """
    Full sync for the logged-in user:
      1. Fetch all their GitHub repos via REST API
      2. Upsert each repo in MongoDB
      3. Backfill full historical activity (commits, PRs, releases) for NEW repos
      4. Register a webhook on each repo for future real-time events
      5. Update the user's tracked_repo_ids list

    Safe to call multiple times:
      - Already-tracked repos skip backfill (events already in DB)
      - Already-registered webhooks are detected and skipped
      - Duplicate events are ignored via the sparse unique delivery_id index
    """
    user = await get_current_user(request)

    if not user.github_access_token:
        raise HTTPException(
            status_code=400,
            detail="No GitHub access token stored. Please log out and log in again."
        )

    gh_repos = await get_user_repos(user.github_access_token)

    registered       = 0
    skipped          = 0
    events_backfilled = 0
    errors: List[str] = []
    repo_ids: List[int] = []

    for gh_repo in gh_repos:
        owner        = gh_repo["owner"]["login"]
        name         = gh_repo["name"]
        rid          = gh_repo["id"]
        full_name    = gh_repo["full_name"]
        repo_ids.append(rid)

        # Upsert repo document ─
        existing = await RepositoryDocument.find_one(
            RepositoryDocument.github_repo_id == rid
        )
        if existing:
            existing.updated_at  = datetime.now(timezone.utc)
            existing.description = gh_repo.get("description")
            await existing.save()
        else:
            await RepositoryDocument(
                github_repo_id = rid,
                name           = name,
                organization   = owner,
                full_name      = full_name,
                private        = gh_repo.get("private", False),
                html_url       = gh_repo.get("html_url"),
                description    = gh_repo.get("description"),
            ).insert()

        # Backfill full history for this repo 
        # Check if we already have events for this repo in the DB.
        # If yes, skip backfill — history already imported.
        # If no events exist yet, fetch everything from GitHub REST API.
        existing_event_count = await GitEventDocument.find(
            GitEventDocument.repo_id == rid
        ).count()

        if existing_event_count == 0:
            logger.info(f"No existing events for {full_name}, starting backfill...")
            try:
                history = await backfill_repo_history(
                    access_token   = user.github_access_token,
                    owner          = owner,
                    repo           = name,
                    repo_id        = rid,
                    repo_full_name = full_name,
                )

                all_events = (
                    history["commits"]
                    + history["pulls"]
                    + history["releases"]
                )

                inserted = 0
                dupes    = 0

                for ev in all_events:
                    # Extract created_at BEFORE constructing the document
                    # (GitEventDocument has a default for it, we override below)
                    created_at         = ev.pop("created_at", None)
                    delivery_id        = ev.get("github_delivery_id")

                    # Upsert the author as a minimal user record
                    try:
                        author_exists = await UserDocument.find_one(
                            UserDocument.github_username == ev["author_github"]
                        )
                        if not author_exists:
                            await UserDocument(github_username=ev["author_github"]).insert()
                    except Exception:
                        pass  

                    # Build and insert the event document
                    try:
                        doc = GitEventDocument(**ev)
                        if created_at:
                            doc.created_at = created_at  # use real historical timestamp
                        await doc.insert()
                        inserted += 1
                        events_backfilled += 1
                    except Exception as ins_exc:
                        err_str = str(ins_exc)
                        if "duplicate" in err_str.lower() or "E11000" in err_str:
                            dupes += 1  # already in DB from a previous sync
                        else:
                            logger.warning(
                                f"Event insert failed [{delivery_id}]: {ins_exc}"
                            )

                logger.info(
                    f"Backfill done for {full_name}: "
                    f"{inserted} inserted, {dupes} duplicates skipped "
                    f"(total fetched: {len(all_events)})"
                )

            except Exception as exc:
                logger.error(f"Backfill failed for {full_name}: {exc}", exc_info=True)
                errors.append(f"{full_name}: backfill error — {exc}")
        else:
            logger.info(
                f"Skipping backfill for {full_name} "
                f"({existing_event_count} events already in DB)"
            )

        # Register webhook for real-time future events ─
        ok, reason = await register_webhook(user.github_access_token, owner, name)
        if ok:
            registered += 1
        elif reason == "exists":
            skipped += 1
        else:
            errors.append(f"{full_name}: webhook — {reason}")

    # Update user's tracked repo list 
    user.tracked_repo_ids = repo_ids
    user.updated_at       = datetime.now(timezone.utc)
    await user.save()

    logger.info(
        f"Sync complete for @{user.github_username}: "
        f"{len(gh_repos)} repos · {events_backfilled} events backfilled · "
        f"{registered} webhooks registered · {skipped} already existed · "
        f"{len(errors)} errors"
    )

    return RepoSyncResponse(
        synced                   = len(gh_repos),
        webhooks_registered      = registered,
        webhooks_already_existed = skipped,
        events_backfilled        = events_backfilled,
        errors                   = errors,
    )


@app.get(
    "/api/repositories",
    response_model=RepositoriesListResponse,
    tags=["Repositories"],
)
async def list_repositories(request: Request):
    """Return repos tracked by the currently logged-in user."""
    user = await get_current_user(request)

    if not user.tracked_repo_ids:
        return RepositoriesListResponse(repositories=[], total=0)

    repos = await RepositoryDocument.find(
        {"github_repo_id": {"$in": user.tracked_repo_ids}}
    ).sort("-updated_at").to_list()

    return RepositoriesListResponse(
        repositories=[
            RepositoryOut(
                id             = str(r.id),
                github_repo_id = r.github_repo_id,
                name           = r.name,
                organization   = r.organization,
                full_name      = r.full_name,
                private        = r.private,
                description    = r.description,
                html_url       = r.html_url,
                updated_at     = r.updated_at,
            )
            for r in repos
        ],
        total=len(repos),
    )


@app.delete(
    "/api/user/repos/{repo_id}/track",
    tags=["Repositories"],
)
async def untrack_repo(repo_id: int, request: Request):
    """Stop tracking a repo: remove webhook from GitHub and remove from user's list."""
    user = await get_current_user(request)

    repo = await RepositoryDocument.find_one(
        RepositoryDocument.github_repo_id == repo_id
    )
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found.")

    # Remove webhook from GitHub
    removed = await delete_webhook(
        user.github_access_token,
        repo.organization,
        repo.name,
    )

    # Remove from user's tracked list
    user.tracked_repo_ids = [r for r in user.tracked_repo_ids if r != repo_id]
    user.updated_at = datetime.now(timezone.utc)
    await user.save()

    return {
        "status":          "untracked",
        "repo":            repo.full_name,
        "webhook_removed": removed,
    }


#  Reports 

@app.get(
    "/api/reports/{repo_id}/summary",
    response_model=SummaryResponse,
    tags=["Reports"],
)
async def get_repo_summary(repo_id: int, request: Request):
    """
    Aggregate the last 24 hours of events for {repo_id}
    and generate an AI standup summary via Ollama.
    User must be authenticated and tracking this repo.
    """
    user = await get_current_user(request)

    if repo_id not in user.tracked_repo_ids:
        raise HTTPException(status_code=403, detail="You are not tracking this repository.")

    repo = await RepositoryDocument.find_one(
        RepositoryDocument.github_repo_id == repo_id
    )
    if not repo:
        raise HTTPException(status_code=404, detail=f"Repository {repo_id} not found.")

    # Try last 24h first. If empty (e.g. repo has only historical data),
    # fall back to the most recent 200 events regardless of age so the
    # summary is always useful for existing repos being registered.
    since        = datetime.now(timezone.utc) - timedelta(hours=24)
    period_hours = 24

    events = (
        await GitEventDocument.find(
            GitEventDocument.repo_id    == repo_id,
            GitEventDocument.created_at >= since,
        )
        .sort(-GitEventDocument.created_at)
        .to_list()
    )

    if not events:
        # No recent activity — use the most recent 200 events from history
        events = (
            await GitEventDocument.find(
                GitEventDocument.repo_id == repo_id,
            )
            .sort(-GitEventDocument.created_at)
            .limit(200)
            .to_list()
        )
        if events:
            oldest = events[-1].created_at
            newest = events[0].created_at
            period_hours = max(1, int((newest - oldest).total_seconds() / 3600))
            logger.info(
                f"No 24h events for {repo.full_name}, "
                f"using {len(events)} historical events spanning {period_hours}h"
            )

    try:
        summary_md = await generate_summary(
            repo_full_name = repo.full_name,
            events         = events,
            period_hours   = period_hours,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return SummaryResponse(
        repo_full_name   = repo.full_name,
        period_hours     = period_hours,
        event_count      = len(events),
        summary_markdown = summary_md,
        generated_at     = datetime.now(timezone.utc),
    )


@app.post(
    "/api/reports/{repo_id}/chat",
    response_model=ChatResponse,
    tags=["Reports"],
)
async def chat_with_repo(repo_id: int, body: ChatRequest, request: Request):
    """
    Answer a natural-language question about the repo.

    Two modes are supported automatically:
    - Activity questions ("who pushed today?") → uses recent event log
    - Code navigation questions ("where is authentication implemented?") →
      fetches the full file tree from GitHub and uses it alongside events
      so the LLM can point to specific files and modules.
    """
    user = await get_current_user(request)

    if repo_id not in user.tracked_repo_ids:
        raise HTTPException(status_code=403, detail="You are not tracking this repository.")

    repo = await RepositoryDocument.find_one(
        RepositoryDocument.github_repo_id == repo_id
    )
    if not repo:
        raise HTTPException(status_code=404, detail=f"Repository {repo_id} not found.")

    # Fetch events (48h window, fall back to 300 most recent) 
    since        = datetime.now(timezone.utc) - timedelta(hours=48)
    period_hours = 48

    events = (
        await GitEventDocument.find(
            GitEventDocument.repo_id    == repo_id,
            GitEventDocument.created_at >= since,
        )
        .sort(-GitEventDocument.created_at)
        .to_list()
    )

    if not events:
        events = (
            await GitEventDocument.find(
                GitEventDocument.repo_id == repo_id,
            )
            .sort(-GitEventDocument.created_at)
            .limit(300)
            .to_list()
        )
        if events:
            oldest       = events[-1].created_at
            newest       = events[0].created_at
            period_hours = max(1, int((newest - oldest).total_seconds() / 3600))

    # Fetch file tree for code navigation questions ─
    # Detects intent in agent.py (_is_code_nav_question).
    # We always fetch the tree here so agent.py can decide whether to use it.
    # Uses the stored access token so private repos are also supported.
    file_tree: str = ""
    if user.github_access_token:
        try:
            file_tree = await fetch_repo_file_tree(
                access_token = user.github_access_token,
                owner        = repo.organization,
                repo         = repo.name,
            )
        except Exception as tree_exc:
            logger.warning(f"File tree fetch failed for {repo.full_name}: {tree_exc}")

    # Ask the LLM 
    try:
        answer = await answer_question(
            repo_full_name = repo.full_name,
            question       = body.message,
            events         = events,
            period_hours   = period_hours,
            file_tree      = file_tree or None,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return ChatResponse(
        repo_full_name = repo.full_name,
        question       = body.message,
        answer         = answer,
        context_events = len(events),
        answered_at    = datetime.now(timezone.utc),
    )


#  Static files — mount LAST so all API routes take priority ─

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")