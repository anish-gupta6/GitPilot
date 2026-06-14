import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from jose import JWTError, jwt

from models import UserDocument

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Auth"])

# ─── Config (all from .env) ───────────────────────────────────────────────────

GITHUB_CLIENT_ID     = os.getenv("GITHUB_CLIENT_ID")
GITHUB_CLIENT_SECRET = os.getenv("GITHUB_CLIENT_SECRET")
JWT_SECRET           = os.getenv("JWT_SECRET")
JWT_ALGORITHM        = "HS256"
JWT_EXPIRE_DAYS      = 7
COOKIE_NAME          = "standup_session"
FRONTEND_URL         = os.getenv("FRONTEND_URL")
APP_PUBLIC_URL       = os.getenv("APP_PUBLIC_URL")

# The exact URL GitHub redirects to after the user approves the OAuth app.
# Must match EXACTLY what you register in:
#   GitHub → Settings → Developer Settings → OAuth Apps → your app
#   → "Authorization callback URL"
# e.g. during local dev with ngrok: https://abc123.ngrok-free.app/auth/callback
# e.g. in production:               https://yourdomain.com/auth/callback
GITHUB_REDIRECT_URI = f"{APP_PUBLIC_URL}/auth/callback"

# GitHub OAuth scopes:
#   repo            → read private/public repos
#   admin:repo_hook → create/list/delete webhooks on repos
GITHUB_OAUTH_SCOPES = "repo,admin:repo_hook"


# ─── JWT helpers ─────────────────────────────────────────────────────────────

def create_jwt(user_id: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(days=JWT_EXPIRE_DAYS)
    return jwt.encode({"sub": user_id, "exp": expire}, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_jwt(token: str) -> Optional[str]:
    """Returns user_id string or None if invalid/expired."""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload.get("sub")
    except JWTError:
        return None


# ─── Auth dependency — use this in protected routes ──────────────────────────

async def get_current_user(request: Request) -> UserDocument:
    """
    FastAPI dependency. Reads the JWT session cookie and returns the UserDocument.
    Raises HTTP 401 if missing, expired, or invalid.
    """
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Not authenticated. Please log in via /auth/login"
        )

    user_id = decode_jwt(token)
    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="Session expired. Please log in again."
        )

    user = await UserDocument.get(user_id)
    if not user:
        raise HTTPException(status_code=401, detail="User not found.")

    return user


# ─── Routes ───────────────────────────────────────────────────────────────────

@router.get("/login", summary="Redirect to GitHub OAuth consent screen")
async def login():
    """
    Step 1: Redirect the browser to GitHub's OAuth authorisation page.

    GitHub will show the user a consent screen listing the requested scopes.
    After the user approves, GitHub redirects to GITHUB_REDIRECT_URI with ?code=XYZ.

    The redirect_uri passed here MUST match the "Authorization callback URL"
    you set in your GitHub OAuth App settings exactly — including protocol and path.
    """
    if not GITHUB_CLIENT_ID:
        raise HTTPException(
            status_code=500,
            detail="GITHUB_CLIENT_ID not configured. Check your .env file."
        )

    logger.info(f"OAuth login initiated → redirect_uri={GITHUB_REDIRECT_URI}")

    github_oauth_url = (
        "https://github.com/login/oauth/authorize"
        f"?client_id={GITHUB_CLIENT_ID}"
        f"&redirect_uri={GITHUB_REDIRECT_URI}"
        f"&scope={GITHUB_OAUTH_SCOPES}"
    )
    return RedirectResponse(url=github_oauth_url)


@router.get("/callback", summary="GitHub OAuth callback — exchanges code for access token")
async def callback(code: str, request: Request):
    """
    Step 2: GitHub redirects here with ?code=XYZ after the user approves.

    This handler:
      1. Exchanges the one-time code for a GitHub access token
      2. Uses the access token to fetch the user's GitHub profile
      3. Upserts the user record in MongoDB (stores the access token)
      4. Issues a signed JWT as an HttpOnly session cookie
      5. Redirects the browser to the dashboard (FRONTEND_URL)

    The redirect_uri sent in the token exchange must match Step 1 exactly.
    GitHub verifies this as a security measure.
    """
    if not GITHUB_CLIENT_SECRET:
        raise HTTPException(
            status_code=500,
            detail="GITHUB_CLIENT_SECRET not configured. Check your .env file."
        )

    logger.info(f"OAuth callback received, exchanging code for token...")

    # ── 1. Exchange the one-time code for a GitHub access token ──────────────
    async with httpx.AsyncClient(timeout=10) as client:
        token_resp = await client.post(
            "https://github.com/login/oauth/access_token",
            json={
                "client_id":     GITHUB_CLIENT_ID,
                "client_secret": GITHUB_CLIENT_SECRET,
                "code":          code,
                # Must match the redirect_uri from Step 1 exactly
                "redirect_uri":  GITHUB_REDIRECT_URI,
            },
            headers={"Accept": "application/json"},
        )

    token_data   = token_resp.json()
    access_token = token_data.get("access_token")

    if not access_token:
        error = token_data.get("error_description", "Unknown error from GitHub")
        logger.error(f"GitHub token exchange failed: {error}")
        raise HTTPException(
            status_code=400,
            detail=f"GitHub OAuth failed: {error}. "
                   f"Make sure your callback URL in GitHub matches: {GITHUB_REDIRECT_URI}"
        )

    # ── 2. Fetch the authenticated user's GitHub profile ─────────────────────
    async with httpx.AsyncClient(timeout=10) as client:
        user_resp = await client.get(
            "https://api.github.com/user",
            headers={
                "Authorization":        f"Bearer {access_token}",
                "Accept":               "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )

    if user_resp.status_code != 200:
        raise HTTPException(
            status_code=400,
            detail="Failed to fetch GitHub user profile."
        )

    gh_user         = user_resp.json()
    github_username = gh_user["login"]
    github_user_id  = gh_user["id"]

    logger.info(f"OAuth callback: authenticated as @{github_username} (id={github_user_id})")

    # ── 3. Upsert user in MongoDB ─────────────────────────────────────────────
    user = await UserDocument.find_one(UserDocument.github_username == github_username)
    now  = datetime.now(timezone.utc)

    if user:
        # Refresh token and profile on every login
        user.github_access_token = access_token
        user.github_user_id      = github_user_id
        user.display_name        = gh_user.get("name") or github_username
        user.avatar_url          = gh_user.get("avatar_url")
        user.updated_at          = now
        await user.save()
        logger.info(f"Updated existing user: @{github_username}")
    else:
        user = UserDocument(
            github_username     = github_username,
            github_user_id      = github_user_id,
            github_access_token = access_token,
            display_name        = gh_user.get("name") or github_username,
            avatar_url          = gh_user.get("avatar_url"),
        )
        await user.insert()
        logger.info(f"Created new user: @{github_username}")

    # ── 4. Issue JWT session cookie and redirect to dashboard ─────────────────
    jwt_token = create_jwt(str(user.id))
    response  = RedirectResponse(url=FRONTEND_URL, status_code=302)
    response.set_cookie(
        key      = COOKIE_NAME,
        value    = jwt_token,
        httponly = True,              # JS cannot read this — XSS protection
        samesite = "lax",            # sent on top-level navigations — CSRF protection
        max_age  = JWT_EXPIRE_DAYS * 86400,
        secure   = False,            # ← set True in production (requires HTTPS)
    )
    return response


@router.get("/me", summary="Return the currently logged-in user's profile")
async def me(request: Request):
    """Returns basic profile info for the authenticated user."""
    user = await get_current_user(request)
    return {
        "github_username": user.github_username,
        "display_name":    user.display_name,
        "avatar_url":      user.avatar_url,
        "tracked_repos":   len(user.tracked_repo_ids),
    }


@router.post("/logout", summary="Clear the session cookie")
async def logout():
    """Deletes the JWT session cookie, effectively logging the user out."""
    response = JSONResponse({"status": "logged out"})
    response.delete_cookie(COOKIE_NAME)
    return response