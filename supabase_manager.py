import logging
import os

import httpx
from dotenv import load_dotenv
from fastapi import HTTPException
from supabase import AsyncClient, create_async_client

load_dotenv()
logger = logging.getLogger(__name__)
_client: AsyncClient | None = None


# ==================== SUPABASE CONFIGURATION ====================

def _supabase_credentials() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
    if not url or not key:
        raise HTTPException(
            status_code=503,
            detail="Supabase is not configured. Set SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY.",
        )
    return url.rstrip("/"), key


async def get_supabase_client() -> AsyncClient:
    """Create and reuse the async Supabase client for this API process."""
    global _client
    if _client is not None:
        return _client

    url, key = _supabase_credentials()
    try:
        _client = await create_async_client(url, key)
    except Exception as exc:
        logger.exception("Could not initialize the Supabase client")
        raise HTTPException(status_code=503, detail="Supabase is unavailable.") from exc
    return _client


# ==================== SUPABASE AUTH HELPER ====================

async def sign_in_with_password(*, email: str, password: str) -> dict[str, object]:
    """Authenticate through Supabase Auth without storing a session on the API client."""
    url, key = _supabase_credentials()
    try:
        async with httpx.AsyncClient(timeout=15.0) as http_client:
            response = await http_client.post(
                f"{url}/auth/v1/token?grant_type=password",
                headers={"apikey": key},
                json={"email": email, "password": password},
            )
    except httpx.RequestError as exc:
        logger.warning("Supabase Auth could not be reached")
        raise HTTPException(status_code=502, detail="Supabase Auth is unavailable.") from exc

    if response.status_code in (400, 401):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if response.is_error:
        logger.error("Supabase Auth sign-in failed with status %s", response.status_code)
        raise HTTPException(status_code=502, detail="Supabase Auth could not complete sign-in.")

    try:
        data = response.json()
        user = data["user"]
        return {
            "access_token": data["access_token"],
            "refresh_token": data["refresh_token"],
            "token_type": data.get("token_type", "bearer"),
            "expires_in": data["expires_in"],
            "user_id": str(user["id"]),
            "email": user.get("email", email),
        }
    except (KeyError, TypeError, ValueError) as exc:
        logger.error("Supabase Auth returned an incomplete sign-in response")
        raise HTTPException(status_code=502, detail="Supabase Auth returned an invalid response.") from exc


# ==================== SUPABASE STORAGE HELPER ====================

async def verify_user_and_upload(
    *, access_token: str, user_id: str, object_path: str, content: bytes, content_type: str
) -> None:
    """Upload one evidence file using the authenticated user's JWT (RLS applies)."""
    client = await get_supabase_client()
    user_client = client.with_token(access_token)
    bucket = os.getenv("SUPABASE_STORAGE_BUCKET", "claim-evidence")
    try:
        await user_client.storage.from_(bucket).upload(
            path=object_path,
            file=content,
            file_options={"content-type": content_type, "upsert": "false"},
        )
    except Exception as exc:
        logger.exception("Supabase Storage upload failed for user %s", user_id)
        raise HTTPException(
            status_code=502,
            detail="Evidence could not be saved. Check that the bucket and Storage RLS policy are configured.",
        ) from exc
