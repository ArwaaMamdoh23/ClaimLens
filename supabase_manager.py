import asyncio
import logging
import os
from pathlib import Path
from uuid import UUID

from dotenv import load_dotenv
from fastapi import HTTPException
from supabase import AsyncClient, create_async_client

load_dotenv(Path(__file__).with_name(".env"))
logger = logging.getLogger(__name__)
_client: AsyncClient | None = None
_local_user_id: str | None = None


# ==================== SUPABASE CONFIGURATION ====================

def _supabase_credentials() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise HTTPException(
            status_code=503,
            detail="Supabase server access is not configured. Set SUPABASE_URL and SUPABASE_SECRET_KEY.",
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


async def get_local_identity() -> tuple[str, str]:
    """Return a project user ID for local development without requiring login."""
    global _local_user_id
    if _local_user_id is not None:
        return "", _local_user_id

    configured_user_id = os.getenv("CLAIMLENS_LOCAL_USER_ID", "").strip()
    if configured_user_id:
        try:
            _local_user_id = str(UUID(configured_user_id))
        except ValueError as exc:
            raise HTTPException(
                status_code=503,
                detail="CLAIMLENS_LOCAL_USER_ID must be the UUID of an existing Supabase Auth user.",
            ) from exc
        return "", _local_user_id

    client = await get_supabase_client()
    for attempt in range(2):
        try:
            users = await client.auth.admin.list_users(page=1, per_page=1)
            break
        except Exception as exc:
            is_retryable_auth_error = exc.__class__.__name__ == "AuthRetryableError"
            if attempt == 0 and is_retryable_auth_error:
                logger.warning("Temporary Supabase Auth error while finding the local owner; retrying once.")
                await asyncio.sleep(0.4)
                continue
            logger.exception("Could not find the local ClaimLens owner")
            raise HTTPException(
                status_code=503,
                detail="Could not initialize the local project owner. Check Supabase connectivity and retry.",
            ) from exc
    if not users:
        raise HTTPException(status_code=503, detail="Create one Supabase Auth user before using local mode.")

    _local_user_id = str(users[0].id)
    return "", _local_user_id


# ==================== SUPABASE STORAGE HELPER ====================

async def verify_user_and_upload(
    *, user_id: str, object_path: str, content: bytes, content_type: str
) -> None:
    """Upload one evidence file using the server client for local development."""
    client = await get_supabase_client()
    user_client = client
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

# ==================== CLAIM AND ANALYSIS DATABASE HELPERS ====================

async def create_claim_with_evidence(
    *, user_id: str, incident_description: str | None,
    insurance_type: str, files: list[dict[str, object]],
) -> tuple[str, list[dict[str, object]]]:
    """Create a claim, store each private file, and save its metadata."""
    from uuid import uuid4
    import hashlib

    client = await get_supabase_client()
    user_client = client
    try:
        created = await user_client.table("claims").insert({
            "user_id": user_id,
            "incident_description": incident_description,
            "insurance_type": insurance_type,
            "status": "processing",
        }).select("id").execute()
        claim_id = str(created.data[0]["id"])

        evidence_rows = []
        saved_files = []
        for item in files:
            content = item["content"]
            extension = str(item["extension"])
            filename = str(item["filename"])
            content_type = str(item["content_type"])
            storage_path = f"{user_id}/{claim_id}/{uuid4().hex}{extension}"
            await verify_user_and_upload(
                user_id=user_id,
                object_path=storage_path,
                content=content,
                content_type=content_type,
            )
            metadata = {
                "claim_id": claim_id,
                "user_id": user_id,
                "original_filename": filename,
                "content_type": content_type,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "storage_path": storage_path,
            }
            evidence_rows.append(metadata)
            saved_files.append({
                **metadata,
                "filename": filename,
                "content": content,
                "extension": extension,
            })

        await user_client.table("claim_evidence").insert(evidence_rows).execute()
        await user_client.table("claim_audit_events").insert({
            "claim_id": claim_id,
            "user_id": user_id,
            "event_type": "claim_created",
            "details": {"evidence_count": len(evidence_rows)},
        }).select("id").execute()
        return claim_id, saved_files
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not save claim and evidence metadata for user %s", user_id)
        raise HTTPException(
            status_code=503,
            detail="Claim database save failed. Check that the current Supabase schema is applied.",
        ) from exc


async def add_evidence_to_claim(
    *, user_id: str, claim_id: str, files: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Store additional private files and attach their metadata to an existing claim."""
    from uuid import uuid4
    import hashlib

    client = await get_supabase_client()
    user_client = client
    try:
        metadata_rows = []
        saved_files = []
        for item in files:
            content = item["content"]
            extension = str(item["extension"])
            filename = str(item["filename"])
            content_type = str(item["content_type"])
            storage_path = f"{user_id}/{claim_id}/{uuid4().hex}{extension}"
            await verify_user_and_upload(
                user_id=user_id,
                object_path=storage_path,
                content=content,
                content_type=content_type,
            )
            metadata = {
                "claim_id": claim_id,
                "user_id": user_id,
                "original_filename": filename,
                "content_type": content_type,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "storage_path": storage_path,
            }
            metadata_rows.append(metadata)
            saved_files.append({
                **metadata,
                "filename": filename,
                "content": content,
                "extension": extension,
            })

        await user_client.table("claim_evidence").insert(metadata_rows).execute()
        await user_client.table("claim_audit_events").insert({
            "claim_id": claim_id,
            "user_id": user_id,
            "event_type": "additional_evidence_added",
            "details": {"evidence_count": len(metadata_rows)},
        }).execute()
        return saved_files
    except Exception as exc:
        logger.exception("Could not attach additional evidence to claim %s", claim_id)
        raise HTTPException(status_code=503, detail="Additional evidence could not be saved.") from exc


async def save_claim_analysis(
    *, user_id: str, claim_id: str, result: dict[str, object],
    status: str = "completed",
) -> str:
    """Persist findings and return the analysis run ID."""
    if status not in {"awaiting_review", "completed"}:
        raise ValueError("Unsupported analysis status.")
    client = await get_supabase_client()
    user_client = client
    try:
        analysis = await user_client.table("claim_analysis_runs").insert({
            "claim_id": claim_id,
            "user_id": user_id,
            "status": status,
            "extracted_findings": result.get("extracted_findings", []),
            "validation_findings": result.get("validation_findings", {}),
            "damage_findings": result.get("damage_findings", []),
            "report_text": result.get("report_text") or None,
            "llm_provider": os.getenv("LLM_PROVIDER", "gemini"),
            "llm_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        }).select("id").execute()
        analysis_id = str(analysis.data[0]["id"])
        claim_status = "awaiting_human_review" if status == "awaiting_review" else "ready_for_review"
        await user_client.table("claims").update({
            "status": claim_status,
        }).eq("id", claim_id).eq("user_id", user_id).execute()
        await user_client.table("claim_audit_events").insert({
            "claim_id": claim_id,
            "user_id": user_id,
            "event_type": "analysis_paused_for_review" if status == "awaiting_review" else "analysis_completed",
            "details": {"analysis_run_id": analysis_id},
        }).execute()
        return analysis_id
    except Exception as exc:
        logger.exception("Could not save analysis results for claim %s", claim_id)
        raise HTTPException(status_code=503, detail="Analysis results could not be saved.") from exc

async def mark_claim_analysis_failed(*, user_id: str, claim_id: str) -> None:
    """Mark a saved claim when its analysis workflow stops with an error."""
    client = await get_supabase_client()
    user_client = client
    try:
        await user_client.table("claims").update({
            "status": "analysis_failed",
        }).eq("id", claim_id).eq("user_id", user_id).execute()
        await user_client.table("claim_audit_events").insert({
            "claim_id": claim_id,
            "user_id": user_id,
            "event_type": "analysis_failed",
            "details": {},
        }).execute()
    except Exception:
        logger.exception("Could not mark claim %s as failed", claim_id)
