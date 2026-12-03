import hashlib
import logging
import re
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, SecretStr

from supabase_manager import get_supabase_client, sign_in_with_password, verify_user_and_upload

logger = logging.getLogger(__name__)
auth_router = APIRouter(prefix="/auth", tags=["Authentication"])
router = APIRouter(prefix="/evidence", tags=["Evidence"])
bearer = HTTPBearer(auto_error=False)
MAX_FILE_BYTES = 20 * 1024 * 1024
ALLOWED_TYPES = {
    ".pdf": ("application/pdf",),
    ".jpg": ("image/jpeg",),
    ".jpeg": ("image/jpeg",),
    ".png": ("image/png",),
}


class LoginRequest(BaseModel):
    email: str = Field(
        min_length=3,
        max_length=254,
        pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
    )
    password: SecretStr = Field(min_length=1, max_length=128)


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str
    expires_in: int
    user_id: str
    email: str


class UploadedEvidence(BaseModel):
    original_filename: str
    content_type: str
    size_bytes: int
    sha256: str
    storage_path: str


class EvidenceUploadResponse(BaseModel):
    uploaded: list[UploadedEvidence]


@auth_router.post("/login", response_model=LoginResponse)
async def login(credentials: LoginRequest) -> LoginResponse:
    """Sign in an existing Supabase Auth user and return their session tokens."""
    result = await sign_in_with_password(
        email=credentials.email.strip().lower(),
        password=credentials.password.get_secret_value(),
    )
    return LoginResponse(**result)


def _validate_signature(extension: str, content: bytes) -> bool:
    if extension == ".pdf":
        return content.startswith(b"%PDF-")
    if extension in (".jpg", ".jpeg"):
        return content.startswith(b"\xff\xd8\xff")
    if extension == ".png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    return False


def _safe_original_name(filename: str | None) -> str:
    name = Path(filename or "evidence").name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:120] or "evidence"


async def _authenticated_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> tuple[str, str]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="A valid Supabase access token is required.")

    client = await get_supabase_client()
    try:
        response = await client.auth.get_user(credentials.credentials)
        user = response.user
        if user is None:
            raise ValueError("No user in auth response")
        return credentials.credentials, str(user.id)
    except Exception as exc:
        logger.info("Rejected an invalid Supabase access token")
        raise HTTPException(status_code=401, detail="Invalid or expired access token.") from exc


@router.post("/upload", response_model=EvidenceUploadResponse, status_code=201)
async def upload_evidence(
    files: list[UploadFile] = File(..., description="PDF, JPEG, or PNG evidence files"),
    identity: tuple[str, str] = Depends(_authenticated_user),
) -> EvidenceUploadResponse:
    """Save claim evidence to the private Supabase Storage bucket."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one evidence file.")

    access_token, user_id = identity
    uploaded: list[UploadedEvidence] = []
    for upload in files:
        original_name = _safe_original_name(upload.filename)
        extension = Path(original_name).suffix.lower()
        supported_types = ALLOWED_TYPES.get(extension)
        if supported_types is None or upload.content_type not in supported_types:
            raise HTTPException(
                status_code=415,
                detail=f"{original_name}: only PDF, JPEG, and PNG files are accepted.",
            )

        content = await upload.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"{original_name}: maximum file size is 20 MB.")
        if not _validate_signature(extension, content):
            raise HTTPException(status_code=422, detail=f"{original_name}: file content does not match its type.")

        storage_name = f"{uuid4().hex}{extension}"
        storage_path = f"{user_id}/{storage_name}"
        await verify_user_and_upload(
            access_token=access_token,
            user_id=user_id,
            object_path=storage_path,
            content=content,
            content_type=upload.content_type,
        )
        uploaded.append(
            UploadedEvidence(
                original_filename=original_name,
                content_type=upload.content_type,
                size_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
                storage_path=storage_path,
            )
        )
        await upload.close()

    return EvidenceUploadResponse(uploaded=uploaded)
