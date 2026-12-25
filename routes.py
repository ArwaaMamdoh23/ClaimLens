import hashlib
import logging
import re
import statistics
import unicodedata
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from pypdf import PdfReader

from supabase_manager import get_local_identity, verify_user_and_upload
from report_generator import InvestigationReport, ReportRequest, generate_investigation_report

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/evidence", tags=["Evidence"])
MAX_FILE_BYTES = 20 * 1024 * 1024
ALLOWED_TYPES = {
    ".pdf": ("application/pdf",),
    ".jpg": ("image/jpeg",),
    ".jpeg": ("image/jpeg",),
    ".png": ("image/png",),
}


# ==================== PYDANTIC REQUEST/RESPONSE MODELS ====================

class UploadedEvidence(BaseModel):
    original_filename: str
    content_type: str
    size_bytes: int
    sha256: str
    storage_path: str


class EvidenceUploadResponse(BaseModel):
    uploaded: list[UploadedEvidence]


class PdfExtractionResponse(BaseModel):
    filename: str
    page_count: int
    extracted_text: str
    has_selectable_text: bool


class ImageTextResponse(BaseModel):
    filename: str
    extracted_text: str
    has_text: bool


# ==================== OCR AND DOCUMENT EXTRACTION HELPERS ====================

_ocr_engine = None


def _get_ocr_engine():
    """Load PaddleOCR only when OCR is needed."""
    global _ocr_engine
    if _ocr_engine is None:
        from paddleocr import PaddleOCR

        _ocr_engine = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            engine="paddle",
        )
    return _ocr_engine


def ocr_image(image_bytes: bytes) -> str:
    """Read visible text in a PNG or JPEG image with PaddleOCR."""
    import numpy as np
    from PIL import Image

    image = np.asarray(Image.open(BytesIO(image_bytes)).convert("RGB"))
    results = _get_ocr_engine().predict(image)
    recognized_text = []
    ocr_words = []
    for result in results:
        data = getattr(result, "json", result)
        if callable(data):
            data = data()
        if isinstance(data, dict):
            data = data.get("res", data)
            texts = [str(value).strip() for value in data.get("rec_texts", []) if value]
            recognized_text.extend(texts)
            boxes = data.get("rec_boxes", [])
            for text, box in zip(texts, boxes):
                try:
                    x0, y0, x1, y1 = (float(value) for value in box[:4])
                except (TypeError, ValueError):
                    continue
                ocr_words.append((x0, y0, x1, y1, text))
    layout_lines = _layout_lines_from_words(ocr_words) if ocr_words else []
    return "\n".join([*recognized_text, *layout_lines])


def _is_bilingual_heading(label: str, value: str) -> bool:
    """Skip long translated section titles that happen to align like table cells."""
    label_arabic = sum("ARABIC" in unicodedata.name(character, "") for character in label)
    label_latin = sum("LATIN" in unicodedata.name(character, "") for character in label)
    value_arabic = sum("ARABIC" in unicodedata.name(character, "") for character in value)
    value_latin = sum("LATIN" in unicodedata.name(character, "") for character in value)
    opposite_scripts = (label_arabic > label_latin and value_latin > value_arabic) or (
        label_latin > label_arabic and value_arabic > value_latin
    )
    value_without_section_number = re.sub(r"\s+\d{1,2}$", "", value).strip()
    section_number_only = len(value_without_section_number) < len(value)
    return opposite_scripts and (
        (section_number_only and len(label) > 12 and len(value_without_section_number) > 10)
        or (len(label) > 17 and len(value_without_section_number) > 17
            and not any(character.isdigit() for character in value))
    )


def _layout_lines_from_words(words: list[tuple]) -> list[str]:
    """Pair neighboring text cells by geometry without assuming field names."""
    if not words:
        return []
    heights = [max(1.0, float(word[3]) - float(word[1])) for word in words]
    median_height = statistics.median(heights)
    y_tolerance = max(3.5, median_height * 0.35)
    column_gap = max(14.0, median_height * 1.4)
    rows: list[dict] = []
    for word in sorted(words, key=lambda item: ((item[1] + item[3]) / 2, item[0])):
        x0, y0, x1, y1, text = word[:5]
        if not str(text).strip():
            continue
        y_center = (y0 + y1) / 2
        row = next((candidate for candidate in rows if abs(candidate["y"] - y_center) <= y_tolerance), None)
        if row is None:
            row = {"y": y_center, "words": []}
            rows.append(row)
        row["words"].append((x0, x1, str(text)))

    pairs = []
    for row in rows:
        row_words = sorted(row["words"], key=lambda item: item[0])
        cells: list[list[tuple[float, float, str]]] = []
        for word in row_words:
            if not cells or word[0] - cells[-1][-1][1] > column_gap:
                cells.append([word])
            else:
                cells[-1].append(word)
        if len(cells) < 2 or len(cells) > 8 or len(cells) % 2:
            continue
        for index in range(0, len(cells), 2):
            label = " ".join(word[2] for word in cells[index]).strip(" :|\t")
            value = " ".join(word[2] for word in cells[index + 1]).strip(" :|\t")
            label_chars = sum(character.isalpha() for character in label)
            value_chars = sum(character.isalnum() for character in value)
            if not 3 <= len(label) <= 40 or label_chars < 2 or value_chars < 3:
                continue
            if _is_bilingual_heading(label, value):
                continue
            pairs.append(f"{label}: {value}")
    return list(dict.fromkeys(pairs))


def _layout_field_lines(page) -> list[str]:
    """Extract generic label/value rows from a text-based PDF page."""
    return _layout_lines_from_words(page.get_text("words", sort=True))


def _page_text_with_layout(page, fallback_text: str = "") -> str:
    text = page.get_text("text", sort=True).strip() or fallback_text.strip()
    layout_lines = _layout_field_lines(page)
    if layout_lines:
        text = "\n".join(part for part in (text, *layout_lines) if part)
    return text


def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[int, str]:
    """Use pypdf first, then OCR any scanned pages that have no text layer."""
    import pymupdf

    reader = PdfReader(BytesIO(pdf_bytes))
    rendered_pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page_texts = []
    for index, page in enumerate(reader.pages):
        layout_page = rendered_pdf[index]
        page_text = _page_text_with_layout(layout_page, page.extract_text() or "")
        if not page_text:
            page_image = layout_page.get_pixmap(dpi=180).tobytes("png")
            page_text = ocr_image(page_image)
        page_texts.append(page_text.strip())
    rendered_pdf.close()
    return len(reader.pages), "\n\n".join(text for text in page_texts if text)


# ==================== EVIDENCE VALIDATION HELPERS ====================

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


# ==================== PDF EXTRACTION ENDPOINT ====================

@router.post("/extract-pdf", response_model=PdfExtractionResponse)
async def extract_pdf(
    file: UploadFile = File(..., description="A PDF evidence file"),
    identity: tuple[str, str] = Depends(get_local_identity),
) -> PdfExtractionResponse:
    """Extract selectable text from an authenticated user's PDF evidence."""
    del identity  # Require authentication; this endpoint does not persist the file.
    filename = _safe_original_name(file.filename)
    if Path(filename).suffix.lower() != ".pdf" or file.content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Upload a PDF file with content type application/pdf.")

    pdf_bytes = await file.read(MAX_FILE_BYTES + 1)
    await file.close()
    if len(pdf_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Maximum file size is 20 MB.")

    try:
        page_count, extracted_text = await run_in_threadpool(extract_text_from_pdf, pdf_bytes)
    except Exception as exc:
        logger.info("Could not extract text from uploaded PDF")
        raise HTTPException(status_code=422, detail="The PDF is invalid, encrypted, or could not be read.") from exc

    return PdfExtractionResponse(
        filename=filename,
        page_count=page_count,
        extracted_text=extracted_text,
        has_selectable_text=bool(extracted_text.strip()),
    )


# ==================== EVIDENCE UPLOAD ENDPOINT ====================

@router.post("/upload", response_model=EvidenceUploadResponse, status_code=201)
async def upload_evidence(
    files: list[UploadFile] = File(..., description="PDF, JPEG, or PNG evidence files"),
    identity: tuple[str, str] = Depends(get_local_identity),
) -> EvidenceUploadResponse:
    """Save claim evidence to the private Supabase Storage bucket."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one evidence file.")

    _, user_id = identity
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

@router.post("/extract-image", response_model=ImageTextResponse)
async def extract_image_text(
    file: UploadFile = File(..., description="A PNG or JPEG evidence image"),
    identity: tuple[str, str] = Depends(get_local_identity),
) -> ImageTextResponse:
    """Extract visible text from an authenticated user's evidence image."""
    del identity
    filename = _safe_original_name(file.filename)
    extension = Path(filename).suffix.lower()
    if extension not in (".jpg", ".jpeg", ".png") or file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=415, detail="Upload a PNG or JPEG image.")

    image_bytes = await file.read(MAX_FILE_BYTES + 1)
    await file.close()
    if len(image_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Maximum file size is 20 MB.")
    if not _validate_signature(extension, image_bytes):
        raise HTTPException(status_code=422, detail="Image content does not match its file type.")

    try:
        extracted_text = await run_in_threadpool(ocr_image, image_bytes)
    except Exception as exc:
        logger.exception("OCR failed for uploaded image")
        raise HTTPException(status_code=503, detail="Image OCR is unavailable or failed.") from exc

    return ImageTextResponse(filename=filename, extracted_text=extracted_text, has_text=bool(extracted_text.strip()))

# ==================== DATE EXTRACTION AND COMPARISON ====================

class EvidenceTextDocument(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    page_number: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=100000)


class DateComparisonRequest(BaseModel):
    documents: list[EvidenceTextDocument] = Field(min_length=1, max_length=20)


class DateFinding(BaseModel):
    filename: str
    page_number: int
    date_type: str
    raw_date: str
    normalized_date: str | None
    context: str


class DateConflict(BaseModel):
    date_type: str
    dates: list[str]
    sources: list[str]


class StructuredFieldFinding(BaseModel):
    field_type: str
    raw_value: str
    normalized_value: str
    filename: str
    page_number: int
    context: str


class StructuredFieldConflict(BaseModel):
    field_type: str
    values: list[str]
    sources: list[str]


class DateComparisonResponse(BaseModel):
    findings: list[DateFinding]
    conflicts: list[DateConflict]
    missing_incident_date: bool
    structured_fields: list[StructuredFieldFinding] = Field(default_factory=list)
    field_conflicts: list[StructuredFieldConflict] = Field(default_factory=list)


_DATE_PATTERN = re.compile(
    r"\b(?:\d{4}\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{1,2}|"
    r"\d{1,2}\s*[/-]\s*\d{1,2}\s*[/-]\s*\d{2,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
    r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{4})\b",
    re.IGNORECASE,
)


def _normalize_date(raw_date: str) -> str | None:
    from datetime import datetime

    formats = (
        "%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y",
        "%m/%d/%y", "%d/%m/%y", "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y",
        "%d %B %Y", "%d %b %Y",
    )
    digits = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    normalized_raw = raw_date.translate(digits).strip()
    normalized_raw = re.sub(r"\s*([/-])\s*", r"\1", normalized_raw)
    candidates = set()
    for date_format in formats:
        try:
            candidates.add(datetime.strptime(normalized_raw, date_format).date().isoformat())
        except ValueError:
            continue
    # Ambiguous numeric dates are retained as raw text; the function does not guess locale.
    return next(iter(candidates)) if len(candidates) == 1 else None


def _classify_date_context(context: str) -> str:
    label = context.casefold()
    english_incident_date = re.search(
        r"date of (?:loss|incident|accident)|(?:loss|incident|accident) date|occurred on",
        label,
    )
    arabic_incident_date = (
        "تاريخ" in label and any(term in label for term in ("الحادث", "الحادثة", "الواقعة"))
    )
    if english_incident_date or arabic_incident_date:
        return "incident_date"
    if re.search(r"effective date|policy start|inception date|coverage begins", label):
        return "policy_start_date"
    if re.search(r"expiration date|expiry date|policy end|coverage ends", label):
        return "policy_end_date"
    if re.search(r"invoice date|receipt date|bill date", label) or (
        "تاريخ" in label and any(term in label for term in ("التقرير", "الإعداد", "المراجعة"))
    ):
        return "document_date"
    if re.search(r"policy.{0,24}(?:period|validity)|(?:period|validity).{0,24}policy|coverage period|سريان", label):
        return "policy_period_date"
    return "unspecified_date"


def extract_labeled_dates(documents: list[EvidenceTextDocument]) -> list[DateFinding]:
    findings = []
    seen = set()
    for document in documents:
        for match in _DATE_PATTERN.finditer(document.text):
            start, end = match.span()
            context = document.text[max(0, start - 70):min(len(document.text), end + 70)].replace("\n", " ")
            raw_date = match.group(0)
            date_type = _classify_date_context(context)
            key = (document.filename, document.page_number, date_type, _normalize_date(raw_date) or raw_date.casefold())
            if key in seen:
                continue
            seen.add(key)
            findings.append(DateFinding(
                filename=document.filename,
                page_number=document.page_number,
                date_type=date_type,
                raw_date=raw_date,
                normalized_date=_normalize_date(raw_date),
                context=context.strip(),
            ))
    return findings


def compare_evidence_dates(findings: list[DateFinding]) -> list[DateConflict]:
    from collections import defaultdict

    grouped: dict[str, list[DateFinding]] = defaultdict(list)
    for finding in findings:
        if finding.date_type == "incident_date" and finding.normalized_date:
            grouped[finding.date_type].append(finding)

    conflicts = []
    for date_type, group in grouped.items():
        dates = sorted({item.normalized_date for item in group if item.normalized_date})
        if len(dates) > 1:
            conflicts.append(DateConflict(
                date_type=date_type,
                dates=dates,
                sources=sorted({f"{item.filename}, page {item.page_number}" for item in group}),
            ))
    return conflicts


_GENERIC_LABEL_VALUE_PATTERN = re.compile(
    r"(?m)^[ \t]*(?P<label>[\w][\w /&().-]{1,59}?)"
    r"[ \t]*[:：=|][ \t]*(?P<value>[^|\r\n]{1,220}?)[ \t]*$"
)


def extract_structured_fields(documents: list[EvidenceTextDocument]) -> list[StructuredFieldFinding]:
    """Extract field labels and values from any clearly separated text rows."""
    findings = []
    seen = set()
    for document in documents:
        for match in _GENERIC_LABEL_VALUE_PATTERN.finditer(document.text):
            label = match.group("label").strip(" .:-|\t")
            value = match.group("value").strip(" .:-|\t")
            if (
                not label
                or not value
                or not any(character.isalnum() for character in value)
                or _is_bilingual_heading(label, value)
            ):
                continue
            field_type = re.sub(r"[^\w]+", "_", label.casefold(), flags=re.UNICODE).strip("_")
            normalized = re.sub(r"\s+", " ", value).strip()
            key = (document.filename, document.page_number, field_type, normalized.casefold())
            if not field_type or key in seen:
                continue
            seen.add(key)
            context = document.text[max(0, match.start() - 50):min(len(document.text), match.end() + 50)]
            findings.append(StructuredFieldFinding(
                field_type=field_type,
                raw_value=value,
                normalized_value=normalized,
                filename=document.filename,
                page_number=document.page_number,
                context=context.replace("\n", " ").strip(),
            ))
    return findings


def compare_structured_fields(findings: list[StructuredFieldFinding]) -> list[StructuredFieldConflict]:
    from collections import defaultdict

    grouped: dict[str, list[StructuredFieldFinding]] = defaultdict(list)
    for finding in findings:
        if finding.normalized_value:
            grouped[finding.field_type].append(finding)

    conflicts = []
    for field_type, group in grouped.items():
        values = sorted({item.normalized_value for item in group})
        if len(values) > 1:
            conflicts.append(StructuredFieldConflict(
                field_type=field_type,
                values=values,
                sources=sorted({f"{item.filename}, page {item.page_number}" for item in group}),
            ))
    return conflicts


_DATE_REQUESTS: dict[str, list[float]] = {}
_DATE_RATE_LIMIT = 20
_DATE_RATE_WINDOW_SECONDS = 60


def _check_date_comparison_rate_limit(user_id: str) -> None:
    import time

    now = time.monotonic()
    recent = [stamp for stamp in _DATE_REQUESTS.get(user_id, []) if now - stamp < _DATE_RATE_WINDOW_SECONDS]
    if len(recent) >= _DATE_RATE_LIMIT:
        logger.warning("Date comparison rate limit reached for user %s", user_id)
        raise HTTPException(status_code=429, detail="Too many comparisons. Try again in a minute.")
    recent.append(now)
    _DATE_REQUESTS[user_id] = recent


@router.post("/compare-dates", response_model=DateComparisonResponse)
async def compare_dates(
    request: DateComparisonRequest,
    identity: tuple[str, str] = Depends(get_local_identity),
) -> DateComparisonResponse:
    """Extract dates and flag possible same-field conflicts for investigator review."""
    _, user_id = identity
    _check_date_comparison_rate_limit(user_id)
    try:
        findings = extract_labeled_dates(request.documents)
        conflicts = compare_evidence_dates(findings)
        structured_fields = extract_structured_fields(request.documents)
        field_conflicts = compare_structured_fields(structured_fields)
    except Exception as exc:
        logger.exception("Date comparison failed for user %s", user_id)
        raise HTTPException(status_code=500, detail="Evidence date comparison failed.") from exc

    missing_incident_date = not any(item.date_type == "incident_date" for item in findings)
    logger.info(
        "Compared dates for user %s across %d evidence pages; found %d candidates and %d conflicts",
        user_id, len(request.documents), len(findings), len(conflicts),
    )
    return DateComparisonResponse(
        findings=findings,
        conflicts=conflicts,
        missing_incident_date=missing_incident_date,
        structured_fields=structured_fields,
        field_conflicts=field_conflicts,
    )

# ==================== EXTRACT AND COMPARE DATE EVIDENCE ====================

def extract_pdf_page_texts(pdf_bytes: bytes) -> list[str]:
    """Return text per PDF page, using OCR on scanned pages."""
    import pymupdf

    reader = PdfReader(BytesIO(pdf_bytes))
    rendered_pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    page_texts = []
    try:
        for index, page in enumerate(reader.pages):
            layout_page = rendered_pdf[index]
            page_text = _page_text_with_layout(layout_page, page.extract_text() or "")
            if not page_text:
                page_image = layout_page.get_pixmap(dpi=180).tobytes("png")
                page_text = ocr_image(page_image)
            page_texts.append(page_text.strip())
    finally:
        rendered_pdf.close()
    return page_texts


@router.post("/analyze-date-evidence", response_model=DateComparisonResponse)
async def analyze_date_evidence(
    files: list[UploadFile] = File(..., description="PDF, JPEG, or PNG evidence files"),
    identity: tuple[str, str] = Depends(get_local_identity),
) -> DateComparisonResponse:
    """Extract text from an evidence bundle and compare labeled incident dates."""
    _, user_id = identity
    _check_date_comparison_rate_limit(user_id)
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one evidence file.")

    documents: list[EvidenceTextDocument] = []
    for upload in files:
        filename = _safe_original_name(upload.filename)
        extension = Path(filename).suffix.lower()
        supported_types = ALLOWED_TYPES.get(extension)
        if supported_types is None or upload.content_type not in supported_types:
            raise HTTPException(status_code=415, detail=f"{filename}: unsupported evidence file type.")

        content = await upload.read(MAX_FILE_BYTES + 1)
        await upload.close()
        if len(content) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"{filename}: maximum file size is 20 MB.")
        if not _validate_signature(extension, content):
            raise HTTPException(status_code=422, detail=f"{filename}: file content does not match its type.")

        try:
            if extension == ".pdf":
                page_texts = await run_in_threadpool(extract_pdf_page_texts, content)
            else:
                page_texts = [await run_in_threadpool(ocr_image, content)]
        except Exception as exc:
            logger.exception("Evidence text extraction failed for user %s and file %s", user_id, filename)
            raise HTTPException(status_code=422, detail=f"Could not extract text from {filename}.") from exc

        for page_number, text in enumerate(page_texts, start=1):
            if text.strip():
                documents.append(
                    EvidenceTextDocument(filename=filename, page_number=page_number, text=text)
                )

    findings = extract_labeled_dates(documents)
    conflicts = compare_evidence_dates(findings)
    structured_fields = extract_structured_fields(documents)
    field_conflicts = compare_structured_fields(structured_fields)
    missing_incident_date = not any(item.date_type == "incident_date" for item in findings)
    logger.info(
        "Analyzed date evidence for user %s across %d files and %d text-bearing pages; found %d dates and %d conflicts",
        user_id, len(files), len(documents), len(findings), len(conflicts),
    )
    return DateComparisonResponse(
        findings=findings,
        conflicts=conflicts,
        missing_incident_date=missing_incident_date,
        structured_fields=structured_fields,
        field_conflicts=field_conflicts,
    )

# ==================== EVIDENCE COMPLETENESS CHECK ====================

class EvidenceCompletenessRequest(BaseModel):
    insurance_type: str = Field(min_length=1, max_length=80)
    required_evidence: list[str] = Field(min_length=1, max_length=50)
    submitted_evidence: list[str] = Field(max_length=50)


class EvidenceCompletenessResponse(BaseModel):
    insurance_type: str
    required_evidence: list[str]
    submitted_evidence: list[str]
    missing_evidence: list[str]
    is_complete: bool


def check_missing_evidence(
    required_evidence: list[str], submitted_evidence: list[str]
) -> list[str]:
    """Return required evidence labels that are absent from the submitted set."""
    submitted = {item.strip().casefold() for item in submitted_evidence if item.strip()}
    return [
        item.strip()
        for item in required_evidence
        if item.strip() and item.strip().casefold() not in submitted
    ]


@router.post("/check-completeness", response_model=EvidenceCompletenessResponse)
async def check_evidence_completeness(
    request: EvidenceCompletenessRequest,
    identity: tuple[str, str] = Depends(get_local_identity),
) -> EvidenceCompletenessResponse:
    """Compare submitted evidence labels with configured requirements."""
    _, user_id = identity
    _check_date_comparison_rate_limit(user_id)
    try:
        missing = check_missing_evidence(
            request.required_evidence,
            request.submitted_evidence,
        )
    except Exception as exc:
        logger.exception("Evidence completeness check failed for user %s", user_id)
        raise HTTPException(status_code=500, detail="Evidence completeness check failed.") from exc

    logger.info(
        "Checked evidence completeness for user %s and insurance type %s: %d required, %d missing",
        user_id, request.insurance_type, len(request.required_evidence), len(missing),
    )
    return EvidenceCompletenessResponse(
        insurance_type=request.insurance_type,
        required_evidence=request.required_evidence,
        submitted_evidence=request.submitted_evidence,
        missing_evidence=missing,
        is_complete=not missing,
    )


# ==================== CAR DAMAGE IMAGE ANALYSIS ====================

class DamageDetection(BaseModel):
    damage_type: str
    confidence: float = Field(ge=0, le=1)
    x1: float
    y1: float
    x2: float
    y2: float


class DamageAnalysisResponse(BaseModel):
    filename: str
    image_width: int
    image_height: int
    detections: list[DamageDetection]


_damage_model = None
_DAMAGE_ANALYSIS_REQUESTS: dict[str, list[float]] = {}
_DAMAGE_RATE_LIMIT = 20
_DAMAGE_RATE_WINDOW_SECONDS = 60


def _check_damage_analysis_rate_limit(user_id: str) -> None:
    import time

    now = time.monotonic()
    recent = [
        stamp
        for stamp in _DAMAGE_ANALYSIS_REQUESTS.get(user_id, [])
        if now - stamp < _DAMAGE_RATE_WINDOW_SECONDS
    ]
    if len(recent) >= _DAMAGE_RATE_LIMIT:
        logger.warning("Damage analysis rate limit reached for user %s", user_id)
        raise HTTPException(status_code=429, detail="Too many image analyses. Try again in a minute.")
    recent.append(now)
    _DAMAGE_ANALYSIS_REQUESTS[user_id] = recent


def _predict_car_damage(image_bytes: bytes) -> tuple[int, int, list[DamageDetection]]:
    """Run the trained CarDD YOLO model against one image."""
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO

    global _damage_model
    if _damage_model is None:
        project_root = Path(__file__).resolve().parent
        weight_files = list((project_root / "runs" / "detect").glob("train*/weights/best.pt"))
        weight_files.extend((project_root / "runs" / "detect").glob("cardd_yolo11n/weights/best.pt"))
        weight_files = [path for path in weight_files if path.is_file()]
        if not weight_files:
            raise FileNotFoundError("Trained YOLO weights were not found. Finish training first.")
        weights_path = max(weight_files, key=lambda path: path.stat().st_mtime)
        _damage_model = YOLO(str(weights_path))
        logger.info("Loaded car damage model from %s", weights_path)

    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image_width, image_height = image.size
    result = _damage_model.predict(np.asarray(image), verbose=False)[0]
    names = result.names
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            damage_type = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            detections.append(
                DamageDetection(
                    damage_type=damage_type,
                    confidence=float(box.conf.item()),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
    return image_width, image_height, detections


@router.post("/analyze-damage", response_model=DamageAnalysisResponse)
async def analyze_damage_image(
    file: UploadFile = File(..., description="A PNG or JPEG car image"),
    identity: tuple[str, str] = Depends(get_local_identity),
) -> DamageAnalysisResponse:
    """Detect and locate visible car damage for an authenticated user."""
    _, user_id = identity
    _check_damage_analysis_rate_limit(user_id)

    filename = _safe_original_name(file.filename)
    extension = Path(filename).suffix.lower()
    if extension not in (".jpg", ".jpeg", ".png") or file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=415, detail="Upload a PNG or JPEG image.")

    image_bytes = await file.read(MAX_FILE_BYTES + 1)
    await file.close()
    if len(image_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Maximum file size is 20 MB.")
    if not _validate_signature(extension, image_bytes):
        raise HTTPException(status_code=422, detail="Image content does not match its file type.")

    try:
        image_width, image_height, detections = await run_in_threadpool(_predict_car_damage, image_bytes)
    except FileNotFoundError as exc:
        logger.info("Car damage analysis requested before model training finished by user %s", user_id)
        raise HTTPException(status_code=503, detail="The car damage model is not ready yet. Finish training first.") from exc
    except Exception as exc:
        logger.exception("Car damage analysis failed for user %s and file %s", user_id, filename)
        raise HTTPException(status_code=422, detail="Could not analyze this image.") from exc

    logger.info(
        "Analyzed car image for user %s, file %s: %d damage detections",
        user_id, filename, len(detections),
    )
    return DamageAnalysisResponse(
        filename=filename,
        image_width=image_width,
        image_height=image_height,
        detections=detections,
    )


@router.post("/generate-report", response_model=InvestigationReport)
async def generate_report(
    request: ReportRequest,
    identity: tuple[str, str] = Depends(get_local_identity),
) -> InvestigationReport:
    """Format supplied analysis findings into a report for human review."""
    _, user_id = identity
    try:
        report = generate_investigation_report(request)
    except Exception as exc:
        logger.exception("Investigation report generation failed for user %s", user_id)
        raise HTTPException(status_code=500, detail="Could not generate the investigation report.") from exc

    logger.info("Generated investigation report for user %s", user_id)
    return report
