
import logging
from pathlib import Path
from typing import Any, TypedDict

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from langgraph.graph import END, START, StateGraph
from llm_gateway import generate_report_text
from supabase_manager import (
    create_claim_with_evidence,
    mark_claim_analysis_failed,
    save_claim_analysis,
)

from routes import (
    ALLOWED_TYPES,
    MAX_FILE_BYTES,
    EvidenceTextDocument,
    _authenticated_user,
    _safe_original_name,
    _validate_signature,
    _predict_car_damage,
    check_missing_evidence,
    compare_evidence_dates,
    compare_structured_fields,
    extract_labeled_dates,
    extract_pdf_page_texts,
    extract_structured_fields,
    ocr_image,
)

logger = logging.getLogger(__name__)
workflow_router = APIRouter(prefix="/evidence", tags=["Claim investigation"])

_WORKFLOW_REQUESTS: dict[str, list[float]] = {}


def _check_workflow_rate_limit(user_id: str) -> None:
    import time

    now = time.monotonic()
    recent = [stamp for stamp in _WORKFLOW_REQUESTS.get(user_id, []) if now - stamp < 60]
    if len(recent) >= 20:
        raise HTTPException(status_code=429, detail="Too many claim investigations. Try again in a minute.")
    recent.append(now)
    _WORKFLOW_REQUESTS[user_id] = recent


class ClaimAnalysisState(TypedDict, total=False):
    claim_reference: str | None
    insurance_type: str
    evidence: list[dict[str, Any]]
    evidence_names: list[str]
    required_evidence: list[str]
    submitted_evidence: list[str]
    documents: list[EvidenceTextDocument]
    extraction_errors: list[str]
    date_findings: list[dict[str, Any]]
    date_conflicts: list[dict[str, Any]]
    structured_findings: list[dict[str, Any]]
    field_conflicts: list[dict[str, Any]]
    missing_evidence: list[str]
    damage_analysis_completed: bool
    damage_detections: list[dict[str, Any]]
    analysis_errors: list[str]
    report_text: str


def extract_evidence_node(state: ClaimAnalysisState) -> dict[str, Any]:
    """Extract text from PDF and image evidence."""
    documents = []
    errors = []
    for item in state["evidence"]:
        try:
            if item["extension"] == ".pdf":
                pages = extract_pdf_page_texts(item["content"])
            else:
                pages = [ocr_image(item["content"])]
            for page_number, text in enumerate(pages, start=1):
                if text.strip():
                    documents.append(EvidenceTextDocument(
                        filename=item["filename"], page_number=page_number, text=text
                    ))
        except Exception:
            logger.exception("Could not extract text from %s", item["filename"])
            errors.append(f"Text extraction failed for {item['filename']}.")
    return {"documents": documents, "extraction_errors": errors}


def compare_claim_details_node(state: ClaimAnalysisState) -> dict[str, Any]:
    """Find dates, labeled claim fields, and possible conflicts."""
    date_findings = extract_labeled_dates(state.get("documents", []))
    date_conflicts = compare_evidence_dates(date_findings)
    structured_findings = extract_structured_fields(state.get("documents", []))
    field_conflicts = compare_structured_fields(structured_findings)
    return {
        "date_findings": [item.model_dump() for item in date_findings],
        "date_conflicts": [item.model_dump() for item in date_conflicts],
        "structured_findings": [item.model_dump() for item in structured_findings],
        "field_conflicts": [item.model_dump() for item in field_conflicts],
    }


def check_completeness_node(state: ClaimAnalysisState) -> dict[str, Any]:
    """Compare required evidence labels with submitted filenames."""
    return {"missing_evidence": check_missing_evidence(
        state.get("required_evidence", []), state.get("submitted_evidence", [])
    )}


def route_after_completeness(state: ClaimAnalysisState) -> str:
    """Skip image analysis when the upload contains no images."""
    return "analyze_damage" if any(
        item["extension"] in (".jpg", ".jpeg", ".png") for item in state["evidence"]
    ) else "write_report"


def analyze_damage_node(state: ClaimAnalysisState) -> dict[str, Any]:
    """Run the fine-tuned YOLO model on each uploaded image."""
    detections = []
    errors = []
    image_items = [
        item for item in state["evidence"]
        if item["extension"] in (".jpg", ".jpeg", ".png")
    ]
    for item in image_items:
        try:
            _, _, image_detections = _predict_car_damage(item["content"])
            detections.extend({
                "damage_type": result.damage_type,
                "confidence": result.confidence,
                "source_file": item["filename"],
            } for result in image_detections)
        except FileNotFoundError:
            errors.append("The trained car damage model was not found.")
        except Exception:
            logger.exception("Damage analysis failed for %s", item["filename"])
            errors.append(f"Damage analysis failed for {item['filename']}.")
    return {
        "damage_analysis_completed": len(errors) == 0,
        "damage_detections": detections,
        "analysis_errors": errors,
    }


def write_report_node(state: ClaimAnalysisState) -> dict[str, str]:
    """Use the privacy-aware LLM gateway to write the investigator report."""
    findings = {
        "claim_reference": state.get("claim_reference"),
        "insurance_type": state.get("insurance_type"),
        "evidence_files": state.get("evidence_names", []),
        "extracted_text_findings": state.get("structured_findings", []),
        "date_findings": state.get("date_findings", []),
        "date_conflicts": state.get("date_conflicts", []),
        "field_conflicts": state.get("field_conflicts", []),
        "missing_evidence": state.get("missing_evidence", []),
        "damage_analysis_completed": state.get("damage_analysis_completed", False),
        "damage_detections": state.get("damage_detections", []),
        "processing_error_count": len(state.get("extraction_errors", [])) + len(state.get("analysis_errors", [])),
    }
    return {"report_text": generate_report_text(findings)}

def build_claim_graph():
    """Build the ClaimLens evidence analysis graph."""
    builder = StateGraph(ClaimAnalysisState)
    builder.add_node("extract_evidence", extract_evidence_node)
    builder.add_node("compare_claim_details", compare_claim_details_node)
    builder.add_node("check_completeness", check_completeness_node)
    builder.add_node("analyze_damage", analyze_damage_node)
    builder.add_node("write_report", write_report_node)
    builder.add_edge(START, "extract_evidence")
    builder.add_edge("extract_evidence", "compare_claim_details")
    builder.add_edge("compare_claim_details", "check_completeness")
    builder.add_conditional_edges(
        "check_completeness",
        route_after_completeness,
        {"analyze_damage": "analyze_damage", "write_report": "write_report"},
    )
    builder.add_edge("analyze_damage", "write_report")
    builder.add_edge("write_report", END)
    return builder.compile()


claim_graph = build_claim_graph()


@workflow_router.post("/investigate")
async def investigate_claim(
    files: list[UploadFile] = File(..., description="PDF, JPEG, or PNG claim evidence"),
    insurance_type: str = Form(min_length=1, max_length=80),
    required_evidence: list[str] = Form(default=[]),
    submitted_evidence: list[str] = Form(default=[]),
    claim_reference: str | None = Form(default=None, max_length=100),
    identity: tuple[str, str] = Depends(_authenticated_user),
) -> dict[str, Any]:
    """Run the evidence workflow and return a report for human review."""
    access_token, user_id = identity
    _check_workflow_rate_limit(user_id)
    if not files or len(files) > 10:
        raise HTTPException(status_code=400, detail="Upload between 1 and 10 evidence files.")

    evidence = []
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
        evidence.append({
            "filename": filename,
            "extension": extension,
            "content": content,
            "content_type": upload.content_type,
        })

    claim_id, saved_files = await create_claim_with_evidence(
        access_token=access_token,
        user_id=user_id,
        claim_reference=claim_reference,
        insurance_type=insurance_type,
        files=evidence,
    )

    initial_state: ClaimAnalysisState = {
        "claim_reference": claim_reference,
        "insurance_type": insurance_type,
        "evidence": saved_files,
        "evidence_names": [item["filename"] for item in saved_files],
        "required_evidence": required_evidence,
        "submitted_evidence": submitted_evidence or [item["filename"] for item in evidence],
    }
    try:
        result = await run_in_threadpool(claim_graph.invoke, initial_state)
    except RuntimeError as exc:
        await mark_claim_analysis_failed(access_token=access_token, user_id=user_id, claim_id=claim_id)
        if "GROQ_API_KEY" in str(exc):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        logger.exception("Claim workflow configuration error for user %s", user_id)
        raise HTTPException(status_code=503, detail="The claim workflow is not configured.") from exc
    except Exception as exc:
        await mark_claim_analysis_failed(access_token=access_token, user_id=user_id, claim_id=claim_id)
        logger.exception("Claim workflow failed for user %s", user_id)
        raise HTTPException(status_code=502, detail="Claim analysis could not be completed.") from exc

    saved_analysis = {
        "extracted_findings": result.get("structured_findings", []) + result.get("date_findings", []),
        "validation_findings": {
            "date_conflicts": result.get("date_conflicts", []),
            "field_conflicts": result.get("field_conflicts", []),
            "missing_evidence": result.get("missing_evidence", []),
            "processing_errors": result.get("extraction_errors", []) + result.get("analysis_errors", []),
        },
        "damage_findings": {
            "analysis_completed": result.get("damage_analysis_completed", False),
            "detections": result.get("damage_detections", []),
        },
        "report_text": result.get("report_text", ""),
    }
    try:
        await save_claim_analysis(
            access_token=access_token,
            user_id=user_id,
            claim_id=claim_id,
            result=saved_analysis,
        )
    except HTTPException:
        await mark_claim_analysis_failed(access_token=access_token, user_id=user_id, claim_id=claim_id)
        raise

    logger.info("Completed claim evidence workflow for user %s", user_id)
    return {
        "claim_id": claim_id,
        "claim_reference": result.get("claim_reference"),
        "insurance_type": result.get("insurance_type"),
        "evidence_files": result.get("evidence_names", []),
        "date_conflicts": result.get("date_conflicts", []),
        "field_conflicts": result.get("field_conflicts", []),
        "missing_evidence": result.get("missing_evidence", []),
        "damage_analysis_completed": result.get("damage_analysis_completed", False),
        "damage_detections": result.get("damage_detections", []),
        "processing_errors": result.get("extraction_errors", []) + result.get("analysis_errors", []),
        "report": result.get("report_text", ""),
        "human_review_required": True,
    }






