
import logging
import os
from pathlib import Path
from uuid import uuid4
from typing import Any, Literal, TypedDict

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.concurrency import run_in_threadpool
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command, interrupt
from llm_gateway import generate_report_text
from pydantic import BaseModel, Field
from supabase_manager import (
    add_evidence_to_claim,
    create_claim_with_evidence,
    get_local_identity,
    get_supabase_client,
    mark_claim_analysis_failed,
    save_claim_analysis,
)

from routes import (
    ALLOWED_TYPES,
    MAX_FILE_BYTES,
    EvidenceTextDocument,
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
from insurance_requirements import evaluate_evidence_requirements
from report_pdf import build_investigation_pdf, build_investigator_review_pdf

logger = logging.getLogger(__name__)
workflow_router = APIRouter(prefix="/evidence", tags=["Claim investigation"])


class InvestigatorReviewRequest(BaseModel):
    action: Literal[
        "confirmed",
        "dismissed",
        "amended",
        "requested_more_evidence",
        "no_more_evidence",
        "completed",
    ]
    finding_reference: str | None = Field(default=None, max_length=200)
    note: str | None = Field(default=None, max_length=2000)
    investigator_opinion: str | None = Field(default=None, max_length=4000)
    final_decision: Literal["approved", "rejected"] | None = None
    requested_evidence: list[str] = Field(default_factory=list, max_length=30)
    amended_value: Any | None = None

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
    incident_description: str | None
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
    requirements_check: dict[str, Any]
    missing_information: list[str]
    review_decision: Any
    resume_report_after_review: bool
    workflow_thread_id: str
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
    missing_information = []
    if not any(
        item.date_type == "incident_date" and item.normalized_date for item in date_findings
    ):
        missing_information.append("No unambiguous labeled incident date was extracted from the submitted evidence.")
    return {
        "date_findings": [item.model_dump() for item in date_findings],
        "date_conflicts": [item.model_dump() for item in date_conflicts],
        "structured_findings": [item.model_dump() for item in structured_findings],
        "field_conflicts": [item.model_dump() for item in field_conflicts],
        "missing_information": missing_information,
    }


def check_completeness_node(state: ClaimAnalysisState) -> dict[str, Any]:
    """Apply the configured checklist and retain its evidence source references."""
    result = evaluate_evidence_requirements(
        state.get("insurance_type", ""),
        state.get("evidence", []),
        state.get("documents", []),
    )
    if not result["configured"] and state.get("required_evidence"):
        result["required"] = state["required_evidence"]
        result["submitted"] = state.get("submitted_evidence", [])
        result["missing"] = check_missing_evidence(
            result["required"], result["submitted"]
        )
        result["items"] = [
            {
                "label": label,
                "present": label not in result["missing"],
                "sources": [],
            }
            for label in result["required"]
        ]
    return {
        "required_evidence": result["required"],
        "submitted_evidence": result["submitted"],
        "missing_evidence": result["missing"],
        "requirements_check": result,
    }


def route_after_completeness(state: ClaimAnalysisState) -> str:
    """Skip image analysis when the upload contains no images."""
    return "analyze_damage" if any(
        item["extension"] in (".jpg", ".jpeg", ".png") for item in state["evidence"]
    ) else "human_review_gate"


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
                "x1": result.x1,
                "y1": result.y1,
                "x2": result.x2,
                "y2": result.y2,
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


def human_review_gate_node(state: ClaimAnalysisState) -> dict[str, Any]:
    """Pause report generation until an investigator reviews evidence sufficiency."""
    decision = interrupt(
        {
            "kind": "evidence_sufficiency_review",
            "message": (
                "Review the available evidence and missing-information findings. "
                "Request more evidence, or confirm that the submitter has no more."
            ),
            "missing_evidence": state.get("missing_evidence", []),
            "requirements_check": state.get("requirements_check", {}),
            "missing_information": state.get("missing_information", []),
        }
    )
    return {"review_decision": decision}


def route_after_human_review(state: ClaimAnalysisState) -> str:
    """Generate a report only after the investigator confirms no more evidence is available."""
    decision = state.get("review_decision")
    action = decision.get("action") if isinstance(decision, dict) else decision
    return "write_report" if action == "no_more_evidence" else END


def write_report_node(state: ClaimAnalysisState) -> dict[str, str]:
    """Use the privacy-aware LLM gateway to write the investigator report."""
    findings = {
        "incident_description": state.get("incident_description"),
        "insurance_type": state.get("insurance_type"),
        "evidence_files": state.get("evidence_names", []),
        "extracted_text_findings": state.get("structured_findings", []),
        "date_findings": state.get("date_findings", []),
        "date_conflicts": state.get("date_conflicts", []),
        "field_conflicts": state.get("field_conflicts", []),
        "missing_evidence": state.get("missing_evidence", []),
        "requirements_check": state.get("requirements_check", {}),
        "missing_information": state.get("missing_information", []),
        "damage_analysis_completed": state.get("damage_analysis_completed", False),
        "damage_detections": state.get("damage_detections", []),
        "processing_error_count": len(state.get("extraction_errors") or []) + len(state.get("analysis_errors") or []),
    }
    return {"report_text": generate_report_text(findings)}


def _persisted_workflow_state(state: ClaimAnalysisState) -> dict[str, Any]:
    """Save only report-ready structured findings, never uploaded bytes or raw OCR text."""
    structured = [
        {
            key: item.get(key)
            for key in ("field_type", "normalized_value", "filename", "page_number")
        }
        for item in state.get("structured_findings", [])
    ]
    dates = [
        {
            key: item.get(key)
            for key in ("date_type", "raw_date", "normalized_date", "filename", "page_number")
        }
        for item in state.get("date_findings", [])
    ]
    keys = (
        "incident_description",
        "insurance_type",
        "evidence_names",
        "required_evidence",
        "submitted_evidence",
        "missing_evidence",
        "requirements_check",
        "missing_information",
        "date_conflicts",
        "field_conflicts",
        "damage_analysis_completed",
        "damage_detections",
        "extraction_errors",
        "analysis_errors",
        "workflow_thread_id",
    )
    persisted = {key: state.get(key) for key in keys}
    persisted["structured_findings"] = structured
    persisted["date_findings"] = dates
    return persisted


def route_at_graph_start(state: ClaimAnalysisState) -> str:
    """Resume from saved structured findings after an API restart."""
    return "write_report" if state.get("resume_report_after_review") else "extract_evidence"


def build_claim_graph(checkpointer=None):
    """Build the ClaimLens graph with a resumable investigator review gate."""
    builder = StateGraph(ClaimAnalysisState)
    builder.add_node("extract_evidence", extract_evidence_node)
    builder.add_node("compare_claim_details", compare_claim_details_node)
    builder.add_node("check_completeness", check_completeness_node)
    builder.add_node("analyze_damage", analyze_damage_node)
    builder.add_node("human_review_gate", human_review_gate_node)
    builder.add_node("write_report", write_report_node)
    builder.add_conditional_edges(
        START,
        route_at_graph_start,
        {"extract_evidence": "extract_evidence", "write_report": "write_report"},
    )
    builder.add_edge("extract_evidence", "compare_claim_details")
    builder.add_edge("compare_claim_details", "check_completeness")
    builder.add_conditional_edges(
        "check_completeness",
        route_after_completeness,
        {
            "analyze_damage": "analyze_damage",
            "human_review_gate": "human_review_gate",
        },
    )
    builder.add_edge("analyze_damage", "human_review_gate")
    builder.add_conditional_edges(
        "human_review_gate",
        route_after_human_review,
        {"write_report": "write_report", END: END},
    )
    builder.add_edge("write_report", END)
    if checkpointer is None:
        serializer = JsonPlusSerializer(
            allowed_msgpack_modules=[EvidenceTextDocument],
        )
        checkpointer = MemorySaver(serde=serializer)
    return builder.compile(checkpointer=checkpointer)


claim_graph = build_claim_graph()


@workflow_router.post("/investigate")
async def investigate_claim(
    files: list[UploadFile] = File(..., description="PDF, JPEG, or PNG claim evidence"),
    insurance_type: str = Form(min_length=1, max_length=80),
    required_evidence: list[str] = Form(default=[]),
    submitted_evidence: list[str] = Form(default=[]),
    incident_description: str | None = Form(default=None, max_length=2000),
    identity: tuple[str, str] = Depends(get_local_identity),
) -> dict[str, Any]:
    """Run the evidence workflow and return a report for human review."""
    _, user_id = identity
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
        user_id=user_id,
        incident_description=incident_description,
        insurance_type=insurance_type,
        files=evidence,
    )

    initial_state: ClaimAnalysisState = {
        "incident_description": incident_description,
        "insurance_type": insurance_type,
        "evidence": saved_files,
        "evidence_names": [item["filename"] for item in saved_files],
        "workflow_thread_id": claim_id,
        "required_evidence": required_evidence,
        "submitted_evidence": submitted_evidence or [item["filename"] for item in evidence],
    }
    try:
        graph_config = {"configurable": {"thread_id": claim_id}}
        result = await run_in_threadpool(claim_graph.invoke, initial_state, graph_config)
    except RuntimeError as exc:
        await mark_claim_analysis_failed( user_id=user_id, claim_id=claim_id)
        if "GEMINI_API_KEY" in str(exc):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        logger.exception("Claim workflow configuration error for user %s", user_id)
        raise HTTPException(status_code=503, detail="The claim workflow is not configured.") from exc
    except Exception as exc:
        await mark_claim_analysis_failed( user_id=user_id, claim_id=claim_id)
        logger.exception("Claim workflow failed for user %s", user_id)
        raise HTTPException(status_code=502, detail="Claim analysis could not be completed.") from exc

    persisted_state = _persisted_workflow_state(result)
    saved_analysis = {
        "extracted_findings": persisted_state["structured_findings"] + persisted_state["date_findings"],
        "validation_findings": {
            "date_conflicts": result.get("date_conflicts", []),
            "field_conflicts": result.get("field_conflicts", []),
            "missing_evidence": result.get("missing_evidence", []),
            "requirements_check": result.get("requirements_check", {}),
            "missing_information": result.get("missing_information", []),
            "processing_errors": (result.get("extraction_errors") or []) + (result.get("analysis_errors") or []),
            "required_evidence": result.get("required_evidence", required_evidence),
            "submitted_evidence": result.get("submitted_evidence", submitted_evidence or [item["filename"] for item in evidence]),
            "workflow_state": persisted_state if result.get("__interrupt__") else {},
        },
        "damage_findings": {
            "analysis_completed": result.get("damage_analysis_completed", False),
            "detections": result.get("damage_detections", []),
        },
        "report_text": result.get("report_text", ""),
    }
    try:
        await save_claim_analysis(
            user_id=user_id,
            claim_id=claim_id,
            result=saved_analysis,
            status="awaiting_review" if result.get("__interrupt__") else "completed",
        )
    except HTTPException:
        await mark_claim_analysis_failed( user_id=user_id, claim_id=claim_id)
        raise

    logger.info("Claim evidence workflow reached human review for user %s", user_id)
    return {
        "claim_id": claim_id,
        "incident_description": result.get("incident_description"),
        "insurance_type": result.get("insurance_type"),
        "evidence_files": result.get("evidence_names", []),
        "date_conflicts": result.get("date_conflicts", []),
        "field_conflicts": result.get("field_conflicts", []),
        "missing_evidence": result.get("missing_evidence", []),
        "requirements_check": result.get("requirements_check", {}),
        "missing_information": result.get("missing_information", []),
        "required_evidence": result.get("required_evidence", required_evidence),
        "damage_analysis_completed": result.get("damage_analysis_completed", False),
        "damage_detections": result.get("damage_detections", []),
        "processing_errors": (result.get("extraction_errors") or []) + (result.get("analysis_errors") or []),
        "report": result.get("report_text", ""),
        "human_review_required": True,
        "review_gate_required": bool(result.get("__interrupt__")),
        "claim_status": "awaiting_human_review" if result.get("__interrupt__") else "ready_for_review",
    }


@workflow_router.post("/claims/{claim_id}/reanalyze")
async def reanalyze_saved_claim(
    claim_id: str,
    identity: tuple[str, str] = Depends(get_local_identity),
) -> dict[str, Any]:
    """Recover a saved claim whose analysis never finished, using its stored evidence."""
    _, user_id = identity
    _check_workflow_rate_limit(user_id)
    user_client = await get_supabase_client()
    try:
        claim_response = await (
            user_client.table("claims")
            .select("id,incident_description,insurance_type")
            .eq("id", claim_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if not claim_response.data:
            raise HTTPException(status_code=404, detail="Saved claim not found.")
        evidence_response = await (
            user_client.table("claim_evidence")
            .select("original_filename,content_type,storage_path")
            .eq("claim_id", claim_id)
            .eq("user_id", user_id)
            .order("created_at")
            .execute()
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not load claim %s for reanalysis", claim_id)
        raise HTTPException(status_code=503, detail="Saved claim data is unavailable.") from exc

    if not evidence_response.data:
        raise HTTPException(status_code=409, detail="This claim has no saved evidence to reanalyze.")

    bucket = os.getenv("SUPABASE_STORAGE_BUCKET", "claim-evidence")
    evidence = []
    try:
        for item in evidence_response.data:
            filename = item["original_filename"]
            content = await user_client.storage.from_(bucket).download(item["storage_path"])
            evidence.append({
                "filename": filename,
                "extension": Path(filename).suffix.lower(),
                "content": content,
                "content_type": item["content_type"],
            })
    except Exception as exc:
        logger.exception("Could not retrieve evidence for claim %s", claim_id)
        raise HTTPException(status_code=503, detail="Saved evidence could not be loaded.") from exc

    claim = claim_response.data[0]
    thread_id = f"{claim_id}:{uuid4().hex}"
    state: ClaimAnalysisState = {
        "incident_description": claim.get("incident_description"),
        "insurance_type": claim["insurance_type"],
        "workflow_thread_id": thread_id,
        "evidence": evidence,
        "evidence_names": [item["filename"] for item in evidence],
        "submitted_evidence": [item["filename"] for item in evidence],
    }
    try:
        result = await run_in_threadpool(
            claim_graph.invoke,
            state,
            {"configurable": {"thread_id": thread_id}},
        )
        persisted_state = _persisted_workflow_state(result)
        saved_analysis = {
            "extracted_findings": persisted_state["structured_findings"] + persisted_state["date_findings"],
            "validation_findings": {
                "date_conflicts": result.get("date_conflicts", []),
                "field_conflicts": result.get("field_conflicts", []),
                "missing_evidence": result.get("missing_evidence", []),
                "requirements_check": result.get("requirements_check", {}),
                "missing_information": result.get("missing_information", []),
                "processing_errors": (result.get("extraction_errors") or []) + (result.get("analysis_errors") or []),
                "required_evidence": result.get("required_evidence", []),
                "submitted_evidence": result.get("submitted_evidence", [item["filename"] for item in evidence]),
                "workflow_state": persisted_state if result.get("__interrupt__") else {},
            },
            "damage_findings": {
                "analysis_completed": result.get("damage_analysis_completed", False),
                "detections": result.get("damage_detections", []),
            },
            "report_text": result.get("report_text", ""),
        }
        await save_claim_analysis(
            user_id=user_id,
            claim_id=claim_id,
            result=saved_analysis,
            status="awaiting_review" if result.get("__interrupt__") else "completed",
        )
    except Exception as exc:
        await mark_claim_analysis_failed(user_id=user_id, claim_id=claim_id)
        logger.exception("Reanalysis failed for saved claim %s", claim_id)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=502, detail="Saved claim reanalysis could not be completed.") from exc

    return {
        "claim_id": claim_id,
        "claim_status": "awaiting_human_review" if result.get("__interrupt__") else "ready_for_review",
        "report": result.get("report_text", ""),
    }


@workflow_router.post("/claims/{claim_id}/add-evidence")
async def add_evidence_and_reanalyze(
    claim_id: str,
    files: list[UploadFile] = File(..., description="Additional PDF, JPEG, or PNG evidence"),
    evidence_types: list[str] = Form(default=[]),
    identity: tuple[str, str] = Depends(get_local_identity),
) -> dict[str, Any]:
    """Attach new evidence to a saved claim and rerun the analysis on all files."""
    _, user_id = identity
    _check_workflow_rate_limit(user_id)
    if not files or len(files) > 10:
        raise HTTPException(status_code=400, detail="Upload between 1 and 10 additional files.")

    client = await get_supabase_client()
    user_client = client
    try:
        claim_response = await (
            user_client.table("claims")
            .select("id,incident_description,insurance_type,status")
            .eq("id", claim_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if not claim_response.data:
            raise HTTPException(status_code=404, detail="Saved claim not found.")
        claim = claim_response.data[0]
        if claim.get("status") != "awaiting_more_evidence":
            raise HTTPException(status_code=409, detail="This claim is not waiting for additional evidence.")
        evidence_response = await (
            user_client.table("claim_evidence")
            .select("original_filename,content_type,storage_path")
            .eq("claim_id", claim_id)
            .eq("user_id", user_id)
            .order("created_at")
            .execute()
        )
        analysis_response = await (
            user_client.table("claim_analysis_runs")
            .select("validation_findings")
            .eq("claim_id", claim_id)
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not load claim %s before adding evidence", claim_id)
        raise HTTPException(status_code=503, detail="Saved claim data is unavailable.") from exc

    bucket = os.getenv("SUPABASE_STORAGE_BUCKET", "claim-evidence")
    combined_evidence = []
    try:
        for item in evidence_response.data or []:
            content = await user_client.storage.from_(bucket).download(item["storage_path"])
            filename = item["original_filename"]
            combined_evidence.append({
                "filename": filename,
                "extension": Path(filename).suffix.lower(),
                "content": content,
                "content_type": item["content_type"],
            })
    except Exception as exc:
        logger.exception("Could not retrieve existing evidence for claim %s", claim_id)
        raise HTTPException(status_code=503, detail="Existing evidence could not be loaded for reanalysis.") from exc

    new_evidence = []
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
        new_evidence.append({
            "filename": filename,
            "extension": extension,
            "content": content,
            "content_type": upload.content_type,
        })

    saved_new_files = await add_evidence_to_claim(
        user_id=user_id,
        claim_id=claim_id,
        files=new_evidence,
    )
    combined_evidence.extend(saved_new_files)

    previous_validation = (
        analysis_response.data[0].get("validation_findings", {})
        if analysis_response.data else {}
    )
    required_evidence = previous_validation.get("required_evidence", [])
    previous_submitted = previous_validation.get("submitted_evidence", [])
    if not previous_submitted:
        previous_submitted = [item["original_filename"] for item in evidence_response.data or []]
    new_types = [item.strip() for item in evidence_types if item.strip()]
    submitted_evidence = previous_submitted + (new_types or [item["filename"] for item in new_evidence])

    try:
        await user_client.table("claims").update({"status": "processing"}).eq(
            "id", claim_id
        ).eq("user_id", user_id).execute()
        workflow_thread_id = f"{claim_id}:{uuid4().hex}"
        state: ClaimAnalysisState = {
            "incident_description": claim.get("incident_description"),
            "insurance_type": claim["insurance_type"],
            "workflow_thread_id": workflow_thread_id,
            "evidence": combined_evidence,
            "evidence_names": [item["filename"] for item in combined_evidence],
            "required_evidence": required_evidence,
            "submitted_evidence": submitted_evidence,
        }
        graph_config = {"configurable": {"thread_id": workflow_thread_id}}
        result = await run_in_threadpool(claim_graph.invoke, state, graph_config)
        persisted_state = _persisted_workflow_state(result)
        saved_analysis = {
            "extracted_findings": persisted_state["structured_findings"] + persisted_state["date_findings"],
            "validation_findings": {
                "date_conflicts": result.get("date_conflicts", []),
                "field_conflicts": result.get("field_conflicts", []),
                "missing_evidence": result.get("missing_evidence", []),
                "requirements_check": result.get("requirements_check", {}),
                "missing_information": result.get("missing_information", []),
                "processing_errors": (result.get("extraction_errors") or []) + (result.get("analysis_errors") or []),
                "required_evidence": result.get("required_evidence", required_evidence),
                "submitted_evidence": result.get("submitted_evidence", submitted_evidence),
                "workflow_state": persisted_state if result.get("__interrupt__") else {},
            },
            "damage_findings": {
                "analysis_completed": result.get("damage_analysis_completed", False),
                "detections": result.get("damage_detections", []),
            },
            "report_text": result.get("report_text", ""),
        }
        await save_claim_analysis(
            user_id=user_id,
            claim_id=claim_id,
            result=saved_analysis,
            status="awaiting_review" if result.get("__interrupt__") else "completed",
        )
    except Exception as exc:
        await mark_claim_analysis_failed( user_id=user_id, claim_id=claim_id)
        logger.exception("Reanalysis failed for claim %s", claim_id)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=502, detail="Claim reanalysis could not be completed.") from exc

    logger.info("Added evidence and reran analysis for claim %s", claim_id)
    return {
        "claim_id": claim_id,
        "incident_description": claim.get("incident_description"),
        "insurance_type": claim["insurance_type"],
        "evidence_files": [item["filename"] for item in combined_evidence],
        "date_conflicts": result.get("date_conflicts", []),
        "field_conflicts": result.get("field_conflicts", []),
        "missing_evidence": result.get("missing_evidence", []),
        "requirements_check": result.get("requirements_check", {}),
        "missing_information": result.get("missing_information", []),
        "required_evidence": result.get("required_evidence", required_evidence),
        "damage_analysis_completed": result.get("damage_analysis_completed", False),
        "damage_detections": result.get("damage_detections", []),
        "processing_errors": (result.get("extraction_errors") or []) + (result.get("analysis_errors") or []),
        "report": result.get("report_text", ""),
        "human_review_required": True,
        "review_gate_required": bool(result.get("__interrupt__")),
        "claim_status": "awaiting_human_review" if result.get("__interrupt__") else "ready_for_review",
    }


@workflow_router.get("/claims")
async def list_saved_claims(
    identity: tuple[str, str] = Depends(get_local_identity),
) -> dict[str, Any]:
    """List the signed-in user's recent saved claims."""
    _, user_id = identity
    _check_workflow_rate_limit(user_id)
    client = await get_supabase_client()
    user_client = client
    try:
        response = await (
            user_client.table("claims")
            .select("id,incident_description,insurance_type,status,created_at,updated_at")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(50)
            .execute()
        )
    except Exception as exc:
        logger.exception("Could not list claims for user %s", user_id)
        raise HTTPException(status_code=503, detail="Saved claims are unavailable.") from exc
    return {"claims": response.data or []}


@workflow_router.get("/claims/{claim_id}")
async def get_saved_claim(
    claim_id: str,
    identity: tuple[str, str] = Depends(get_local_identity),
) -> dict[str, Any]:
    """Return one saved claim with evidence metadata and its latest analysis."""
    _, user_id = identity
    _check_workflow_rate_limit(user_id)
    client = await get_supabase_client()
    user_client = client
    try:
        claim_response = await (
            user_client.table("claims")
            .select("id,incident_description,insurance_type,status,created_at,updated_at")
            .eq("id", claim_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if not claim_response.data:
            raise HTTPException(status_code=404, detail="Saved claim not found.")
        evidence_response = await (
            user_client.table("claim_evidence")
            .select("id,original_filename,content_type,size_bytes,sha256,storage_path,created_at")
            .eq("claim_id", claim_id)
            .eq("user_id", user_id)
            .order("created_at")
            .execute()
        )
        analysis_response = await (
            user_client.table("claim_analysis_runs")
            .select("id,status,extracted_findings,validation_findings,damage_findings,report_text,llm_provider,llm_model,created_at")
            .eq("claim_id", claim_id)
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        review_response = await (
            user_client.table("claim_review_actions")
            .select("id,analysis_run_id,action,finding_reference,note,amended_value,created_at")
            .eq("claim_id", claim_id)
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not load claim %s for user %s", claim_id, user_id)
        raise HTTPException(status_code=503, detail="Saved claim details are unavailable.") from exc

    return {
        "claim": claim_response.data[0],
        "evidence": evidence_response.data or [],
        "analysis": analysis_response.data[0] if analysis_response.data else None,
        "review_actions": review_response.data or [],
    }


@workflow_router.get("/claims/{claim_id}/report.pdf")
async def download_investigation_pdf(
    claim_id: str,
    identity: tuple[str, str] = Depends(get_local_identity),
) -> Response:
    """Build the report from the latest saved analysis and investigator actions."""
    saved = await get_saved_claim(claim_id, identity)
    if not saved.get("analysis"):
        raise HTTPException(status_code=409, detail="This claim has no saved analysis to include.")
    try:
        pdf_bytes, report_reference = build_investigation_pdf(
            saved["claim"],
            saved.get("evidence", []),
            saved["analysis"],
        )
    except Exception as exc:
        logger.exception("Could not build investigation PDF for claim %s", claim_id)
        raise HTTPException(status_code=500, detail="Could not generate the investigation PDF.") from exc

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="ClaimLens_{report_reference}.pdf"',
            "Cache-Control": "no-store",
        },
    )


@workflow_router.get("/claims/{claim_id}/review.pdf")
async def download_investigator_review_pdf(
    claim_id: str,
    identity: tuple[str, str] = Depends(get_local_identity),
) -> Response:
    """Download the investigator's separate review record, linked to the findings report."""
    saved = await get_saved_claim(claim_id, identity)
    review_actions = saved.get("review_actions", [])
    substantive_actions = [
        action for action in review_actions
        if action.get("action") not in {"no_more_evidence"}
    ]
    if not substantive_actions:
        raise HTTPException(status_code=409, detail="Save an investigator review action before downloading this record.")
    try:
        pdf_bytes, review_reference = build_investigator_review_pdf(
            saved["claim"],
            substantive_actions,
        )
    except Exception as exc:
        logger.exception("Could not build investigator review PDF for claim %s", claim_id)
        raise HTTPException(status_code=500, detail="Could not generate the investigator review record.") from exc

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="ClaimLens_{review_reference}.pdf"',
            "Cache-Control": "no-store",
        },
    )


@workflow_router.post("/claims/{claim_id}/review-actions", status_code=201)
async def record_review_action(
    claim_id: str,
    request: InvestigatorReviewRequest,
    identity: tuple[str, str] = Depends(get_local_identity),
) -> dict[str, Any]:
    """Record investigator actions and resume the report graph when evidence is sufficient."""
    _, user_id = identity
    _check_workflow_rate_limit(user_id)
    if request.action == "requested_more_evidence" and not request.requested_evidence:
        raise HTTPException(status_code=422, detail="List the evidence being requested.")
    if request.action in ("confirmed", "dismissed", "amended") and not request.finding_reference:
        raise HTTPException(status_code=422, detail="Provide the finding being reviewed.")
    if request.action == "amended" and request.amended_value is None:
        raise HTTPException(status_code=422, detail="Provide the corrected finding value.")
    if request.final_decision and request.action != "completed":
        raise HTTPException(status_code=422, detail="Choose the Completed action to record a final decision.")

    client = await get_supabase_client()
    user_client = client
    report = ""
    try:
        owned_claim = await (
            user_client.table("claims")
            .select("id,status,incident_description,insurance_type")
            .eq("id", claim_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if not owned_claim.data:
            raise HTTPException(status_code=404, detail="Saved claim not found.")
        current_status = owned_claim.data[0]["status"]

        if current_status == "awaiting_human_review":
            if request.action not in ("requested_more_evidence", "no_more_evidence"):
                raise HTTPException(
                    status_code=409,
                    detail="First request more evidence or confirm that no more evidence is available.",
                )
            decision = {
                "action": request.action,
                "requested_evidence": request.requested_evidence,
            }
            latest_analysis = await (
                user_client.table("claim_analysis_runs")
                .select("extracted_findings,validation_findings,damage_findings")
                .eq("claim_id", claim_id)
                .eq("user_id", user_id)
                .order("created_at", desc=True)
                .limit(1)
                .execute()
            )
            validation = latest_analysis.data[0].get("validation_findings", {}) if latest_analysis.data else {}
            persisted_state = validation.get("workflow_state", {})
            if not persisted_state and latest_analysis.data:
                # Older saved claims may not have a serialized LangGraph checkpoint.
                # Rebuild the report input from the persisted analysis instead of
                # asking the investigator to rerun OCR and computer vision.
                analysis_row = latest_analysis.data[0]
                claim_info = owned_claim.data[0]
                evidence_rows = await (
                    user_client.table("claim_evidence")
                    .select("original_filename")
                    .eq("claim_id", claim_id)
                    .eq("user_id", user_id)
                    .order("created_at")
                    .execute()
                )
                extracted = analysis_row.get("extracted_findings") or []
                if isinstance(extracted, dict):
                    extracted = extracted.get("findings", [])
                damage = analysis_row.get("damage_findings") or {}
                if isinstance(damage, list):
                    damage = {"analysis_completed": bool(damage), "detections": damage}
                persisted_state = {
                    "incident_description": claim_info.get("incident_description"),
                    "insurance_type": claim_info.get("insurance_type", ""),
                    "evidence_names": [
                        row["original_filename"] for row in (evidence_rows.data or [])
                    ],
                    "structured_findings": [item for item in extracted if item.get("field_type")],
                    "date_findings": [item for item in extracted if item.get("date_type")],
                    "date_conflicts": validation.get("date_conflicts", []),
                    "field_conflicts": validation.get("field_conflicts", []),
                    "missing_evidence": validation.get("missing_evidence", []),
                    "requirements_check": validation.get("requirements_check", {}),
                    "missing_information": validation.get("missing_information", []),
                    "required_evidence": validation.get("required_evidence", []),
                    "submitted_evidence": validation.get("submitted_evidence", []),
                    "extraction_errors": validation.get("processing_errors") or [],
                    "analysis_errors": [],
                    "damage_analysis_completed": damage.get("analysis_completed", False),
                    "damage_detections": damage.get("detections", []),
                }
            workflow_thread_id = persisted_state.get("workflow_thread_id", claim_id)
            graph_config = {"configurable": {"thread_id": workflow_thread_id}}
            if request.action == "no_more_evidence":
                snapshot = await run_in_threadpool(claim_graph.get_state, graph_config)
                if snapshot.next:
                    result = await run_in_threadpool(
                        claim_graph.invoke,
                        Command(resume=decision),
                        graph_config,
                    )
                elif persisted_state:
                    persisted_state["review_decision"] = decision
                    persisted_state["resume_report_after_review"] = True
                    recovery_config = {
                        "configurable": {"thread_id": f"{claim_id}:report:{uuid4().hex}"}
                    }
                    result = await run_in_threadpool(
                        claim_graph.invoke,
                        persisted_state,
                        recovery_config,
                    )
                else:
                    raise HTTPException(
                        status_code=503,
                        detail="The saved review state is unavailable. Reanalyze the claim before generating its report.",
                    )
                persisted_state = _persisted_workflow_state(result)
                saved_analysis = {
                    "extracted_findings": persisted_state["structured_findings"]
                    + persisted_state["date_findings"],
                    "validation_findings": {
                        "date_conflicts": result.get("date_conflicts", []),
                        "field_conflicts": result.get("field_conflicts", []),
                        "missing_evidence": result.get("missing_evidence", []),
                        "requirements_check": result.get("requirements_check", {}),
                        "missing_information": result.get("missing_information", []),
                        "processing_errors": (result.get("extraction_errors") or [])
                        + (result.get("analysis_errors") or []),
                        "required_evidence": result.get("required_evidence", []),
                        "submitted_evidence": result.get("submitted_evidence", []),
                    },
                    "damage_findings": {
                        "analysis_completed": result.get("damage_analysis_completed", False),
                        "detections": result.get("damage_detections", []),
                    },
                    "report_text": result.get("report_text", ""),
                }
                await save_claim_analysis(
                    user_id=user_id,
                    claim_id=claim_id,
                    result=saved_analysis,
                    status="completed",
                )
                report = result.get("report_text", "")

        amended_value = request.amended_value
        review_metadata = {}
        if request.investigator_opinion:
            review_metadata["investigator_opinion"] = request.investigator_opinion
        if request.final_decision:
            review_metadata["final_decision"] = request.final_decision
        if request.action == "requested_more_evidence":
            amended_value = {"requested_evidence": request.requested_evidence}
        if review_metadata:
            if not isinstance(amended_value, dict):
                amended_value = {"corrected_value": amended_value} if amended_value is not None else {}
            amended_value.update(review_metadata)
        action_row = await user_client.table("claim_review_actions").insert({
            "claim_id": claim_id,
            "user_id": user_id,
            "action": request.action,
            "finding_reference": request.finding_reference,
            "note": request.note,
            "amended_value": amended_value,
        }).select("id").execute()

        if request.action == "requested_more_evidence":
            await user_client.table("claims").update({"status": "awaiting_more_evidence"}).eq(
                "id", claim_id
            ).eq("user_id", user_id).execute()
        elif request.action in ("no_more_evidence", "completed"):
            new_status = "ready_for_review" if request.action == "no_more_evidence" else "reviewed"
            await user_client.table("claims").update({"status": new_status}).eq(
                "id", claim_id
            ).eq("user_id", user_id).execute()

        await user_client.table("claim_audit_events").insert({
            "claim_id": claim_id,
            "user_id": user_id,
            "event_type": "investigator_review_action",
            "details": {"action": request.action, "review_action_id": action_row.data[0]["id"]},
        }).execute()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not save or resume review for claim %s", claim_id)
        raise HTTPException(status_code=503, detail="The review action could not be saved.") from exc

    return {
        "saved": True,
        "action": request.action,
        "claim_id": claim_id,
        "report": report,
        "claim_status": "ready_for_review" if request.action == "no_more_evidence" else (
            "awaiting_more_evidence" if request.action == "requested_more_evidence" else "reviewed"
        ),
    }
