

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
_llm: ChatGoogleGenerativeAI | None = None
_EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})[ .-]?\d{3,4}[ .-]?\d{3,4}(?!\w)"
)
_LONG_ID_PATTERN = re.compile(r"\b\d{9,16}\b")
_ADDRESS_PATTERN = re.compile(
    r"(?im)\b(?:home|mailing|street|residential)\s+address\s*:\s*[^\r\n]+"
)
_CURRENCY_PATTERN = re.compile(
    r"(?i)(?<!\w)(?:USD|EUR|GBP|EGP|\$|€|£)\s*\d[\d,]*(?:\.\d{1,2})?"
)


class LLMReportOutput(BaseModel):
    summary: str = Field(min_length=20, max_length=600)
    findings: list[str] = Field(default_factory=list, max_length=30)
    missing_information: list[str] = Field(default_factory=list, max_length=30)


def _is_payment_card(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, character in enumerate(digits):
        digit = int(character)
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _mask_text(value: str) -> str:
    protected_currency = {}

    def preserve_currency(match):
        token = f"__CURRENCY_{len(protected_currency)}__"
        protected_currency[token] = match.group(0)
        return token

    value = _CURRENCY_PATTERN.sub(preserve_currency, value)
    value = _EMAIL_PATTERN.sub("[redacted email]", value)
    value = _SSN_PATTERN.sub("[redacted identifier]", value)
    value = _CARD_PATTERN.sub(
        lambda match: "[redacted payment card]" if _is_payment_card(match.group(0)) else match.group(0),
        value,
    )
    value = _PHONE_PATTERN.sub("[redacted phone number]", value)
    value = _ADDRESS_PATTERN.sub("[redacted address]", value)
    value = _LONG_ID_PATTERN.sub("[redacted identifier]", value)
    for token, original in protected_currency.items():
        value = value.replace(token, original)
    return value


def _sanitize_for_llm(value: Any, field_type: str | None = None) -> Any:
    """Minimize LLM input: drop raw text/context and mask personal identifiers."""
    if isinstance(value, dict):
        current_type = str(value.get("field_type", field_type or "" )).casefold()
        sensitive_type = current_type in {"claim_number", "policy_number"}
        cleaned = {}
        for key, item in value.items():
            if key in {"incident_description", "evidence_files", "filename", "source_file", "sources", "context", "raw_value"}:
                continue
            if sensitive_type and key in {"normalized_value", "values"}:
                cleaned[key] = "[redacted identifier]" if isinstance(item, str) else ["[redacted identifier]"] * len(item)
            else:
                cleaned[key] = _sanitize_for_llm(item, current_type)
        return cleaned
    if isinstance(value, list):
        return [_sanitize_for_llm(item, field_type) for item in value]
    if isinstance(value, str):
        return _mask_text(value)
    return value


def _get_llm() -> ChatGoogleGenerativeAI:
    global _llm
    load_dotenv(Path(__file__).with_name(".env"))
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().casefold()
    if provider != "gemini":
        raise RuntimeError("Unsupported LLM_PROVIDER. Set LLM_PROVIDER=gemini in the project .env file.")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add your Google AI Studio key to the project .env file.")
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            api_key=api_key,
            max_output_tokens=1200,
            timeout=20,
            max_retries=0,
        )
    return _llm


_PARSER = PydanticOutputParser(pydantic_object=LLMReportOutput)
_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Write a short, clear investigation summary for a human insurance investigator.
Evidence-grounded generation:
- Use only the supplied extracted information and validated findings.
- Never invent facts, dates, amounts, documents, causes, or evidence.
- Say when a detail is missing or could not be verified.
- Do not treat missing evidence as proof of fraud.
- Do not recommend approval or rejection, and do not make the insurer's decision.
- Do not include personal names, contact details, claim IDs, policy IDs, file names, or other identifiers.
- Keep the summary to 1–3 sentences. Do not add numbers unless they appear in supplied findings.
Copy every item from Allowed findings and Allowed missing information exactly, once each.
Return only the requested structured output."""),
    ("human", "Supplied findings (JSON):\n{findings}\n\n"
              "Allowed findings (JSON):\n{allowed_findings}\n\n"
              "Allowed missing information (JSON):\n{allowed_missing}\n\n"
              "{format_instructions}"),
])


def _allowed_report_content(safe_facts: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Build concise report statements from supported findings."""
    findings = []
    for item in safe_facts.get("date_findings", []):
        value = item.get("normalized_date")
        date_type = item.get("date_type")
        if value and date_type == "incident_date":
            findings.append(f"Incident date extracted from evidence: {value}.")
    for item in safe_facts.get("extracted_text_findings", []):
        value = item.get("normalized_value")
        field_type = item.get("field_type")
        if value and field_type not in {"claim_number", "policy_number"}:
            findings.append(f"{field_type.replace('_', ' ').title()} extracted: {value}.")
    for item in safe_facts.get("date_conflicts", []):
        values = ", ".join(str(value) for value in item.get("dates", []))
        findings.append(f"Possible {item.get('date_type', 'date')} conflict: {values}.")
    for item in safe_facts.get("field_conflicts", []):
        field_type = str(item.get("field_type", "field"))
        values = ", ".join(str(value) for value in item.get("values", []))
        if values:
            findings.append(f"Possible {field_type} conflict: {values}.")
        elif item.get("conflict_detected"):
            findings.append(f"A possible inconsistency was found for the extracted field {field_type}.")
    for item in safe_facts.get("damage_detections", []):
        findings.append(
            f"Image model detected possible {item.get('damage_type', 'damage')} "
            f"with {float(item.get('confidence', 0)):.0%} confidence."
        )

    missing = [str(item) for item in safe_facts.get("missing_information", [])]
    missing.extend(str(item) for item in safe_facts.get("missing_evidence", []))
    requirements = safe_facts.get("requirements_check", {})
    if isinstance(requirements, dict) and not requirements.get("configured", False):
        missing.append("Evidence checklist is not configured for this insurance type.")
    if safe_facts.get("processing_error_count", 0):
        missing.append("Some submitted files could not be fully processed.")
    return list(dict.fromkeys(findings))[:20], list(dict.fromkeys(missing))[:20]

def validate_llm_report_output(
    parsed: LLMReportOutput,
    safe_facts: dict[str, Any],
) -> LLMReportOutput:
    """Reject unsupported lists, claim decisions, or new numeric details."""
    allowed_findings, allowed_missing = _allowed_report_content(safe_facts)
    if not parsed.summary.strip():
        raise ValueError("The model returned an empty summary.")
    if re.search(r"\b(?:approve|approved|reject|rejected|fraud|fraudulent)\b", parsed.summary, re.IGNORECASE):
        raise ValueError("The model returned a claim decision or unsupported fraud language.")
    if sorted(parsed.findings) != sorted(allowed_findings):
        raise ValueError("The model added, changed, or omitted a finding.")
    if sorted(parsed.missing_information) != sorted(allowed_missing):
        raise ValueError("The model added, changed, or omitted missing information.")
    supplied = json.dumps([allowed_findings, allowed_missing], ensure_ascii=False)
    allowed_numbers = set(re.findall(r"\d+(?:[./:-]\d+)*", supplied))
    summary_numbers = set(re.findall(r"\d+(?:[./:-]\d+)*", parsed.summary))
    if not summary_numbers.issubset(allowed_numbers):
        raise ValueError("The model added numeric details absent from supplied findings.")
    return parsed



def _evidence_reference_lines(facts: dict[str, Any]) -> list[str]:
    """Return concise references for incident dates, conflicts, and image findings."""
    references = []
    for item in facts.get("date_findings", []):
        if item.get("date_type") == "incident_date" and item.get("normalized_date"):
            references.append(
                f"Incident date: {item.get('filename')}, page {item.get('page_number')}."
            )
    for item in facts.get("date_conflicts") or []:
        references.extend(f"Date conflict: {source}." for source in item.get("sources", []))
    for item in facts.get("field_conflicts") or []:
        references.extend(f"Field conflict: {source}." for source in item.get("sources", []))
    for item in facts.get("damage_detections") or []:
        source = item.get("source_file")
        if source:
            references.append(f"Image analysis: {source}.")
    return list(dict.fromkeys(references))[:20]


def _safe_report_payload(facts: dict[str, Any]) -> dict[str, Any]:
    """Allow only minimized findings into the external LLM request."""
    payload: dict[str, Any] = {
        "insurance_type": _mask_text(str(facts.get("insurance_type") or "")),
        "date_findings": [],
        "date_conflicts": [],
        "field_conflicts": [],
        "damage_detections": [],
        "missing_information": [],
        "missing_evidence": [],
        "processing_error_count": int(facts.get("processing_error_count") or 0),
        "requirements_check": {
            "configured": bool((facts.get("requirements_check") or {}).get("configured", False))
        },
    }
    for item in facts.get("date_findings") or []:
        if item.get("date_type") == "incident_date" and item.get("normalized_date"):
            payload["date_findings"].append({
                "date_type": _mask_text(str(item.get("date_type") or "date")),
                "normalized_date": str(item["normalized_date"]),
            })
    for item in facts.get("date_conflicts") or []:
        payload["date_conflicts"].append({
            "date_type": _mask_text(str(item.get("date_type") or "date")),
            "dates": [str(value) for value in item.get("dates", [])],
        })
    for item in facts.get("field_conflicts") or []:
        payload["field_conflicts"].append({
            "field_type": _mask_text(str(item.get("field_type") or "claim detail")),
            "conflict_detected": True,
        })
    for item in facts.get("damage_detections") or []:
        payload["damage_detections"].append({
            "damage_type": _mask_text(str(item.get("damage_type") or "possible damage")),
            "confidence": float(item.get("confidence", 0)),
        })
    payload["missing_information"] = [
        _mask_text(str(item)) for item in (facts.get("missing_information") or [])
    ]
    payload["missing_evidence"] = [
        _mask_text(str(item)) for item in (facts.get("missing_evidence") or [])
    ]
    return payload


def _format_report_text(
    summary: str,
    findings: list[str],
    missing: list[str],
    summary_label: str,
) -> str:
    lines = ["ClaimLens Investigation Report", "", summary_label, summary.strip()]
    if findings:
        lines.extend(["", "Findings", *[f"- {item}" for item in findings]])
    if missing:
        lines.extend(["", "Missing information or evidence", *[f"- {item}" for item in missing]])
    lines.extend([
        "",
        "Investigator review",
        "These are preliminary findings. The investigator checks the evidence and makes the final decision.",
    ])
    return "\n".join(lines)


def _fallback_summary(findings: list[str], missing: list[str]) -> str:
    if findings and missing:
        return "The available evidence produced the findings below. Some information or evidence is still missing and needs investigator review."
    if findings:
        return "The available evidence produced the findings below for investigator review."
    if missing:
        return "The available evidence is incomplete. The missing information below needs investigator review."
    return "No validated findings were available to summarize. The investigator should review the submitted evidence."


def generate_report_text(facts: dict[str, Any]) -> str:
    """Generate a report summary with Groq from minimized findings and validate its output."""
    safe_facts = _safe_report_payload(facts)
    allowed_findings, allowed_missing = _allowed_report_content(safe_facts)
    prompt_values = {
        "findings": json.dumps(safe_facts, ensure_ascii=False),
        "allowed_findings": json.dumps(allowed_findings, ensure_ascii=False),
        "allowed_missing": json.dumps(allowed_missing, ensure_ascii=False),
        "format_instructions": _PARSER.get_format_instructions(),
    }

    for attempt in range(2):
        try:
            response = _get_llm().invoke(_PROMPT.format_prompt(**prompt_values).to_messages())
        except Exception:
            logger.exception("Gemini report request failed on attempt %d", attempt + 1)
            break

        try:
            content = response.content
            if isinstance(content, list):
                content = "\n".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in content
                )
            parsed = _PARSER.parse(str(content))
            validated = validate_llm_report_output(parsed, safe_facts)
            logger.info("Generated evidence-grounded report summary with Gemini")
            return _format_report_text(
                validated.summary,
                validated.findings,
                validated.missing_information,
                "LLM-generated summary",
            )
        except Exception:
            logger.exception("Gemini report response validation failed on attempt %d", attempt + 1)

    logger.warning("Using deterministic summary after LLM report generation failed")
    return _format_report_text(
        _fallback_summary(allowed_findings, allowed_missing),
        allowed_findings,
        allowed_missing,
        "System fallback summary",
    )
