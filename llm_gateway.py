

import json
import logging
import os
import re
import time
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
_llm = None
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
    summary: Literal["System findings are prepared for investigator review."]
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


def _get_llm() -> ChatGroq:
    global _llm
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "groq").strip().casefold()
    if provider != "groq":
        raise RuntimeError("Unsupported LLM_PROVIDER. The configured gateway currently supports groq.")
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the project .env file.")
    if _llm is None:
        _llm = ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=0.1,
            max_tokens=1200,
        )
    return _llm


_PARSER = PydanticOutputParser(pydantic_object=LLMReportOutput)
_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Prepare an evidence-grounded investigation report for a human investigator.
Evidence-grounded generation:
- Use only extracted information and validated findings.
- Never fabricate facts, dates, amounts, documents, or evidence.
- Clearly distinguish extracted facts from possible or unverified findings.
- Mark unavailable details as missing.
- Do not interpret missing evidence as proof of fraud.
- Produce the best possible report from available evidence, including incomplete evidence.
The summary must be exactly: "System findings are prepared for investigator review."
Copy every item from Allowed findings and Allowed missing information exactly, once each.
Do not paraphrase, add facts, infer causes, accuse anyone, or approve or deny a claim.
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
        values = ", ".join(str(value) for value in item.get("values", []))
        findings.append(f"Possible {item.get('field_type', 'field')} conflict: {values}.")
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
    """Reject model statements that are not exact items from supplied findings."""
    allowed_findings, allowed_missing = _allowed_report_content(safe_facts)
    if parsed.summary != "System findings are prepared for investigator review.":
        raise ValueError("The model returned an unsupported summary.")
    if sorted(parsed.findings) != sorted(allowed_findings):
        raise ValueError("The model added, changed, or omitted a finding.")
    if sorted(parsed.missing_information) != sorted(allowed_missing):
        raise ValueError("The model added, changed, or omitted missing information.")
    return parsed



def _evidence_reference_lines(facts: dict[str, Any]) -> list[str]:
    """Return concise references for incident dates, conflicts, and image findings."""
    references = []
    for item in facts.get("date_findings", []):
        if item.get("date_type") == "incident_date" and item.get("normalized_date"):
            references.append(
                f"Incident date: {item.get('filename')}, page {item.get('page_number')}."
            )
    for item in facts.get("date_conflicts", []):
        references.extend(f"Date conflict: {source}." for source in item.get("sources", []))
    for item in facts.get("field_conflicts", []):
        references.extend(f"Field conflict: {source}." for source in item.get("sources", []))
    for item in facts.get("damage_detections", []):
        source = item.get("source_file")
        if source:
            references.append(f"Image analysis: {source}.")
    return list(dict.fromkeys(references))[:20]


def generate_report_text(facts: dict[str, Any]) -> str:
    """Write a concise report using only supplied claim and analysis facts."""
    description = str(facts.get("incident_description") or "").strip()
    files = list(dict.fromkeys(str(name) for name in facts.get("evidence_files", []) if name))
    damage = facts.get("damage_detections", [])
    date_conflicts = facts.get("date_conflicts", [])
    field_conflicts = facts.get("field_conflicts", [])
    missing = list(dict.fromkeys(
        [str(item) for item in facts.get("missing_information", [])]
        + [str(item) for item in facts.get("missing_evidence", [])]
    ))

    lines = ["ClaimLens Investigation Report", ""]
    if description:
        lines.extend(["Incident description", description, ""])
    if files:
        lines.extend(["Evidence reviewed", f"{len(files)} file(s)", ""])
    lines.append("Findings")
    findings = []
    for item in damage:
        findings.append(
            f"Possible {item.get('damage_type', 'damage')} detected in an image "
            f"({float(item.get('confidence', 0)):.0%} model confidence)."
        )
    for item in date_conflicts:
        values = ", ".join(str(value) for value in item.get("dates", []))
        findings.append(f"Possible {item.get('date_type', 'date')} inconsistency: {values}.")
    for item in field_conflicts:
        values = ", ".join(str(value) for value in item.get("values", []))
        findings.append(f"Possible {item.get('field_type', 'claim detail')} inconsistency: {values}.")
    incident_dates = list(dict.fromkeys(
        str(item["normalized_date"])
        for item in facts.get("date_findings", [])
        if item.get("date_type") == "incident_date" and item.get("normalized_date")
    ))
    if len(incident_dates) == 1:
        findings.append(f"Incident date extracted from the evidence: {incident_dates[0]}.")
    if findings:
        lines.extend(f"- {item}" for item in findings)
    else:
        lines.append("- No inconsistencies or image damage detections were identified.")
    if missing:
        lines.extend(["", "Missing information or evidence"])
        lines.extend(f"- {item}" for item in missing)
    references = _evidence_reference_lines(facts)
    if references:
        lines.extend(["", "Relevant sources"])
        lines.extend(f"- {item}" for item in references)
    lines.extend([
        "",
        "Investigator review",
        "These are preliminary findings. The investigator checks the evidence and makes the final decision.",
    ])
    return "\\n".join(lines)
