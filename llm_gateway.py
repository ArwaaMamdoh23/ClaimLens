

import json
import logging
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
_llm = None
_EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_LONG_ID_PATTERN = re.compile(r"\b\d{9,16}\b")


class LLMReportOutput(BaseModel):
    summary: str = Field(min_length=1, max_length=3000)
    findings: list[str] = Field(default_factory=list, max_length=30)
    missing_information: list[str] = Field(default_factory=list, max_length=30)


def _mask_text(value: str) -> str:
    value = _EMAIL_PATTERN.sub("[redacted email]", value)
    value = _SSN_PATTERN.sub("[redacted identifier]", value)
    return _LONG_ID_PATTERN.sub("[redacted identifier]", value)


def _sanitize_for_llm(value: Any, field_type: str | None = None) -> Any:
    """Minimize LLM input: drop raw text/context and mask personal identifiers."""
    if isinstance(value, dict):
        current_type = str(value.get("field_type", field_type or "" )).casefold()
        sensitive_type = current_type in {"claim_number", "policy_number"}
        cleaned = {}
        for key, item in value.items():
            if key in {"claim_reference", "evidence_files", "filename", "source_file", "context", "raw_value"}:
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
    ("system", """Write a short investigation report for an insurance investigator.
Evidence-grounded generation:
- Use only extracted information and validated findings.
- Never fabricate facts, dates, amounts, documents or evidence.
- Clearly distinguish verified information from unverified information.
- Mark unavailable details as missing.
- Do not interpret missing evidence as proof of fraud.
- Generate the best possible report from the available evidence, even when incomplete.
Call image-model results possible visible damage and include their confidence.
Do not approve, deny, or recommend a claim decision.
Return only the requested structured output."""),
    ("human", "Findings (JSON):\n{findings}\n\n{format_instructions}"),
])


def generate_report_text(facts: dict[str, Any]) -> str:
    """Generate and validate a report from minimized, supplied findings only."""
    safe_facts = _sanitize_for_llm(facts)
    llm = _get_llm()
    attempts = min(max(int(os.getenv("LLM_MAX_ATTEMPTS", "2")), 1), 3)
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            response = (_PROMPT | llm).invoke({
                "findings": json.dumps(safe_facts, ensure_ascii=False, indent=2),
                "format_instructions": _PARSER.get_format_instructions(),
            })
            parsed = _PARSER.parse(str(response.content))
            sections = ["Investigation report", "", parsed.summary]
            if parsed.findings:
                sections.extend(["", "Findings", *[f"- {item}" for item in parsed.findings]])
            if parsed.missing_information:
                sections.extend(["", "Missing information", *[f"- {item}" for item in parsed.missing_information]])
            sections.extend(["", "Human review required. The investigator makes the final decision."])
            return "\n".join(sections)
        except Exception as exc:
            last_error = exc
            logger.warning("LLM report attempt %d of %d failed validation or generation", attempt, attempts)
            if attempt < attempts:
                time.sleep(attempt)

    raise RuntimeError("The LLM did not return a valid report after the allowed attempts.") from last_error
