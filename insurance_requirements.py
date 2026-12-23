"""Editable, explicitly non-authoritative insurance evidence demo checklists."""

import json
from pathlib import Path
from typing import Any


_CONFIG_PATH = Path(__file__).resolve().with_name("insurance_requirements.json")
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def evaluate_evidence_requirements(
    insurance_type: str,
    evidence: list[dict[str, Any]],
    documents: list[Any],
) -> dict[str, Any]:
    """Match configured demo requirements against filenames and extracted text."""
    try:
        config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "configured": False,
            "checklist_kind": None,
            "notice": "Evidence requirements could not be loaded; completeness was not checked.",
            "required": [],
            "submitted": [],
            "missing": [],
            "items": [],
        }

    normalized_type = " ".join(insurance_type.casefold().split())
    selected = None
    for definition in config.get("insurance_types", {}).values():
        aliases = {str(alias).casefold() for alias in definition.get("aliases", [])}
        if normalized_type in aliases:
            selected = definition
            break

    if selected is None:
        return {
            "configured": False,
            "checklist_kind": None,
            "notice": f"No evidence checklist is configured for {insurance_type!r}.",
            "required": [],
            "submitted": [],
            "missing": [],
            "items": [],
        }

    sources: dict[str, list[dict[str, Any]]] = {}
    for item in evidence:
        sources.setdefault(str(item["filename"]), []).append(
            {"filename": str(item["filename"]), "page_number": None}
        )
    for document in documents:
        sources.setdefault(str(document.filename), []).append(
            {
                "filename": str(document.filename),
                "page_number": int(document.page_number),
                "text": str(document.text).casefold(),
            }
        )

    results = []
    required = []
    submitted = []
    missing = []
    for requirement in selected.get("items", []):
        label = str(requirement["label"])
        required.append(label)
        match_rule = requirement.get("match", {})
        matched_sources = []
        for filename, references in sources.items():
            extension = Path(filename).suffix.casefold()
            if match_rule.get("kind") == "image" and extension in _IMAGE_EXTENSIONS:
                matched_sources.append({"filename": filename, "page_number": None})
                continue
            keywords = [str(word).casefold() for word in match_rule.get("keywords", [])]
            if any(
                keyword in filename.casefold()
                or any(keyword in reference.get("text", "") for reference in references)
                for keyword in keywords
            ):
                matched_sources.extend(
                    {"filename": filename, "page_number": reference["page_number"]}
                    for reference in references
                    if reference.get("page_number") is not None
                    and any(keyword in reference.get("text", "") for keyword in keywords)
                )
                if not any(source["filename"] == filename for source in matched_sources):
                    matched_sources.append({"filename": filename, "page_number": None})

        unique_sources = []
        seen = set()
        for source in matched_sources:
            key = (source["filename"], source["page_number"])
            if key not in seen:
                seen.add(key)
                unique_sources.append(source)
        is_present = bool(unique_sources)
        if is_present:
            submitted.append(label)
        else:
            missing.append(label)
        results.append({"label": label, "present": is_present, "sources": unique_sources})

    return {
        "configured": True,
        "checklist_kind": selected.get("checklist_kind", "custom"),
        "checklist_name": selected.get("label", insurance_type),
        "notice": config.get("_notice", ""),
        "required": required,
        "submitted": submitted,
        "missing": missing,
        "items": results,
    }
