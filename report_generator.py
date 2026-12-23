

from pydantic import BaseModel, Field


class ReportDateConflict(BaseModel):
    date_type: str = Field(min_length=1, max_length=80)
    dates: list[str] = Field(min_length=2, max_length=20)
    sources: list[str] = Field(default_factory=list, max_length=40)


class ReportFieldConflict(BaseModel):
    field_type: str = Field(min_length=1, max_length=80)
    values: list[str] = Field(min_length=2, max_length=20)
    sources: list[str] = Field(default_factory=list, max_length=40)


class ReportDamageDetection(BaseModel):
    damage_type: str = Field(min_length=1, max_length=80)
    confidence: float = Field(ge=0, le=1)
    source_file: str | None = Field(default=None, max_length=255)


class ReportRequest(BaseModel):
    incident_description: str | None = Field(default=None, max_length=2000)
    insurance_type: str | None = Field(default=None, max_length=80)
    evidence_files: list[str] = Field(default_factory=list, max_length=50)
    date_conflicts: list[ReportDateConflict] = Field(default_factory=list, max_length=50)
    field_conflicts: list[ReportFieldConflict] = Field(default_factory=list, max_length=50)
    missing_evidence: list[str] = Field(default_factory=list, max_length=50)
    requirements_configured: bool = False
    damage_analysis_completed: bool = False
    damage_detections: list[ReportDamageDetection] = Field(default_factory=list, max_length=200)


class InvestigationReport(BaseModel):
    incident_description: str | None
    insurance_type: str | None
    report_text: str
    human_review_required: bool = True


def generate_investigation_report(request: ReportRequest) -> InvestigationReport:
    """Summarize supplied findings without deciding whether a claim is valid."""
    lines = ["ClaimLens Investigation Report"]
    if request.incident_description:
        lines.append(f"Submitter description (unverified): {request.incident_description}")
    if request.insurance_type:
        lines.append(f"Insurance type: {request.insurance_type}")

    lines.extend(["", "Evidence reviewed"])
    if request.evidence_files:
        lines.extend(f"- {filename}" for filename in request.evidence_files)
    else:
        lines.append("- No evidence file names were provided.")

    lines.extend(["", "Findings"])
    if request.date_conflicts:
        for item in request.date_conflicts:
            sources = f" Sources: {', '.join(item.sources)}." if item.sources else ""
            lines.append(f"- Possible {item.date_type} conflict: {', '.join(item.dates)}.{sources}")
    else:
        lines.append("- No date conflicts were provided to the report step.")

    if request.field_conflicts:
        for item in request.field_conflicts:
            sources = f" Sources: {', '.join(item.sources)}." if item.sources else ""
            lines.append(f"- Possible {item.field_type} conflict: {', '.join(item.values)}.{sources}")
    else:
        lines.append("- No other field conflicts were provided to the report step.")

    if request.missing_evidence:
        lines.append(f"- Missing evidence listed: {', '.join(request.missing_evidence)}.")
    elif request.requirements_configured:
        lines.append("- No missing evidence was found by the supplied checklist.")
    else:
        lines.append("- Evidence completeness was not checked because no checklist was configured.")

    if not request.damage_analysis_completed:
        lines.append("- Image damage analysis was not completed.")
    elif request.damage_detections:
        for item in request.damage_detections:
            source = f" in {item.source_file}" if item.source_file else ""
            lines.append(
                f"- Possible {item.damage_type}{source} (model confidence {item.confidence:.1%})."
            )
    else:
        lines.append("- Damage analysis completed; no damage detections were returned.")

    lines.extend([
        "",
        "Reviewer note",
        "These are system findings for review. They do not approve or reject the claim.",
    ])
    return InvestigationReport(
        incident_description=request.incident_description,
        insurance_type=request.insurance_type,
        report_text="\n".join(lines),
    )
