"""Create professional, evidence-grounded ClaimLens investigation PDFs."""

from datetime import datetime, timezone
from io import BytesIO
from typing import Any
from uuid import uuid4

import pymupdf


NAVY = (0.12, 0.18, 0.27)
SLATE = (0.25, 0.29, 0.34)
MUTED = (0.43, 0.47, 0.51)
RULE = (0.78, 0.80, 0.83)
HEADER_FILL = (0.94, 0.95, 0.96)


class ReportCanvas:
    """Small layout helper with repeated page header and footer."""

    def __init__(self, report_reference: str):
        self.document = pymupdf.open()
        self.report_reference = report_reference
        self.page = None
        self.y = 0
        self.new_page()

    def new_page(self):
        self.page = self.document.new_page(width=595, height=842)
        self.page.insert_text((42, 34), "CLAIMLENS", fontname="hebo", fontsize=9, color=NAVY)
        self.page.insert_text((420, 34), "INVESTIGATION REPORT", fontname="helv", fontsize=8, color=MUTED)
        self.page.draw_line((42, 45), (553, 45), color=RULE, width=0.6)
        self.page.draw_line((42, 802), (553, 802), color=RULE, width=0.6)
        self.page.insert_text((42, 820), f"{self.report_reference}  |  Confidential", fontname="helv", fontsize=7, color=MUTED)
        self.page.insert_text((511, 820), f"Page {self.document.page_count}", fontname="helv", fontsize=7, color=MUTED)
        self.y = 66

    def ensure(self, height: float):
        if self.y + height > 785:
            self.new_page()

    def text(self, value: str, *, size=9, color=SLATE, bold=False, x=42, width=510, gap=4):
        font = "hebo" if bold else "helv"
        available_width = width
        words = str(value).split()
        lines = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if pymupdf.get_text_length(candidate, fontname=font, fontsize=size) <= available_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        if not lines:
            lines = [""]
        required = len(lines) * size * 1.35 + gap
        self.ensure(required)
        for line in lines:
            self.page.insert_text(
                (x, self.y + size),
                line,
                fontname=font,
                fontsize=size,
                color=color,
            )
            self.y += size * 1.35
        self.y += gap

    def heading(self, title: str):
        self.ensure(30)
        self.y += 7
        self.text(title.upper(), size=9.5, color=NAVY, bold=True, x=42, width=511, gap=2)
        self.page.draw_line((42, self.y), (553, self.y), color=RULE, width=0.45)
        self.y += 8

    def bullet(self, value: str):
        self.text(f"- {value}", size=8.5, x=50, width=500, gap=3)

    def table(self, headers: list[str], rows: list[list[str]], widths: list[float]):
        self.ensure(25)
        x0 = 42
        row_height = 21

        def draw_header():
            self.page.draw_rect(
                pymupdf.Rect(x0, self.y, x0 + sum(widths), self.y + row_height),
                color=HEADER_FILL,
                fill=HEADER_FILL,
            )
            x = x0
            for header, width in zip(headers, widths):
                self.page.insert_text((x + 5, self.y + 14), header[:42], fontname="hebo", fontsize=7, color=NAVY)
                x += width
            self.y += row_height

        draw_header()
        for row in rows:
            cells = [str(value or "Not provided") for value in row]
            wrapped = []
            max_lines = 1
            for value, width in zip(cells, widths):
                words = value.split()
                lines = []
                current = ""
                for word in words:
                    candidate = f"{current} {word}".strip()
                    if pymupdf.get_text_length(candidate, fontname="helv", fontsize=7) < width - 10:
                        current = candidate
                    else:
                        if current:
                            lines.append(current)
                        current = word
                if current:
                    lines.append(current)
                wrapped.append(lines or ["Not provided"])
                max_lines = max(max_lines, len(lines))
            height = max(row_height, 11 * max_lines + 10)
            previous_page_count = self.document.page_count
            self.ensure(height)
            if self.document.page_count != previous_page_count:
                draw_header()
            self.page.draw_rect(
                pymupdf.Rect(x0, self.y, x0 + sum(widths), self.y + height),
                color=(1, 1, 1), fill=(1, 1, 1),
            )
            x = x0
            for lines, width in zip(wrapped, widths):
                for line_index, line in enumerate(lines):
                    self.page.insert_text(
                        (x + 5, self.y + 12 + line_index * 10),
                        line,
                        fontname="helv",
                        fontsize=7,
                        color=SLATE,
                    )
                x += width
            self.page.draw_line((x0, self.y + height), (x0 + sum(widths), self.y + height), color=RULE, width=0.4)
            self.y += height
        self.y += 8

    def finish(self) -> bytes:
        output = self.document.tobytes(garbage=4, deflate=True)
        self.document.close()
        return output


def _date_label(value: Any) -> str:
    if not value:
        return "Not provided"
    return str(value)[:19].replace("T", " ")


def _findings_from_analysis(analysis: dict[str, Any]) -> tuple[list[dict], dict, dict]:
    extracted = analysis.get("extracted_findings") or []
    validation = analysis.get("validation_findings") or {}
    damage = analysis.get("damage_findings") or {}
    return extracted, validation, damage


def build_investigation_pdf(
    claim: dict[str, Any],
    evidence: list[dict[str, Any]],
    analysis: dict[str, Any] | None,
    review_actions: list[dict[str, Any]],
) -> tuple[bytes, str]:
    """Build a PDF from the latest saved analysis and investigator actions."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report_reference = f"CL-REPORT-{str(claim.get('id') or uuid4().hex).replace('-', '')[:8].upper()}"
    canvas = ReportCanvas(report_reference)
    extracted, validation, damage = _findings_from_analysis(analysis or {})
    status = str(claim.get("status") or "unknown").replace("_", " ").title()
    insurance_type = str(claim.get("insurance_type") or "Not provided")
    incident = str(claim.get("incident_description") or "").strip()

    canvas.heading("1. Claim Information")
    canvas.table(
        ["Claim reference", "Insurance type", "Submitted", "Generated", "Status"],
        [[str(claim.get("id") or "Not provided"), insurance_type,
          _date_label(claim.get("created_at")), generated_at, status]],
        [125, 85, 95, 95, 111],
    )

    canvas.heading("2. Executive Summary")
    if incident:
        canvas.text(f"Submitter description (unverified): {incident}")
    else:
        canvas.text("Incident description: Not provided.")
    canvas.text(
        f"{len(evidence)} evidence file(s) were submitted. "
        f"Investigation status: {status}. The findings below support investigator review."
    )
    conflict_count = len(validation.get("date_conflicts", [])) + len(validation.get("field_conflicts", []))
    if conflict_count:
        canvas.text(f"{conflict_count} possible document inconsistency/inconsistencies require review.", color=NAVY, bold=True)
    if validation.get("missing_evidence"):
        canvas.text(
            "Possible missing evidence: " + ", ".join(validation["missing_evidence"]),
            color=(0.58, 0.28, 0.08),
            bold=True,
        )
    elif validation.get("requirements_check", {}).get("configured"):
        canvas.text("No missing items were identified by the configured checklist.")
    else:
        canvas.text("Evidence completeness could not be checked because no checklist is configured.")

    canvas.heading("3. Submitted Evidence")
    evidence_rows = []
    processing_errors = set(validation.get("processing_errors", []))
    fields_by_file: dict[str, set[int]] = {}
    for item in extracted:
        if item.get("filename") and item.get("page_number"):
            fields_by_file.setdefault(item["filename"], set()).add(int(item["page_number"]))
    for item in evidence:
        filename = item.get("original_filename") or "Unnamed file"
        category = "Image" if str(item.get("content_type", "")).startswith("image/") else "Document"
        processing = "Review findings below"
        if any(filename in message for message in processing_errors):
            processing = "Processing issue recorded"
        pages = sorted(fields_by_file.get(filename, set()))
        page_label = ", ".join(map(str, pages)) if pages else "Not available"
        evidence_rows.append([
            filename,
            item.get("content_type", "Not provided"),
            category,
            processing,
            page_label,
        ])
    canvas.table(["Filename", "File type", "Category", "Processing", "Pages"], evidence_rows, [145, 85, 65, 115, 101])

    canvas.heading("4. Extracted Claim Information")
    field_rows = []
    for item in extracted:
        field_name = str(item.get("field_type") or item.get("date_type") or "Extracted field").replace("_", " ").title()
        value = item.get("normalized_value") or item.get("normalized_date") or item.get("raw_date") or item.get("raw_value")
        source = item.get("filename") or "Not provided"
        if item.get("page_number"):
            source += f", page {item['page_number']}"
        confidence = item.get("confidence")
        confidence_label = f"{float(confidence):.0%}" if isinstance(confidence, (float, int)) else "Not available"
        field_rows.append([field_name, str(value or "Could not be verified"), source, confidence_label])
    if field_rows:
        canvas.table(["Field", "Extracted value", "Source", "Confidence"], field_rows, [105, 145, 190, 71])
    else:
        canvas.text("No structured claim information could be verified from the available extraction results.")

    detections = damage.get("detections") or []
    if detections:
        canvas.heading("5. Computer Vision Findings")
        canvas.text("Model output is a possible visual finding. Confidence is not proof of correctness.")
        for item in detections:
            canvas.bullet(
                f"Possible {item.get('damage_type', 'damage')}; "
                f"confidence {float(item.get('confidence', 0)):.1%}; "
                f"source image {item.get('source_file') or 'Not provided'}."
            )
        canvas.text("Bounding box coordinates are retained in the analysis record. Annotated images are not available in saved evidence metadata.")

    canvas.heading("6. Document Comparison and Inconsistencies")
    date_conflicts = validation.get("date_conflicts", [])
    field_conflicts = validation.get("field_conflicts", [])
    if not date_conflicts and not field_conflicts:
        canvas.text("No cross-document conflicts were detected by the current comparison checks.")
    for item in date_conflicts:
        canvas.bullet(
            f"{item.get('date_type', 'Date')} values differ: {', '.join(map(str, item.get('dates', [])))}. "
            f"Sources: {', '.join(item.get('sources', [])) or 'Could not be verified'}."
        )
    for item in field_conflicts:
        canvas.bullet(
            f"{item.get('field_type', 'Field')} values differ: {', '.join(map(str, item.get('values', [])))}. "
            f"Sources: {', '.join(item.get('sources', [])) or 'Could not be verified'}."
        )
    missing_info = validation.get("missing_information", [])
    if missing_info:
        canvas.text("Information that could not be verified:", bold=True)
        for item in missing_info:
            canvas.bullet(str(item))

    canvas.heading("7. Missing Evidence and Recommendations")
    missing_evidence = validation.get("missing_evidence", [])
    if missing_evidence:
        for item in missing_evidence:
            canvas.bullet(f"Possible missing item: {item}. Investigator should verify the checklist match.")
    elif validation.get("requirements_check", {}).get("configured"):
        canvas.text("No missing items were identified by the configured checklist. Verify each possible match.")
    else:
        canvas.text("Not assessed. No evidence checklist is configured for this insurance type.")
    requested = []
    for action in review_actions:
        if action.get("action") == "requested_more_evidence":
            amended = action.get("amended_value") or {}
            requested.extend(amended.get("requested_evidence", []))
    if requested:
        canvas.text("Evidence already requested by the investigator:", bold=True)
        for item in dict.fromkeys(requested):
            canvas.bullet(str(item))
    else:
        canvas.text("Recommendation: review the missing-information list and request supporting documents when needed.")

    canvas.heading("8. Investigator Assessment and Decision")
    if review_actions:
        review_rows = []
        for action in review_actions:
            review_rows.append([
                str(action.get("action", "Not provided")).replace("_", " ").title(),
                action.get("finding_reference") or "Not provided",
                action.get("note") or "Not provided",
                _date_label(action.get("created_at")),
            ])
        canvas.table(["Action", "Finding", "Investigator comment", "Date"], review_rows, [105, 115, 190, 101])
    else:
        canvas.text("No investigator review actions have been recorded.")
    canvas.text(f"Investigation status: {status}.")
    canvas.text("Final insurance decision: Not recorded in ClaimLens.", bold=True)
    canvas.text(
        "This report supports human investigation. It does not approve or reject an insurance claim, "
        "and missing evidence alone is not proof of fraud.",
        size=8,
        color=NAVY,
        bold=True,
    )
    return canvas.finish(), report_reference
