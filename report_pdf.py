"""Create professional, evidence-grounded ClaimLens investigation PDFs."""

import html
import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Any
from uuid import uuid4

import pymupdf


NAVY = (0.12, 0.18, 0.27)
SLATE = (0.25, 0.29, 0.34)
MUTED = (0.43, 0.47, 0.51)
RULE = (0.78, 0.80, 0.83)
HEADER_FILL = (0.94, 0.95, 0.96)
logger = logging.getLogger(__name__)


def _arabic_font_file() -> Path | None:
    configured = os.getenv("CLAIMLENS_ARABIC_FONT")
    candidates = [
        Path(configured) if configured else None,
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\arabtype.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    return next((candidate for candidate in candidates if candidate and candidate.is_file()), None)


def _contains_arabic(text: str) -> bool:
    return any("ARABIC" in unicodedata.name(character, "") for character in text)


def _normalize_arabic_tounicode(document: pymupdf.Document) -> None:
    """Map shaped Arabic glyphs back to standard Unicode in PDF text extraction.

    MuPDF shapes Arabic for display and may write presentation-form characters
    into a font's ToUnicode map. Some PDF readers cannot decode those forms and
    show replacement characters. Rewriting only those mappings keeps the
    rendered glyphs unchanged while making copied text portable.
    """

    def normalized_text(value: str) -> str:
        if any(0xFB50 <= ord(character) <= 0xFDFF or 0xFE70 <= ord(character) <= 0xFEFF for character in value):
            return unicodedata.normalize("NFKC", value)
        return value

    def patch_cmap(cmap: str) -> str:
        expanded_ranges: list[str] = []

        def patch_chars(match: re.Match[str]) -> str:
            lines = []
            for line in match.group(1).splitlines():
                entry = re.fullmatch(r"\s*<([0-9a-f]+)>\s*<([0-9a-f]+)>\s*", line, re.IGNORECASE)
                if not entry:
                    if line.strip():
                        lines.append(line.strip())
                    continue
                source, target = entry.groups()
                try:
                    text = bytes.fromhex(target).decode("utf-16-be")
                    target = normalized_text(text).encode("utf-16-be").hex().upper()
                except (UnicodeDecodeError, ValueError):
                    pass
                lines.append(f"<{source}> <{target}>")
            return f"{len(lines)} beginbfchar\n" + "\n".join(lines) + "\nendbfchar"

        def patch_ranges(match: re.Match[str]) -> str:
            lines = []
            for line in match.group(1).splitlines():
                entry = re.fullmatch(
                    r"\s*<([0-9a-f]+)>\s*<([0-9a-f]+)>\s*<([0-9a-f]+)>\s*",
                    line,
                    re.IGNORECASE,
                )
                if entry:
                    source_start, source_end, target_start = entry.groups()
                    first, last, target = int(source_start, 16), int(source_end, 16), int(target_start, 16)
                    if 0xFB50 <= target <= 0xFDFF or 0xFE70 <= target <= 0xFEFF:
                        for offset, source in enumerate(range(first, last + 1)):
                            codepoint = target + offset
                            text = normalized_text(chr(codepoint)) if codepoint <= 0x10FFFF else chr(codepoint)
                            expanded_ranges.append(
                                f"<{source:0{len(source_start)}X}> <{text.encode('utf-16-be').hex().upper()}>"
                            )
                        continue
                if line.strip():
                    lines.append(line.strip())
            return f"{len(lines)} beginbfrange\n" + "\n".join(lines) + "\nendbfrange"

        cmap = re.sub(r"\d+\s+beginbfchar(.*?)endbfchar", patch_chars, cmap, flags=re.DOTALL)
        cmap = re.sub(r"\d+\s+beginbfrange(.*?)endbfrange", patch_ranges, cmap, flags=re.DOTALL)
        if expanded_ranges:
            blocks = [
                f"{len(expanded_ranges[index:index + 100])} beginbfchar\n"
                + "\n".join(expanded_ranges[index:index + 100])
                + "\nendbfchar\n"
                for index in range(0, len(expanded_ranges), 100)
            ]
            cmap = cmap.replace("endcmap", "".join(blocks) + "endcmap")
        return cmap

    for xref in range(1, document.xref_length()):
        try:
            kind, reference = document.xref_get_key(xref, "ToUnicode")
            if kind != "xref":
                continue
            stream_xref = int(reference.split()[0])
            original = document.xref_stream(stream_xref)
            if not original:
                continue
            cmap = original.decode("latin1")
            updated = patch_cmap(cmap)
            if updated != cmap:
                document.update_stream(stream_xref, updated.encode("latin1"))
        except Exception:
            logger.exception("Could not normalize Arabic text mapping for PDF font %s", xref)


class ReportCanvas:
    """Small layout helper with repeated page header and footer."""

    def __init__(self, report_reference: str, document_title: str):
        self.document = pymupdf.open()
        self.report_reference = report_reference
        self.document_title = document_title
        self.page = None
        self.y = 0
        self.arabic_font = _arabic_font_file()
        self.arabic_archive = (
            pymupdf.Archive(str(self.arabic_font.parent)) if self.arabic_font else None
        )
        self.arabic_metrics = (
            pymupdf.Font(fontfile=str(self.arabic_font)) if self.arabic_font else None
        )
        if not self.arabic_font:
            logger.warning("No Arabic font found; Arabic report text may not render correctly.")
        self.new_page()

    @staticmethod
    def _measure(value: str, size: float, font: str = "helv") -> float:
        if _contains_arabic(value):
            return len(value) * size * 0.62
        return pymupdf.get_text_length(value, fontname=font, fontsize=size)

    @staticmethod
    def _hex_color(color: tuple[float, float, float]) -> str:
        return "#" + "".join(f"{round(channel * 255):02x}" for channel in color)

    def _draw_line(
        self,
        value: str,
        *,
        x: float,
        y: float,
        width: float,
        height: float,
        size: float,
        color: tuple[float, float, float],
        bold: bool = False,
    ) -> None:
        if _contains_arabic(value) and self.arabic_font and self.arabic_archive:
            font_name = html.escape(self.arabic_font.name, quote=True)
            css = (
                f"@font-face {{ font-family: ClaimLensArabic; src: url('{font_name}'); }}"
                f"div {{ font-family: ClaimLensArabic; font-size: {size}pt; "
                f"font-weight: {'bold' if bold else 'normal'}; color: {self._hex_color(color)}; "
                "direction: rtl; text-align: left; line-height: 1.2; margin: 0; padding: 0; }"
            )
            markup = f'<div dir="rtl">{html.escape(value)}</div>'
            try:
                rendered_width = self.arabic_metrics.text_length(value, fontsize=size)
            except Exception:
                rendered_width = len(value) * size * 0.62
            rendered_width = min(width, max(size, rendered_width))
            right_aligned_x = x + width - rendered_width
            spare, _ = self.page.insert_htmlbox(
                pymupdf.Rect(right_aligned_x, y, x + width, y + height),
                markup,
                css=css,
                archive=self.arabic_archive,
                scale_low=0.75,
            )
            if spare >= 0:
                return
            logger.warning("Arabic report text did not fit its PDF layout box.")
        font = "hebo" if bold else "helv"
        self.page.insert_text((x, y + size), value, fontname=font, fontsize=size, color=color)

    def new_page(self):
        self.page = self.document.new_page(width=595, height=842)
        self.page.insert_text((42, 34), "CLAIMLENS", fontname="hebo", fontsize=9, color=NAVY)
        title_width = pymupdf.get_text_length(self.document_title, fontname="helv", fontsize=8)
        self.page.insert_text((553 - title_width, 34), self.document_title, fontname="helv", fontsize=8, color=MUTED)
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
            if self._measure(candidate, size, font) <= available_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        if not lines:
            lines = [""]
        line_height = size * 1.35
        required = len(lines) * line_height + gap
        self.ensure(required)
        for line in lines:
            self._draw_line(
                line,
                x=x,
                y=self.y,
                width=width,
                height=line_height + 2,
                size=size,
                color=color,
                bold=bold,
            )
            self.y += line_height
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
                cell_size = 8 if _contains_arabic(value) else 7
                words = value.split()
                lines = []
                current = ""
                for word in words:
                    max_width = width - 10
                    if self._measure(word, cell_size) > max_width:
                        if current:
                            lines.append(current)
                            current = ""
                        chunk = ""
                        for character in word:
                            candidate = chunk + character
                            if chunk and self._measure(candidate, cell_size) > max_width:
                                lines.append(chunk)
                                chunk = character
                            else:
                                chunk = candidate
                        current = chunk
                        continue
                    candidate = f"{current} {word}".strip()
                    if self._measure(candidate, cell_size) < max_width:
                        current = candidate
                    else:
                        if current:
                            lines.append(current)
                        current = word
                if current:
                    lines.append(current)
                cell_lines = lines or ["Not provided"]
                wrapped.append((cell_lines, cell_size))
                max_lines = max(max_lines, len(cell_lines))
            height = max(row_height, 12 * max_lines + 11)
            previous_page_count = self.document.page_count
            self.ensure(height)
            if self.document.page_count != previous_page_count:
                draw_header()
            self.page.draw_rect(
                pymupdf.Rect(x0, self.y, x0 + sum(widths), self.y + height),
                color=(1, 1, 1), fill=(1, 1, 1),
            )
            x = x0
            for (lines, cell_size), width in zip(wrapped, widths):
                for line_index, line in enumerate(lines):
                    self._draw_line(
                        line,
                        x=x + 5,
                        y=self.y + 2 + line_index * 11,
                        width=width - 10,
                        height=cell_size + 4,
                        size=cell_size,
                        color=SLATE,
                    )
                x += width
            self.page.draw_line((x0, self.y + height), (x0 + sum(widths), self.y + height), color=RULE, width=0.4)
            self.y += height
        self.y += 8

    def finish(self) -> bytes:
        _normalize_arabic_tounicode(self.document)
        output = self.document.tobytes(garbage=4, deflate=True)
        self.document.close()
        return output

def _report_executive_summary(report_text: str | None) -> tuple[str, str]:
    """Get the generated summary and identify whether Groq or fallback wrote it."""
    if not report_text:
        return "", ""
    lines = report_text.splitlines()
    headers = {"llm-generated summary", "system fallback summary", "executive summary"}
    try:
        header_index = next(i for i, line in enumerate(lines) if line.strip().casefold() in headers)
    except StopIteration:
        return "", ""
    label = lines[header_index].strip()
    summary_lines = []
    stop_headers = {"findings", "missing information or evidence", "investigator review", "relevant sources"}
    for line in lines[header_index + 1:]:
        if line.strip().casefold() in stop_headers:
            break
        if line.strip():
            summary_lines.append(line.strip())
    return label, " ".join(summary_lines).strip()


def _date_label(value: Any) -> str:
    if not value:
        return "Not provided"
    return str(value)[:10]


def _findings_from_analysis(analysis: dict[str, Any]) -> tuple[list[dict], dict, dict]:
    extracted = analysis.get("extracted_findings") or []
    validation = analysis.get("validation_findings") or {}
    damage = analysis.get("damage_findings") or {}
    return extracted, validation, damage


def build_investigation_pdf(
    claim: dict[str, Any],
    evidence: list[dict[str, Any]],
    analysis: dict[str, Any] | None,
) -> tuple[bytes, str]:
    """Build the ClaimLens findings report before investigator review."""
    report_reference = f"CL-REPORT-{str(claim.get('id') or uuid4().hex).replace('-', '')[:8].upper()}"
    canvas = ReportCanvas(report_reference, "INVESTIGATION FINDINGS REPORT")
    extracted, validation, damage = _findings_from_analysis(analysis or {})
    status = str(claim.get("status") or "unknown").replace("_", " ").title()
    insurance_type = str(claim.get("insurance_type") or "Not provided")
    incident = str(claim.get("incident_description") or "").strip()

    canvas.heading("1. Claim Information")
    canvas.table(
        ["Claim reference", "Insurance type", "Submission date", "Investigation status"],
        [[str(claim.get("id") or "Not provided"), insurance_type,
          _date_label(claim.get("created_at")), status]],
        [175, 95, 100, 141],
    )

    canvas.heading("2. Claim Summary")
    if incident:
        canvas.text("Incident description from submitter", size=8, color=MUTED, bold=True, gap=2)
        canvas.text(incident)
    else:
        canvas.text("Incident description: Not provided.")
    summary_label, ai_summary = _report_executive_summary((analysis or {}).get("report_text"))
    if ai_summary:
        canvas.text(summary_label, size=8, color=MUTED, bold=True, gap=2)
        canvas.text(ai_summary)
    detections = damage.get("detections") or []

    canvas.heading("3. Evidence Analysis")
    canvas.text("Submitted files", size=8, color=MUTED, bold=True, gap=2)
    evidence_rows = []
    fields_by_file: dict[str, set[int]] = {}
    for item in extracted:
        if item.get("filename") and item.get("page_number"):
            fields_by_file.setdefault(item["filename"], set()).add(int(item["page_number"]))
    for item in evidence:
        filename = item.get("original_filename") or "Unnamed file"
        content_type = str(item.get("content_type") or "Not provided")
        file_type = {
            "application/pdf": "PDF",
            "image/jpeg": "JPEG",
            "image/png": "PNG",
        }.get(content_type, content_type)
        pages = sorted(fields_by_file.get(filename, set()))
        page_label = ", ".join(map(str, pages)) if pages else "Not available"
        evidence_rows.append([
            filename,
            file_type,
            page_label,
        ])
    if evidence_rows:
        canvas.table(["Filename", "File type", "Pages referenced"], evidence_rows, [260, 105, 146])
    else:
        canvas.text("No submitted files were found in the saved claim record.")

    canvas.text("Extracted information", size=8, color=MUTED, bold=True, gap=2)
    field_rows = []
    unlabeled_dates = []
    labeled_date_keys = {
        (
            item.get("filename"),
            item.get("page_number"),
            re.sub(r"\s+", "", str(item.get("raw_date") or "")).casefold(),
        )
        for item in extracted
        if item.get("date_type") != "unspecified_date" and item.get("raw_date")
    }
    for item in extracted:
        if item.get("date_type") == "unspecified_date":
            date_value = item.get("normalized_date") or item.get("raw_date") or "Could not be verified"
            source = item.get("filename") or "Source not provided"
            if item.get("page_number"):
                source += f", page {item['page_number']}"
            unlabeled_dates.append([str(date_value), source])
            continue
        field_name = str(item.get("field_type") or item.get("date_type") or "Extracted field").replace("_", " ").title()
        value = item.get("normalized_value") or item.get("normalized_date") or item.get("raw_date") or item.get("raw_value")
        if item.get("field_type") and (
            item.get("filename"),
            item.get("page_number"),
            re.sub(r"\s+", "", str(value or "")).casefold(),
        ) in labeled_date_keys:
            continue
        source = item.get("filename") or "Not provided"
        if item.get("page_number"):
            source += f", page {item['page_number']}"
        field_rows.append([field_name, str(value or "Could not be verified"), source])
    if field_rows:
        canvas.table(["Field", "Extracted information", "Source"], field_rows, [115, 205, 191])
    else:
        canvas.text("No labeled claim fields were extracted from the submitted files.")
    if unlabeled_dates:
        canvas.ensure(90)
        canvas.text("Dates found without a clear label", size=8, color=MUTED, bold=True, gap=2)
        canvas.table(["Date as shown", "Source"], unlabeled_dates, [150, 361])

    if detections:
        canvas.text("Detected damage", size=8, color=MUTED, bold=True, gap=2)
        damage_rows = []
        for item in detections:
            confidence = item.get("confidence")
            confidence_label = f"{float(confidence):.0%}" if isinstance(confidence, (int, float)) else "Not available"
            damage_rows.append([
                item.get("damage_type") or "Possible damage",
                item.get("source_file") or "Not provided",
                confidence_label,
            ])
        canvas.table(["Possible damage", "Source image", "Confidence"], damage_rows, [190, 235, 86])

    date_conflicts = validation.get("date_conflicts", [])
    field_conflicts = validation.get("field_conflicts", [])
    if date_conflicts or field_conflicts:
        canvas.text("Document inconsistencies", size=8, color=MUTED, bold=True, gap=2)
        for item in date_conflicts:
            date_type = str(item.get("date_type") or "Date").replace("_", " ").title()
            canvas.bullet(f"{date_type} differs: {', '.join(map(str, item.get('dates', [])))}. Sources: {', '.join(item.get('sources', [])) or 'Could not be verified'}.")
        for item in field_conflicts:
            field_type = str(item.get("field_type") or "Field").replace("_", " ").title()
            canvas.bullet(f"{field_type} differs: {', '.join(map(str, item.get('values', [])))}. Sources: {', '.join(item.get('sources', [])) or 'Could not be verified'}.")
    else:
        canvas.text("No document inconsistencies were identified by the current comparison checks.")

    canvas.heading("4. Missing Information")
    missing_evidence = validation.get("missing_evidence", [])
    missing_info = validation.get("missing_information", [])
    if missing_evidence:
        canvas.text("Checklist items not matched", size=8, color=MUTED, bold=True, gap=2)
        for item in missing_evidence:
            canvas.bullet(str(item))
        canvas.text("Confirm whether these items are required for this claim; they were not matched in the submitted files.", size=8, color=MUTED)
    elif validation.get("requirements_check", {}).get("configured"):
        canvas.text("No missing documents were identified by the configured checklist.")
    else:
        canvas.text("Document completeness was not assessed because no checklist is configured for this insurance type.")
    if missing_info:
        canvas.text("Information requiring verification", size=8, color=MUTED, bold=True, gap=2)
        for item in missing_info:
            canvas.bullet(str(item))
    if missing_evidence or missing_info:
        canvas.text("Recommended next step: verify these items and request supporting information where needed.")

    canvas.text(
        "This report contains ClaimLens findings for investigator review. The investigator's assessment and any final decision are recorded separately.",
        size=8,
        color=MUTED,
    )
    return canvas.finish(), report_reference


def review_action_value(action: dict[str, Any], key: str) -> Any:
    """Read review fields from existing JSONB or a compatible newer database column."""
    if action.get(key) is not None:
        return action[key]
    amended = action.get("amended_value")
    return amended.get(key) if isinstance(amended, dict) else None


def build_investigator_review_pdf(
    claim: dict[str, Any],
    review_actions: list[dict[str, Any]],
) -> tuple[bytes, str]:
    """Build a separate record from investigator actions saved after report review."""
    claim_key = str(claim.get("id") or uuid4().hex).replace("-", "")[:8].upper()
    review_reference = f"CL-REVIEW-{claim_key}"
    findings_reference = f"CL-REPORT-{claim_key}"
    canvas = ReportCanvas(review_reference, "INVESTIGATOR REVIEW RECORD")
    canvas.heading("Review Record")
    canvas.table(
        ["Claim reference", "Insurance type", "Related findings report"],
        [[
            str(claim.get("id") or "Not provided"),
            claim.get("insurance_type") or "Not provided",
            findings_reference,
        ]],
        [180, 135, 196],
    )

    investigator_opinion = next(
        (
            str(review_action_value(action, "investigator_opinion")).strip()
            for action in review_actions
            if review_action_value(action, "investigator_opinion")
            and str(review_action_value(action, "investigator_opinion")).strip()
        ),
        None,
    )
    final_decision = next(
        (
            str(review_action_value(action, "final_decision")).strip().lower()
            for action in review_actions
            if review_action_value(action, "final_decision") in {"approved", "rejected"}
        ),
        None,
    )
    canvas.heading("Investigator Opinion")
    canvas.text(investigator_opinion or "No investigator opinion has been recorded.")

    canvas.heading("Review Actions")
    action_rows = []
    for action in review_actions:
        amended = action.get("amended_value") or {}
        if not isinstance(amended, dict):
            amended = {}
        finding_or_request = action.get("finding_reference") or "Not provided"
        if action.get("action") == "requested_more_evidence":
            finding_or_request = "; ".join(amended.get("requested_evidence", [])) or "Evidence request recorded"
        action_rows.append([
            str(action.get("action") or "Review").replace("_", " ").title(),
            finding_or_request,
            action.get("note") or "Not provided",
            _date_label(action.get("created_at")),
        ])
    if action_rows:
        canvas.table(
            ["Action", "Finding or request", "Comment", "Date"],
            action_rows,
            [105, 165, 155, 86],
        )
    else:
        canvas.text("No investigator review actions have been recorded.")

    decision_label = final_decision.title() if final_decision else "Not recorded"
    canvas.heading("Final Insurance Decision")
    canvas.text(decision_label)
    canvas.text("The investigator records this decision; ClaimLens does not decide claim outcomes.", size=8, color=MUTED)
    return canvas.finish(), review_reference
