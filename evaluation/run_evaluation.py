"""Run deterministic extraction/comparison metrics on synthetic text bundles."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from routes import (  # noqa: E402
    EvidenceTextDocument,
    compare_evidence_dates,
    compare_structured_fields,
    extract_labeled_dates,
    extract_structured_fields,
)


def score_binary(expected: set[tuple[str, str]], predicted: set[tuple[str, str]]) -> dict[str, float]:
    true_positive = len(expected & predicted)
    false_positive = len(predicted - expected)
    false_negative = len(expected - predicted)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    cases = json.loads((Path(__file__).with_name("synthetic_cases.json")).read_text(encoding="utf-8"))
    expected_conflicts = set()
    predicted_conflicts = set()
    expected_fields = set()
    predicted_fields = set()
    source_references = set()

    for case in cases:
        documents = [EvidenceTextDocument(**item) for item in case["documents"]]
        date_findings = extract_labeled_dates(documents)
        field_findings = extract_structured_fields(documents)
        date_conflicts = compare_evidence_dates(date_findings)
        field_conflicts = compare_structured_fields(field_findings)

        for category, expected in case["expected_conflicts"].items():
            key = (case["case_id"], category)
            if expected:
                expected_conflicts.add(key)
            found = (
                any(item.date_type == category for item in date_conflicts)
                if category == "incident_date"
                else any(item.field_type == category for item in field_conflicts)
            )
            if found:
                predicted_conflicts.add(key)

        for item in case["expected_extracted_fields"]:
            expected_fields.add((
                item["field_type"], item["normalized_value"],
                item["filename"], item["page_number"],
            ))
        for item in date_findings:
            if item.normalized_date:
                predicted_fields.add((
                    item.date_type, item.normalized_date,
                    item.filename, item.page_number,
                ))
                source_references.add((item.filename, item.page_number))
        for item in field_findings:
            predicted_fields.add((
                item.field_type, item.normalized_value,
                item.filename, item.page_number,
            ))
            source_references.add((item.filename, item.page_number))

    field_metrics = score_binary(expected_fields, predicted_fields)
    conflict_metrics = score_binary(expected_conflicts, predicted_conflicts)
    document_refs = {
        (doc["filename"], doc["page_number"])
        for case in cases for doc in case["documents"]
    }
    traced = sum(reference in document_refs for reference in source_references)
    traceability = traced / len(source_references) if source_references else 0.0

    print(f"Synthetic bundles: {len(cases)}")
    print(
        "Field extraction exact-match: "
        f"precision={field_metrics['precision']:.3f}, "
        f"recall={field_metrics['recall']:.3f}, "
        f"F1={field_metrics['f1']:.3f}"
    )
    print(
        "Conflict detection: "
        f"precision={conflict_metrics['precision']:.3f}, "
        f"recall={conflict_metrics['recall']:.3f}, "
        f"F1={conflict_metrics['f1']:.3f}"
    )
    print(f"Source reference validity: {traceability:.3f}")
    print("These synthetic text results do not measure OCR, image analysis, or real insurer policy accuracy.")


if __name__ == "__main__":
    main()
