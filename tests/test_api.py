"""FastAPI route tests; external services and ML inference are mocked."""
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

import claim_workflow
import main
import routes
import llm_gateway
from insurance_requirements import evaluate_evidence_requirements
from supabase_manager import get_local_identity


class ClaimLensApiTests(unittest.TestCase):
    def setUp(self):
        self.user_id = f"test-{uuid4().hex}"
        main.app.dependency_overrides[get_local_identity] = lambda: ("", self.user_id)
        self.client = TestClient(main.app)

    def tearDown(self):
        main.app.dependency_overrides.clear()

    def test_check_completeness_returns_missing_labels(self):
        response = self.client.post("/evidence/check-completeness", json={
            "insurance_type": "Motor",
            "required_evidence": ["repair estimate", "damage photos"],
            "submitted_evidence": ["damage photos"],
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["missing_evidence"], ["repair estimate"])
        self.assertFalse(response.json()["is_complete"])

    def test_compare_dates_finds_different_incident_dates(self):
        response = self.client.post("/evidence/compare-dates", json={
            "documents": [
                {"filename": "claim.pdf", "page_number": 1, "text": "Accident date: 2026-12-01"},
                {"filename": "report.pdf", "page_number": 1, "text": "Accident date: 2026-12-03"},
            ],
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["conflicts"][0]["dates"], ["2026-12-01", "2026-12-03"])

    def test_extract_pdf_returns_extracted_text(self):
        with patch.object(routes, "extract_text_from_pdf", return_value=(1, "Sample extracted text")):
            response = self.client.post(
                "/evidence/extract-pdf",
                files={"file": ("sample.pdf", b"%PDF-test", "application/pdf")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["extracted_text"], "Sample extracted text")
        self.assertEqual(response.json()["page_count"], 1)

    def test_extract_image_uses_ocr_result(self):
        with patch.object(routes, "ocr_image", return_value="TEST REPAIR ESTIMATE"):
            response = self.client.post(
                "/evidence/extract-image",
                files={"file": ("sample.png", b"\x89PNG\r\n\x1a\nmock", "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["extracted_text"], "TEST REPAIR ESTIMATE")
        self.assertTrue(response.json()["has_text"])

    def test_upload_sends_file_to_storage_helper(self):
        with patch.object(routes, "verify_user_and_upload", new_callable=AsyncMock) as upload_mock:
            response = self.client.post(
                "/evidence/upload",
                files={"files": ("sample.png", b"\x89PNG\r\n\x1a\nmock", "image/png")},
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["uploaded"][0]["original_filename"], "sample.png")
        upload_mock.assert_awaited_once()

    def test_damage_route_returns_model_detections(self):
        detection = routes.DamageDetection(
            damage_type="dent", confidence=0.9, x1=10, y1=20, x2=100, y2=120
        )
        with patch.object(routes, "_predict_car_damage", return_value=(640, 480, [detection])):
            response = self.client.post(
                "/evidence/analyze-damage",
                files={"file": ("car.jpg", b"\xff\xd8\xffmock", "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["detections"][0]["damage_type"], "dent")
        self.assertEqual(response.json()["image_width"], 640)

    def test_investigate_route_pauses_before_report_for_investigator(self):
        saved_files = [{
            "filename": "claim.pdf",
            "original_filename": "claim.pdf",
            "extension": ".pdf",
            "content": b"%PDF-test",
            "content_type": "application/pdf",
            "storage_path": "test/claim.pdf",
        }]
        graph_result = {
            "incident_description": "The vehicle was damaged in a rear-end collision.",
            "insurance_type": "Motor",
            "evidence_names": ["claim.pdf"],
            "structured_findings": [],
            "date_findings": [],
            "date_conflicts": [],
            "field_conflicts": [],
            "missing_evidence": [],
            "damage_analysis_completed": False,
            "damage_detections": [],
            "extraction_errors": [],
            "analysis_errors": [],
            "report_text": "",
            "__interrupt__": ("waiting_for_investigator",),
        }
        with (
            patch.object(claim_workflow, "create_claim_with_evidence", new_callable=AsyncMock,
                         return_value=("claim-id", saved_files)) as create_mock,
            patch.object(claim_workflow, "run_in_threadpool", new_callable=AsyncMock,
                         return_value=graph_result),
            patch.object(claim_workflow, "save_claim_analysis", new_callable=AsyncMock) as save_mock,
        ):
            response = self.client.post(
                "/evidence/investigate",
                data={"insurance_type": "Motor", "incident_description": "The vehicle was damaged in a rear-end collision."},
                files=[("files", ("claim.pdf", b"%PDF-test", "application/pdf"))],
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["claim_id"], "claim-id")
        self.assertEqual(response.json()["evidence_files"], ["claim.pdf"])
        self.assertTrue(response.json()["human_review_required"])
        self.assertTrue(response.json()["review_gate_required"])
        self.assertEqual(response.json()["claim_status"], "awaiting_human_review")
        create_mock.assert_awaited_once()
        save_mock.assert_awaited_once()
        self.assertEqual(save_mock.await_args.kwargs["status"], "awaiting_review")


    def test_motor_demo_requirements_match_files_and_text(self):
        from routes import EvidenceTextDocument

        result = evaluate_evidence_requirements(
            "motor",
            [
                {"filename": "car.jpg"},
                {"filename": "repair_estimate.pdf"},
            ],
            [
                EvidenceTextDocument(
                    filename="incident.pdf",
                    page_number=2,
                    text="Accident report and incident statement",
                ),
                EvidenceTextDocument(
                    filename="repair_estimate.pdf",
                    page_number=1,
                    text="Repair estimate total: USD 1200.00",
                ),
            ],
        )

        self.assertTrue(result["configured"])
        self.assertEqual(result["checklist_kind"], "demo")
        self.assertIn("Vehicle damage photos", result["submitted"])
        self.assertIn("Incident or accident report", result["submitted"])
        self.assertIn("Driver's licence", result["missing"])

    def test_unknown_insurance_type_has_no_claimed_requirements(self):
        result = evaluate_evidence_requirements("travel", [], [])

        self.assertFalse(result["configured"])
        self.assertEqual(result["required"], [])
        self.assertIn("No evidence checklist", result["notice"])

    def test_llm_sanitization_masks_common_pii_and_keeps_currency(self):
        sanitized = llm_gateway._sanitize_for_llm({
            "note": "Email arwaa@example.com, phone +1 (212) 555-0100, card 4111 1111 1111 1111",
            "amount": "USD 1,234.56",
            "address": "Home address: 12 Example Street",
        })

        self.assertIn("[redacted email]", sanitized["note"])
        self.assertIn("[redacted phone number]", sanitized["note"])
        self.assertIn("[redacted payment card]", sanitized["note"])
        self.assertEqual(sanitized["amount"], "USD 1,234.56")
        self.assertEqual(sanitized["address"], "[redacted address]")


    def test_graph_gate_requires_no_more_evidence_before_report(self):
        self.assertEqual(
            claim_workflow.route_after_human_review(
                {"review_decision": {"action": "no_more_evidence"}}
            ),
            "write_report",
        )
        self.assertEqual(
            claim_workflow.route_after_human_review(
                {"review_decision": {"action": "requested_more_evidence"}}
            ),
            claim_workflow.END,
        )

    def test_langgraph_pause_resume_and_saved_state_recovery(self):
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.types import Command

        with patch.object(
            claim_workflow,
            "write_report_node",
            return_value={"report_text": "Generated after investigator confirmation."},
        ):
            graph = claim_workflow.build_claim_graph(MemorySaver())
            config = {"configurable": {"thread_id": "test-human-gate"}}
            initial_state = {
                "insurance_type": "motor",
                "evidence": [],
                "evidence_names": [],
                "workflow_thread_id": "test-human-gate",
            }
            pending = graph.invoke(initial_state, config)
            self.assertTrue(pending.get("__interrupt__"))

            resumed = graph.invoke(
                Command(resume={"action": "no_more_evidence"}),
                config,
            )
            self.assertEqual(
                resumed["report_text"],
                "Generated after investigator confirmation.",
            )

            recovered_state = claim_workflow._persisted_workflow_state(pending)
            recovered_state["review_decision"] = {"action": "no_more_evidence"}
            recovered_state["resume_report_after_review"] = True
            recovered_graph = claim_workflow.build_claim_graph(MemorySaver())
            recovered = recovered_graph.invoke(
                recovered_state,
                {"configurable": {"thread_id": "test-recovered-report"}},
            )
            self.assertEqual(
                recovered["report_text"],
                "Generated after investigator confirmation.",
            )

    def test_llm_report_rejects_unsupported_facts(self):
        parsed = llm_gateway.LLMReportOutput(
            summary="System findings are prepared for investigator review.",
            findings=["The driver caused the collision."],
            missing_information=[],
        )
        with self.assertRaises(ValueError):
            llm_gateway.validate_llm_report_output(parsed, {})


if __name__ == "__main__":
    unittest.main()
