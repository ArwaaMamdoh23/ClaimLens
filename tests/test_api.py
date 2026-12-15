"""FastAPI route tests; external services and ML inference are mocked."""
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

import claim_workflow
import main
import routes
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

    def test_investigate_route_connects_upload_workflow_and_saves_report(self):
        saved_files = [{
            "filename": "claim.pdf",
            "extension": ".pdf",
            "content": b"%PDF-test",
            "content_type": "application/pdf",
            "storage_path": "test/claim.pdf",
        }]
        graph_result = {
            "claim_reference": "CL-TEST-001",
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
            "report_text": "Sample report for human review.",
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
                data={"insurance_type": "Motor", "claim_reference": "CL-TEST-001"},
                files=[("files", ("claim.pdf", b"%PDF-test", "application/pdf"))],
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["claim_id"], "claim-id")
        self.assertTrue(response.json()["human_review_required"])
        create_mock.assert_awaited_once()
        save_mock.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
