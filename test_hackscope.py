from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pptx import Presentation

from app import app as web_app
from input_handling import extract_pptx, parse_github_url, score_project
from llm_suggestions import get_suggestions


class HackScopeInputTests(unittest.TestCase):
    def test_github_url_parser(self):
        owner, repo = parse_github_url("https://github.com/pallets/flask")
        self.assertEqual(owner, "pallets")
        self.assertEqual(repo, "flask")

    def test_github_url_parser_rejects_non_repository_url(self):
        with self.assertRaises(ValueError):
            parse_github_url("https://github.com/pallets")

    def test_pptx_extraction_returns_model_features(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deck.pptx"
            presentation = Presentation()
            slide = presentation.slides.add_slide(presentation.slide_layouts[1])
            slide.shapes.title.text = "HackScope"
            slide.placeholders[1].text = "An accessibility project."
            presentation.save(path)

            features = extract_pptx(str(path))

        self.assertIn("text", features)
        self.assertIn("HackScope", features["text"])
        self.assertEqual(features["tag_count"], 0)
        self.assertEqual(features["has_demo_video"], 0)
        self.assertGreater(features["readme_length"] if features["readme_length"] else features["description_length"], 0)

    def test_saved_model_accepts_feature_row(self):
        features = {
            "text": "AI app for accessibility",
            "description_length": 24,
            "readme_length": 100,
            "tag_count": 3,
            "has_demo_video": 1,
        }
        score = score_project(features)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


class HackScopeWebTests(unittest.TestCase):
    def setUp(self):
        web_app.config["TESTING"] = True
        self.client = web_app.test_client()

    def test_home_serves_the_frontend(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"How HackScope works", response.data)
        self.assertIn(b"Personal Gemini API key", response.data)
        self.assertIn(b"Show extracted project text", response.data)
        response.close()

    def test_github_analysis_returns_score_and_metrics(self):
        features = {
            "text": "A small accessibility tool",
            "description_length": 27,
            "readme_length": 120,
            "tag_count": 2,
            "has_demo_video": 1,
        }
        with patch("app.extract_github", return_value=features), patch(
            "app.score_project", return_value=0.312
        ):
            response = self.client.post(
                "/api/analyze", json={"url": "https://github.com/example/project"}
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["score"], 0.312)
        self.assertEqual(payload["tag_count"], 2)
        self.assertEqual(payload["source_name"], "https://github.com/example/project")

    def test_pptx_upload_is_analyzed(self):
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = "Upload test"
        slide.placeholders[1].text = "A local slide deck."
        content = BytesIO()
        presentation.save(content)
        content.seek(0)

        with patch("app.score_project", return_value=0.61):
            response = self.client.post(
                "/api/analyze",
                data={"file": (content, "deck.pptx")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["score"], 0.61)
        self.assertIn("Upload test", payload["project_text"])

    def test_analysis_rejects_non_repository_url(self):
        response = self.client.post(
            "/api/analyze", json={"url": "https://github.com/example"}
        )
        self.assertEqual(response.status_code, 400)

    def test_health_reports_gemini_review_availability(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            response = self.client.get("/api/health")

        self.assertTrue(response.get_json()["suggestions_available"])

    def test_suggestions_accept_personal_api_key(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}), patch(
            "app.get_suggestions", return_value="Five improvements"
        ) as get_review:
            response = self.client.post(
                "/api/suggestions",
                json={
                    "project_text": "Project details",
                    "score": 0.42,
                    "api_key": "personal-key",
                },
            )

        self.assertEqual(response.status_code, 200)
        get_review.assert_called_once_with(
            "Project details", 0.42, api_key="personal-key"
        )

    def test_suggestions_require_key_when_no_server_key_is_configured(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
            response = self.client.post(
                "/api/suggestions",
                json={"project_text": "Project details", "score": 0.42},
            )

        self.assertEqual(response.status_code, 503)


class GeminiSuggestionTests(unittest.TestCase):
    def test_suggestions_use_gemini_flash_lite(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}), patch(
            "llm_suggestions.genai.Client"
        ) as client_factory:
            client = client_factory.return_value
            client.models.generate_content.return_value.text = (
                "Weaknesses and five improvements"
            )

            review = get_suggestions("Project details", 0.42)

        self.assertEqual(review, "Weaknesses and five improvements")
        client.models.generate_content.assert_called_once()
        self.assertEqual(
            client.models.generate_content.call_args.kwargs["model"],
            "gemini-3.5-flash-lite",
        )


if __name__ == "__main__":
    unittest.main()
