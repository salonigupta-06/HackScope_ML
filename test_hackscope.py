from io import BytesIO
import base64
import json
import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
import requests

from app import app as web_app
from input_handling import (
    _PageTextParser,
    _extract_shape_text,
    explain_project,
    extract_event_context,
    extract_github,
    extract_pptx,
    github_headers,
    normalize_model_text,
    parse_github_url,
    score_project,
)
from llm_suggestions import (
    get_challenge_fit,
    get_rubric_assessment,
    get_suggestions,
)
from evaluate import calculate_metrics, performance_index
from train_baseline import build_features, build_relative_features


class HackScopeInputTests(unittest.TestCase):
    def test_github_url_parser(self):
        owner, repo = parse_github_url("https://github.com/pallets/flask")
        self.assertEqual(owner, "pallets")
        self.assertEqual(repo, "flask")

    def test_github_url_parser_rejects_non_repository_url(self):
        with self.assertRaises(ValueError):
            parse_github_url("https://github.com/pallets")

    def test_github_url_parser_rejects_non_repository_paths(self):
        for url in (
            "https://github.com/orgs/name",
            "https://github.com/owner/.git",
            "https://github.com/users/name",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                parse_github_url(url)

    def test_github_headers_include_optional_token(self):
        with patch.dict("os.environ", {"GITHUB_TOKEN": "test-token"}):
            self.assertEqual(
                github_headers()["Authorization"], "Bearer test-token"
            )

    def test_github_extraction_uses_topics_from_repo_response(self):
        repository_response = Mock()
        repository_response.json.return_value = {
            "name": "project",
            "description": "A demo",
            "language": "Python",
            "topics": ["accessibility", "ml"],
        }
        readme_response = Mock(status_code=200)
        readme_response.json.return_value = {
            "content": base64.b64encode(b"README content").decode("ascii")
        }
        with patch("input_handling.requests.Session") as session_factory:
            session_factory.return_value.get.side_effect = [
                repository_response,
                readme_response,
            ]

            features = extract_github("https://github.com/example/project")

        self.assertEqual(features["tag_count"], 2)
        self.assertIn("accessibility ml", features["text"])
        self.assertIn("README content", features["text"])
        self.assertEqual(session_factory.return_value.get.call_count, 2)

    def test_event_page_text_parser_skips_scripts_and_reads_description(self):
        parser = _PageTextParser()
        parser.feed(
            '<html><head><title>Build Fest</title>'
            '<meta name="description" content="Judging details"></head>'
            '<body><p>Impact matters</p><script>ignore this</script></body></html>'
        )

        self.assertEqual(" ".join(parser.title_parts), "Build Fest")
        self.assertEqual(parser.description, "Judging details")
        self.assertNotIn("ignore this", " ".join(parser.parts))

    def test_event_page_fetch_rejects_private_addresses(self):
        with patch("input_handling.requests.Session") as session_factory:
            with self.assertRaisesRegex(ValueError, "public host"):
                extract_event_context("http://127.0.0.1/")

        session_factory.return_value.get.assert_not_called()

    def test_event_page_fetch_extracts_title_description_and_body(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.is_redirect = False
        response.headers = {"Content-Type": "text/html; charset=utf-8"}
        response.encoding = "utf-8"
        response.iter_content.return_value = [
            b'<title>Build Fest</title><meta name="description" '
            b'content="Judging rules"><p>Impact and execution</p>'
        ]
        with patch(
            "input_handling.socket.getaddrinfo",
            return_value=[(None, None, None, None, ("8.8.8.8", 443))],
        ), patch("input_handling.requests.Session") as session_factory:
            session_factory.return_value.get.return_value = response

            context = extract_event_context("https://hackathon.example/event")

        self.assertIn("Build Fest", context)
        self.assertIn("Judging rules", context)
        self.assertIn("Impact and execution", context)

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
        self.assertGreater(len(features["text"]), 0)

    def test_pptx_extraction_includes_table_and_speaker_notes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deck.pptx"
            presentation = Presentation()
            slide = presentation.slides.add_slide(presentation.slide_layouts[6])
            table = slide.shapes.add_table(1, 2, 0, 0, 4_000_000, 1_000_000).table
            table.cell(0, 0).text = "Impact"
            table.cell(0, 1).text = "High"
            slide.notes_slide.notes_text_frame.text = "We tested with users."
            presentation.save(path)

            features = extract_pptx(str(path))

        self.assertIn("Impact", features["text"])
        self.assertIn("High", features["text"])
        self.assertIn("We tested with users.", features["text"])

    def test_grouped_powerpoint_shapes_are_walked_recursively(self):
        child = Mock(
            has_text_frame=True,
            text="Nested implementation details",
            has_table=False,
            shape_type=MSO_SHAPE_TYPE.AUTO_SHAPE,
        )
        group = Mock(
            has_text_frame=False,
            has_table=False,
            shape_type=MSO_SHAPE_TYPE.GROUP,
            shapes=[child],
        )

        self.assertEqual(
            _extract_shape_text(group), ["Nested implementation details"]
        )

    def test_training_features_read_numpy_arrow_columns(self):
        frame = pd.DataFrame(
            {
                "title": ["Project"],
                "tagline": ["A useful tool"],
                "description": ["Description."],
                "readmes": [np.array([{"content": "README technical details"}])],
                "built_with": [np.array(["Python", "Flask"])],
                "is_winner": [True],
            }
        )

        features, labels = build_features(frame)

        self.assertIn("text", features.columns)
        self.assertIn("description_length", features.columns)
        self.assertIn("readme_length", features.columns)
        self.assertIn("tag_count", features.columns)
        self.assertIn("has_demo_video", features.columns)
        self.assertIn("README technical details", features.iloc[0]["text"])
        self.assertIn("Python Flask", features.iloc[0]["text"])
        self.assertEqual(labels.tolist(), [True])

    def test_relative_features_use_event_medians_and_cold_start_fallback(self):
        frame = pd.DataFrame(
            {
                "hackathon": ["A", "A", "B", "B"],
                "team_rating": [90, 70, np.nan, 50],
            }
        )

        relative = build_relative_features(frame)

        self.assertIn("rating_minus_event_median", relative.columns)
        self.assertIn("rating_event_percentile", relative.columns)
        self.assertIn("rating_missing", relative.columns)
        self.assertEqual(relative["rating_missing"].tolist(), [0, 0, 1, 0])
        self.assertGreater(relative["rating_minus_event_median"].iloc[0], 0)
        self.assertLess(relative["rating_minus_event_median"].iloc[1], 0)

    def test_relative_features_use_neutral_cold_start_percentile(self):
        frame = pd.DataFrame(
            {
                "hackathon": ["NEW", "NEW"],
                "team_rating": [np.nan, np.nan],
            }
        )

        relative = build_relative_features(frame)

        self.assertEqual(relative["rating_event_percentile"].tolist(), [0.5, 0.5])
        self.assertEqual(relative["rating_minus_event_median"].tolist(), [0.0, 0.0])

    def test_evaluation_metrics_are_computed_within_hackathons(self):
        labels = [1, 0, 0, 1, 0, 0]
        scores = [0.9, 0.2, 0.1, 0.1, 0.9, 0.8]
        groups = ["A", "A", "A", "B", "B", "B"]

        metrics = calculate_metrics(labels, scores, groups)

        self.assertGreaterEqual(metrics["ndcg_at_3"], 0.0)
        self.assertLessEqual(metrics["ndcg_at_3"], 1.0)
        self.assertGreaterEqual(metrics["pr_auc"], 0.0)
        self.assertLessEqual(metrics["brier_score"], 1.0)
        self.assertEqual(performance_index(metrics), performance_index(metrics))

    def test_evaluation_metrics_reject_empty_hackathon_group(self):
        with self.assertRaisesRegex(ValueError, "non-empty hackathon"):
            calculate_metrics([1], [0.8], [""])

    def test_model_text_normalization_removes_urls(self):
        self.assertEqual(
            normalize_model_text("Working at https://example.com/demo."),
            "Working at  ",
        )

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
        changed_metadata = {
            **features,
            "description_length": 100000,
            "readme_length": 0,
            "tag_count": 0,
            "has_demo_video": 0,
        }
        self.assertNotEqual(score, score_project(changed_metadata))


class HackScopeWebTests(unittest.TestCase):
    def setUp(self):
        self.gemini_env_patch = patch.dict(os.environ, {"GEMINI_API_KEY": ""})
        self.gemini_env_patch.start()
        web_app.config["TESTING"] = True
        self.client = web_app.test_client()

    def tearDown(self):
        self.gemini_env_patch.stop()

    def test_home_serves_the_frontend(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        required_ids = (
            "analyze-form",
            "analyze-button",
            "reset-button",
            "reset-results",
            "repo-tab",
            "slides-tab",
            "repo-panel",
            "slides-panel",
            "repo-url",
            "pptx-file",
            "problem-statement",
            "hackathon-url",
            "judging-rubric",
            "input-error",
            "results",
            "result-source",
            "score-value",
            "score-label",
            "score-meter",
            "score-fill",
            "score-caveat",
            "base-score-value",
            "challenge-fit-value",
            "challenge-fit-reasoning",
            "judging-summary",
            "judging-criteria",
            "judging-base-score",
            "project-text",
            "text-length",
            "description-length",
            "readme-length",
            "tag-count",
            "demo-video",
            "document-text-label",
            "review-button",
            "review-output",
            "review-hint",
            "review-error",
            "service-status",
            "service-banner",
            "retry-connection",
            "segment-indicator",
            "prompt-toggle",
            "event-toggle",
            "rubric-toggle",
            "file-drop-zone",
            "button-spinner",
            "loading-step-label",
            "rating-panel",
            "score-change",
            "settings-button",
            "settings-dialog",
            "settings-close-button",
            "gemini-api-key",
            "clear-key-button",
            "dismiss-intro",
            "show-intro",
            "intro",
        )
        for element_id in required_ids:
            with self.subTest(element_id=element_id):
                self.assertEqual(html.count(f'id="{element_id}"'), 1)
        self.assertIn("aria-live=\"polite\"", html)
        self.assertIn("role=\"meter\"", html)
        self.assertIn("prefers-reduced-motion: reduce", html)
        self.assertIn("Stored in this browser tab's session only.", html)
        self.assertIn(
            '<output id="score-value" for="score-meter">0</output>'
            '<span class="rating-denominator">/ 100</span>',
            html,
        )
        response.close()

    @staticmethod
    def local_features():
        return {
            "text": (
                "Accessibility study app. Includes a working demo, clear setup, "
                "tests, and outcomes for student users."
            ),
            "description_length": 180,
            "readme_length": 420,
            "tag_count": 3,
            "has_demo_video": 0,
        }

    def test_analysis_works_without_gemini_and_returns_local_review(self):
        features = self.local_features()
        with patch.dict(os.environ, {}, clear=True), patch(
            "app.extract_github", return_value=features
        ), patch("app.get_suggestions") as gemini:
            response = self.client.post(
                "/api/analyze",
                json={"url": "https://github.com/example/project"},
            )

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(np.isfinite(payload["rating"]))
        self.assertGreaterEqual(payload["rating"], 0)
        self.assertLessEqual(payload["rating"], 100)
        self.assertEqual(payload["review_mode"], "local_ml")
        self.assertEqual(payload["gemini_status"], "not_configured")
        self.assertTrue(payload["explanation"]["strengths"])
        self.assertTrue(payload["explanation"]["weaknesses"])
        self.assertEqual(len(payload["explanation"]["improvements"]), 5)
        gemini.assert_not_called()

    def test_gemini_narrative_failure_keeps_local_rating_and_review(self):
        features = self.local_features()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
            "app.extract_github", return_value=features
        ), patch("app.get_suggestions", side_effect=RuntimeError("offline")):
            response = self.client.post(
                "/api/analyze",
                json={"url": "https://github.com/example/project"},
            )

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(np.isfinite(payload["rating"]))
        self.assertEqual(payload["review_mode"], "local_ml")
        self.assertEqual(payload["gemini_status"], "failed")
        self.assertEqual(len(payload["explanation"]["improvements"]), 5)

    def test_explanation_contributions_are_ordered_and_tips_follow_them(self):
        explanation = explain_project(self.local_features())
        positive = [
            item["contribution"]
            for item in explanation["top_positive_features"]
        ]
        negative = [
            item["contribution"]
            for item in explanation["top_negative_features"]
        ]

        self.assertEqual(positive, sorted(positive, reverse=True))
        self.assertEqual(negative, sorted(negative))
        self.assertEqual(len(explanation["improvements"]), 5)
        for tip, contributor in zip(
            explanation["improvements"],
            explanation["top_negative_features"],
        ):
            self.assertEqual(tip["feature"], contributor["feature"])
            self.assertEqual(tip["contribution"], contributor["contribution"])

    def test_local_analysis_is_deterministic(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "app.extract_github", return_value=self.local_features()
        ):
            first = self.client.post(
                "/api/analyze",
                json={"url": "https://github.com/example/project"},
            ).get_json()
            second = self.client.post(
                "/api/analyze",
                json={"url": "https://github.com/example/project"},
            ).get_json()

        self.assertEqual(first, second)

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
        self.assertEqual(payload["document_text_length"], 120)
        self.assertEqual(payload["document_text_label"], "README text")
        self.assertEqual(payload["source_name"], "https://github.com/example/project")

    def test_missing_github_readme_is_reported_as_zero(self):
        features = {
            "text": "Repository without a README",
            "description_length": 27,
            "readme_length": 0,
            "tag_count": 0,
            "has_demo_video": 0,
        }
        with patch("app.extract_github", return_value=features), patch(
            "app.score_project", return_value=0.25
        ):
            response = self.client.post(
                "/api/analyze",
                json={"url": "https://github.com/example/project"},
            )

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["description_length"], 27)
        self.assertEqual(payload["document_text_length"], 0)

    def test_pptx_upload_is_analyzed(self):
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = "Upload test"
        slide.placeholders[1].text = "A local slide deck."
        content = BytesIO()
        presentation.save(content)
        content.seek(0)

        with patch("app.score_project", return_value=0.61), patch(
            "app.get_challenge_fit", return_value=(90, "Strong challenge alignment.")
        ) as get_fit, patch("app.get_suggestions", return_value="Narrative"):
            response = self.client.post(
                "/api/analyze",
                data={
                    "file": (content, "deck.pptx"),
                    "problem_statement": "Improve accessible transit.",
                    "api_key": "personal-key",
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertAlmostEqual(payload["score"], 0.697)
        self.assertEqual(payload["base_score"], 0.61)
        self.assertEqual(payload["challenge_fit_score"], 90)
        self.assertEqual(payload["document_text_label"], "Slide and notes text")
        self.assertGreater(payload["document_text_length"], 0)
        self.assertEqual(
            payload["problem_statement"], "Improve accessible transit."
        )
        self.assertIn("Upload test", payload["project_text"])
        get_fit.assert_called_once_with(
            "Improve accessible transit.",
            payload["project_text"],
            api_key="personal-key",
        )

    def test_analysis_rejects_non_repository_url(self):
        response = self.client.post(
            "/api/analyze", json={"url": "https://github.com/example"}
        )
        self.assertEqual(response.status_code, 400)

    def test_github_not_found_is_returned_as_404(self):
        upstream_response = Mock(status_code=404, headers={})
        upstream_request = requests.Request(
            "GET", "https://api.github.com/repos/example/missing"
        ).prepare()
        error = requests.HTTPError(
            "Not found", response=upstream_response, request=upstream_request
        )
        with patch("app.extract_github", side_effect=error):
            response = self.client.post(
                "/api/analyze",
                json={"url": "https://github.com/example/missing"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertIn("not found", response.get_json()["error"].lower())

    def test_github_rate_limit_is_returned_as_429(self):
        upstream_response = Mock(
            status_code=403, headers={"X-RateLimit-Remaining": "0"}
        )
        upstream_request = requests.Request(
            "GET", "https://api.github.com/repos/example/project"
        ).prepare()
        error = requests.HTTPError(
            "Rate limit", response=upstream_response, request=upstream_request
        )
        with patch("app.extract_github", side_effect=error):
            response = self.client.post(
                "/api/analyze",
                json={"url": "https://github.com/example/project"},
            )

        self.assertEqual(response.status_code, 429)
        self.assertIn("GITHUB_TOKEN", response.get_json()["error"])
    def test_analysis_blends_challenge_fit_with_baseline_score(self):
        features = {
            "text": "A project for accessible transit",
            "description_length": 32,
            "readme_length": 100,
            "tag_count": 2,
            "has_demo_video": 0,
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), patch(
            "app.extract_github", return_value=features
        ), patch(
            "app.score_project", return_value=0.5
        ), patch(
            "app.get_challenge_fit", return_value=(80, "It addresses the stated need.")
        ) as get_fit, patch("app.get_suggestions", return_value="Narrative") as get_review:
            response = self.client.post(
                "/api/analyze",
                json={
                    "url": "https://github.com/example/project",
                    "problem_statement": "Improve accessible transit.",
                    "api_key": "personal-key",
                },
            )

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(payload["score"], 0.59)
        self.assertEqual(payload["base_score"], 0.5)
        self.assertEqual(payload["challenge_fit_score"], 80)
        self.assertEqual(payload["score_mode"], "challenge_fit")
        self.assertEqual(payload["problem_statement"], "Improve accessible transit.")
        get_fit.assert_called_once_with(
            "Improve accessible transit.",
            features["text"],
            api_key="personal-key",
        )
        get_review.assert_called_once()

    def test_challenge_scoring_without_key_falls_back_to_local_model(self):
        features = self.local_features()
        with patch.dict(os.environ, {}, clear=True), patch(
            "app.extract_github", return_value=features
        ), patch("app.score_project", return_value=0.4) as score, patch(
            "app.get_challenge_fit"
        ) as get_fit:
            response = self.client.post(
                "/api/analyze",
                json={
                    "url": "https://github.com/example/project",
                    "problem_statement": "Improve accessible transit.",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["score_mode"], "baseline")
        self.assertEqual(response.get_json()["gemini_status"], "not_configured")
        score.assert_called_once_with(features)
        get_fit.assert_not_called()

    def test_rubric_analysis_returns_weighted_score_and_evidence(self):
        features = {
            "text": "A project for accessible transit",
            "description_length": 32,
            "readme_length": 100,
            "tag_count": 2,
            "has_demo_video": 0,
        }
        criteria = [
            {"name": "Impact", "weight": 25.0, "score": 50, "evidence": "Need is described."},
            {"name": "Execution", "weight": 75.0, "score": 100, "evidence": "Working demo is shown."},
        ]
        with patch("app.extract_github", return_value=features), patch(
            "app.score_project", return_value=0.4
        ), patch(
            "app.extract_event_context", return_value="Build Fest event details"
        ) as extract_event, patch(
            "app.get_rubric_assessment", return_value=(87.5, criteria)
        ) as assess, patch("app.get_suggestions", return_value="Narrative"):
            response = self.client.post(
                "/api/analyze",
                json={
                    "url": "https://github.com/example/project",
                    "hackathon_url": "https://example.org/hackathon",
                    "judging_rubric": "Impact 25%, execution 75%",
                    "api_key": "personal-key",
                },
            )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["score_mode"], "judging_rubric")
        self.assertEqual(payload["score"], 0.875)
        self.assertEqual(payload["base_score"], 0.4)
        self.assertEqual(payload["rubric_criteria"], criteria)
        extract_event.assert_called_once_with("https://example.org/hackathon")
        assess.assert_called_once_with(
            features["text"],
            judging_rubric="Impact 25%, execution 75%",
            event_context="Build Fest event details",
            problem_statement="",
            api_key="personal-key",
        )

    def test_rubric_assessment_without_key_falls_back_to_local_model(self):
        features = self.local_features()
        with patch.dict(os.environ, {}, clear=True), patch(
            "app.extract_github", return_value=features
        ), patch("app.score_project", return_value=0.4) as score, patch(
            "app.get_rubric_assessment"
        ) as assess:
            response = self.client.post(
                "/api/analyze",
                json={
                    "url": "https://github.com/example/project",
                    "judging_rubric": "Impact 40%, execution 60%",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["score_mode"], "baseline")
        self.assertEqual(response.get_json()["gemini_status"], "not_configured")
        score.assert_called_once_with(features)
        assess.assert_not_called()

    def test_health_reports_gemini_review_availability(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            response = self.client.get("/api/health")

        self.assertTrue(response.get_json()["suggestions_available"])
        self.assertTrue(response.get_json()["model_loaded"])

    def test_health_reports_offline_model_when_gemini_is_not_configured(self):
        with patch.dict(os.environ, {}, clear=True):
            response = self.client.get("/api/health")

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertFalse(payload["suggestions_available"])
        self.assertTrue(payload["model_loaded"])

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
                    "problem_statement": "Improve accessible transit.",
                },
            )

        self.assertEqual(response.status_code, 200)
        get_review.assert_called_once_with(
            "Project details",
            0.42,
            api_key="personal-key",
            problem_statement="Improve accessible transit.",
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

            review = get_suggestions(
                "Project details",
                0.42,
                problem_statement="Improve accessible transit.",
            )

        self.assertEqual(review, "Weaknesses and five improvements")
        client.models.generate_content.assert_called_once()
        self.assertEqual(
            client.models.generate_content.call_args.kwargs["model"],
            "gemini-3.5-flash-lite",
        )
        self.assertIn(
            "Improve accessible transit.",
            client.models.generate_content.call_args.kwargs["contents"],
        )

    def test_challenge_fit_parses_gemini_assessment(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}), patch(
            "llm_suggestions.genai.Client"
        ) as client_factory:
            client = client_factory.return_value
            client.models.generate_content.return_value.text = (
                '{"fit_score":87,"reasoning":"The project directly addresses access."}'
            )

            fit_score, reasoning = get_challenge_fit(
                "Improve transit access.", "Accessible transit project."
            )

        self.assertEqual(fit_score, 87)
        self.assertEqual(reasoning, "The project directly addresses access.")
        self.assertEqual(
            client.models.generate_content.call_args.kwargs["model"],
            "gemini-3.5-flash-lite",
        )

    def test_rubric_assessment_calculates_weighted_score(self):
        response_data = {
            "criteria": [
                {"name": "Impact", "weight": 1, "score": 50, "evidence": "Impact described."},
                {"name": "Execution", "weight": 3, "score": 100, "evidence": "Demo shown."},
            ]
        }
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}), patch(
            "llm_suggestions.genai.Client"
        ) as client_factory:
            client = client_factory.return_value
            client.models.generate_content.return_value.text = json.dumps(response_data)

            score, criteria = get_rubric_assessment(
                "Project text",
                judging_rubric="Impact 25%, execution 75%",
                event_context="Build Fest",
            )

        self.assertEqual(score, 87.5)
        self.assertEqual(
            criteria,
            [
                {"name": "Impact", "weight": 25.0, "score": 50, "evidence": "Impact described."},
                {"name": "Execution", "weight": 75.0, "score": 100, "evidence": "Demo shown."},
            ],
        )
        prompt = client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("Impact 25%", prompt)
        self.assertIn("Build Fest", prompt)

    def test_rubric_assessment_rejects_invalid_scores(self):
        invalid_response = {
            "criteria": [
                {"name": "Impact", "weight": 1, "score": 110, "evidence": "Evidence."},
                {"name": "Execution", "weight": 1, "score": 80, "evidence": "Evidence."},
            ]
        }
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}), patch(
            "llm_suggestions.genai.Client"
        ) as client_factory:
            client_factory.return_value.models.generate_content.return_value.text = (
                json.dumps(invalid_response)
            )

            with self.assertRaises(RuntimeError):
                get_rubric_assessment("Project text")


if __name__ == "__main__":
    unittest.main()
