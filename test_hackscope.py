import tempfile
import unittest
from pathlib import Path

from pptx import Presentation

from input_handling import extract_pptx, parse_github_url, score_project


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


if __name__ == "__main__":
    unittest.main()
