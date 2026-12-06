import base64
import sys
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
import requests
from pptx import Presentation


MODEL_PATH = Path(__file__).with_name("model.joblib")
GITHUB_API = "https://api.github.com"


def parse_github_url(url: str) -> tuple[str, str]:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() not in {
        "github.com",
        "www.github.com",
    }:
        raise ValueError("Expected a GitHub repository URL.")

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        raise ValueError("GitHub URL must include an owner and repository.")
    return parts[0], parts[1].removesuffix(".git")


def github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "HackScope-ML",
    }
    return headers


def extract_github(url: str) -> dict:
    owner, repo = parse_github_url(url)
    session = requests.Session()
    headers = github_headers()

    repository_response = session.get(
        f"{GITHUB_API}/repos/{owner}/{repo}",
        headers=headers,
        timeout=30,
    )
    repository_response.raise_for_status()
    repository = repository_response.json()

    topics_response = session.get(
        f"{GITHUB_API}/repos/{owner}/{repo}/topics",
        headers={**headers, "Accept": "application/vnd.github+json"},
        timeout=30,
    )
    topics_response.raise_for_status()
    topics = topics_response.json().get("names", [])

    readme = ""
    readme_response = session.get(
        f"{GITHUB_API}/repos/{owner}/{repo}/readme",
        headers=headers,
        timeout=30,
    )
    if readme_response.status_code == 200:
        readme_data = readme_response.json()
        encoded = readme_data.get("content")
        if encoded:
            readme = base64.b64decode(encoded).decode("utf-8", errors="replace")

    description = repository.get("description") or ""
    language = repository.get("language") or ""
    text = "\n".join(
        value
        for value in (
            repository.get("name") or "",
            description,
            language,
            " ".join(topics),
            readme,
        )
        if value
    )

    return {
        "text": text,
        "description_length": len(description),
        "readme_length": len(readme),
        "tag_count": len(topics),
        "has_demo_video": 0,
    }


def extract_pptx(path: str) -> dict:
    presentation_path = Path(path)
    if presentation_path.suffix.lower() != ".pptx":
        raise ValueError("Expected a .pptx file.")
    if not presentation_path.is_file():
        raise FileNotFoundError(presentation_path)

    presentation = Presentation(presentation_path)
    slide_text = []
    for slide in presentation.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_text.append(shape.text.strip())

    text = "\n".join(slide_text)
    return {
        "text": text,
        "description_length": len(text),
        "readme_length": 0,
        "tag_count": 0,
        "has_demo_video": 0,
    }


def score_project(features: dict) -> float:
    saved = joblib.load(MODEL_PATH)
    row = pd.DataFrame([features], columns=saved["feature_columns"])
    return float(saved["pipeline"].predict_proba(row)[0, 1])


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python input_handling.py <GitHub URL or .pptx path>")

    source = sys.argv[1]
    features = (
        extract_github(source)
        if source.lower().startswith(("http://", "https://"))
        else extract_pptx(source)
    )

    score = score_project(features)
    print(f"Rough win score: {score:.4f}")
    print(f"Text length: {len(features['text'])}")
    print(f"Description length: {features['description_length']}")
    print(f"README/slide length: {features['readme_length'] or features['description_length']}")
    print(f"Tag count: {features['tag_count']}")
    print(f"Demo video: {'yes' if features['has_demo_video'] else 'no/unknown'}")


if __name__ == "__main__":
    main()
