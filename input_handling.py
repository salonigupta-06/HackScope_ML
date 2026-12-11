import base64
from functools import lru_cache
import ipaddress
import os
import re
import socket
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import joblib
import numpy as np
import pandas as pd
import requests
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


MODEL_PATH = Path(__file__).with_name("model.joblib")
GITHUB_API = "https://api.github.com"
MAX_EVENT_PAGE_BYTES = 1024 * 1024
MAX_EVENT_PAGE_TEXT = 12000


class _PageTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.description = ""
        self._in_title = False
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "meta" and attributes.get("name", "").lower() == "description":
            self.description = attributes.get("content", "") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if not text or self._skip_depth:
            return
        self.parts.append(text)
        if self._in_title:
            self.title_parts.append(text)


def _validate_public_page_url(url: str) -> None:
    parsed = urlparse(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Enter a public HTTP or HTTPS hackathon URL.")

    try:
        addresses = {
            ipaddress.ip_address(result[4][0])
            for result in socket.getaddrinfo(
                parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
            )
        }
    except (OSError, ValueError) as error:
        raise ValueError("The hackathon URL host could not be resolved.") from error
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("The hackathon URL must resolve to a public host.")


def extract_event_context(url: str) -> str:
    current_url = url.strip()
    session = requests.Session()
    for redirect_count in range(4):
        _validate_public_page_url(current_url)
        with session.get(
            current_url,
            headers={"User-Agent": "HackScope-ML", "Accept": "text/html"},
            timeout=10,
            allow_redirects=False,
            stream=True,
        ) as response:
            if response.is_redirect:
                location = response.headers.get("Location")
                if not location or redirect_count == 3:
                    raise ValueError("The hackathon URL has too many redirects.")
                current_url = urljoin(current_url, location)
                continue

            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if "html" not in content_type:
                raise ValueError("The hackathon URL must point to an HTML event page.")

            body = bytearray()
            for chunk in response.iter_content(chunk_size=16384):
                body.extend(chunk)
                if len(body) > MAX_EVENT_PAGE_BYTES:
                    raise ValueError("The hackathon event page is too large to read.")
            page = body.decode(response.encoding or "utf-8", errors="replace")

        parser = _PageTextParser()
        parser.feed(page)
        title = " ".join(parser.title_parts)
        text = " ".join(parser.parts)
        context = " ".join(
            part for part in (title, parser.description, text) if part
        )[:MAX_EVENT_PAGE_TEXT]
        if not context:
            raise ValueError("No readable text was found on the hackathon page.")
        return context

    raise ValueError("The hackathon URL could not be read.")


@lru_cache(maxsize=1)
def _load_model() -> dict:
    return joblib.load(MODEL_PATH)


def normalize_model_text(text: str) -> str:
    return re.sub(r"(?i)\b(?:https?://|www\.)\S+", " ", text)


def clean_text(value: object) -> str:
    if value is None:
        return ""
    return str(value)


def parse_github_url(url: str) -> tuple[str, str]:
    try:
        parsed = urlparse(url.strip())
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ValueError("Expected a valid GitHub repository URL.") from error
    if (
        parsed.scheme not in {"http", "https"}
        or hostname not in {"github.com", "www.github.com"}
        or port is not None
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Expected a GitHub repository URL.")

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        raise ValueError("GitHub URL must include an owner and repository.")
    owner = parts[0]
    repo = parts[1].removesuffix(".git")
    if (
        owner.lower() in {"orgs", "users", "topics", "settings"}
        or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})?", owner)
        or not repo
        or repo in {".", ".."}
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", repo)
    ):
        raise ValueError("GitHub URL must identify a repository.")
    return owner, repo


def github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "HackScope-ML",
    }
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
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

    topics = repository.get("topics") or []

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
    elif readme_response.status_code != 404:
        readme_response.raise_for_status()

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
            slide_text.extend(_extract_shape_text(shape))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame
            if notes is not None and notes.text.strip():
                slide_text.append(notes.text.strip())

    text = "\n".join(slide_text)
    return {
        "text": text,
        "description_length": len(text),
        "readme_length": 0,
        "tag_count": 0,
        "has_demo_video": 0,
    }


def _extract_shape_text(shape) -> list[str]:
    text = []
    if shape.has_text_frame and shape.text.strip():
        text.append(shape.text.strip())
    if shape.has_table:
        text.extend(
            cell.text.strip()
            for row in shape.table.rows
            for cell in row.cells
            if cell.text.strip()
        )
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child in shape.shapes:
            text.extend(_extract_shape_text(child))
    return text


def _model_input(features: dict, feature_columns: list[str]) -> pd.DataFrame:
    row = {}
    for column in feature_columns:
        value = features.get(column)
        if column == "text":
            value = normalize_model_text(clean_text(value))
        elif value is None or (
            isinstance(value, (int, float, np.number)) and pd.isna(value)
        ):
            value = (
                0.5
                if column.endswith("_event_percentile")
                else 0.0
                if column.endswith("_minus_event_median")
                else 0
            )
        row[column] = value
    return pd.DataFrame([row], columns=feature_columns)


def score_project(features: dict) -> float:
    saved = _load_model()
    model_input = _model_input(features, saved["feature_columns"])
    return float(saved["pipeline"].predict_proba(model_input)[0, 1])


def _model_coefficients(classifier) -> np.ndarray:
    if hasattr(classifier, "coef_"):
        return np.asarray(classifier.coef_[0], dtype=float)

    calibrated_models = getattr(classifier, "calibrated_classifiers_", None)
    if not calibrated_models:
        raise TypeError("The active model does not expose logistic coefficients.")
    estimators = [
        getattr(model, "estimator", None) or getattr(model, "base_estimator", None)
        for model in calibrated_models
    ]
    coefficients = [
        np.asarray(estimator.coef_[0], dtype=float)
        for estimator in estimators
        if estimator is not None and hasattr(estimator, "coef_")
    ]
    if len(coefficients) != len(calibrated_models):
        raise TypeError("A calibrated model estimator has no logistic coefficients.")
    return np.mean(coefficients, axis=0)


def _contributor_message(
    feature: str,
    positive: bool,
    value: object,
    readme_median: float,
) -> str:
    display = feature.removeprefix("text__").removeprefix("numeric__")
    if feature.startswith("text__"):
        if positive:
            return (
                f'The project text gives "{display}" a positive model signal. '
                "Keep this evidence clear and easy to verify."
            )
        return (
            f'The model found a weaker signal around "{display}". Add concrete '
            "implementation or user-outcome evidence where it applies."
        )
    if display == "has_demo_video" and not positive and value == 0:
        return (
            "Add a demo video. Projects that show the working product tend to "
            "score higher in this model."
        )
    if display == "readme_length" and not positive and value < readme_median:
        return (
            "Expand the README with setup, usage, and architecture. A thin "
            "README lowers the signal."
        )
    if display == "description_length":
        return (
            "The project description provides useful detail."
            if positive
            else "Clarify the project description with its users, approach, and results."
        )
    if display == "readme_length":
        return (
            "The README provides substantive project detail."
            if positive
            else "Expand the README with setup, usage, and architecture."
        )
    if display == "tag_count":
        return (
            "Repository topics give the project useful discoverability signals."
            if positive
            else "Add accurate repository topics so the project is easier to understand."
        )
    if display == "has_demo_video":
        return (
            "A demo video helps make the working product easy to assess."
            if positive
            else "Add a demo video to show the working product."
        )
    if display.endswith("_event_percentile"):
        signal = display.removesuffix("_event_percentile").replace("_", " ")
        return (
            f"The {signal} is strong relative to the event baseline."
            if positive
            else f"Strengthen the {signal} evidence relative to the event baseline."
        )
    if display.endswith("_minus_event_median"):
        signal = display.removesuffix("_minus_event_median").replace("_", " ")
        return (
            f"The {signal} is above the event median."
            if positive
            else f"Improve the {signal} detail relative to the event median."
        )
    return f"Review the project evidence associated with {display}."


def explain_project(features: dict) -> dict:
    saved = _load_model()
    model_input = _model_input(features, saved["feature_columns"])
    pipeline = saved["pipeline"]
    preprocessor = pipeline.named_steps["features"]
    transformed = preprocessor.transform(model_input)
    transformed_row = (
        transformed.toarray()[0]
        if hasattr(transformed, "toarray")
        else np.asarray(transformed)[0]
    )
    coefficients = _model_coefficients(pipeline.named_steps["classifier"])
    if transformed_row.shape != coefficients.shape:
        raise ValueError("Transformed feature row does not match model coefficients.")
    contributions = transformed_row * coefficients
    feature_names = preprocessor.get_feature_names_out()

    numeric_columns = next(
        columns
        for name, _, columns in preprocessor.transformers_
        if name == "numeric"
    )
    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    imputer_medians = numeric_pipeline.named_steps["imputer"].statistics_
    readme_median = float(
        imputer_medians[numeric_columns.index("readme_length")]
    )

    def ranked_items(positive: bool) -> list[dict]:
        if positive:
            ranked = [
                index for index, value in enumerate(contributions) if value > 0
            ]
        else:
            ranked = [
                index for index, value in enumerate(contributions) if value < 0
            ]
        ranked.sort(
            key=lambda index: (
                -contributions[index] if positive else contributions[index],
                str(feature_names[index]),
            )
        )
        items = []
        for index in ranked[:5]:
            feature_name = str(feature_names[index])
            feature = feature_name.split("__", 1)[-1]
            source_value = model_input.iloc[0].get(feature, 0)
            items.append(
                {
                    "feature": feature,
                    "contribution": round(float(contributions[index]), 8),
                    "message": _contributor_message(
                        feature_name,
                        positive,
                        source_value,
                        readme_median,
                    ),
                }
            )
        return items

    positive = ranked_items(True)
    negative = ranked_items(False)
    improvements = [
        {
            "rank": rank,
            "feature": item["feature"],
            "contribution": item["contribution"],
            "title": item["message"],
            "generic": False,
        }
        for rank, item in enumerate(negative, start=1)
    ]
    generic_tips = (
        "Show a short end-to-end demo of the main user flow.",
        "Add a reproducible setup and test command.",
        "Include one measured user outcome or evaluation result.",
        "Explain the key design trade-offs and limitations.",
        "Link to a working demo and document how to try it.",
    )
    for tip in generic_tips:
        if len(improvements) == 5:
            break
        improvements.append(
            {
                "rank": len(improvements) + 1,
                "feature": "generic",
                "contribution": None,
                "title": tip,
                "generic": True,
            }
        )

    return {
        "strengths": [item["message"] for item in positive[:3]],
        "weaknesses": [item["message"] for item in negative[:3]],
        "improvements": improvements,
        "top_positive_features": positive,
        "top_negative_features": negative,
    }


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
    document_text_length = (
        features["readme_length"]
        if source.lower().startswith(("http://", "https://"))
        else len(features["text"])
    )
    print(f"README/slide length: {document_text_length}")
    print(f"Tag count: {features['tag_count']}")
    print(f"Demo video: {'yes' if features['has_demo_video'] else 'no/unknown'}")


if __name__ == "__main__":
    main()
