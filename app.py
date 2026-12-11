import math
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import requests
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from input_handling import (
    _load_model,
    explain_project,
    extract_event_context,
    extract_github,
    extract_pptx,
    score_project,
)
from llm_suggestions import get_challenge_fit, get_rubric_assessment, get_suggestions


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 + 128 * 1024
MAX_PROBLEM_STATEMENT_LENGTH = 4000
MAX_JUDGING_RUBRIC_LENGTH = 4000
MAX_HACKATHON_URL_LENGTH = 2048
BASE_SCORE_WEIGHT = 0.7
CHALLENGE_FIT_WEIGHT = 0.3


@app.get("/")
def index():
    return send_from_directory(app.root_path, "hackscope-ui.html")


@app.get("/api/health")
def health():
    try:
        _load_model()
        model_loaded = True
    except Exception:
        app.logger.exception("The local scoring model could not be loaded")
        model_loaded = False
    return jsonify(
        {
            "status": "ok",
            "suggestions_available": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "model_loaded": model_loaded,
        }
    )


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(error):
    app.logger.warning("Request rejected because upload was too large: %s", error)
    return jsonify({"error": "The upload is too large. Keep PowerPoint files under 4 MB."}), 413


@app.post("/api/analyze")
def analyze():
    uploaded_file = request.files.get("file")
    if uploaded_file is not None:
        problem_statement = request.form.get("problem_statement", "")
        hackathon_url = request.form.get("hackathon_url", "")
        judging_rubric = request.form.get("judging_rubric", "")
        api_key = request.form.get("api_key")
        url = None
    else:
        payload = request.get_json(silent=True)
        url = payload.get("url") if isinstance(payload, dict) else None
        problem_statement = (
            payload.get("problem_statement", "") if isinstance(payload, dict) else ""
        )
        hackathon_url = (
            payload.get("hackathon_url", "") if isinstance(payload, dict) else ""
        )
        judging_rubric = (
            payload.get("judging_rubric", "") if isinstance(payload, dict) else ""
        )
        api_key = payload.get("api_key") if isinstance(payload, dict) else None
        if not isinstance(url, str) or not url.strip():
            return jsonify({"error": "Enter a GitHub repository URL."}), 400

    if not isinstance(problem_statement, str):
        return jsonify({"error": "The problem statement must be text."}), 400
    if not isinstance(judging_rubric, str):
        return jsonify({"error": "The judging rubric must be text."}), 400
    if not isinstance(hackathon_url, str):
        return jsonify({"error": "The hackathon URL must be text."}), 400
    problem_statement = problem_statement.strip()
    if len(problem_statement) > MAX_PROBLEM_STATEMENT_LENGTH:
        return jsonify(
            {"error": "Keep the problem statement under 4,000 characters."}
        ), 400
    judging_rubric = judging_rubric.strip()
    if len(judging_rubric) > MAX_JUDGING_RUBRIC_LENGTH:
        return jsonify({"error": "Keep the judging rubric under 4,000 characters."}), 400
    hackathon_url = hackathon_url.strip()
    if len(hackathon_url) > MAX_HACKATHON_URL_LENGTH:
        return jsonify({"error": "Keep the hackathon URL under 2,048 characters."}), 400
    if api_key is not None and not isinstance(api_key, str):
        return jsonify({"error": "The Gemini API key is invalid."}), 400
    api_key = api_key.strip() if isinstance(api_key, str) else None
    try:
        if uploaded_file is not None:
            if not uploaded_file.filename:
                return jsonify({"error": "Choose a PowerPoint file to analyze."}), 400
            if Path(uploaded_file.filename).suffix.lower() != ".pptx":
                return jsonify({"error": "Upload a .pptx PowerPoint file."}), 400

            with tempfile.TemporaryDirectory() as temporary_directory:
                temporary_path = Path(temporary_directory) / "upload.pptx"
                uploaded_file.save(str(temporary_path))
                features = extract_pptx(str(temporary_path))
            source_name = Path(uploaded_file.filename).name
            source_type = "pptx"
        else:
            features = extract_github(url)
            source_name = url.strip()
            source_type = "github"

        base_score = score_project(features)
        explanation = explain_project(features)
        score = base_score
        score_mode = "baseline"
        challenge_fit_score = None
        challenge_fit_reasoning = None
        rubric_score = None
        rubric_criteria = None
        review_mode = "local_ml"
        gemini_narrative = None
        has_gemini_key = bool(api_key or os.getenv("GEMINI_API_KEY", "").strip())
        gemini_status = "used" if has_gemini_key else "not_configured"
        event_context = ""

        if has_gemini_key and hackathon_url:
            try:
                event_context = extract_event_context(hackathon_url)
            except Exception:
                gemini_status = "failed"
                app.logger.exception("Hackathon context could not be read; using local scoring")

        if has_gemini_key and (judging_rubric or hackathon_url):
            try:
                rubric_score, rubric_criteria = get_rubric_assessment(
                    features["text"],
                    judging_rubric=judging_rubric,
                    event_context=event_context,
                    problem_statement=problem_statement,
                    api_key=api_key,
                )
            except Exception:
                gemini_status = "failed"
                app.logger.exception("Judging rubric assessment failed; using local scoring")
            else:
                score = rubric_score / 100
                score_mode = "judging_rubric"
        elif has_gemini_key and problem_statement:
            try:
                challenge_fit_score, challenge_fit_reasoning = get_challenge_fit(
                    problem_statement, features["text"], api_key=api_key
                )
            except Exception:
                gemini_status = "failed"
                app.logger.exception("Challenge fit analysis failed; using local scoring")
            else:
                score = (
                    BASE_SCORE_WEIGHT * base_score
                    + CHALLENGE_FIT_WEIGHT * (challenge_fit_score / 100)
                )
                score_mode = "challenge_fit"

        if has_gemini_key:
            try:
                gemini_narrative = get_suggestions(
                    features["text"],
                    base_score,
                    api_key=api_key,
                    problem_statement=problem_statement,
                    explanation=explanation,
                    rating=round(score * 100, 1),
                )
                review_mode = "gemini_enriched"
            except Exception:
                gemini_status = "failed"
                app.logger.exception("Gemini narrative failed; returning local review")

        return jsonify(
            {
                "score": score,
                "base_score": base_score,
                "score_mode": score_mode,
                "rating": round(score * 100, 1),
                "review_mode": review_mode,
                "gemini_status": gemini_status,
                "gemini_narrative": gemini_narrative,
                "explanation": explanation,
                "problem_statement": problem_statement,
                "challenge_fit_score": challenge_fit_score,
                "challenge_fit_reasoning": challenge_fit_reasoning,
                "rubric_score": rubric_score,
                "rubric_criteria": rubric_criteria,
                "hackathon_url": hackathon_url,
                "source_name": source_name,
                "source_type": source_type,
                "text_length": len(features["text"]),
                "document_text_length": (
                    features["readme_length"]
                    if source_type == "github"
                    else len(features["text"])
                ),
                "document_text_label": (
                    "README text" if source_type == "github" else "Slide and notes text"
                ),
                "description_length": features["description_length"],
                "readme_length": features["readme_length"],
                "tag_count": features["tag_count"],
                "has_demo_video": bool(features["has_demo_video"]),
                "project_text": features["text"][:12000],
            }
        )
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400
    except requests.HTTPError as error:
        response = error.response
        upstream_status = response.status_code if response is not None else 502
        request_url = error.request.url if error.request is not None else ""
        github_api_error = urlparse(request_url).hostname == "api.github.com"
        headers = response.headers if response is not None else {}

        if github_api_error and upstream_status == 404:
            return jsonify(
                {"error": "The GitHub repository was not found or is not public."}
            ), 404
        if github_api_error and upstream_status == 403:
            response_body = response.text if response is not None else ""
            rate_limited = (
                headers.get("X-RateLimit-Remaining") == "0"
                or bool(headers.get("Retry-After"))
                or (
                    isinstance(response_body, str)
                    and "rate limit" in response_body.lower()
                )
            )
            if rate_limited:
                return jsonify(
                    {
                        "error": (
                            "GitHub API rate limit reached. Configure GITHUB_TOKEN "
                            "and try again later."
                        )
                    }
                ), 429
            return jsonify(
                {"error": "GitHub denied access. Check the repository and token permissions."}
            ), 403
        if 400 <= upstream_status < 500:
            return jsonify(
                {"error": "The hackathon page rejected the request or was not found."}
            ), upstream_status
        app.logger.info("Upstream HTTP request failed: %s", error)
        return jsonify(
            {"error": "An upstream service failed while reading the project."}
        ), 502
    except requests.RequestException as error:
        app.logger.info("External page request failed: %s", error)
        return jsonify(
            {
                "error": (
                    "GitHub or the hackathon page could not be reached. "
                    "Check the URL and try again."
                )
            }
        ), 502
    except Exception:
        app.logger.exception("Project analysis failed")
        return jsonify(
            {"error": "The project could not be analyzed. Check that the model and input are valid."}
        ), 500


@app.post("/api/suggestions")
def suggestions():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A project result is required for AI review."}), 400

    project_text = payload.get("project_text")
    score = payload.get("score")
    api_key = payload.get("api_key")
    problem_statement = payload.get("problem_statement", "")
    if not isinstance(project_text, str) or not project_text.strip():
        return jsonify({"error": "Project text is missing from this result."}), 400
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return jsonify({"error": "The project score is invalid."}), 400
    if not math.isfinite(score) or not 0 <= score <= 1:
        return jsonify({"error": "The project score is invalid."}), 400
    if api_key is not None and not isinstance(api_key, str):
        return jsonify({"error": "The Gemini API key is invalid."}), 400
    if not isinstance(problem_statement, str):
        return jsonify({"error": "The problem statement is invalid."}), 400

    api_key = api_key.strip() if isinstance(api_key, str) else None
    if not api_key and not os.getenv("GEMINI_API_KEY"):
        return jsonify(
            {"error": "Enter a Gemini API key to request an AI review."}
        ), 503

    try:
        review = get_suggestions(
            project_text[:12000],
            float(score),
            api_key=api_key,
            problem_statement=problem_statement,
        )
        return jsonify({"suggestions": review})
    except Exception:
        app.logger.exception("AI review failed")
        return jsonify(
            {"error": "AI review could not be completed. Try again in a moment."}
        ), 502


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=False,
    )
