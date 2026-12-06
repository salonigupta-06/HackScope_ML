import math
import os
import tempfile
from pathlib import Path

import requests
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from input_handling import extract_github, extract_pptx, score_project
from llm_suggestions import get_challenge_fit, get_suggestions


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 + 128 * 1024
MAX_PROBLEM_STATEMENT_LENGTH = 4000
BASE_SCORE_WEIGHT = 0.7
CHALLENGE_FIT_WEIGHT = 0.3


@app.get("/")
def index():
    return send_from_directory(app.root_path, "hackscope-ui.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "suggestions_available": bool(os.getenv("GEMINI_API_KEY")),
        }
    )


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_error):
    return jsonify({"error": "The upload is too large. Keep PowerPoint files under 4 MB."}), 413


@app.post("/api/analyze")
def analyze():
    uploaded_file = request.files.get("file")
    if uploaded_file is not None:
        problem_statement = request.form.get("problem_statement", "")
        api_key = request.form.get("api_key")
        url = None
    else:
        payload = request.get_json(silent=True)
        url = payload.get("url") if isinstance(payload, dict) else None
        problem_statement = (
            payload.get("problem_statement", "") if isinstance(payload, dict) else ""
        )
        api_key = payload.get("api_key") if isinstance(payload, dict) else None
        if not isinstance(url, str) or not url.strip():
            return jsonify({"error": "Enter a GitHub repository URL."}), 400

    if not isinstance(problem_statement, str):
        return jsonify({"error": "The problem statement must be text."}), 400
    problem_statement = problem_statement.strip()
    if len(problem_statement) > MAX_PROBLEM_STATEMENT_LENGTH:
        return jsonify(
            {"error": "Keep the problem statement under 4,000 characters."}
        ), 400
    if api_key is not None and not isinstance(api_key, str):
        return jsonify({"error": "The Gemini API key is invalid."}), 400
    api_key = api_key.strip() if isinstance(api_key, str) else None
    if problem_statement and not api_key and not os.getenv("GEMINI_API_KEY"):
        return jsonify(
            {
                "error": (
                    "Add a Gemini API key in Settings to score against a problem statement."
                )
            }
        ), 503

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
        else:
            features = extract_github(url)
            source_name = url.strip()

        base_score = score_project(features)
        score = base_score
        challenge_fit_score = None
        challenge_fit_reasoning = None
        if problem_statement:
            try:
                challenge_fit_score, challenge_fit_reasoning = get_challenge_fit(
                    problem_statement, features["text"], api_key=api_key
                )
            except Exception:
                app.logger.exception("Challenge fit analysis failed")
                return jsonify(
                    {
                        "error": (
                            "Challenge fit analysis failed. Check the Gemini API key "
                            "and try again."
                        )
                    }
                ), 502
            score = (
                BASE_SCORE_WEIGHT * base_score
                + CHALLENGE_FIT_WEIGHT * (challenge_fit_score / 100)
            )

        return jsonify(
            {
                "score": score,
                "base_score": base_score,
                "problem_statement": problem_statement,
                "challenge_fit_score": challenge_fit_score,
                "challenge_fit_reasoning": challenge_fit_reasoning,
                "source_name": source_name,
                "text_length": len(features["text"]),
                "description_length": features["description_length"],
                "readme_length": features["readme_length"],
                "tag_count": features["tag_count"],
                "has_demo_video": bool(features["has_demo_video"]),
                "project_text": features["text"][:12000],
            }
        )
    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400
    except requests.RequestException as error:
        app.logger.info("GitHub request failed: %s", error)
        return jsonify(
            {"error": "GitHub could not be reached. Check the URL and try again."}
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
