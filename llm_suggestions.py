import json
import math
import os
import sys

from google import genai

from input_handling import extract_github, extract_pptx, score_project


GEMINI_MODEL = "gemini-3.5-flash-lite"


def _client(api_key: str | None) -> genai.Client:
    effective_api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not effective_api_key:
        raise RuntimeError(
            "A Gemini API key is required. Add one in Settings or set GEMINI_API_KEY."
        )
    return genai.Client(api_key=effective_api_key)


def get_project_features(source: str) -> dict:
    if source.lower().startswith(("http://", "https://")):
        return extract_github(source)
    return extract_pptx(source)


def get_suggestions(
    project_text: str,
    rough_score: float,
    api_key: str | None = None,
    problem_statement: str = "",
) -> str:
    client = _client(api_key)
    challenge_context = (
        f"HACKATHON PROBLEM STATEMENT:\n{problem_statement[:4000]}\n\n"
        if problem_statement.strip()
        else ""
    )
    prompt = (
        "This project received a rough hackathon win score of "
        f"{rough_score:.4f}. The score is not a calibrated probability.\n\n"
        f"{challenge_context}"
        "PROJECT DESCRIPTION AND TEXT:\n"
        f"{project_text[:12000]}\n\n"
        "Identify the project's main weaknesses. Then give exactly five concrete "
        "improvements, ordered from highest to lowest priority."
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config={"max_output_tokens": 1200},
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty review.")
    return response.text


def get_challenge_fit(
    problem_statement: str, project_text: str, api_key: str | None = None
) -> tuple[int, str]:
    client = _client(api_key)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=(
            "Evaluate how directly this project addresses the hackathon problem "
            "statement. Judge relevance and coverage of the stated need, not "
            "writing quality or general technical polish. Give an integer fit "
            "score from 0 (unrelated) to 100 (strongly addresses the need), "
            "and one concise evidence-based explanation.\n\n"
            f"PROBLEM STATEMENT:\n{problem_statement[:4000]}\n\n"
            f"PROJECT DESCRIPTION AND TEXT:\n{project_text[:12000]}"
        ),
        config={
            "max_output_tokens": 400,
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "fit_score": {"type": "INTEGER"},
                    "reasoning": {"type": "STRING"},
                },
                "required": ["fit_score", "reasoning"],
            },
        },
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty challenge-fit assessment.")

    try:
        assessment = json.loads(response.text)
    except json.JSONDecodeError as error:
        raise RuntimeError("Gemini returned invalid challenge-fit data.") from error

    fit_score = assessment.get("fit_score")
    reasoning = assessment.get("reasoning")
    if (
        isinstance(fit_score, bool)
        or not isinstance(fit_score, int)
        or not 0 <= fit_score <= 100
    ):
        raise RuntimeError("Gemini returned an invalid challenge-fit score.")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise RuntimeError("Gemini returned no challenge-fit explanation.")
    return fit_score, reasoning.strip()


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python llm_suggestions.py <GitHub URL or .pptx path>"
        )

    source = sys.argv[1]
    features = get_project_features(source)
    score = score_project(features)

    print(f"Rough win score: {score:.4f}")
    print(get_suggestions(features["text"], score))


if __name__ == "__main__":
    main()
