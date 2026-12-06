import os
import sys

from google import genai

from input_handling import extract_github, extract_pptx, score_project


GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_project_features(source: str) -> dict:
    if source.lower().startswith(("http://", "https://")):
        return extract_github(source)
    return extract_pptx(source)


def get_suggestions(
    project_text: str, rough_score: float, api_key: str | None = None
) -> str:
    effective_api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not effective_api_key:
        raise RuntimeError(
            "A Gemini API key is required. Enter one in the app or set GEMINI_API_KEY."
        )

    client = genai.Client(api_key=effective_api_key)
    prompt = (
        "This project received a rough hackathon win score of "
        f"{rough_score:.4f}. The score is not a calibrated probability.\n\n"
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
