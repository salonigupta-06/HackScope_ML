import os
import sys

from anthropic import Anthropic

from input_handling import extract_github, extract_pptx, score_project


CLAUDE_MODEL = "claude-sonnet-5-5"


def get_project_features(source: str) -> dict:
    if source.lower().startswith(("http://", "https://")):
        return extract_github(source)
    return extract_pptx(source)


def get_suggestions(project_text: str, rough_score: float) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is missing. Set it as an environment variable before requesting suggestions."
        )

    client = Anthropic(api_key=api_key)
    prompt = (
        "This project received a rough hackathon win score of "
        f"{rough_score:.4f}. The score is not a calibrated probability.\n\n"
        "PROJECT DESCRIPTION AND TEXT:\n"
        f"{project_text[:12000]}\n\n"
        "Identify the project's main weaknesses. Then give exactly five concrete "
        "improvements, ordered from highest to lowest priority."
    )

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1200,
        messages=[{"role": "user", "content": prompt}],
    )
    return "\n".join(
        block.text
        for block in response.content
        if getattr(block, "text", None)
    )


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
