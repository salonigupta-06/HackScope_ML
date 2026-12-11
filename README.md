# HackScope ML

HackScope ML gives a relative hackathon project rating from a GitHub repository
or `.pptx` deck. The local model and feature-based review work offline;
`GEMINI_API_KEY` is optional and only adds a narrative critique or contextual
challenge/rubric assessment. Ratings are uncalibrated model signals, not
guaranteed outcomes.

## Setup

```powershell
py -3.14 -m pip install -r requirements.txt
```

Use standard CPython 3.14 (not the free-threaded `3.14t` build). The current
dependencies include native extensions that are not compatible with the
free-threaded build.

To add an optional AI narrative, enter a personal Gemini API key from the
settings gear, or configure a server key. Local scoring, strengths, weaknesses,
and ranked improvements work without Gemini. A personal key is kept in the
current browser tab session and sent only with requests that use Gemini; it is
not written to server-side storage. Create a key in
[Google AI Studio](https://aistudio.google.com/apikey).

Optional server-key setup:

```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

For higher GitHub API rate limits, optionally set a server-side token:

```powershell
$env:GITHUB_TOKEN = "your-token-here"
```

The token is sent only to `api.github.com`; do not commit it. One repository
metadata request supplies topics, and a second request fetches its README.

Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) optionally adds challenge-fit
scoring, rubric assessments, and a narrative grounded in local feature
contributions. You can optionally provide a problem
statement, a public hackathon page URL, and/or the event's judging rubric.
Providing a rubric or event URL produces a weighted rubric assessment for the
extracted criteria, with evidence for each score; if no rubric is pasted, usual
hackathon criteria are used. A problem statement by itself produces the legacy
70/30 model/challenge-fit blend when Gemini is available. If Gemini is absent
or fails, the local uncalibrated rating and review are still returned. Event
pages are fetched as public HTML with size and redirect limits.

## Commands

Run the web app:

```powershell
py -3.14 .\app.py
```

Then open `http://127.0.0.1:5000`. The app accepts public GitHub repository URLs
and `.pptx` uploads under 4 MB. Add an event URL or judging rubric to score
against hackathon criteria, or add only a problem statement for the
context-adjusted rough signal. Without event-specific context, the baseline
signal is used. Results also show model-derived strengths, weaknesses, five prioritized
improvements, and extracted project text. An optional Gemini narrative can
enrich the local review. The server binds to localhost only.

The original command-line tools remain available:

Train or retrain the baseline:

```powershell
py -3.14 -m pip install -r requirements-training.txt
py -3.14 .\train_baseline.py
```

Training reads README/tag arrays, uses text and numeric features shared by
repositories and slides, and reports grouped cross-validation with entire
hackathons held out. The rating is an uncalibrated historical winner signal.
For before/after ranking and calibration metrics:

```powershell
py -3.14 .\evaluate.py
```

Run the tests:

```powershell
py -3.14 -m unittest -v
```

Score a GitHub repository or PowerPoint deck:

```powershell
py -3.14 .\input_handling.py "https://github.com/pallets/flask"
py -3.14 .\input_handling.py ".\test_hackathon_deck.pptx"
```

Get Gemini suggestions:

```powershell
py -3.14 .\llm_suggestions.py "https://github.com/pallets/flask"
py -3.14 .\llm_suggestions.py ".\test_hackathon_deck.pptx"
```

## Deploy to Vercel

The repository is configured for Vercel's Python runtime and Flask entrypoint.
Import the GitHub repository in Vercel, or deploy from the CLI with
`npx vercel@latest`. The `.python-version` file selects Python 3.14, and
`vercel.json` includes the model and UI in the function bundle.

To enable AI reviews in production, add `GEMINI_API_KEY` in the Vercel
project's Environment Variables settings. Optionally add `GITHUB_TOKEN` to
raise GitHub API rate limits. Do not commit keys to this repo.

## Output note

The baseline classifier was trained on Devpost winner labels, not judge rubric
scores. Its output is a rough signal and may not transfer to a different hackathon or from project descriptions to
repositories/slides. The rubric path assesses the current submission against
the provided event criteria; it is not trained on historical judging outcomes.
Improving actual win prediction requires a larger, event-labeled dataset with
consistent rubrics and held-out event validation. See `RESULTS.md` for baseline
metrics and limitations.
