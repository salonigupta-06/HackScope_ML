# HackScope ML

HackScope ML estimates a rough hackathon win signal from a GitHub repository or
`.pptx` deck and optionally asks Gemini for weaknesses and improvements.

## Setup

```powershell
py -3.14 -m pip install -r requirements.txt
```

Use standard CPython 3.14 (not the free-threaded `3.14t` build). The current
dependencies include native extensions that are not compatible with the
free-threaded build.

To use AI features, enter a personal Gemini API key from the settings gear, or
configure a server key. A personal key is kept in the current browser tab
session and sent only with challenge scoring or AI review requests; it is not
written to server-side storage. Create a key in
[Google AI Studio](https://aistudio.google.com/apikey).

Optional server-key setup:

```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) powers challenge-fit scoring and
reviews. An optional hackathon problem statement produces a context-adjusted
rough signal: 70% of the baseline ML signal plus 30% of Gemini's challenge-fit
score. This is a heuristic, not a calibrated win probability.

## Commands

Run the web app:

```powershell
py -3.14 .\app.py
```

Then open `http://127.0.0.1:5000`. The app accepts public GitHub repository URLs
and `.pptx` uploads under 4 MB. Add a problem statement in the analysis form to
get a context-adjusted rough signal; otherwise the baseline signal is used.
Results also show extracted project text and an AI review option. The server
binds to localhost only.

The original command-line tools remain available:

Train or retrain the baseline:

```powershell
py -3.14 -m pip install -r requirements-training.txt
py -3.14 .\train_baseline.py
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
project's Environment Variables settings. Do not commit API keys to this repo.

## Output note

The win score is a rough model signal, not a calibrated probability. See
`RESULTS.md` for metrics and limitations.
