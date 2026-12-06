# HackScope ML

HackScope ML estimates a rough hackathon win signal from a GitHub repository or
`.pptx` deck and optionally asks Claude for weaknesses and improvements.

## Setup

```powershell
py -3.14 -m pip install -r requirements.txt
```

Use standard CPython 3.14 (not the free-threaded `3.14t` build). The current
dependencies include native extensions that are not compatible with the
free-threaded build.

Set the Claude API key before using suggestions:

```powershell
$env:ANTHROPIC_API_KEY = "your-key-here"
```

## Commands

Run the web app:

```powershell
py -3.14 .\app.py
```

Then open `http://127.0.0.1:5000`. The app accepts public GitHub repository URLs
and `.pptx` uploads under 4 MB. Set `ANTHROPIC_API_KEY` to enable the optional
AI review button. The server binds to localhost only.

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

Get Claude suggestions:

```powershell
py -3.14 .\llm_suggestions.py "https://github.com/pallets/flask"
py -3.14 .\llm_suggestions.py ".\test_hackathon_deck.pptx"
```

## Deploy to Vercel

The repository is configured for Vercel's Python runtime and Flask entrypoint.
Import the GitHub repository in Vercel, or deploy from the CLI with
`npx vercel@latest`. The `.python-version` file selects Python 3.14, and
`vercel.json` includes the model and UI in the function bundle.

To enable AI reviews in production, add `ANTHROPIC_API_KEY` in the Vercel
project's Environment Variables settings. Do not commit API keys to this repo.

## Output note

The win score is a rough model signal, not a calibrated probability. See
`RESULTS.md` for metrics and limitations.
