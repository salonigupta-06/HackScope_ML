# HackScope ML

HackScope ML estimates a rough hackathon win signal from a GitHub repository or
`.pptx` deck and optionally asks Claude for weaknesses and improvements.

## Setup

```powershell
py -m pip install -r requirements.txt
```

Set the Claude API key before using suggestions:

```powershell
$env:ANTHROPIC_API_KEY = "your-key-here"
```

## Commands

Train or retrain the baseline:

```powershell
py .\train_baseline.py
```

Score a GitHub repository or PowerPoint deck:

```powershell
py .\input_handling.py "https://github.com/pallets/flask"
py .\input_handling.py ".\test_hackathon_deck.pptx"
```

Get Claude suggestions:

```powershell
py .\llm_suggestions.py "https://github.com/pallets/flask"
py .\llm_suggestions.py ".\test_hackathon_deck.pptx"
```

## Output note

The win score is a rough model signal, not a calibrated probability. See
`RESULTS.md` for metrics and limitations.
