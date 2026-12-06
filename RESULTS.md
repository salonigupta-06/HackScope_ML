# HackScope ML Results Note

## Baseline

The baseline used 2,222 Devpost projects from the `twangodev/devpost-hacks`
training split: 363 winners and 1,859 non-winners. The split was stratified,
with 1,777 rows in training and 445 in testing.

The model combined TF-IDF text features with description length, README length,
tag count, and demo-video presence. It used logistic regression with
`class_weight="balanced"` and `random_state=42`.

## Metrics

- ROC-AUC: 0.7160
- Non-winner precision: 0.89
- Non-winner recall: 0.81
- Winner precision: 0.35
- Winner recall: 0.51
- Winner F1-score: 0.41
- Test accuracy: 0.76

The model is saved as `model.joblib`.

## Input validation

- GitHub extraction was tested with `https://github.com/pallets/flask`.
- The `.pptx` extractor was tested with a local three-slide test deck.
- Gemini integration is implemented using `GEMINI_API_KEY`, but live
  suggestions could not be verified because the key was not available.

## Limitations

- The model predicts text patterns, not project quality or judges' decisions.
- The win score is not a calibrated probability.
- When a problem statement is supplied, the displayed signal blends the
  baseline model (70%) with Gemini's challenge-fit rating (30%). This is a
  heuristic and has not been validated against statement-labeled winner data.
- The model may favor polished descriptions over well-built projects.
- One-hackathon results do not automatically transfer to another hackathon.
- The sample of 2,222 projects is small, and results vary between runs.
- GitHub and PowerPoint inputs differ from the Devpost write-ups used in training,
  so their scores are rough signals.
- `is_winner` reflects Devpost awards and may not match judges' actual scores.

The research-use licence and README truncation limit should also be considered
before publishing the tool.

## Data expansion status

The Tartu and Bangalore expansions remain future scope. Their data files and
download terms have not been confirmed, and no extra scraping or expansion was
added. The current implementation continues to use only the Hugging Face
dataset and GitHub API as specified.
