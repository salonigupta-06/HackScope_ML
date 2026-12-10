# HackScope ML Results Note

## Baseline retrain

The classifier uses 2,222 Devpost projects from the `twangodev/devpost-hacks`
training split: 363 winners and 1,859 non-winners, across nine hackathons.
Nested README and technology-tag columns are normalized from NumPy arrays
before feature construction.

The classifier now uses the combined title, tagline, description, README text,
and technology tags. Numeric features that were unavailable or inconsistent at
GitHub/PPT inference time (description length, README length, tag count, and
demo-video presence) are excluded. TF-IDF uses English stop words, `min_df=2`,
and sublinear term frequency, followed by balanced logistic regression.

## Validation

The reported estimates use five-fold cross-validation grouped by hackathon, so
no event appears in both a fold's training and validation rows.

- ROC-AUC: 0.6752
- Non-winner precision: 0.86
- Non-winner recall: 0.85
- Non-winner F1-score: 0.86
- Winner precision: 0.28
- Winner recall: 0.30
- Winner F1-score: 0.29
- Accuracy: 0.76

These are out-of-fold metrics for the corrected text model. The earlier ROC-AUC
of 0.7160 came from a random row split and is superseded; it may have benefited
from projects from the same hackathon appearing in both partitions.

The final model is then fit on all 2,222 rows and saved as `model.joblib`.
Grouped validation is still limited to nine hackathons and cannot establish
reliable performance on future events or prove a project's chance of winning.

## Input handling

- GitHub analysis takes topics from the repository response, fetches README
  content separately, and supports an optional server-side `GITHUB_TOKEN`.
- PowerPoint extraction includes text frames, tables, grouped shapes, and
  speaker notes.
- Event-specific rubric assessment uses Gemini and is an evidence-based
  assessment, not an outcome-trained win prediction.

## Limitations

- The Devpost data labels winners, not judge-level rubric scores.
- GitHub and slide content still differ from Devpost project descriptions.
- ROC-AUC and ranking scores are not calibrated probabilities.
- The dataset is small, covers only nine hackathons, and may not transfer to
  new events or judging conventions.
- The research-use licence and README truncation limit should be considered
  before publishing the tool.

The Tartu and Bangalore dataset expansions remain future scope; their data and
download terms have not been confirmed.
