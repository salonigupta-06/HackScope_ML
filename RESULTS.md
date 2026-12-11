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

The evaluation entry point now compares the balanced text classifier before
and after sigmoid calibration under the same five-fold event-grouped split.
It reports NDCG@3, PR-AUC, Brier score, top-3 winner hit rate, and a
0-100 HackScope Performance Index. Numeric within-hackathon relative features
are supported for datasets that include pre-hackathon `team_rating`, `rating`,
`prior_score`, or `score` fields; the current Devpost loader has no such
field, so the active model remains text-only and the saved interface is unchanged.

Measured out-of-fold scores:

- Before calibration: NDCG@3 0.2654, PR-AUC 0.2639, Brier 0.1821,
  top-3 winner hit rate 0.7500, HackScope Performance Index 40.30/100.
- After sigmoid calibration: NDCG@3 0.2577, PR-AUC 0.2641, Brier 0.1306,
  top-3 winner hit rate 0.6250, HackScope Performance Index 41.25/100.

Final full-feature verification (C=2.0, no calibration):

- NDCG@3 0.4337, PR-AUC 0.2816, Brier 0.1782,
  top-3 winner hit rate 0.8750, HackScope Performance Index 48.51/100.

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
