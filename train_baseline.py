from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from input_handling import normalize_model_text


MODEL_PATH = Path(__file__).with_name("model.joblib")
FEATURE_VERSION = 4


def build_relative_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add event-relative numeric features when a pre-hackathon score exists."""
    if "hackathon" not in frame:
        return pd.DataFrame(index=frame.index)

    relative = pd.DataFrame(index=frame.index)
    event_groups = frame["hackathon"].map(clean_text)

    derived_numeric = {
        "description_length": frame["description"].map(
            lambda value: len(clean_text(value))
        ) if "description" in frame else pd.Series(np.nan, index=frame.index),
        "readme_length": frame["readmes"].map(readme_content).map(len)
        if "readmes" in frame else pd.Series(np.nan, index=frame.index),
        "tag_count": frame["built_with"].map(sequence_items).map(len)
        if "built_with" in frame else pd.Series(np.nan, index=frame.index),
    }
    for source_name, scores in derived_numeric.items():
        scores = pd.to_numeric(scores, errors="coerce")
        event_medians = scores.groupby(event_groups, dropna=True).transform("median")
        fallback = event_medians.fillna(scores.median()).fillna(0.0)
        missing = scores.isna()
        values = scores.fillna(fallback)
        percentile = pd.Series(0.5, index=frame.index, dtype=float)
        known = ~missing
        if known.any():
            percentile.loc[known] = (
                pd.DataFrame(
                    {"event": event_groups.loc[known], "score": values.loc[known]}
                )
                .groupby("event", dropna=False)["score"]
                .rank(pct=True)
                .to_numpy()
            )
        relative[f"{source_name}_minus_event_median"] = values - fallback
        relative[f"{source_name}_event_percentile"] = percentile

    score_column = next(
        (
            column
            for column in ("team_rating", "rating", "prior_score", "score")
            if column in frame
        ),
        None,
    )
    if score_column is None:
        return relative

    scores = pd.to_numeric(frame[score_column], errors="coerce")
    event_medians = scores.groupby(event_groups, dropna=True).transform("median")
    event_medians = event_medians.fillna(scores.median())
    missing = scores.isna()
    fallback = event_medians.fillna(0.0)
    values = scores.fillna(fallback)

    relative["rating_minus_event_median"] = values - fallback
    percentile_frame = pd.DataFrame(
        {"event": event_groups, "score": values},
        index=frame.index,
    )
    known_ratings = ~missing
    percentile = pd.Series(0.5, index=frame.index, dtype=float)
    percentile.loc[known_ratings] = (
        percentile_frame.loc[known_ratings]
        .groupby("event", dropna=False)["score"]
        .rank(pct=True)
        .to_numpy()
    )
    relative["rating_event_percentile"] = percentile
    relative["rating_missing"] = missing.astype(int)
    return relative


def build_model_pipeline(
    *,
    calibrated: bool = False,
    groups=None,
    C: float = 1.0,
    relative_feature_columns=None,
) -> Pipeline:
    numeric_columns = [
        "description_length",
        "readme_length",
        "tag_count",
        "has_demo_video",
    ]
    numeric_columns.extend(relative_feature_columns or [])
    classifier = LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    text_vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words=["english", "best", "solution", "project"],
        min_df=3,
        max_df=0.85,
        sublinear_tf=True,
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", text_vectorizer, "text"),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(
        steps=[
            ("features", preprocessor),
            ("classifier", classifier),
        ]
    )
    if not calibrated:
        return pipeline
    if groups is None:
        raise ValueError("calibrated=True requires grouped cross-validation.")
    n_splits = min(3, groups.nunique())
    if n_splits < 2:
        raise ValueError("At least two hackathons are required for calibration.")
    inner_splits = list(
        GroupKFold(n_splits=n_splits).split(
            np.zeros(len(groups)),
            np.zeros(len(groups)),
            groups,
        )
    )
    return Pipeline(
        steps=[
            ("features", preprocessor),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=classifier,
                    method="sigmoid",
                    cv=inner_splits,
                ),
            ),
        ]
    )


def clean_text(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, (list, tuple, np.ndarray)) and pd.isna(value):
        return ""
    return str(value)


def sequence_items(value: object) -> list:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def readme_content(readmes: object) -> str:
    return "\n".join(
        clean_text(item.get("content"))
        for item in sequence_items(readmes)
        if isinstance(item, dict) and item.get("content")
    )


def tag_content(tags: object) -> str:
    return " ".join(filter(None, (clean_text(tag) for tag in sequence_items(tags))))


def build_features(dataset) -> tuple[pd.DataFrame, pd.Series]:
    frame = dataset.to_pandas() if hasattr(dataset, "to_pandas") else dataset
    description_lengths = frame["description"].map(
        lambda value: len(clean_text(value))
    )
    readme_text = frame["readmes"].map(readme_content)
    readme_lengths = readme_text.map(len)
    tag_count = frame["built_with"].map(
        lambda value: len(sequence_items(value))
    )
    if "has_demo_video" in frame:
        has_demo_video = pd.to_numeric(frame["has_demo_video"], errors="coerce").fillna(0)
    else:
        has_demo_video = pd.Series(0, index=frame.index, dtype=int)

    text = (
        frame["title"].map(clean_text)
        + " "
        + frame["tagline"].map(clean_text)
        + " "
        + frame["description"].map(clean_text)
        + " "
        + readme_text
        + " "
        + frame["built_with"].map(tag_content)
    )

    features = pd.DataFrame(
        {
            "text": text.map(normalize_model_text),
            "description_length": description_lengths,
            "readme_length": readme_lengths,
            "tag_count": tag_count,
            "has_demo_video": has_demo_video,
        },
        index=frame.index,
    )
    features = pd.concat(
        [features, build_relative_features(frame)],
        axis=1,
    )
    labels = frame["is_winner"].astype(bool)
    return features, labels


def main() -> None:
    from datasets import load_dataset

    dataset = load_dataset("twangodev/devpost-hacks")
    train_data = dataset["train"]

    frame = train_data.to_pandas()
    features, labels = build_features(frame)
    relative_features = build_relative_features(frame)
    groups = frame["hackathon"].map(clean_text)
    if groups.str.strip().eq("").any():
        raise ValueError("Every training row must have a hackathon group.")
    if groups.nunique() < 3:
        raise ValueError(
            "At least three hackathons are required for grouped validation."
        )

    relative_feature_columns = list(relative_features.columns)
    feature_columns = [
        "text",
        "description_length",
        "readme_length",
        "tag_count",
        "has_demo_video",
        *relative_feature_columns,
    ]
    pipeline = build_model_pipeline(
        C=2.0,
        relative_feature_columns=relative_feature_columns,
    )

    validation = GroupKFold(n_splits=min(5, groups.nunique()))
    win_scores = cross_val_predict(
        pipeline,
        features,
        labels,
        groups=groups,
        cv=validation,
        method="predict_proba",
    )[:, 1]
    predictions = win_scores >= 0.5

    print(f"Sample size: {len(features)}")
    print(f"Winners: {int(labels.sum())}")
    print(f"Hackathons: {groups.nunique()}")
    print(f"Validation: {validation.get_n_splits()}-fold grouped by hackathon")
    print(f"ROC-AUC: {roc_auc_score(labels, win_scores):.4f}")
    print(
        classification_report(
            labels,
            predictions,
            target_names=["Non-winner", "Winner"],
            zero_division=0,
        )
    )

    pipeline = build_model_pipeline(
        C=2.0,
        relative_feature_columns=relative_feature_columns,
    )
    pipeline.fit(features, labels)
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": feature_columns,
            "feature_version": FEATURE_VERSION,
            "validation": "grouped_by_hackathon",
            "calibration": "none",
            "relative_feature_columns": list(relative_features.columns),
        },
        MODEL_PATH,
    )
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
