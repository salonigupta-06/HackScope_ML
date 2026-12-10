from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from input_handling import normalize_model_text


MODEL_PATH = Path(__file__).with_name("model.joblib")
FEATURE_VERSION = 2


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
    text = (
        frame["title"].map(clean_text)
        + " "
        + frame["tagline"].map(clean_text)
        + " "
        + frame["description"].map(clean_text)
        + " "
        + frame["readmes"].map(readme_content)
        + " "
        + frame["built_with"].map(tag_content)
    )

    features = pd.DataFrame({"text": text.map(normalize_model_text)})
    labels = frame["is_winner"].astype(bool)
    return features, labels


def main() -> None:
    from datasets import load_dataset

    dataset = load_dataset("twangodev/devpost-hacks")
    train_data = dataset["train"]

    frame = train_data.to_pandas()
    features, labels = build_features(frame)
    groups = frame["hackathon"].map(clean_text)
    if groups.str.strip().eq("").any():
        raise ValueError("Every training row must have a hackathon group.")
    if groups.nunique() < 3:
        raise ValueError(
            "At least three hackathons are required for grouped validation."
        )

    pipeline = Pipeline(
        steps=[
            (
                "text",
                TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    stop_words="english",
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    validation = GroupKFold(n_splits=min(5, groups.nunique()))
    win_scores = cross_val_predict(
        pipeline,
        features["text"],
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

    pipeline.fit(features["text"], labels)
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": ["text"],
            "feature_version": FEATURE_VERSION,
            "validation": "grouped_by_hackathon",
        },
        MODEL_PATH,
    )
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
