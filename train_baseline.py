from pathlib import Path

import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_PATH = Path(__file__).with_name("model.joblib")


def clean_text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value)


def readme_content(readmes) -> str:
    if not isinstance(readmes, (list, tuple)):
        return ""
    return "\n".join(
        clean_text(item.get("content"))
        for item in readmes
        if isinstance(item, dict)
    )


def build_features(dataset) -> tuple[pd.DataFrame, pd.Series]:
    frame = dataset.to_pandas()

    text = (
        frame["title"].map(clean_text)
        + " "
        + frame["tagline"].map(clean_text)
        + " "
        + frame["description"].map(clean_text)
        + " "
        + frame["readmes"].map(readme_content)
    )

    readme_lengths = frame["readmes"].map(
        lambda readmes: sum(
            len(clean_text(item.get("content")))
            for item in readmes
            if isinstance(item, dict)
        )
        if isinstance(readmes, (list, tuple))
        else 0
    )

    features = pd.DataFrame(
        {
            "text": text,
            "description_length": frame["description"].map(
                lambda value: len(clean_text(value))
            ),
            "readme_length": readme_lengths,
            "tag_count": frame["built_with"].map(
                lambda tags: len(tags) if isinstance(tags, (list, tuple)) else 0
            ),
            "has_demo_video": frame["video_link"].map(
                lambda value: int(bool(clean_text(value).strip()))
            ),
        }
    )

    labels = frame["is_winner"].astype(bool)
    return features, labels


def main() -> None:
    dataset = load_dataset("twangodev/devpost-hacks")
    train_data = dataset["train"]

    features, labels = build_features(train_data)
    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    preprocessing = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=10000, ngram_range=(1, 2)), "text"),
            (
                "numeric",
                StandardScaler(),
                ["description_length", "readme_length", "tag_count", "has_demo_video"],
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", max_iter=1000),
            ),
        ]
    )

    pipeline.fit(train_features, train_labels)
    win_scores = pipeline.predict_proba(test_features)[:, 1]
    predictions = pipeline.predict(test_features)

    print(f"Sample size: {len(features)}")
    print(f"Winners: {int(labels.sum())}")
    print(f"Train rows: {len(train_features)}")
    print(f"Test rows: {len(test_features)}")
    print(f"ROC-AUC: {roc_auc_score(test_labels, win_scores):.4f}")
    print(classification_report(test_labels, predictions, target_names=["Non-winner", "Winner"]))

    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": [
                "text",
                "description_length",
                "readme_length",
                "tag_count",
                "has_demo_video",
            ],
        },
        MODEL_PATH,
    )
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
