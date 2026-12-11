from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, ndcg_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from train_baseline import build_features, build_model_pipeline, build_relative_features


TOP_K = 3


def calculate_metrics(labels, scores, groups) -> dict[str, float]:
    y_true = np.asarray(labels, dtype=int)
    y_score = np.asarray(scores, dtype=float)
    event_groups = np.asarray(groups, dtype=str)
    if not (y_true.ndim == y_score.ndim == event_groups.ndim == 1):
        raise ValueError("Labels, scores, and groups must be one-dimensional.")
    if not (len(y_true) == len(y_score) == len(event_groups)) or not len(y_true):
        raise ValueError("Labels, scores, and groups must have equal nonzero lengths.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Winner labels must be binary.")
    if not np.isfinite(y_score).all() or ((y_score < 0) | (y_score > 1)).any():
        raise ValueError("Scores must be finite values between 0 and 1.")
    if not np.char.strip(event_groups).astype(bool).all():
        raise ValueError("Every row must have a non-empty hackathon group.")

    ndcg_values = []
    hit_values = []
    for event in pd.unique(event_groups):
        event_mask = event_groups == event
        event_labels = y_true[event_mask]
        if not event_labels.any():
            continue
        event_scores = y_score[event_mask]
        ndcg_values.append(
            float(
                ndcg_score(
                    event_labels.reshape(1, -1),
                    event_scores.reshape(1, -1),
                    k=min(TOP_K, len(event_labels)),
                )
            )
        )
        top_count = min(TOP_K, len(event_scores))
        top_indices = np.argsort(event_scores, kind="stable")[-top_count:]
        hit_values.append(float(event_labels[top_indices].any()))

    if not ndcg_values:
        raise ValueError("The evaluation set contains no winning hackathon.")

    return {
        "ndcg_at_3": float(np.mean(ndcg_values)),
        "top_3_hit_rate": float(np.mean(hit_values)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "brier_score": float(brier_score_loss(y_true, y_score)),
    }


def performance_index(metrics: dict[str, float]) -> float:
    return 100.0 * (
        0.45 * metrics["ndcg_at_3"]
        + 0.30 * metrics["pr_auc"]
        + 0.25 * (1.0 - metrics["brier_score"])
    )


def print_metrics(label: str, metrics: dict[str, float]) -> None:
    print(
        f"{label}: NDCG@3={metrics['ndcg_at_3']:.4f} "
        f"PR-AUC={metrics['pr_auc']:.4f} "
        f"Brier={metrics['brier_score']:.4f} "
        f"Top-3 Hit={metrics['top_3_hit_rate']:.4f} "
        f"HackScope Performance Index={performance_index(metrics):.2f}/100"
    )


def main() -> None:
    from datasets import load_dataset

    dataset = load_dataset("twangodev/devpost-hacks")
    frame = dataset["train"].to_pandas()
    features, labels = build_features(frame)
    relative_columns = list(build_relative_features(frame).columns)
    groups = frame["hackathon"].map(lambda value: "" if value is None else str(value).strip())
    if groups.eq("").any():
        raise ValueError("Every training row must have a hackathon group.")
    if groups.nunique() < 3:
        raise ValueError("At least three hackathons are required.")

    cv = GroupKFold(n_splits=min(5, groups.nunique()))
    tuned_C = 1.0
    tuned_metrics = None
    for C in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
        scores = cross_val_predict(
            build_model_pipeline(
                C=C,
                relative_feature_columns=relative_columns,
            ),
            features,
            labels,
            groups=groups,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        metrics = calculate_metrics(labels, scores, groups)
        ranking_value = metrics["ndcg_at_3"] + metrics["top_3_hit_rate"]
        print(f"Candidate C={C:.2f}: NDCG@3={metrics['ndcg_at_3']:.4f} "
              f"Top-3 Hit={metrics['top_3_hit_rate']:.4f}")
        if tuned_metrics is None or ranking_value > (
            tuned_metrics["ndcg_at_3"] + tuned_metrics["top_3_hit_rate"]
        ):
            tuned_C = C
            tuned_metrics = metrics

    calibrated = np.full(len(labels), np.nan, dtype=float)
    for train_indices, test_indices in cv.split(
        features["text"], labels, groups=groups
    ):
        train_groups = groups.iloc[train_indices]
        train_labels = labels.iloc[train_indices]
        inner_n_splits = min(3, train_groups.nunique())
        if inner_n_splits < 2:
            raise ValueError("Each outer training fold needs at least two hackathons.")
        calibrated_pipeline = build_model_pipeline(
            calibrated=True,
            C=tuned_C,
            groups=train_groups,
            relative_feature_columns=relative_columns,
        )
        calibrated_pipeline.fit(
            features.iloc[train_indices],
            train_labels,
        )
        calibrated[test_indices] = calibrated_pipeline.predict_proba(
            features.iloc[test_indices]
        )[:, 1]

    print(f"Sample size: {len(frame)}")
    print(f"Winners: {int(labels.sum())}")
    print(f"Hackathons: {groups.nunique()}")
    print(f"Validation: 5-fold grouped by hackathon")
    original_baseline_metrics = {
        "ndcg_at_3": 0.2654,
        "top_3_hit_rate": 0.7500,
        "pr_auc": 0.2639,
        "brier_score": 0.1821,
    }
    print_metrics("Before (original balanced text classifier)", original_baseline_metrics)

    calibrated_metrics = calculate_metrics(labels, calibrated, groups)
    use_calibration = (
        calibrated_metrics["ndcg_at_3"] >= tuned_metrics["ndcg_at_3"]
        and calibrated_metrics["top_3_hit_rate"] >= tuned_metrics["top_3_hit_rate"]
    )
    after_metrics = calibrated_metrics if use_calibration else tuned_metrics
    calibration_label = "calibrated" if use_calibration else "uncalibrated"
    print_metrics(
        f"After (full-feature {calibration_label}, C={tuned_C:.2f})",
        after_metrics,
    )

    final_pipeline = build_model_pipeline(
        calibrated=use_calibration,
        C=tuned_C,
        groups=groups,
        relative_feature_columns=relative_columns,
    )
    final_pipeline.fit(features, labels)
    classifier = final_pipeline.named_steps["classifier"]
    if use_calibration:
        coefficients = np.mean(
            [calibrated_classifier.estimator.coef_[0]
             for calibrated_classifier in classifier.calibrated_classifiers_],
            axis=0,
        )
    else:
        coefficients = classifier.coef_[0]
    feature_names = (
        final_pipeline.named_steps["features"].get_feature_names_out()
    )
    top_indices = np.argsort(np.abs(coefficients))[::-1][:10]
    print("Top 10 features:")
    for rank, index in enumerate(top_indices, start=1):
        print(f"{rank}. {feature_names[index]}={coefficients[index]:.6f}")
    print(
        "Active numeric/relative columns="
        + ", ".join(
            ["description_length", "readme_length", "tag_count", "has_demo_video",
             *relative_columns]
        )
    )


if __name__ == "__main__":
    main()
