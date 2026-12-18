"""Model training, cross-validation benchmarking, and artifact export for 57 crops."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from smart_crop.crops_catalog import (
    CATEGORICAL_FEATURES,
    CATEGORICAL_META,
    DEFAULT_DATA_PATH,
    FEATURE_META,
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "crop_model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def _make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def _build_candidates(seed: int = 42, n_estimators: int = 60) -> Dict[str, Any]:
    return {
        "Random Forest": Pipeline(
            [
                ("prep", _make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=24,
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("prep", _make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=24,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("prep", _make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=n_estimators,
                        max_depth=24,
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "Gaussian Naive Bayes": Pipeline(
            [
                ("prep", _make_preprocessor(scale_numeric=True)),
                ("clf", GaussianNB()),
            ]
        ),
    }


def _extract_feature_importances(
    model: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute normalized permutation importance across all 10 raw input features."""
    if len(X_eval) > 2850:
        _, X_sub, _, y_sub = train_test_split(
            X_eval, y_eval, test_size=2850, stratify=y_eval, random_state=seed
        )
    else:
        X_sub, y_sub = X_eval, y_eval

    perm = permutation_importance(
        model, X_sub, y_sub, n_repeats=5, random_state=seed, n_jobs=1
    )
    raw = np.maximum(np.asarray(perm.importances_mean, dtype=float), 0.0)
    total = float(raw.sum()) or 1.0
    return {
        name: round(float(val / total) * 100.0, 2)
        for name, val in zip(FEATURE_NAMES, raw)
    }


def _feature_label(feat: str) -> str:
    if feat in FEATURE_META:
        return str(FEATURE_META[feat]["label"])
    return str(CATEGORICAL_META[feat]["label"])


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    seed: int = 42,
    cv_splits: int = 5,
    n_estimators: int = 60,
) -> Dict[str, Any]:
    """Train candidate models on the 57-crop dataset, benchmark, and persist artifacts."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    X = df[FEATURE_NAMES]
    y = df[TARGET_COLUMN].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    candidates = _build_candidates(seed=seed, n_estimators=n_estimators)

    leaderboard = []
    best_name = ""
    best_score = (-1.0, -1.0)
    best_estimator = None

    for name, estimator in candidates.items():
        cv_scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="accuracy")
        estimator.fit(X_train, y_train)
        preds = estimator.predict(X_test)
        test_acc = float(accuracy_score(y_test, preds))
        test_prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        test_rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        test_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        leaderboard.append(
            {
                "model": name,
                "cv_accuracy": round(cv_mean * 100.0, 2),
                "cv_std": round(cv_std * 100.0, 2),
                "test_accuracy": round(test_acc * 100.0, 2),
                "test_precision": round(test_prec * 100.0, 2),
                "test_recall": round(test_rec * 100.0, 2),
                "test_f1": round(test_f1 * 100.0, 2),
            }
        )

        score_tuple = (test_acc, cv_mean)
        if score_tuple > best_score:
            best_score = score_tuple
            best_name = name
            best_estimator = estimator

    assert best_estimator is not None
    best_preds = best_estimator.predict(X_test)
    per_class = classification_report(y_test, best_preds, output_dict=True, zero_division=0)
    cm_labels = sorted(y.unique().tolist())
    cm_matrix = confusion_matrix(y_test, best_preds, labels=cm_labels).tolist()

    importances = _extract_feature_importances(best_estimator, X_test, y_test, seed=seed)

    # Refit all candidate estimators on full dataset so users can switch models live
    trained_models: Dict[str, Any] = {}
    for name in candidates:
        est = _build_candidates(seed=seed, n_estimators=n_estimators)[name]
        est.fit(X, y)
        trained_models[name] = est

    production_model = trained_models[best_name]

    sorted_importances = [
        {
            "feature": feat,
            "label": _feature_label(feat),
            "importance": importances[feat],
        }
        for feat in sorted(FEATURE_NAMES, key=lambda f: importances[f], reverse=True)
    ]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": production_model,
        "models": trained_models,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "classes": list(production_model.classes_),
    }
    joblib.dump(bundle, model_path)

    leaderboard.sort(key=lambda item: (item["test_accuracy"], item["cv_accuracy"]), reverse=True)
    metrics_payload: Dict[str, Any] = {
        "best_model": best_name,
        "dataset": {
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "num_crops": int(y.nunique()),
            "features": FEATURE_NAMES,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
        "leaderboard": leaderboard,
        "feature_importances": sorted_importances,
        "confusion_matrix": {
            "labels": cm_labels,
            "matrix": cm_matrix,
        },
        "per_crop_f1": {
            crop: round(float(stats["f1-score"]) * 100.0, 2)
            for crop, stats in per_class.items()
            if isinstance(stats, dict) and crop not in {"accuracy", "macro avg", "weighted avg"}
        },
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Best model: {summary['best_model']} ({summary['dataset']['num_crops']} crops)")
    for row in summary["leaderboard"]:
        print(
            f"  - {row['model']}: Test Acc={row['test_accuracy']}%, "
            f"Precision={row['test_precision']}%, Recall={row['test_recall']}%, "
            f"F1={row['test_f1']}%, CV={row['cv_accuracy']}% (+/- {row['cv_std']}%)"
        )
