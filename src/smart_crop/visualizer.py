"""Dataset EDA payload computation and Matplotlib report figure generation for 57 crops."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from smart_crop.crops_catalog import (
    DEFAULT_DATA_PATH,
    FEATURE_META,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    get_crops_catalog,
)
from smart_crop.trainer import DEFAULT_METRICS_PATH, train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def compute_eda_payload(
    data_path: Path = DEFAULT_DATA_PATH,
    samples_per_crop_scatter: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute EDA statistics, correlation matrix, histograms, and scatter samples."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    catalog = get_crops_catalog(str(data_path))

    feature_stats: Dict[str, Dict[str, Any]] = {}
    histograms: Dict[str, Dict[str, Any]] = {}

    for feat in NUMERIC_FEATURES:
        series = df[feat].astype(float)
        feature_stats[feat] = {
            "label": FEATURE_META[feat]["label"],
            "unit": FEATURE_META[feat]["unit"],
            "min": round(float(series.min()), 2),
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "max": round(float(series.max()), 2),
            "std": round(float(series.std()), 2),
        }
        counts, edges = np.histogram(series, bins=12)
        histograms[feat] = {
            "counts": [int(c) for c in counts],
            "edges": [round(float(e), 2) for e in edges],
        }

    corr_df = df[NUMERIC_FEATURES].corr().round(2)
    correlation_matrix = {
        "features": NUMERIC_FEATURES,
        "labels": [FEATURE_META[f]["label"].split(" (")[0] for f in NUMERIC_FEATURES],
        "matrix": corr_df.values.tolist(),
    }

    category_map: Dict[str, int] = {}
    for crop_key in df[TARGET_COLUMN]:
        cat = catalog[str(crop_key)]["category"]
        category_map[cat] = category_map.get(cat, 0) + 1
    category_counts = [
        {"category": cat, "samples": count}
        for cat, count in sorted(category_map.items(), key=lambda x: x[1], reverse=True)
    ]

    season_counts = [
        {"season": str(s).title(), "samples": int(cnt)}
        for s, cnt in df["SEASON"].value_counts().items()
    ]

    # Stratified sample for responsive browser scatter plot (57 * 10 = 570 points)
    sampled_parts: List[pd.DataFrame] = []
    for _, group in df.groupby(TARGET_COLUMN, sort=True):
        take = min(samples_per_crop_scatter, len(group))
        sampled_parts.append(group.sample(n=take, random_state=seed))
    sampled_df = pd.concat(sampled_parts, ignore_index=True)

    scatter_points = []
    for _, row in sampled_df.iterrows():
        crop_key = str(row[TARGET_COLUMN])
        profile = catalog[crop_key]
        point: Dict[str, Any] = {feat: round(float(row[feat]), 2) for feat in NUMERIC_FEATURES}
        point["crop"] = crop_key
        point["display_name"] = profile["display_name"]
        point["category"] = profile["category"]
        scatter_points.append(point)

    return {
        "total_samples": int(len(df)),
        "num_crops": int(df[TARGET_COLUMN].nunique()),
        "feature_stats": feature_stats,
        "histograms": histograms,
        "correlation_matrix": correlation_matrix,
        "category_counts": category_counts,
        "season_counts": season_counts,
        "scatter_points": scatter_points,
    }


def _save_figure(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out_path)


def generate_report_figures(
    data_path: Path = DEFAULT_DATA_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    output_dir: Path = DEFAULT_FIGURES_DIR,
) -> Dict[str, str]:
    """Generate static Matplotlib PNG charts for the 57-crop dataset and models."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    df = pd.read_csv(data_path)

    if not metrics_path.exists():
        metrics = train_and_evaluate(data_path=data_path, metrics_path=metrics_path)
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    output_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, str] = {}

    # 1. Model Comparison Grouped Bar Chart
    lb = metrics["leaderboard"]
    models = [row["model"] for row in lb]
    x = np.arange(len(models))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(x - 1.5 * width, [r["cv_accuracy"] for r in lb], width, label="5-Fold CV", color="#0ea5e9")
    ax.bar(x - 0.5 * width, [r["test_accuracy"] for r in lb], width, label="Test Accuracy", color="#16a34a")
    ax.bar(x + 0.5 * width, [r["test_precision"] for r in lb], width, label="Precision", color="#14b8a6")
    ax.bar(x + 1.5 * width, [r["test_f1"] for r in lb], width, label="Weighted F1", color="#f59e0b")
    min_score = min(
        min(r["cv_accuracy"], r["test_accuracy"], r["test_precision"], r["test_f1"]) for r in lb
    )
    ax.set_ylim(max(0, min_score - 8), 101.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_title(f"ML Model Performance Comparison ({metrics['dataset']['num_crops']} Crops)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", ncol=2, frameon=True)
    generated["model_comparison"] = _save_figure(fig, output_dir / "model_comparison.png")

    # 2. Confusion Matrix Heatmap (57x57)
    cm_data = metrics["confusion_matrix"]
    cm_arr = np.asarray(cm_data["matrix"], dtype=int)
    labels = cm_data["labels"]
    fig, ax = plt.subplots(figsize=(15, 13))
    im = ax.imshow(cm_arr, cmap="Greens", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=90, ha="center", fontsize=6.5)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Predicted Crop")
    ax.set_ylabel("True Crop")
    ax.set_title(f"Confusion Matrix — {metrics['best_model']} ({len(labels)} Crops Holdout Set)")
    generated["confusion_matrix"] = _save_figure(fig, output_dir / "confusion_matrix.png")

    # 3. Feature Importance Horizontal Bar Chart (10 Features)
    imps = list(reversed(metrics["feature_importances"]))
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    y_pos = np.arange(len(imps))
    vals = [item["importance"] for item in imps]
    names = [item["label"] for item in imps]
    bars = ax.barh(y_pos, vals, color="#15803d", height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Relative Permutation Importance (%)")
    ax.set_title("Feature Importance Ranking (Soil, Climate & Context Features)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.18 if vals else 30)
    generated["feature_importance"] = _save_figure(fig, output_dir / "feature_importance.png")

    # 4. Feature Correlation Matrix Heatmap (6x6 Numeric)
    corr = df[NUMERIC_FEATURES].corr().values
    short_labels = [FEATURE_META[f]["label"].split(" (")[0] for f in NUMERIC_FEATURES]
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    ax.set_xticks(np.arange(len(short_labels)))
    ax.set_yticks(np.arange(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(short_labels, fontsize=9)
    ax.set_title("Soil & Climate Numeric Feature Correlation Heatmap")
    for i in range(len(short_labels)):
        for j in range(len(short_labels)):
            val = corr[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white" if abs(val) > 0.6 else "#0f172a",
                fontsize=8.5,
            )
    generated["correlation_heatmap"] = _save_figure(fig, output_dir / "correlation_heatmap.png")

    # 5. Feature Distributions Grid (2x3 for 6 Numeric Features)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    axes_flat = axes.flatten()
    for idx, feat in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        vals = df[feat].astype(float)
        ax.hist(vals, bins=18, color="#0284c7", edgecolor="white", alpha=0.85)
        ax.axvline(vals.mean(), color="#dc2626", linestyle="--", linewidth=1.3, label="Mean")
        ax.set_title(f"{FEATURE_META[feat]['label']} ({FEATURE_META[feat]['unit']})", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)
    fig.suptitle(
        f"Distribution of Soil & Climate Features Across {len(df):,} Samples ({df[TARGET_COLUMN].nunique()} Crops)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    generated["feature_distributions"] = _save_figure(fig, output_dir / "feature_distributions.png")

    return generated


if __name__ == "__main__":
    paths = generate_report_figures()
    for key, path in paths.items():
        print(f"Saved {key}: {path}")
