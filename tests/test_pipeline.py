"""End-to-end tests for the 57-crop dataset, training, visualizations, recommender, and API."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from smart_crop.api import (
    RecommendationRequest,
    app,
    get_eda,
    get_features,
    get_metrics,
    get_presets,
    health_check,
    list_crops,
    list_figures,
    list_models,
    recommend_crop,
    recommender,
    serve_index,
)
from smart_crop.crops_catalog import (
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    get_crops_catalog,
)
from smart_crop.data_generator import generate_crop_dataset
from smart_crop.recommender import CropRecommender, generate_fertilizer_advice
from smart_crop.trainer import train_and_evaluate
from smart_crop.visualizer import compute_eda_payload, generate_report_figures


def test_generate_dataset_shape_and_57_crops(tmp_path: Path) -> None:
    catalog = get_crops_catalog()
    assert len(catalog) == 57

    out_csv = tmp_path / "crops_57.csv"
    df = generate_crop_dataset(samples_per_crop=10, seed=7, output_path=out_csv)

    assert out_csv.exists()
    assert len(df) == 10 * 57
    assert list(df.columns) == FEATURE_NAMES + [TARGET_COLUMN]
    assert df[TARGET_COLUMN].nunique() == 57
    assert not df.isna().any().any()


def test_training_and_recommendation_pipeline(tmp_path: Path) -> None:
    data_path = tmp_path / "crop_data.csv"
    model_path = tmp_path / "crop_model.joblib"
    metrics_path = tmp_path / "metrics.json"

    generate_crop_dataset(samples_per_crop=25, seed=42, output_path=data_path)
    metrics = train_and_evaluate(
        data_path=data_path,
        model_path=model_path,
        metrics_path=metrics_path,
        seed=42,
        cv_splits=3,
        n_estimators=25,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert metrics["dataset"]["num_crops"] == 57
    assert metrics["leaderboard"][0]["test_accuracy"] >= 85.0
    assert "test_precision" in metrics["leaderboard"][0]
    assert "test_recall" in metrics["leaderboard"][0]
    assert len(metrics["confusion_matrix"]["labels"]) == 57

    rec_engine = CropRecommender(
        model_path=model_path, metrics_path=metrics_path, data_path=data_path
    )
    rice_sample = {
        "N": 90.0,
        "P": 50.0,
        "K": 50.0,
        "SOIL_PH": 6.6,
        "TEMP": 28.0,
        "RELATIVE_HUMIDITY": 72.0,
        "SOIL": "alluvial soil",
        "SEASON": "kharif",
        "WATER_SOURCE": "irrigated",
        "SOWN": "Jun",
    }
    result = rec_engine.recommend(rice_sample, top_k=3)

    assert len(result["recommendations"]) == 3
    assert result["recommendations"][0]["crop"] in get_crops_catalog()
    assert len(result["fertilizer_advice"]) == 4

    dt_result = rec_engine.recommend(rice_sample, top_k=3, model_name="Decision Tree")
    assert dt_result["model_used"] == "Decision Tree"

    nb_result = rec_engine.recommend(rice_sample, top_k=3, model_name="Gaussian Naive Bayes")
    assert nb_result["model_used"] == "Gaussian Naive Bayes"


def test_eda_and_matplotlib_figure_generation(tmp_path: Path) -> None:
    data_path = tmp_path / "crop_data.csv"
    metrics_path = tmp_path / "metrics.json"
    fig_dir = tmp_path / "figures"

    generate_crop_dataset(samples_per_crop=15, seed=42, output_path=data_path)
    train_and_evaluate(
        data_path=data_path,
        model_path=tmp_path / "m.joblib",
        metrics_path=metrics_path,
        cv_splits=3,
        n_estimators=20,
    )

    eda = compute_eda_payload(data_path=data_path, samples_per_crop_scatter=3)
    assert eda["total_samples"] == 15 * 57
    assert eda["num_crops"] == 57
    assert len(eda["correlation_matrix"]["matrix"]) == len(NUMERIC_FEATURES)
    assert set(eda["histograms"].keys()) == set(NUMERIC_FEATURES)
    assert len(eda["scatter_points"]) == 3 * 57

    figs = generate_report_figures(data_path=data_path, metrics_path=metrics_path, output_dir=fig_dir)
    assert len(figs) == 5
    for path_str in figs.values():
        p = Path(path_str)
        assert p.exists()
        assert p.stat().st_size > 1000


def test_fertilizer_advice_flags_deficiency_and_acidity() -> None:
    acidic_low_npk = {
        "N": 10.0,
        "P": 10.0,
        "K": 10.0,
        "SOIL_PH": 4.2,
        "TEMP": 28.0,
        "RELATIVE_HUMIDITY": 72.0,
    }
    advice = generate_fertilizer_advice(acidic_low_npk, "rice")
    statuses = {item["parameter"]: item["status"] for item in advice}

    assert statuses["Nitrogen (N)"] == "deficient"
    assert statuses["Phosphorus (P)"] == "deficient"
    assert statuses["Potassium (K)"] == "deficient"
    assert statuses["Soil pH"] == "acidic"


def test_fastapi_routes_and_validation() -> None:
    recommender.ensure_loaded()

    route_paths = {route.path for route in app.routes}
    assert {
        "/",
        "/api/health",
        "/api/models",
        "/api/features",
        "/api/presets",
        "/api/metrics",
        "/api/eda",
        "/api/figures",
        "/api/crops",
        "/api/recommend",
    }.issubset(route_paths)

    index_resp = serve_index()
    index_path = Path(index_resp.path)
    assert index_path.exists()
    assert "AgroSense AI" in index_path.read_text(encoding="utf-8")

    health = health_check()
    assert health["status"] == "ok"
    assert health["num_crops"] == 57
    assert "Decision Tree" in health["available_models"]
    assert "Gaussian Naive Bayes" in health["available_models"]

    models_res = list_models()
    assert "Random Forest" in models_res["available_models"]

    features = get_features()
    assert features["order"] == NUMERIC_FEATURES
    assert len(features["categorical_order"]) == 4

    presets = get_presets()
    assert len(presets["presets"]) >= 5

    all_crops = list_crops()
    assert all_crops["count"] == 57

    kharif_crops = list_crops(season="kharif")
    assert kharif_crops["count"] == 19

    metrics_res = get_metrics()
    assert metrics_res["dataset"]["num_crops"] == 57
    assert len(metrics_res["confusion_matrix"]["labels"]) == 57
    assert len(metrics_res["feature_importances"]) == len(FEATURE_NAMES)

    eda_res = get_eda()
    assert eda_res["num_crops"] == 57
    assert "correlation_matrix" in eda_res

    figs_res = list_figures()
    assert len(figs_res["figures"]) >= 5

    req = RecommendationRequest(
        N=115.0,
        P=45.0,
        K=35.0,
        SOIL_PH=7.2,
        TEMP=29.0,
        RELATIVE_HUMIDITY=65.0,
        SOIL="black cotton soil",
        SEASON="kharif",
        WATER_SOURCE="rainfed",
        SOWN="Jun",
        top_k=3,
    )
    body = recommend_crop(req)
    assert len(body["recommendations"]) == 3

    dt_req = RecommendationRequest(
        N=115.0,
        P=45.0,
        K=35.0,
        SOIL_PH=7.2,
        TEMP=29.0,
        RELATIVE_HUMIDITY=65.0,
        SOIL="black cotton soil",
        SEASON="kharif",
        WATER_SOURCE="rainfed",
        SOWN="Jun",
        top_k=3,
        model_name="Decision Tree",
    )
    dt_body = recommend_crop(dt_req)
    assert dt_body["model_used"] == "Decision Tree"

    bad_model_req = RecommendationRequest(
        N=115.0,
        P=45.0,
        K=35.0,
        SOIL_PH=7.2,
        TEMP=29.0,
        RELATIVE_HUMIDITY=65.0,
        model_name="Unknown Model",
    )
    with pytest.raises(HTTPException) as exc_info:
        recommend_crop(bad_model_req)
    assert exc_info.value.status_code == 400

    with pytest.raises(ValidationError):
        RecommendationRequest(
            N=500.0,
            P=45.0,
            K=35.0,
            SOIL_PH=7.2,
            TEMP=29.0,
            RELATIVE_HUMIDITY=65.0,
        )
