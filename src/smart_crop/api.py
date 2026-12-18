"""FastAPI application serving 57-crop recommendations, model metrics, EDA, and the web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Dict

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from smart_crop.crops_catalog import (
    CATEGORICAL_FEATURES,
    CATEGORICAL_META,
    FEATURE_META,
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    PRESETS,
    get_categorical_options,
    get_crops_catalog,
)
from smart_crop.recommender import CropRecommender
from smart_crop.visualizer import DEFAULT_FIGURES_DIR, compute_eda_payload, generate_report_figures

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = PROJECT_ROOT / "static"

recommender = CropRecommender()
_eda_cache: Dict[str, Any] | None = None


def _get_eda() -> Dict[str, Any]:
    global _eda_cache
    if _eda_cache is None:
        _eda_cache = compute_eda_payload()
    return _eda_cache


class RecommendationRequest(BaseModel):
    N: float = Field(..., ge=0.0, le=220.0, description="Nitrogen (kg/ha)")
    P: float = Field(..., ge=0.0, le=120.0, description="Phosphorus (kg/ha)")
    K: float = Field(..., ge=0.0, le=170.0, description="Potassium (kg/ha)")
    SOIL_PH: float = Field(..., ge=4.0, le=9.5, description="Soil pH")
    TEMP: float = Field(..., ge=4.0, le=48.0, description="Temperature (°C)")
    RELATIVE_HUMIDITY: float = Field(..., ge=10.0, le=100.0, description="Relative Humidity (%)")
    SOIL: str = Field(default="alluvial soil", description="Soil type")
    SEASON: str = Field(default="kharif", description="Cropping season")
    WATER_SOURCE: str = Field(default="irrigated", description="Water source")
    SOWN: str = Field(default="Jun", description="Sowing month")
    top_k: int = Field(default=3, ge=1, le=5, description="Number of crops to return")
    model_name: str | None = Field(
        default=None,
        description="ML model to use (e.g. 'Random Forest', 'Decision Tree', 'Gaussian Naive Bayes')",
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    recommender.ensure_loaded()
    _get_eda()
    if not (DEFAULT_FIGURES_DIR / "confusion_matrix.png").exists():
        generate_report_figures()
    yield


app = FastAPI(
    title="Smart Crop Recommendation System (57 Crops)",
    description="ML-powered 57-crop selection, agronomic fit scoring, data visualization, and fertilizer advisory API.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

DEFAULT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=str(DEFAULT_FIGURES_DIR)), name="figures")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    metrics = recommender.get_metrics()
    return {
        "status": "ok",
        "model": metrics["best_model"],
        "available_models": recommender.get_available_models(),
        "num_crops": metrics["dataset"]["num_crops"],
    }


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    metrics = recommender.get_metrics()
    return {
        "default_model": metrics["best_model"],
        "available_models": recommender.get_available_models(),
    }


@app.get("/api/features")
def get_features() -> Dict[str, Any]:
    cat_options = get_categorical_options()
    categorical = {
        col: {
            "label": CATEGORICAL_META[col]["label"],
            "default": CATEGORICAL_META[col]["default"],
            "options": cat_options[col],
        }
        for col in CATEGORICAL_FEATURES
    }
    return {
        "order": NUMERIC_FEATURES,
        "numeric_order": NUMERIC_FEATURES,
        "categorical_order": CATEGORICAL_FEATURES,
        "features": FEATURE_META,
        "categorical": categorical,
    }


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    return {"presets": PRESETS}


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    return recommender.get_metrics()


@app.get("/api/eda")
def get_eda() -> Dict[str, Any]:
    return _get_eda()


@app.get("/api/figures")
def list_figures() -> Dict[str, Any]:
    if not (DEFAULT_FIGURES_DIR / "confusion_matrix.png").exists():
        generate_report_figures()
    files = sorted(p.name for p in DEFAULT_FIGURES_DIR.glob("*.png"))
    return {
        "figures": [
            {
                "name": name,
                "title": name.replace(".png", "").replace("_", " ").title(),
                "url": f"/figures/{name}",
            }
            for name in files
        ]
    }


@app.get("/api/crops")
def list_crops(season: Annotated[str | None, Query()] = None) -> Dict[str, Any]:
    catalog = get_crops_catalog()
    crops = []
    for key, profile in catalog.items():
        if season and season.lower() not in profile["season"].lower():
            continue
        crops.append(
            {
                "id": key,
                "display_name": profile["display_name"],
                "category": profile["category"],
                "season": profile["season"],
                "water_need": profile["water_need"],
                "soil_type": profile["soil_type"],
                "sown_months": ", ".join(profile["sown_months"]),
                "summary": profile["summary"],
                "ranges": profile["ranges"],
            }
        )
    return {"count": len(crops), "crops": crops}


@app.post("/api/recommend")
def recommend_crop(payload: RecommendationRequest) -> Dict[str, Any]:
    features: Dict[str, Any] = {name: getattr(payload, name) for name in FEATURE_NAMES}
    try:
        return recommender.recommend(
            features, top_k=payload.top_k, model_name=payload.model_name
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
