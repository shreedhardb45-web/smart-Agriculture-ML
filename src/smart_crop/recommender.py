"""Crop inference, agronomic fit explanation, and fertilizer advisory engine for 57 crops."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from smart_crop.crops_catalog import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    FEATURE_META,
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    get_crops_catalog,
)
from smart_crop.trainer import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, train_and_evaluate


def _normalize_feature(feature: str, value: float) -> float:
    """Normalize a numeric feature value onto a 0-100 scale using global bounds."""
    spec = FEATURE_META[feature]
    span = spec["max"] - spec["min"]
    if span <= 0:
        return 50.0
    pct = ((value - spec["min"]) / span) * 100.0
    return round(float(np.clip(pct, 0.0, 100.0)), 1)


def _compute_parameter_fit(
    feature: str, value: float, bounds: tuple[float, float, float]
) -> Dict[str, Any]:
    """Evaluate how well a single numeric measurement fits a crop's ideal range."""
    low, optimal, high = bounds
    spec = FEATURE_META[feature]
    half_span = max((high - low) / 2.0, 1e-3)

    if low <= value <= high:
        status = "optimal"
        dist = abs(value - optimal) / half_span
        score = max(75.0, 100.0 - dist * 25.0)
    elif value < low:
        status = "low"
        dist = (low - value) / half_span
        score = max(0.0, 70.0 - dist * 45.0)
    else:
        status = "high"
        dist = (value - high) / half_span
        score = max(0.0, 70.0 - dist * 45.0)

    return {
        "feature": feature,
        "label": spec["label"],
        "unit": spec["unit"],
        "value": round(float(value), 2),
        "min": low,
        "optimal": optimal,
        "max": high,
        "status": status,
        "fit_score": round(float(score), 1),
        "delta_from_optimal": round(float(value - optimal), 2),
    }


def generate_fertilizer_advice(
    inputs: Dict[str, Any],
    target_crop: str,
    catalog: Dict[str, Dict[str, Any]] | None = None,
) -> List[Dict[str, str]]:
    """Generate actionable N-P-K and SOIL_PH amendment advice for a target crop."""
    crops_map = catalog or get_crops_catalog()
    profile = crops_map[target_crop]
    ranges = profile["ranges"]
    advice: List[Dict[str, str]] = []

    nutrient_guides = {
        "N": {
            "name": "Nitrogen (N)",
            "low": "Apply split doses of Urea (46% N) or nitrogen-rich Vermicompost; consider green manuring with legumes.",
            "high": "Hold off synthetic nitrogen fertilizers and incorporate high-carbon organic mulch to prevent excessive leafy growth.",
            "optimal": "Nitrogen levels align well with crop demand; maintain with standard basal + top-dress schedule.",
        },
        "P": {
            "name": "Phosphorus (P)",
            "low": "Incorporate Single Superphosphate (SSP), Diammonium Phosphate (DAP), or Bone Meal near the root zone.",
            "high": "Avoid phosphate fertilizers this cycle; excess phosphorus can lock out zinc and iron uptake.",
            "optimal": "Phosphorus availability is within the optimal window for root establishment and flowering.",
        },
        "K": {
            "name": "Potassium (K)",
            "low": "Supplement with Muriate of Potash (MOP), Sulfate of Potash (SOP), or wood ash / compost.",
            "high": "Skip potash applications this season and maintain balanced calcium and magnesium availability.",
            "optimal": "Potassium levels support strong stalk strength, water regulation, and harvest quality.",
        },
    }

    for nutrient, guide in nutrient_guides.items():
        low, opt, high = ranges[nutrient]
        val = float(inputs[nutrient])
        if val < low:
            deficit = round(opt - val, 1)
            advice.append(
                {
                    "parameter": guide["name"],
                    "status": "deficient",
                    "summary": f"Below ideal range ({val} vs. {low}–{high} kg/ha; ~{deficit} kg/ha below median target).",
                    "action": guide["low"],
                }
            )
        elif val > high:
            excess = round(val - opt, 1)
            advice.append(
                {
                    "parameter": guide["name"],
                    "status": "excess",
                    "summary": f"Above ideal range ({val} vs. {low}–{high} kg/ha; ~{excess} kg/ha above median target).",
                    "action": guide["high"],
                }
            )
        else:
            advice.append(
                {
                    "parameter": guide["name"],
                    "status": "optimal",
                    "summary": f"In optimal range ({val} within {low}–{high} kg/ha).",
                    "action": guide["optimal"],
                }
            )

    ph_low, ph_opt, ph_high = ranges["SOIL_PH"]
    ph_val = float(inputs["SOIL_PH"])
    if ph_val < ph_low:
        advice.append(
            {
                "parameter": "Soil pH",
                "status": "acidic",
                "summary": f"Soil is too acidic ({ph_val} vs. ideal {ph_low}–{ph_high}).",
                "action": f"Apply Agricultural Limestone (CaCO3) or Dolomite 2–3 weeks before sowing to raise pH toward {ph_opt}.",
            }
        )
    elif ph_val > ph_high:
        advice.append(
            {
                "parameter": "Soil pH",
                "status": "alkaline",
                "summary": f"Soil is too alkaline ({ph_val} vs. ideal {ph_low}–{ph_high}).",
                "action": f"Incorporate Gypsum, Elemental Sulfur, or organic compost to gradually lower pH toward {ph_opt}.",
            }
        )
    else:
        advice.append(
            {
                "parameter": "Soil pH",
                "status": "optimal",
                "summary": f"Balanced pH ({ph_val} within {ph_low}–{ph_high}).",
                "action": "Maintain soil buffering capacity with regular organic matter additions.",
            }
        )

    return advice


class CropRecommender:
    """Loads the trained 57-crop ML bundle and produces ranked recommendations."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metrics_path: Path = DEFAULT_METRICS_PATH,
        data_path: Path = DEFAULT_DATA_PATH,
    ) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.data_path = data_path
        self._bundle: Dict[str, Any] | None = None
        self._metrics: Dict[str, Any] | None = None
        self._catalog: Dict[str, Dict[str, Any]] | None = None

    def ensure_loaded(self) -> None:
        """Load trained artifacts and crop catalog from disk."""
        if not self.model_path.exists() or not self.metrics_path.exists():
            train_and_evaluate(
                data_path=self.data_path,
                model_path=self.model_path,
                metrics_path=self.metrics_path,
            )
        if self._bundle is None:
            self._bundle = joblib.load(self.model_path)
        if self._metrics is None:
            self._metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        if self._catalog is None:
            self._catalog = get_crops_catalog(str(self.data_path))

    def get_metrics(self) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self._metrics is not None
        return self._metrics

    def get_available_models(self) -> List[str]:
        self.ensure_loaded()
        assert self._bundle is not None
        models_map = self._bundle.get("models")
        if isinstance(models_map, dict) and models_map:
            return list(models_map.keys())
        return [str(self._bundle["model_name"])]

    def recommend(
        self,
        inputs: Dict[str, Any],
        top_k: int = 3,
        model_name: str | None = None,
    ) -> Dict[str, Any]:
        """Predict top-k suitable crops and return explanations and soil advice."""
        self.ensure_loaded()
        assert self._bundle is not None and self._catalog is not None

        default_name = str(self._bundle["model_name"])
        chosen_name = model_name or default_name
        models_map = self._bundle.get("models")
        if isinstance(models_map, dict) and models_map:
            if chosen_name not in models_map:
                raise ValueError(
                    f"Unknown model '{chosen_name}'. Available: {list(models_map.keys())}"
                )
            model = models_map[chosen_name]
        else:
            if chosen_name != default_name:
                raise ValueError(f"Model '{chosen_name}' is not available in bundle.")
            model = self._bundle["model"]

        feature_names: List[str] = self._bundle["feature_names"]
        classes: List[str] = list(getattr(model, "classes_", self._bundle["classes"]))

        row_dict: Dict[str, Any] = {}
        for name in feature_names:
            row_dict[name] = (
                float(inputs[name]) if name in NUMERIC_FEATURES else str(inputs[name])
            )
        row_df = pd.DataFrame([row_dict])
        probs = model.predict_proba(row_df)[0]

        ranked_indices = np.argsort(probs)[::-1][:top_k]
        recommendations = []

        for rank, idx in enumerate(ranked_indices, start=1):
            crop_key = str(classes[idx])
            confidence = round(float(probs[idx]) * 100.0, 2)
            profile = self._catalog[crop_key]
            param_fits = [
                _compute_parameter_fit(feat, float(inputs[feat]), profile["ranges"][feat])
                for feat in NUMERIC_FEATURES
            ]
            avg_fit = round(float(np.mean([p["fit_score"] for p in param_fits])), 1)

            radar = [
                {
                    "feature": feat,
                    "label": FEATURE_META[feat]["label"].split(" (")[0],
                    "user": _normalize_feature(feat, float(inputs[feat])),
                    "optimal": _normalize_feature(feat, profile["ranges"][feat][1]),
                }
                for feat in NUMERIC_FEATURES
            ]

            context_matches = {
                "soil_match": str(inputs["SOIL"]) in profile["soil_types"],
                "season_match": str(inputs["SEASON"]) in profile["seasons"],
                "water_match": str(inputs["WATER_SOURCE"]) in profile["water_sources"],
                "sown_match": str(inputs["SOWN"]) in profile["sown_months"],
            }

            recommendations.append(
                {
                    "rank": rank,
                    "crop": crop_key,
                    "display_name": profile["display_name"],
                    "confidence": confidence,
                    "agronomic_fit": avg_fit,
                    "category": profile["category"],
                    "season": profile["season"],
                    "water_need": profile["water_need"],
                    "soil_type": profile["soil_type"],
                    "sown_months": ", ".join(profile["sown_months"]),
                    "summary": profile["summary"],
                    "parameter_fits": param_fits,
                    "context_matches": context_matches,
                    "radar_comparison": radar,
                }
            )

        primary_crop = recommendations[0]["crop"]
        fertilizer_plan = generate_fertilizer_advice(inputs, primary_crop, catalog=self._catalog)

        soil_score = round(
            float(
                np.mean(
                    [
                        fit["fit_score"]
                        for fit in recommendations[0]["parameter_fits"]
                        if fit["feature"] in {"N", "P", "K", "SOIL_PH"}
                    ]
                )
            ),
            1,
        )

        formatted_inputs: Dict[str, Any] = {
            feat: (round(float(inputs[feat]), 2) if feat in NUMERIC_FEATURES else str(inputs[feat]))
            for feat in feature_names
        }

        return {
            "model_used": chosen_name,
            "available_models": self.get_available_models(),
            "inputs": formatted_inputs,
            "soil_health_score": soil_score,
            "recommendations": recommendations,
            "fertilizer_advice": fertilizer_plan,
        }
