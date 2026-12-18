"""Agronomic crop catalog, feature metadata, and presets derived from the 57-crop dataset."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_dataset.csv"

NUMERIC_FEATURES: List[str] = [
    "N",
    "P",
    "K",
    "SOIL_PH",
    "TEMP",
    "RELATIVE_HUMIDITY",
]

CATEGORICAL_FEATURES: List[str] = [
    "SOIL",
    "SEASON",
    "WATER_SOURCE",
    "SOWN",
]

FEATURE_NAMES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "CROPS"

FEATURE_META: Dict[str, Dict[str, Any]] = {
    "N": {
        "label": "Nitrogen (N)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 220.0,
        "step": 1.0,
        "default": 90.0,
        "description": "Nitrogen content in soil",
    },
    "P": {
        "label": "Phosphorus (P)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 120.0,
        "step": 1.0,
        "default": 50.0,
        "description": "Phosphorus content in soil",
    },
    "K": {
        "label": "Potassium (K)",
        "unit": "kg/ha",
        "min": 0.0,
        "max": 170.0,
        "step": 1.0,
        "default": 50.0,
        "description": "Potassium content in soil",
    },
    "SOIL_PH": {
        "label": "Soil pH",
        "unit": "pH",
        "min": 4.0,
        "max": 9.5,
        "step": 0.1,
        "default": 6.6,
        "description": "Soil acidity or alkalinity",
    },
    "TEMP": {
        "label": "Temperature",
        "unit": "°C",
        "min": 4.0,
        "max": 48.0,
        "step": 0.5,
        "default": 26.0,
        "description": "Ambient growing temperature",
    },
    "RELATIVE_HUMIDITY": {
        "label": "Relative Humidity",
        "unit": "%",
        "min": 10.0,
        "max": 100.0,
        "step": 1.0,
        "default": 72.0,
        "description": "Average relative humidity",
    },
}

CATEGORICAL_META: Dict[str, Dict[str, Any]] = {
    "SOIL": {"label": "Soil Type", "default": "alluvial soil"},
    "SEASON": {"label": "Cropping Season", "default": "kharif"},
    "WATER_SOURCE": {"label": "Water Source", "default": "irrigated"},
    "SOWN": {"label": "Sowing Month", "default": "Jun"},
}

CROP_CATEGORY_MAP: Dict[str, str] = {
    # Cereals & Millets
    "rice": "Cereal & Millet",
    "maize": "Cereal & Millet",
    "wheat": "Cereal & Millet",
    "sorghum": "Cereal & Millet",
    "pearl millet": "Cereal & Millet",
    "ragi": "Cereal & Millet",
    "kudiraivali": "Cereal & Millet",
    "panivaragu": "Cereal & Millet",
    "samai": "Cereal & Millet",
    "thinai": "Cereal & Millet",
    "varagu": "Cereal & Millet",
    # Pulses & Legumes
    "bengalgram": "Pulse & Legume",
    "blackgram": "Pulse & Legume",
    "cluster bean": "Pulse & Legume",
    "cowpea": "Pulse & Legume",
    "french bean": "Pulse & Legume",
    "greengram": "Pulse & Legume",
    "horsegram": "Pulse & Legume",
    "peas": "Pulse & Legume",
    "redgram": "Pulse & Legume",
    "soyabean": "Pulse & Legume",
    "vegetable cowpea": "Pulse & Legume",
    # Vegetables
    "annual moringa": "Vegetable",
    "bhendi": "Vegetable",
    "brinjal": "Vegetable",
    "cabbage": "Vegetable",
    "capsicum": "Vegetable",
    "cauliflower": "Vegetable",
    "chillies": "Vegetable",
    "onion": "Vegetable",
    "small onion": "Vegetable",
    "tomato": "Vegetable",
    # Gourds & Cucurbits
    "ash gourd": "Gourd & Cucurbit",
    "bitter gourd": "Gourd & Cucurbit",
    "bottle gourd": "Gourd & Cucurbit",
    "chowchow": "Gourd & Cucurbit",
    "cucumber": "Gourd & Cucurbit",
    "pumpkin": "Gourd & Cucurbit",
    "ribbed gourd": "Gourd & Cucurbit",
    "snake gourd": "Gourd & Cucurbit",
    "tinda": "Gourd & Cucurbit",
    # Fruits & Melons
    "muskmelon": "Fruit & Melon",
    "watermelon": "Fruit & Melon",
    # Roots & Tubers
    "beetroot": "Root & Tuber",
    "carrot": "Root & Tuber",
    "elephant foot yam": "Root & Tuber",
    "radish": "Root & Tuber",
    "sugarbeet": "Root & Tuber",
    "sweet potato": "Root & Tuber",
    "tapoica": "Root & Tuber",
    # Oilseeds
    "castor": "Oilseed",
    "gingely": "Oilseed",
    "groundnut": "Oilseed",
    "sunflower": "Oilseed",
    # Fiber & Cash Crops
    "cotton": "Fiber & Cash Crop",
    "jute": "Fiber & Cash Crop",
    "sugarcane": "Fiber & Cash Crop",
}


def build_crops_catalog(data_path: Path = DEFAULT_DATA_PATH) -> Dict[str, Dict[str, Any]]:
    """Build per-crop agronomic profiles and categorical metadata from the 57-crop dataset."""
    df = pd.read_csv(data_path)
    catalog: Dict[str, Dict[str, Any]] = {}

    for crop_key, group in df.groupby(TARGET_COLUMN, sort=True):
        crop_str = str(crop_key)
        ranges: Dict[str, tuple[float, float, float]] = {}
        for feat in NUMERIC_FEATURES:
            s = group[feat].astype(float)
            ranges[feat] = (
                round(float(s.min()), 2),
                round(float(s.median()), 2),
                round(float(s.max()), 2),
            )

        soils = sorted(group["SOIL"].astype(str).unique().tolist())
        seasons = sorted(group["SEASON"].astype(str).unique().tolist())
        water_sources = sorted(group["WATER_SOURCE"].astype(str).unique().tolist())
        sown_months = sorted(group["SOWN"].astype(str).unique().tolist())
        category = CROP_CATEGORY_MAP.get(crop_str, "Crop")

        display_name = crop_str.title()
        summary = (
            f"{category} grown across {', '.join(s.title() for s in seasons)} season(s) "
            f"({', '.join(water_sources)}), suited to {', '.join(soils[:3])}"
            f"{'...' if len(soils) > 3 else ''}."
        )

        catalog[crop_str] = {
            "display_name": display_name,
            "category": category,
            "season": " / ".join(s.title() for s in seasons),
            "seasons": seasons,
            "water_need": " / ".join(w.title() for w in water_sources),
            "water_sources": water_sources,
            "soil_type": ", ".join(s.title() for s in soils[:3]),
            "soil_types": soils,
            "sown_months": sown_months,
            "summary": summary,
            "ranges": ranges,
            "sample_count": int(len(group)),
        }

    return catalog


@lru_cache(maxsize=4)
def get_crops_catalog(data_path: str | None = None) -> Dict[str, Dict[str, Any]]:
    path = Path(data_path) if data_path else DEFAULT_DATA_PATH
    return build_crops_catalog(path)


@lru_cache(maxsize=4)
def get_categorical_options(data_path: str | None = None) -> Dict[str, List[str]]:
    path = Path(data_path) if data_path else DEFAULT_DATA_PATH
    df = pd.read_csv(path, usecols=CATEGORICAL_FEATURES)
    return {
        col: sorted(df[col].astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }


PRESETS: List[Dict[str, Any]] = [
    {
        "id": "kharif_rice",
        "name": "Kharif Paddy Alluvial",
        "region": "Monsoon Irrigated Plains",
        "values": {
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
        },
    },
    {
        "id": "rabi_wheat",
        "name": "Rabi Wheat Loam",
        "region": "Cool Winter Belt",
        "values": {
            "N": 110.0,
            "P": 55.0,
            "K": 45.0,
            "SOIL_PH": 6.8,
            "TEMP": 18.0,
            "RELATIVE_HUMIDITY": 58.0,
            "SOIL": "loamy soil",
            "SEASON": "rabi",
            "WATER_SOURCE": "irrigated",
            "SOWN": "Nov",
        },
    },
    {
        "id": "black_cotton",
        "name": "Black Cotton Belt",
        "region": "Semi-Arid Rainfed Plateau",
        "values": {
            "N": 115.0,
            "P": 45.0,
            "K": 35.0,
            "SOIL_PH": 7.2,
            "TEMP": 29.0,
            "RELATIVE_HUMIDITY": 65.0,
            "SOIL": "black cotton soil",
            "SEASON": "kharif",
            "WATER_SOURCE": "rainfed",
            "SOWN": "Jun",
        },
    },
    {
        "id": "zaid_watermelon",
        "name": "Zaid Melon Sandy",
        "region": "Warm Summer Riverbed",
        "values": {
            "N": 100.0,
            "P": 25.0,
            "K": 50.0,
            "SOIL_PH": 6.5,
            "TEMP": 31.0,
            "RELATIVE_HUMIDITY": 78.0,
            "SOIL": "sandy loamy soil",
            "SEASON": "zaid",
            "WATER_SOURCE": "irrigated",
            "SOWN": "Mar",
        },
    },
    {
        "id": "veg_tomato",
        "name": "Red Loam Vegetable Bed",
        "region": "Intensive Horticulture",
        "values": {
            "N": 115.0,
            "P": 70.0,
            "K": 90.0,
            "SOIL_PH": 6.4,
            "TEMP": 24.5,
            "RELATIVE_HUMIDITY": 74.0,
            "SOIL": "red loamy soil",
            "SEASON": "rabi",
            "WATER_SOURCE": "irrigated",
            "SOWN": "Oct",
        },
    },
]
