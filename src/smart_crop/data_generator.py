"""Dataset loading and synthetic sampling helper grounded in the 57-crop catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from smart_crop.crops_catalog import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    get_crops_catalog,
)


def generate_crop_dataset(
    samples_per_crop: int = 100,
    seed: int = 42,
    output_path: Optional[Path] = None,
    source_path: Path = DEFAULT_DATA_PATH,
) -> pd.DataFrame:
    """Sample or synthesize a balanced 57-crop dataset matching cleaned_dataset.csv schema."""
    rng = np.random.default_rng(seed)
    catalog = get_crops_catalog(str(source_path))
    rows = []

    for crop_key, profile in catalog.items():
        ranges = profile["ranges"]
        crop_data: dict[str, object] = {}

        for feature in NUMERIC_FEATURES:
            low, optimal, high = ranges[feature]
            spread = max((high - low) / 4.2, 1e-3)
            values = rng.normal(loc=optimal, scale=spread, size=samples_per_crop)
            values = np.clip(values, low, high)
            crop_data[feature] = np.round(values, 1)

        crop_data["SOIL"] = rng.choice(profile["soil_types"], size=samples_per_crop)
        crop_data["SEASON"] = rng.choice(profile["seasons"], size=samples_per_crop)
        crop_data["WATER_SOURCE"] = rng.choice(profile["water_sources"], size=samples_per_crop)
        crop_data["SOWN"] = rng.choice(profile["sown_months"], size=samples_per_crop)
        crop_data[TARGET_COLUMN] = [crop_key] * samples_per_crop
        rows.append(pd.DataFrame(crop_data))

    df = pd.concat(rows, ignore_index=True)[FEATURE_NAMES + [TARGET_COLUMN]]
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    source_df = pd.read_csv(DEFAULT_DATA_PATH)
    print(
        f"Loaded complete dataset: {len(source_df)} rows across "
        f"{source_df[TARGET_COLUMN].nunique()} crops -> {DEFAULT_DATA_PATH}"
    )
