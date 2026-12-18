# Smart Crop Recommendation System (AgroSense AI — 57 Crops)

An end-to-end machine learning, data visualization, and agronomic advisory web application trained on **57,000 agricultural records across 57 crop varieties**.

## Features

- **57-Crop ML Recommendation Engine**: Evaluates **Random Forest**, **Decision Tree**, **Extra Trees**, and **Gaussian Naive Bayes** using 5-fold stratified cross-validation + 80/20 holdout evaluation across **57 crops** (1,000 samples per crop; 10 input features: `N`, `P`, `K`, `SOIL_PH`, `TEMP`, `RELATIVE_HUMIDITY`, `SOIL`, `SEASON`, `WATER_SOURCE`, `SOWN`).
- **Live Model Switcher**: Toggle directly in the top navigation bar between **Random Forest**, **Decision Tree**, and **Gaussian Naive Bayes**.
- **Top-3 Ranked Matches**: Returns calibrated probability scores, agronomic fit scores, soil health index, radar comparison, and crop profiles.
- **Interactive Data Visualizations**:
  - **Data Visualizations Tab**: Feature distribution histograms + summary statistics, 6×6 Pearson correlation matrix heatmap, interactive 2D feature cluster scatter plot across 8 crop categories, and downloadable Matplotlib report figures.
  - **Model Analytics Tab**: Grouped model comparison chart, 57×57 holdout confusion matrix heatmap, feature importance ranking across all 10 features, and per-crop F1 grid for all 57 crops.
- **Fertilizer & Soil Amendment Plan**: Generates actionable N-P-K and `SOIL_PH` correction advice tailored to the primary recommended crop.

## Project Structure

```text
smart_crop_recommendation/
├── data/                       # Complete 57-crop dataset (cleaned_dataset.csv, 57,000 rows)
├── models/                     # Persisted multi-model bundle & metrics.json
├── reports/figures/            # Generated Matplotlib PNG charts for report & viva
├── src/smart_crop/
│   ├── crops_catalog.py        # Dynamic 57-crop agronomic catalog, 10 features, & presets
│   ├── data_generator.py       # Schema-compatible dataset helper
│   ├── trainer.py              # ColumnTransformer + 4-model training & 57x57 evaluation
│   ├── visualizer.py           # EDA stats payload & Matplotlib PNG figure generator
│   ├── recommender.py          # Inference, fit scoring, & fertilizer advisory engine
│   └── api.py                  # FastAPI backend, /api/eda, /api/figures, & static UI server
├── static/                     # Responsive HTML/CSS/JS dashboard + SVG charts
├── tests/test_pipeline.py      # Unit & FastAPI integration tests
├── open_in_antigravity_ide.bat # Opens project folder directly in Antigravity IDE
├── run_server.bat              # Starts FastAPI web server on http://127.0.0.1:8000
├── REPORT.md                   # Complete 4-chapter academic project report
├── pyproject.toml
└── requirements.txt
```

## Quick Start

1. Train models on `data/cleaned_dataset.csv` and export Matplotlib report charts:
   ```powershell
   $env:PYTHONPATH = "src"
   .\.venv\Scripts\python.exe -m smart_crop.trainer
   .\.venv\Scripts\python.exe -m smart_crop.visualizer
   ```

2. Run tests:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

3. Start the web server (or double-click `run_server.bat`):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn smart_crop.api:app --app-dir src --host 127.0.0.1 --port 8000
   ```
   Then open **http://127.0.0.1:8000** in your browser.
