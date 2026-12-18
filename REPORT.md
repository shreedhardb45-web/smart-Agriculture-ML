# Smart Crop Recommendation System (AgroSense AI — 57 Crops) — Project Report

---

## Chapter 1 – Introduction

### 1.1 Introduction
Precision agriculture applies soil chemistry, climatic measurements, and seasonal context to improve crop yield, sustainability, and resource efficiency. **AgroSense AI (Smart Crop Recommendation System)** is an end-to-end Machine Learning and web advisory application trained on **57,000 agricultural records covering 57 crop varieties**. Using 10 inputs—Nitrogen (`N`), Phosphorus (`P`), Potassium (`K`), Soil pH (`SOIL_PH`), Temperature (`TEMP`), Relative Humidity (`RELATIVE_HUMIDITY`), Soil Type (`SOIL`), Season (`SEASON`), Water Source (`WATER_SOURCE`), and Sowing Month (`SOWN`)—it recommends the top suitable crops alongside soil health scoring, visual analytics, and fertilizer/pH amendment advice.

### 1.2 Problem Definition
Farmers frequently select crops based on intuition or traditional cycles rather than measured soil fertility, soil type, and climatic parameters. Planting an unsuitable crop results in lower yields, excess chemical fertilizer runoff, and soil nutrient depletion. This problem is formulated as a **57-class supervised classification and agronomic decision-support task**.

### 1.3 Existing System
* Manual crop selection or generic regional advisories that ignore plot-level N-P-K, soil type, and pH variations.
* Small-scale prototypes limited to 22 crops without categorical context (`SOIL`, `SEASON`, `WATER_SOURCE`, `SOWN`).
* **Drawbacks:** Higher risk of crop failure, over/under-fertilization, zero visibility into why a crop is recommended, and limited crop coverage.

### 1.4 Proposed System
A full-stack FastAPI + scikit-learn web application (`src/smart_crop/api.py` + `static/index.html`) that:
* Uses the complete **57-crop, 57,000-row cleaned dataset** (`data/cleaned_dataset.csv`).
* Benchmarks four classifiers (**Random Forest**, **Decision Tree**, **Extra Trees**, and **Gaussian Naïve Bayes**) with a `ColumnTransformer` preprocessing pipeline.
* Allows users to switch live between **Random Forest**, **Decision Tree**, and **Gaussian Naïve Bayes** directly from the top navigation bar.
* Returns **Top-3 ranked crops**, parameter-by-parameter agronomic fit scores, a composite **Soil Health Index (`0–100`)**, interactive radar/EDA charts, and actionable N-P-K and pH fertilizer guidance.

### 1.5 Objectives
1. Integrate the complete 57-crop, 57,000-sample dataset (`data/cleaned_dataset.csv`).
2. Perform data validation, exploratory data analysis (histograms, summary statistics, 6×6 correlation matrix, crop category breakdown), and domain feature engineering.
3. Implement, cross-validate, and compare syllabus supervised ML algorithms (**Decision Tree**, **Gaussian Naïve Bayes**) with tree ensembles (**Random Forest**, **Extra Trees**).
4. Evaluate models using Accuracy, Precision, Recall, Weighted F1-score, and a 57×57 Confusion Matrix, and generate Matplotlib report figures.
5. Deploy a responsive web dashboard with live model switching, data visualizations, 57-crop encyclopedia, and fertilizer/pH recommendations.

### 1.6 Scope of the Project
Covers **57 crops** grouped into 8 agronomic categories (**Cereal & Millet**, **Pulse & Legume**, **Vegetable**, **Gourd & Cucurbit**, **Fruit & Melon**, **Root & Tuber**, **Oilseed**, and **Fiber & Cash Crop**), across **29 soil types**, **3 cropping seasons** (`kharif`, `rabi`, `zaid`), **2 water sources** (`irrigated`, `rainfed`), and **8 sowing months**.

---

## Chapter 2 – System Analysis and Design

### 2.1 System Requirements
Supports complete 57-crop catalog indexing, `ColumnTransformer` preprocessing, multi-model training and persistence, Matplotlib figure export, Pydantic-validated REST inference, and an interactive 4-tab web UI.

### 2.2 Hardware Requirements *(Recommended Development Setup)*
* **Processor:** Dual-core CPU (Intel Core i3 / AMD Ryzen 3 or higher)
* **Memory (RAM):** 4 GB minimum (8 GB recommended for 57,000-row training)
* **Storage:** 500 MB free disk space (virtual environment, 57k-row CSV, model bundle, and report figures)

### 2.3 Software Requirements *(Verified Versions)*
* **Operating System:** Windows
* **Programming Language:** Python `3.12.10`
* **ML & Data Libraries:** `scikit-learn 1.9.1`, `pandas 3.1.1`, `numpy 2.5.5`, `joblib 1.6.0`, `matplotlib 3.11.2`
* **Backend & Validation:** `fastapi 0.165.0`, `uvicorn 0.55.0`, `pydantic 2.14.4`
* **Testing:** `pytest 9.2.0`, `httpx 0.29.0`
* **Frontend & IDE:** HTML5, CSS3, Vanilla JS, SVG charts; Antigravity IDE / modern web browser

### 2.4 Dataset Description
* **File:** `data/cleaned_dataset.csv`
* **Shape:** `57,000` rows × `11` columns (`6` numeric + `4` categorical features + `1` target `CROPS`; `0` null values)
* **Numeric Features:** `N` (`20.0–199.9` kg/ha), `P` (`20.0–100.0` kg/ha), `K` (`20.0–149.9` kg/ha), `SOIL_PH` (`5.0–9.0`), `TEMP` (`5.0–47.0` °C), `RELATIVE_HUMIDITY` (`15.0–100.0` %)
* **Categorical Features:** `SOIL` (29 classes), `SEASON` (`kharif`, `rabi`, `zaid`), `WATER_SOURCE` (`irrigated`, `rainfed`), `SOWN` (8 months)
* **Target (`CROPS`):** 57 balanced crop classes (`1,000` samples per crop)

### 2.5 System Architecture

```mermaid
flowchart TD
    A["data/cleaned_dataset.csv (57,000 Rows, 57 Crops)"] --> B["crops_catalog.py (Dynamic 57-Crop Catalog & Presets)"]
    A --> C["trainer.py (ColumnTransformer + 5-Fold CV + 80/20 Holdout)"]
    C --> D["models/crop_model.joblib (RF, DT, ET, GNB)"]
    C --> E["models/metrics.json"]
    A --> F["visualizer.py (EDA + Matplotlib)"]
    E --> F
    F --> G["reports/figures/*.png"]
    D --> H["recommender.py (Top-3 + Fit + Fertilizer Advice)"]
    B --> H
    E --> H
    H --> I["api.py (FastAPI REST Server)"]
    F --> I
    I --> J["static/ Web UI (4 Tabs + Model Switcher)"]
```

### 2.6 Data Flow Diagram

```mermaid
flowchart LR
    U["User Numeric + Categorical Inputs + Model Choice"] --> V["Pydantic Validation (/api/recommend)"]
    V --> P["ColumnTransformer (Scale/Passthrough + OneHotEncoder)"]
    P --> M["Selected Classifier (RF / Decision Tree / Gaussian NB)"]
    M --> R["Top-3 Probabilities"]
    R --> F["Agronomic Fit & Soil Health Scoring"]
    R --> A["Fertilizer & pH Amendment Advisor"]
    F --> UI["Dashboard Cards, Radar Chart & Advice Grid"]
    A --> UI
```

### 2.7 Dataset Distribution
The dataset contains **1,000 samples for each of the 57 crops** (`45,600` training / `11,400` holdout test via stratified 80/20 split). Feature distributions across all 57,000 rows are exported in `reports/figures/feature_distributions.png` and explored interactively in the **Data Visualizations** tab.

![Feature Distributions](reports/figures/feature_distributions.png)

---

## Chapter 3 – Methodology and Implementation

### 3.1 Methodology Overview
Follows the end-to-end Machine Learning lifecycle: Problem Definition → Dataset Integration (`cleaned_dataset.csv`) → Preprocessing & EDA → Multi-Model Training & 5-Fold Stratified Cross-Validation → Holdout Evaluation & Visualization → FastAPI + Web Deployment.

### 3.2 Data Preprocessing
* Verified zero missing values across all 57,000 rows and 11 columns.
* Built unified `ColumnTransformer` pipelines (`src/smart_crop/trainer.py`): `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for `SOIL`, `SEASON`, `WATER_SOURCE`, and `SOWN`, paired with `StandardScaler()` for Gaussian Naïve Bayes and numeric passthrough for tree-based models.
* Enforced strict Pydantic input range validation in `RecommendationRequest` (`api.py`).

### 3.3 Exploratory Data Analysis
Implemented in `src/smart_crop/visualizer.py`:
* Computed per-feature summary statistics (`min`, `mean`, `median`, `max`, `std`) and 12-bin histogram counts across all 57,000 records.
* Computed the **6×6 Pearson correlation matrix** across numeric soil and climate features.
* Sampled stratified points (`10` per crop = `570` points) for the interactive **2D Feature Cluster Scatter Plot**.

![Correlation Heatmap](reports/figures/correlation_heatmap.png)

### 3.4 Feature Engineering
* **One-Hot Categorical Encoding:** Transforms `SOIL` (29 types), `SEASON`, `WATER_SOURCE`, and `SOWN` into model-ready binary indicators.
* **Min-Max Radar Normalization (`_normalize_feature`):** Maps user inputs and crop median targets onto `[0, 100]`.
* **Agronomic Fit & Soil Health Index:** Evaluates per-feature alignment (`optimal`, `low`, `high`) and averages soil fertility fit across `N`, `P`, `K`, and `SOIL_PH`.

### 3.5 Gaussian Naïve Bayes
Implemented via `Pipeline([("prep", scaled_preprocessor), ("clf", GaussianNB())])`. Serves as a fast probabilistic baseline (`81.96%` test accuracy on mixed numeric + sparse one-hot categorical inputs).

### 3.6 Decision Tree
Implemented via `Pipeline([("prep", tree_preprocessor), ("clf", DecisionTreeClassifier(max_depth=24, random_state=42))])`. Captures non-linear feature interactions across soil type, season, and NPK levels (`98.03%` test accuracy), outperforming Gaussian NB by `+16.07` percentage points on the 57-crop dataset.

### 3.7 Random Forest and Extra Trees
Implemented with `n_estimators=60, max_depth=24` (`RandomForestClassifier` and `ExtraTreesClassifier`). **Random Forest** reduces single-tree variance via bagging and achieves the highest accuracy (`98.50%` test accuracy).

### 3.8 Model Training and Cross-Validation
In `src/smart_crop/trainer.py`:
* Stratified **80/20 train-test split** (`45,600` train, `11,400` test).
* **5-fold `StratifiedKFold` CV** (`random_state=42`) plus holdout evaluation (`accuracy`, weighted `precision`, weighted `recall`, weighted `f1`).
* Fitted all four candidate pipelines on the full 57,000-row dataset and stored them in `models/crop_model.joblib` for live runtime switching.

### 3.9 Web Application Implementation
* **Backend (`src/smart_crop/api.py`):** Exposes `/api/health`, `/api/models`, `/api/features`, `/api/presets`, `/api/metrics`, `/api/eda`, `/api/figures`, `/api/crops`, and `POST /api/recommend`.
* **Frontend (`static/`):** 4 tabs (**Crop Advisor**, **Data Visualizations**, **Model Analytics**, **Crop Encyclopedia**) with 6 numeric sliders, 4 categorical dropdowns, and the top-bar **Model Switcher** (`Random Forest` | `Decision Tree` | `Gaussian Naive Bayes`).
* **Automated Testing (`tests/test_pipeline.py`):** 5 `pytest` tests covering 57-crop schema, training pipeline, Matplotlib export, fertilizer advice, model switching, and API validation.

---

## Chapter 4 – Results and Discussion

### 4.1 Model Performance Comparison

| Model | 5-Fold CV Accuracy | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Best / Default)* | `98.44% (±0.04%)` | **`98.50%`** | **`98.54%`** | **`98.50%`** | **`98.50%`** |
| **Decision Tree** *(Selectable)* | `97.88% (±0.13%)` | `98.03%` | `98.19%` | `98.03%` | `98.01%` |
| **Extra Trees** | `97.38% (±0.06%)` | `97.57%` | `97.73%` | `97.57%` | `97.55%` |
| **Gaussian Naive Bayes** *(Selectable)* | `82.13% (±0.38%)` | `81.96%` | `89.89%` | `81.96%` | `82.16%` |

![Model Performance Comparison](reports/figures/model_comparison.png)

### 4.2 Confusion Matrix
The 57×57 holdout confusion matrix (`11,400` test samples, `200` per crop) shows strong diagonal dominance across all 57 crops for **Random Forest** (`98.50%` overall accuracy).

![Confusion Matrix](reports/figures/confusion_matrix.png)

### 4.3 Feature Importance Analysis
Computed via permutation importance across all 10 raw features on the holdout test set:
1. **Cropping Season (`SEASON`):** `28.20%`
2. **Soil Type (`SOIL`):** `27.80%`
3. **Relative Humidity (`RELATIVE_HUMIDITY`):** `15.73%`
4. **Potassium (`K`):** `9.49%`
5. **Nitrogen (`N`):** `7.27%`
6. **Soil pH (`SOIL_PH`):** `4.18%`
7. **Temperature (`TEMP`):** `3.76%`
8. **Water Source (`WATER_SOURCE`):** `2.58%`
9. **Phosphorus (`P`):** `0.82%`
10. **Sowing Month (`SOWN`):** `0.17%`

![Feature Importance](reports/figures/feature_importance.png)

### 4.4 Crop Prediction Results & 4.5 Top-3 Crop Recommendations
Using the 5 built-in regional presets across `kharif`, `rabi`, and `zaid` seasons, the recommender predicts the matching crop with ranked Top-3 confidence probabilities, agronomic fit score, season, water source, and radar comparison.

### 4.6 Fertilizer and Soil pH Advice
`generate_fertilizer_advice()` compares user `N`, `P`, `K`, and `SOIL_PH` against the #1 recommended crop's observed min/median/max ranges from `cleaned_dataset.csv`, flagging `deficient` / `excess` nutrients and `acidic` / `alkaline` pH with actionable organic/inorganic amendments.

### 4.7 Web Application Screenshots
Capture screenshots from the running web application (`http://127.0.0.1:8000`) covering **Crop Advisor**, **Data Visualizations**, **Model Analytics** (57×57 matrix), and **Crop Encyclopedia** (57 crops).

### 4.8 Limitations
1. **Gaussian NB Conditional Independence:** Gaussian Naïve Bayes assumes independent features and scores `81.96%` when mixed with one-hot categorical features, whereas tree models (`Random Forest` `98.50%`, `Decision Tree` `98.03%`) capture interactions cleanly.
2. **Omitted Economic & Spatial Factors:** Market prices, pest incidence, and regional rainfall volume (`mm`) are not present in `cleaned_dataset.csv`.
3. **Static Catalog Bounds:** Agronomic advice relies on dataset min/median/max distributions rather than live local soil-lab calibration curves.
