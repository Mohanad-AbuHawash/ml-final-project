# CE377 Machine Learning Project (Used Car Price Prediction)

End-to-end regression pipeline and FastAPI web application for predicting UK used car prices across 9 brands 

## Team members

* **Mohanad AbuHawash** - **20241502037** (Training Pipeline & prediction Endpoint)
* **Mohammad Almasa'afeh** - **20241502154** (Data Preprocessing & EDA)
* **Qusai Al-khatib** - **20231502097** (Model Evaluation, Comparison & Report)


## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full ML pipeline
Downloads the dataset, merges brand CSVs, cleans and splits the data, trains all 5 models, and generates evaluation metrics and figures:
```bash
python -m src
```

*(You can also run individual stages: `python -m src.fetch_data`, `python -m src.ingest`, `python -m src.preprocess`, `python -m src.train`, `python -m src.evaluate`, `python -m src.predict`.)*

### 3. Launch the web app
```bash
uvicorn src.api:app --reload
```

- **Web UI:** http://127.0.0.1:8000/
- **API Docs (Swagger):** http://127.0.0.1:8000/docs



## Repository Map

| Area | Location | What's Inside |
|---|---|---|
| Dataset download & merge | `src/fetch_data.py`, `src/ingest.py` | Downloads Kaggle dataset via `kagglehub` and merges all 9 brand CSVs |
| Exploratory Data Analysis | `notebooks/02_eda_and_cleaning.ipynb` | Distributions, outlier checks, correlations, skew analysis, and cleaning justifications |
| Data cleaning & split | `src/preprocess.py` | Whitespace stripping, deduplication, range filters, and stratified 80/20 split |
| Scaling, encoding & training | `src/train.py` | Manual `StandardScaler`, `OneHotEncoder`, `log1p` target transform, and 5 regression models |
| Evaluation & comparison | `src/evaluate.py`, `reports/` | Test-set metrics (`reports/metrics.csv`) and 4 diagnostic figures (`reports/figures/`) |
| Inference & Web App | `src/predict.py`, `src/api.py`, `static/` | Live price prediction backend (FastAPI + Pydantic validation) and HTML/CSS frontend |



## Technical Summary

### Dataset
- **Source:** Kaggle — [100,000 UK Used Car Data set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) (`adityadesai13`)
- **Size:** 99,187 raw listings across 9 brands (`Audi`, `BMW`, `Ford`, `Hyundai`, `Mercedes`, `Skoda`, `Toyota`, `Vauxhall`, `Volkswagen`)
- **Features:** `brand`, `model`, `year`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg`, `engineSize`
- **Target:** `price` (GBP £)

### Cleaning & Manual Preprocessing
- **Cleaning (`src/preprocess.py`):** Strip padded text in categorical columns, drop exact duplicates before splitting, keep `1996 <= year <= 2020`, drop `engineSize == 0` unless `fuelType == "Electric"`, drop `mpg < 10`, and perform an 80/20 split stratified by `brand` (`random_state=42`).
- **Feature & target transforms (`src/train.py`):** `StandardScaler` on numeric features and `OneHotEncoder(handle_unknown="ignore")` on categorical features fitted strictly on `train.csv` and saved to `models/preprocessors.joblib`. Target `price` is transformed with `np.log1p` during training and inverted with `np.expm1` at evaluation/prediction time.

### Models Trained
1. **Linear Regression** (`LinearRegression`)
2. **K-Nearest Neighbors** (`KNeighborsRegressor`, `n_neighbors=5`)
3. **Decision Tree** (`DecisionTreeRegressor`, `max_depth=20`, `min_samples_leaf=5`)
4. **Random Forest** (`RandomForestRegressor`, `n_estimators=100`, `max_depth=25`, `min_samples_leaf=2`)
5. **Support Vector Machine** (`LinearSVR`, `C=1.0`, `max_iter=5000`)

### Evaluation & Saved Outputs
All 5 models are evaluated on the held-out test set using **RMSE (£)**, **MAE (£)**, **MAPE (%)**, and **R²** (full ranked results in [`reports/metrics.csv`](reports/metrics.csv)).

![Model Comparison](reports/figures/model_comparison.png)

- `reports/figures/model_comparison.png` — Side-by-side RMSE, MAE, and R² across all 5 models
- `reports/figures/actual_vs_predicted.png` — Actual vs. predicted prices for the best model
- `reports/figures/residuals_best_model.png` — Residual scatter plot and error distribution
- `reports/figures/error_by_brand.png` — Mean absolute error broken down by brand

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Interactive HTML/CSS price prediction UI |
| `GET` | `/health` | Service health check |
| `GET` | `/options` | Valid brands, brand-scoped models, transmissions, fuel types, ML models, and test metrics |
| `POST` | `/predict` | Validates input specs and returns predicted price in GBP (£) |