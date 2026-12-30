import joblib
import numpy as np
import pandas as pd

from src.config import METRICS_FILE, MODELS_DIR, TRAIN_FILE

PREP_PATH = MODELS_DIR / "preprocessors.joblib"


def load_preprocessors() -> dict:
    if not PREP_PATH.exists():
        raise FileNotFoundError(
            f"Missing preprocessors: {PREP_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(PREP_PATH)


def list_available_models() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    return sorted(
        p.stem for p in MODELS_DIR.glob("*.joblib") if p.name != "preprocessors.joblib"
    )


def get_default_model() -> str:
    available = list_available_models()
    if not available:
        raise FileNotFoundError(
            f"No trained models found in {MODELS_DIR}. Run `python -m src.train` first."
        )

    # Pick the lowest-RMSE model from reports/metrics.csv when available
    if METRICS_FILE.exists():
        metrics_df = pd.read_csv(METRICS_FILE)
        if not metrics_df.empty and metrics_df.loc[0, "model"] in available:
            return str(metrics_df.loc[0, "model"])

    return "random_forest" if "random_forest" in available else available[0]


def load_model(model_name: str):
    model_path = MODELS_DIR / f"{model_name}.joblib"
    if not model_path.exists():
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list_available_models()}"
        )
    return joblib.load(model_path)


def transform_single_car(car: dict, prep: dict) -> np.ndarray:
    row = dict(car)

    for col in prep["cat_cols"]:
        row[col] = str(row[col]).strip()

    df = pd.DataFrame([row])

    X_num = prep["scaler"].transform(df[prep["num_cols"]])
    X_cat = prep["encoder"].transform(df[prep["cat_cols"]])
    return np.hstack([X_num, X_cat])


def predict_price(car: dict, model_name: str | None = None) -> dict:
    prep = load_preprocessors()
    chosen_model = model_name or get_default_model()
    model = load_model(chosen_model)

    X_ready = transform_single_car(car, prep)
    raw_pred = float(model.predict(X_ready)[0])

    if prep.get("use_log_target", False):
        price = float(np.expm1(raw_pred))
    else:
        price = raw_pred

    return {
        "model": chosen_model,
        "predicted_price": round(max(0.0, price), 2),
    }


def get_ui_options() -> dict:
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Missing training file: {TRAIN_FILE}. Run `python -m src.preprocess` first."
        )

    df = pd.read_csv(TRAIN_FILE, usecols=["brand", "model", "transmission", "fuelType"])

    brands = sorted(df["brand"].unique().tolist())
    models_by_brand = {
        brand: sorted(group["model"].unique().tolist())
        for brand, group in df.groupby("brand")
    }

    metrics = []
    if METRICS_FILE.exists():
        metrics = pd.read_csv(METRICS_FILE).to_dict(orient="records")

    return {
        "brands": brands,
        "models_by_brand": models_by_brand,
        "transmissions": sorted(df["transmission"].unique().tolist()),
        "fuel_types": sorted(df["fuelType"].unique().tolist()),
        "available_models": list_available_models(),
        "default_model": get_default_model(),
        "metrics": metrics,
    }


if __name__ == "__main__":
    sample_car = {
        "brand": "Audi",
        "model": "A3",
        "year": 2019,
        "transmission": "Manual",
        "mileage": 15000,
        "fuelType": "Petrol",
        "tax": 145,
        "mpg": 51.4,
        "engineSize": 1.5,
    }

    print("Sample car:", sample_car)
    print("Default prediction:", predict_price(sample_car))
    print("\nAll models:")
    for name in list_available_models():
        res = predict_price(sample_car, model_name=name)
        print(f"  {res['model']:<18} -> £{res['predicted_price']:,.2f}")