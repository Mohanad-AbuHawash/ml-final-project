import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

matplotlib.use("Agg")  # Save figures without opening GUI windows
import matplotlib.pyplot as plt

from src.config import FIGURES_DIR, METRICS_FILE, MODELS_DIR, REPORTS_DIR, TEST_FILE

TARGET_COL = "price"


def transform_test_features(df: pd.DataFrame, prep: dict) -> np.ndarray:
    X_num = prep["scaler"].transform(df[prep["num_cols"]])
    X_cat = prep["encoder"].transform(df[prep["cat_cols"]])
    return np.hstack([X_num, X_cat])


def plot_model_comparison(metrics_df: pd.DataFrame) -> None:
    df = metrics_df.sort_values("RMSE (£)", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].barh(df["model"], df["RMSE (£)"], edgecolor="black")
    axes[0].set_title("RMSE (£) — Lower is Better")
    axes[0].set_xlabel("RMSE (£)")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(df["model"], df["MAE (£)"], edgecolor="black")
    axes[1].set_title("MAE (£) — Lower is Better")
    axes[1].set_xlabel("MAE (£)")
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(df["model"], df["R2"], edgecolor="black")
    axes[2].set_title("R² — Higher is Better")
    axes[2].set_xlabel("R²")
    axes[2].set_xlim(0, 1.0)
    axes[2].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close()


def plot_actual_vs_predicted(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str
) -> None:
    plt.figure(figsize=(6.5, 6))
    plt.scatter(y_true, y_pred, s=6, alpha=0.2)

    limit = max(y_true.max(), y_pred.max())
    plt.plot([0, limit], [0, limit], color="red", linestyle="--", label="Perfect fit")

    plt.title(f"Actual vs. Predicted Price ({model_name})")
    plt.xlabel("Actual Price (£)")
    plt.ylabel("Predicted Price (£)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()


def plot_residuals(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str
) -> None:
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].scatter(y_pred, residuals, s=6, alpha=0.2)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_title(f"Residuals vs. Predicted ({model_name})")
    axes[0].set_xlabel("Predicted Price (£)")
    axes[0].set_ylabel("Residual: Actual - Predicted (£)")
    axes[0].grid(True, alpha=0.3)

    # Clip display range to 1st–99th percentile so extreme outliers don't squash the histogram
    low, high = np.percentile(residuals, [1, 99])
    axes[1].hist(residuals, bins=60, range=(low, high), edgecolor="black")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_title(f"Residual Distribution ({model_name})")
    axes[1].set_xlabel("Error (£)")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "residuals_best_model.png", dpi=150)
    plt.close()


def plot_error_by_brand(
    test_df: pd.DataFrame, y_pred: np.ndarray, model_name: str
) -> None:
    err_df = pd.DataFrame(
        {
            "brand": test_df["brand"].values,
            "abs_error": np.abs(test_df[TARGET_COL].values - y_pred),
        }
    )
    brand_mae = err_df.groupby("brand")["abs_error"].mean().sort_values(ascending=True)

    plt.figure(figsize=(8, 4.5))
    plt.barh(brand_mae.index, brand_mae.values, edgecolor="black")
    plt.title(f"Mean Absolute Error by Brand ({model_name})")
    plt.xlabel("MAE (£)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "error_by_brand.png", dpi=150)
    plt.close()


def run() -> None:
    prep_path = MODELS_DIR / "preprocessors.joblib"
    if not TEST_FILE.exists() or not prep_path.exists():
        raise FileNotFoundError(
            "Missing test data or saved preprocessors. Run `python -m src.train` first."
        )

    test_df = pd.read_csv(TEST_FILE)
    y_test = test_df[TARGET_COL].values
    prep = joblib.load(prep_path)
    X_test_ready = transform_test_features(test_df, prep)

    model_paths = sorted(
        p for p in MODELS_DIR.glob("*.joblib") if p.name != "preprocessors.joblib"
    )
    if not model_paths:
        raise FileNotFoundError(f"No trained models found in {MODELS_DIR}.")

    results = []
    predictions = {}

    for path in model_paths:
        name = path.stem
        model = joblib.load(path)
        y_pred = model.predict(X_test_ready)
        if prep.get("use_log_target", False):
            y_pred = np.expm1(y_pred)

        predictions[name] = y_pred
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

        results.append(
            {
                "model": name,
                "MAE (£)": round(mean_absolute_error(y_test, y_pred), 2),
                "RMSE (£)": round(root_mean_squared_error(y_test, y_pred), 2),
                "MAPE (%)": round(mape, 2),
                "R2": round(r2_score(y_test, y_pred), 4),
            }
        )

    metrics_df = pd.DataFrame(results).sort_values("RMSE (£)").reset_index(drop=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_FILE, index=False)

    best_model = metrics_df.loc[0, "model"]
    best_pred = predictions[best_model]

    plot_model_comparison(metrics_df)
    plot_actual_vs_predicted(y_test, best_pred, best_model)
    plot_residuals(y_test, best_pred, best_model)
    plot_error_by_brand(test_df, best_pred, best_model)

    print("\n=== Test Set Evaluation ===")
    print(metrics_df.to_string(index=False))
    print(f"\nBest model: {best_model}")
    print(f"Saved metrics -> {METRICS_FILE}")
    print(f"Saved 4 figures -> {FIGURES_DIR}")


if __name__ == "__main__":
    run()