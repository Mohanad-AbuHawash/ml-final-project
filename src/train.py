import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

from src.config import MODELS_DIR, SEED, TEST_FILE, TRAIN_FILE

TARGET_COL = "price"
NUM_COLS = ["year", "mileage", "tax", "mpg", "engineSize"]
CAT_COLS = ["brand", "model", "transmission", "fuelType"]


def build_models() -> dict:
    return {
        "linear_regression": LinearRegression(),
        "knn": KNeighborsRegressor(n_neighbors=5, algorithm="brute", n_jobs=-1),
        "decision_tree": DecisionTreeRegressor(
            max_depth=20, min_samples_leaf=5, random_state=SEED
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=25,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=SEED,
        ),
        "svm": LinearSVR(C=1.0, max_iter=5000, dual="auto", random_state=SEED),
    }


def preprocess_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, StandardScaler, OneHotEncoder]:
    # 1. Scale numeric columns (fit ONLY on train)
    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(X_train[NUM_COLS])
    X_test_num = scaler.transform(X_test[NUM_COLS])

    # 2. One-hot encode categorical columns (fit ONLY on train)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_train_cat = encoder.fit_transform(X_train[CAT_COLS])
    X_test_cat = encoder.transform(X_test[CAT_COLS])

    # 3. Combine numeric + encoded categorical arrays manually
    X_train_ready = np.hstack([X_train_num, X_train_cat])
    X_test_ready = np.hstack([X_test_num, X_test_cat])

    return X_train_ready, X_test_ready, scaler, encoder


def run() -> None:
    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            "Missing processed train/test files. Run `python -m src.preprocess` first."
        )

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df[NUM_COLS + CAT_COLS]
    y_train = train_df[TARGET_COL].values
    X_test = test_df[NUM_COLS + CAT_COLS]
    y_test = test_df[TARGET_COL].values

    # Manual feature preprocessing
    X_train_ready, X_test_ready, scaler, encoder = preprocess_features(X_train, X_test)

    # Manual log-transform on target (from EDA: skew drops from 2.31 -> 0.02)
    y_train_log = np.log1p(y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save preprocessors so predict.py can apply the exact same steps
    joblib.dump(
        {
            "scaler": scaler,
            "encoder": encoder,
            "num_cols": NUM_COLS,
            "cat_cols": CAT_COLS,
            "use_log_target": True,
        },
        MODELS_DIR / "preprocessors.joblib",
    )

    results = []
    models = build_models()

    for name, model in models.items():
        print(f"Training {name}...")

        model.fit(X_train_ready, y_train_log)

        # Predict in log space, then convert back to GBP (£)
        y_pred_log = model.predict(X_test_ready)
        y_pred = np.expm1(y_pred_log)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

        results.append(
            {
                "model": name,
                "MAE (£)": round(mae, 2),
                "RMSE (£)": round(rmse, 2),
                "R2": round(r2, 4),
            }
        )

    results_df = pd.DataFrame(results).sort_values("RMSE (£)")
    results_df.to_csv(MODELS_DIR / "metrics.csv", index=False)

    print("\n=== Model Comparison (Test Set) ===")
    print(results_df.to_string(index=False))
    print(f"\nSaved models and preprocessors to {MODELS_DIR}")


if __name__ == "__main__":
    run()