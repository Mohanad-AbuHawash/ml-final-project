import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

from src.config import MODELS_DIR, SEED, TRAIN_FILE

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

def fit_preprocessors(
    X_train: pd.DataFrame,
) -> tuple[np.ndarray, StandardScaler, OneHotEncoder]:
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X_train[NUM_COLS])

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_cat = encoder.fit_transform(X_train[CAT_COLS])

    X_ready = np.hstack([X_num, X_cat])
    return X_ready, scaler, encoder


def run() -> None:
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Missing training file: {TRAIN_FILE}. Run `python -m src.preprocess` first."
        )

    train_df = pd.read_csv(TRAIN_FILE)
    X_train = train_df[NUM_COLS + CAT_COLS]
    y_train_log = np.log1p(train_df[TARGET_COL].values)

    X_train_ready, scaler, encoder = fit_preprocessors(X_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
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

    for name, model in build_models().items():
        print(f"Training {name}...")
        model.fit(X_train_ready, y_train_log)
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
        print(f"  Saved {name}.joblib")

    print(f"\nAll models and preprocessors saved to {MODELS_DIR}")


if __name__ == "__main__":
    run()