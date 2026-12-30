import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import (
    MERGED_FILE,
    PROCESSED_DIR,
    SEED,
    TEST_FILE,
    TEST_SIZE,
    TRAIN_FILE,
)

TEXT_COLS = ["brand", "model", "transmission", "fuelType"]

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    start_rows = len(df)

    for col in TEXT_COLS:
        df[col] = df[col].str.strip()

    df = df.drop_duplicates()

    df = df[(df["year"] >= 1996) & (df["year"] <= 2020)]

    valid_engine = (df["engineSize"] > 0) | (df["fuelType"] == "Electric")
    df = df[valid_engine]

    df = df[df["mpg"] >= 10]

    df = df.reset_index(drop=True)
    dropped = start_rows - len(df)
    print(f"Cleaned data: {start_rows:,} -> {len(df):,} rows (dropped {dropped:,})")
    return df


def run() -> None:
    if not MERGED_FILE.exists():
        raise FileNotFoundError(
            f"Missing interim file: {MERGED_FILE}. Run `python -m src.ingest` first."
        )

    df = pd.read_csv(MERGED_FILE)
    clean_df = clean_data(df)

    train_df, test_df = train_test_split(
        clean_df,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=clean_df["brand"],
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print(f"Saved train ({len(train_df)} rows) -> {TRAIN_FILE}")
    print(f"Saved test  ({len(test_df)} rows) -> {TEST_FILE}")


if __name__ == "__main__":
    run()