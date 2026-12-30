import pandas as pd
from src.config import INTERIM_DIR, MERGED_FILE, RAW_DIR

BRANDS = {
    "audi": "Audi",
    "bmw": "BMW",
    "ford": "Ford",
    "hyundi": "Hyundai",
    "merc": "Mercedes",
    "skoda": "Skoda",
    "toyota": "Toyota",
    "vauxhall": "Vauxhall",
    "vw": "Volkswagen",
}

EXPECTED_COLS = [
    "brand",
    "model",
    "year",
    "price",
    "transmission",
    "mileage",
    "fuelType",
    "tax",
    "mpg",
    "engineSize",
]


def run() -> None:
    parts = []

    for file_stem, brand_name in BRANDS.items():
        file_path = RAW_DIR / f"{file_stem}.csv"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing raw file: {file_path}")

        df = pd.read_csv(file_path)
        df = df.rename(columns={"tax(£)": "tax"})
        df["brand"] = brand_name
        parts.append(df[EXPECTED_COLS])

    merged = pd.concat(parts, ignore_index=True)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(MERGED_FILE, index=False)

    print(f"Saved {len(merged):,} rows and {merged.shape[1]} columns to {MERGED_FILE}")


if __name__ == "__main__":
    run()