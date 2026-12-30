import kagglehub
from src.config import DATASET_ID, RAW_DIR


def run(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if any(RAW_DIR.glob("*.csv")) and not force:
        print(f"Raw data already exists in {RAW_DIR}. Skipping download.")
        return

    print("Downloading dataset...")
    path = kagglehub.dataset_download(
        DATASET_ID,
        output_dir=str(RAW_DIR),
        force_download=force,
    )
    print(f"All files downloaded to {path}")


if __name__ == "__main__":
    run()