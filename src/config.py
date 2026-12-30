from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MERGED_FILE = INTERIM_DIR / "cars_merged.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"
METRICS_FILE = REPORTS_DIR / "metrics.csv"

DATASET_ID = "adityadesai13/used-car-dataset-ford-and-mercedes"
SEED = 42
TEST_SIZE = 0.2

STATIC_DIR = PROJECT_ROOT / "static"