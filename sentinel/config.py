from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DB_PATH = DATA_DIR / "sentinel.db"
MODEL_PATH = MODEL_DIR / "isolation_forest.joblib"
for p in (DATA_DIR, MODEL_DIR):
    p.mkdir(parents=True, exist_ok=True)
