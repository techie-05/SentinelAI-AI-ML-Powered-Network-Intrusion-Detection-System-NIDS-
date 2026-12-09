import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from .config import MODEL_PATH
from .schema import FEATURES

def train_demo_baseline(seed=42, samples=5000):
    # Synthetic BENIGN-like baseline for a first-run demonstration only.
    # Replace with a verified benign training split from CICIDS2017/UNSW-NB15
    # before making real-world performance claims.
    rng = np.random.default_rng(seed)
    duration = rng.lognormal(mean=0.2, sigma=0.8, size=samples)
    packets = rng.poisson(12, samples) + 1
    mean_size = np.clip(rng.normal(550, 180, samples), 40, 1500)
    byte_count = packets * mean_size
    syn = rng.binomial(np.minimum(packets, 8), 0.25)
    ports = np.clip(rng.poisson(1.5, samples) + 1, 1, 8)
    pps = packets / np.maximum(duration, 0.05)
    bps = byte_count / np.maximum(duration, 0.05)
    X = np.column_stack([duration, packets, byte_count, byte_count/packets, syn, ports, pps, bps])
    model = IsolationForest(n_estimators=250, contamination=0.025, random_state=seed)
    model.fit(X)
    joblib.dump({"model": model, "features": FEATURES, "training_note":
                 "Synthetic benign-like baseline; demo only"}, MODEL_PATH)
    return MODEL_PATH

def load_model():
    if not MODEL_PATH.exists():
        train_demo_baseline()
    return joblib.load(MODEL_PATH)["model"]

def score_flow(feature_dict):
    model = load_model()
    x = np.array([[feature_dict[k] for k in FEATURES]], dtype=float)
    raw = float(model.decision_function(x)[0])
    pred = int(model.predict(x)[0] == -1)
    # Higher normalized score means more anomalous; heuristic display scale.
    score = float(np.clip(0.5 - raw, 0, 1))
    return score, pred
