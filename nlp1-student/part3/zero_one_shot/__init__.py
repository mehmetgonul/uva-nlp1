from pathlib import Path

SEED = 42
RESULTS_DIR = Path(__file__).resolve().parent / "results"
FOLDS_PATH = RESULTS_DIR / "snli_folds.pkl"
