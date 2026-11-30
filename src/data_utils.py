"""Small helpers shared by the training / evaluation scripts."""
import datetime as dt

import pandas as pd

from . import config


def load_table() -> pd.DataFrame:
    """manifest + splits merged, with an absolute image path."""
    if not config.SPLITS_CSV.exists():
        raise SystemExit("data/splits.csv missing. Run: python -m src.manifest ; python -m src.split")
    m = pd.read_csv(config.MANIFEST_CSV, keep_default_na=False, na_values=[""])
    s = pd.read_csv(config.SPLITS_CSV)[["image_id", "partition"]]
    df = m.merge(s, on="image_id", how="inner")
    df["abs_path"] = df["path"].map(lambda p: str(config.RAW_DIR / p))
    df["quality"] = df["quality_flags"].fillna("").map(lambda f: "flagged" if f else "ok")
    return df


def log_experiment(row: dict):
    """Append one line to results/experiments.csv (feeds docs/experiment_journal.md)."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / "experiments.csv"
    row = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"), **row}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
