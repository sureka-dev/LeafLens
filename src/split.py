"""FR-03 / CP-2: plant-level (group) split.  Every image of one group lands in ONE partition.

Partitions: train / val / test, plus optional
  holdout  - whole groups whose --holdout-col equals --holdout-values (e.g. a device the model
             never saw, mirroring the mentor's withheld device/location set)
  dropped  - with --train-lighting, train/val images from other lighting conditions are removed so
             the test set contains a lighting condition the model has never seen.

Run:  python -m src.split
      python -m src.split --train-lighting daylight                  # lighting-shift experiment
      python -m src.split --holdout-col capture_device --holdout-values phoneB
"""
import argparse
import warnings

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config


def make_splits(manifest: pd.DataFrame, holdout_col=None, holdout_values=(),
                train_lighting=None, seed=config.SEED) -> pd.DataFrame:
    df = manifest[manifest["usable"]].reset_index(drop=True).copy()
    part = pd.Series("train", index=df.index)

    if holdout_col:
        hold_groups = set(df.loc[df[holdout_col].isin(holdout_values), "group_id"])
        part[df["group_id"].isin(hold_groups)] = "holdout"

    rest = df[part != "holdout"]
    if rest["group_id"].nunique() < 10:
        raise SystemExit("Need at least 10 plant groups to split. Collect more data / check plant ids.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tiny classes trigger harmless sklearn warnings
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(sgkf.split(rest, rest["label"], rest["group_id"]))
    part.loc[rest.index[folds[0][1]]] = "test"   # fold 0 -> test (20 %)
    part.loc[rest.index[folds[1][1]]] = "val"    # fold 1 -> val  (20 %), rest train (60 %)

    if train_lighting:
        shifted = ~df["lighting_group"].isin(train_lighting) & part.isin(["train", "val"])
        part[shifted] = "dropped"

    out = df[["image_id", "group_id", "label", "lighting_group"]].copy()
    out["partition"] = part.values
    check_integrity(out)
    return out


def check_integrity(splits: pd.DataFrame):
    """AT-01: no group may appear in more than one partition ('dropped' images don't count)."""
    live = splits[splits["partition"] != "dropped"]
    spread = live.groupby("group_id")["partition"].nunique()
    bad = spread[spread > 1]
    assert bad.empty, f"LEAKAGE: groups in several partitions: {list(bad.index[:5])}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-col", choices=["capture_device", "location_group", "lighting_group"])
    ap.add_argument("--holdout-values", nargs="*", default=[])
    ap.add_argument("--train-lighting", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args()
    m = pd.read_csv(config.MANIFEST_CSV, keep_default_na=False, na_values=[""])
    m["usable"] = m["usable"].astype(bool)
    s = make_splits(m, a.holdout_col, a.holdout_values, a.train_lighting, a.seed)
    s.to_csv(config.SPLITS_CSV, index=False)
    print(s.pivot_table(index="label", columns="partition", values="image_id",
                        aggfunc="count", fill_value=0).to_string())
    print(f"\nOK: no plant group spans two partitions. Wrote {config.SPLITS_CSV}")


if __name__ == "__main__":
    main()
