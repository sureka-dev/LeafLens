"""FR-02 / T4: simple image-feature baseline (colour + edge features -> scikit-learn).

Trains a majority-class reference, logistic regression and random forest on the TRAIN partition,
picks the best by validation macro-F1, saves models/baseline.joblib, logs every run, and writes
results/label_suspects.csv (cross-validated 'this label looks wrong' list for label uncertainty).

Run:  python -m src.train_baseline
"""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data_utils import load_table, log_experiment
from .features import extract
from .preprocess import load_rgb


def featurize(df):
    return np.stack([extract(load_rgb(p)) for p in df["abs_path"]])


def main():
    df = load_table()
    tr, va = df[df.partition == "train"], df[df.partition == "val"]
    if tr.empty or va.empty:
        raise SystemExit("Empty train/val partition - check the split.")
    classes = sorted(df["label"].unique())
    t0 = time.time()
    Xtr, Xva = featurize(tr), featurize(va)
    ytr, yva = tr["label"].values, va["label"].values

    candidates = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")),
        "random_forest": make_pipeline(StandardScaler(), RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=config.SEED, n_jobs=-1)),
    }
    best, best_f1, rows = None, -1, []
    for name, pipe in candidates.items():
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xva)
        acc, f1 = accuracy_score(yva, pred), f1_score(yva, pred, average="macro")
        print(f"{name:14s} val acc={acc:.3f} macro-F1={f1:.3f}")
        log_experiment(dict(model=f"baseline/{name}", n_train=len(tr), n_val=len(va), seed=config.SEED,
                            settings="hand-crafted colour+edge features", val_acc=round(acc, 4),
                            val_macro_f1=round(f1, 4), seconds=round(time.time() - t0, 1)))
        if name != "majority" and f1 > best_f1:
            best, best_f1, best_name = pipe, f1, name
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best, "classes": list(best.classes_), "name": best_name}, config.MODELS_DIR / "baseline.joblib")
    print(f"Saved models/baseline.joblib ({best_name})")

    # label-uncertainty suspects via grouped cross-validation
    n_splits = min(5, tr["group_id"].nunique())
    if n_splits >= 2:
        proba = cross_val_predict(best, Xtr, ytr, groups=tr["group_id"], cv=GroupKFold(n_splits), method="predict_proba")
        idx = {c: i for i, c in enumerate(best.classes_)}
        p_own = np.array([proba[i, idx[y]] for i, y in enumerate(ytr)])
        sus = tr.assign(p_given_label=p_own, cv_pred=np.array(best.classes_)[proba.argmax(1)])
        sus = sus[sus.p_given_label < 0.2].sort_values("p_given_label")
        sus[["image_id", "label", "cv_pred", "p_given_label"]].to_csv(config.RESULTS_DIR / "label_suspects.csv", index=False)
        print(f"{len(sus)} possible label errors -> results/label_suspects.csv (review by eye)")


if __name__ == "__main__":
    main()
