"""FR-03 / FR-04 / T5: evaluation, calibration and abstention.

For one trained model this script
  * fits a temperature on the VALIDATION set (calibration) and picks an abstention threshold,
  * reports accuracy / macro-F1 / ECE / abstention for val, test and holdout, overall and per
    lighting_group, capture_device and image-quality bucket,
  * writes per-class recall, confusion matrices, reliability + coverage curves, and an error list
    with the 3 most confident mistakes (picture grid) for the report.

Run:  python -m src.evaluate --model baseline
      python -m src.evaluate --model transfer
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from . import config
from .data_utils import load_table
from .models import load_model
from .preprocess import load_rgb


def get_probs(model, df, batch=32):
    out = []
    for i in range(0, len(df), batch):
        out.append(model.predict_proba([load_rgb(p) for p in df["abs_path"].iloc[i:i + batch]]))
    return np.concatenate(out) if out else np.zeros((0, len(model.classes)))


def calibrate(probs, T):
    return softmax(np.log(probs + 1e-12) / T, axis=1)


def fit_temperature(probs, y_idx):
    logp = np.log(probs + 1e-12)
    nll = lambda T: -np.mean(np.log(softmax(logp / T, axis=1)[np.arange(len(y_idx)), y_idx] + 1e-12))
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)


def ece(probs, y_idx, bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y_idx[m]).mean() - conf[m].mean())
    return float(total)


def pick_threshold(probs, y_idx):
    conf, ok = probs.max(1), probs.argmax(1) == y_idx
    for t in np.arange(0.30, 0.96, 0.05):
        ans = conf >= t
        if ans.mean() >= config.MIN_COVERAGE and ok[ans].mean() >= config.TARGET_ANSWERED_ACC:
            return float(round(t, 2))
    return config.DEFAULT_ABSTAIN_THRESHOLD


def summarize(probs_raw, probs_cal, y_idx, thr):
    pred = probs_cal.argmax(1)
    ans = probs_cal.max(1) >= thr
    return dict(n=len(y_idx), accuracy=accuracy_score(y_idx, pred),
                macro_f1=f1_score(y_idx, pred, average="macro"), ece_raw=ece(probs_raw, y_idx),
                ece_calibrated=ece(probs_cal, y_idx), abstain_rate=1 - ans.mean(),
                acc_on_answered=(pred[ans] == y_idx[ans]).mean() if ans.any() else np.nan)


def plot_cm(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(1.2 + 1.1 * len(classes),) * 2)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right"); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def reliability(ax, probs, y_idx, title, bins=10):
    conf, ok = probs.max(1), probs.argmax(1) == y_idx
    edges = np.linspace(0, 1, bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean()); ys.append(ok[m].mean())
    ax.plot([0, 1], [0, 1], "k--"); ax.plot(xs, ys, "o-")
    ax.set_xlabel("mean confidence"); ax.set_ylabel("accuracy"); ax.set_title(title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "transfer"], required=True)
    name = ap.parse_args().model
    model = load_model(name)
    classes = model.classes
    c2i = {c: i for i, c in enumerate(classes)}
    df = load_table()
    df = df[df["label"].isin(c2i)].copy()
    df["y"] = df["label"].map(c2i)
    out = config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    val = df[df.partition == "val"]
    if val.empty:
        raise SystemExit("Empty validation partition.")
    pv = get_probs(model, val)
    T = fit_temperature(pv, val["y"].values)
    thr = pick_threshold(calibrate(pv, T), val["y"].values)
    print(f"[{name}] temperature={T:.3f}  abstention threshold={thr}")
    (config.MODELS_DIR / f"{name}_calibration.json").write_text(json.dumps(
        dict(temperature=T, threshold=thr, classes=classes, target_answered_acc=config.TARGET_ANSWERED_ACC)), encoding="utf-8")

    rows, recall_rows, errors = [], [], []
    for part in ["val", "test", "holdout"]:
        d = df[df.partition == part].reset_index(drop=True)
        if d.empty:
            continue
        raw = get_probs(model, d)
        cal = calibrate(raw, T)
        d["pred"], d["conf"] = cal.argmax(1), cal.max(1)
        subsets = [("all", np.ones(len(d), bool))]
        for col in ["lighting_group", "capture_device", "quality"]:
            for v in sorted(d[col].astype(str).unique()):
                subsets.append((f"{col}={v}", (d[col].astype(str) == v).values))
        for sname, mask in subsets:
            if mask.sum() == 0:
                continue
            rows.append(dict(model=name, partition=part, subset=sname,
                             **summarize(raw[mask], cal[mask], d["y"].values[mask], thr)))
            if part != "val" and (sname == "all" or sname.startswith("lighting_group")):
                cm = confusion_matrix(d["y"].values[mask], d["pred"].values[mask], labels=range(len(classes)))
                support = cm.sum(1)
                for k, c in enumerate(classes):
                    recall_rows.append(dict(model=name, partition=part, subset=sname, **{"class": c},
                                            recall=cm[k, k] / support[k] if support[k] else np.nan, support=int(support[k])))
                plot_cm(cm, classes, f"{name} / {part} / {sname}", out / f"{name}_cm_{part}_{sname.replace('=', '-')}.png")
        if part == "test":
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            reliability(axes[0], raw, d["y"].values, f"Reliability BEFORE calibration (ECE {ece(raw, d['y'].values):.3f})")
            reliability(axes[1], cal, d["y"].values, f"Reliability AFTER temperature scaling (ECE {ece(cal, d['y'].values):.3f})")
            ts = np.arange(0.3, 0.99, 0.02)
            ok = cal.argmax(1) == d["y"].values
            cov = [(cal.max(1) >= t).mean() for t in ts]
            accs = [ok[cal.max(1) >= t].mean() if (cal.max(1) >= t).any() else np.nan for t in ts]
            axes[2].plot(ts, cov, label="coverage (answered share)"); axes[2].plot(ts, accs, label="accuracy on answered")
            axes[2].axvline(thr, color="k", ls="--", label=f"chosen threshold {thr}")
            axes[2].set_xlabel("confidence threshold"); axes[2].legend(); axes[2].set_title("Abstention trade-off (test)")
            plt.tight_layout(); plt.savefig(out / f"{name}_calibration_abstention.png", dpi=150); plt.close()
        wrong = d[d.pred != d.y].assign(true=lambda x: [classes[i] for i in x.y],
                                        predicted=lambda x: [classes[i] for i in x.pred])
        errors.append(wrong[["partition", "image_id", "abs_path", "true", "predicted", "conf", "lighting_group", "capture_device", "quality"]])

    res = pd.DataFrame(rows)
    res.to_csv(out / f"{name}_results.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(out / f"{name}_per_class_recall.csv", index=False)
    err = pd.concat(errors) if errors else pd.DataFrame()
    if len(err):
        err = err.sort_values("conf", ascending=False)
        err.drop(columns="abs_path").to_csv(out / f"{name}_errors.csv", index=False)
        top = err.head(3)
        fig, axes = plt.subplots(1, len(top), figsize=(4.2 * len(top), 4.4), squeeze=False)
        for ax, (_, r) in zip(axes[0], top.iterrows()):
            ax.imshow(load_rgb(r.abs_path)); ax.axis("off")
            ax.set_title(f"true: {r.true}\npred: {r.predicted} ({r.conf:.2f})\n{r.lighting_group} / {r.capture_device}", fontsize=9)
        plt.tight_layout(); plt.savefig(out / f"{name}_error_examples.png", dpi=150); plt.close()
    print(res[res.subset.isin(["all"]) | res.subset.str.startswith("lighting")].round(3).to_string(index=False))
    print(f"\nWrote results to {out}")


if __name__ == "__main__":
    main()
