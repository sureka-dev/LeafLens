"""T5 / section 10: acceptance tests AT-01..AT-03 + CP-5, with evidence files in results/acceptance/.

AT-01  same leaf photographed several times -> all variants in ONE partition
AT-02  dim, cluttered image -> model reports confidence and (preferably) abstains
AT-03  new device with warmer colours -> compare performance, test a mitigation
CP-5   motion blur / background clutter on completely new images

Run:  python -m src.acceptance --model baseline
      python -m src.acceptance --model transfer --mentor-image path/to/mentor.jpg
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from . import config, perturb
from .data_utils import load_table
from .predict import LeafLensPredictor
from .preprocess import load_rgb
from .split import check_integrity


def at01(df, out):
    check_integrity(df[["group_id", "partition"]])
    live = df[df.partition != "dropped"]
    multi = live.groupby("group_id").filter(lambda g: len(g) > 1)
    lines = ["AT-01  Same leaf photographed multiple times -> one partition", "RESULT: PASS (no group spans two partitions)",
             f"groups: {live.group_id.nunique()}, groups with >1 photo: {multi.group_id.nunique()}", ""]
    for gid, g in list(multi.groupby("group_id"))[:15]:
        lines.append(f"  {gid}: {len(g)} images -> partition(s) {sorted(g.partition.unique())}")
    (out / "AT-01_grouping.txt").write_text("\n".join(lines), encoding="utf-8")
    print("AT-01 PASS")


def batch_predict(pred, imgs):
    return [pred.predict(__import__("PIL.Image", fromlist=["Image"]).fromarray(i)) for i in imgs]


def at02_cp5(pred, test, out, n=30):
    sample = test.sample(min(n, len(test)), random_state=config.SEED)
    imgs = [load_rgb(p) for p in sample.abs_path]
    variants = {
        "original": imgs,
        "dim_cluttered (AT-02)": [perturb.dim_cluttered(i, s) for s, i in enumerate(imgs)],
        "motion_blur (CP-5)": [perturb.motion_blur(i) for i in imgs],
        "clutter_only (CP-5)": [perturb.clutter(i, s) for s, i in enumerate(imgs)],
    }
    rows, examples = [], {}
    for name, ims in variants.items():
        res = batch_predict(pred, ims)
        ans = [r for r in res if r["status"] == "predicted"]
        correct = [r["label"] == t for r, t in zip(res, sample.label) if r["status"] == "predicted"]
        rows.append(dict(variant=name, n=len(res), abstain_rate=1 - len(ans) / len(res),
                         mean_confidence=np.mean([r["confidence"] for r in res]),
                         acc_on_answered=np.mean(correct) if correct else np.nan))
        examples[name] = (ims[0], res[0])
    pd.DataFrame(rows).round(3).to_csv(out / "AT-02_CP-5_robustness.csv", index=False)
    fig, axes = plt.subplots(1, len(examples), figsize=(4 * len(examples), 4.3))
    for ax, (name, (im, r)) in zip(axes, examples.items()):
        ax.imshow(im); ax.axis("off")
        ax.set_title(f"{name}\n{r['status']}: {r.get('label') or r.get('best_guess')} ({r['confidence']:.2f})", fontsize=9)
    plt.tight_layout(); plt.savefig(out / "AT-02_examples.png", dpi=150); plt.close()
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def at03(pred, test, out):
    imgs = [load_rgb(p) for p in test.abs_path]
    y = test.label.values
    variants = {"original": imgs, "warm (R x1.25, B x0.75)": [perturb.warm(i) for i in imgs],
                "warm + gray-world white balance (mitigation)": [perturb.gray_world(perturb.warm(i)) for i in imgs]}
    rows = []
    for name, ims in variants.items():
        probs = pred.model.predict_proba(ims)
        guess = np.array(pred.model.classes)[probs.argmax(1)]
        rows.append(dict(model=pred.name, variant=name, n=len(y), accuracy=accuracy_score(y, guess),
                         macro_f1=f1_score(y, guess, average="macro")))
    r = pd.DataFrame(rows).round(3)
    r.to_csv(out / "AT-03_warm_shift.csv", index=False)
    print(r.to_string(index=False))
    # real device comparison, if the data has several devices
    dev = test.assign(pred=np.array(pred.model.classes)[pred.model.predict_proba(
        [load_rgb(p) for p in test.abs_path]).argmax(1)])
    by = dev.groupby("capture_device").apply(lambda g: pd.Series(dict(n=len(g), accuracy=(g.pred == g.label).mean())),
                                              include_groups=False).round(3)
    by.to_csv(out / "AT-03_by_device.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="auto", choices=["auto", "baseline", "transfer"])
    ap.add_argument("--mentor-image", help="run the mentor-supplied image through the predictor (CP-5)")
    a = ap.parse_args()
    out = config.RESULTS_DIR / "acceptance"
    out.mkdir(parents=True, exist_ok=True)
    df = load_table()
    pred = LeafLensPredictor(a.model)
    test = df[df.partition.isin(["test", "holdout"])].reset_index(drop=True)
    if test.empty:
        raise SystemExit("No test images.")
    at01(df, out)
    print("\nAT-02 / CP-5 (abstention on degraded images)")
    at02_cp5(pred, test, out)
    print("\nAT-03 (warmer colours)")
    at03(pred, test, out)
    if a.mentor_image:
        r = pred.predict(a.mentor_image)
        (out / "mentor_image_result.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        print("\nMentor image:", r["status"], r.get("label") or r.get("best_guess"), f"{r.get('confidence', 0):.2f}")
    print(f"\nEvidence written to {out}")


if __name__ == "__main__":
    main()
