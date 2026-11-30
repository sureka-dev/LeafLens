"""T3: EDA and validity checks.  Writes 3 labelled plots + results/eda/eda_summary.md.

Run:  python -m src.eda
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config


def main():
    df = pd.read_csv(config.MANIFEST_CSV, keep_default_na=False, na_values=[""])
    out = config.RESULTS_DIR / "eda"
    out.mkdir(parents=True, exist_ok=True)
    ok = df[df["usable"].astype(bool)]

    # Figure 1 - class balance per lighting condition
    ct = ok.pivot_table(index="label", columns="lighting_group", values="image_id", aggfunc="count", fill_value=0)
    ax = ct.plot.bar(figsize=(8, 4.5))
    ax.set_title("Fig 1. Images per class and lighting condition")
    ax.set_xlabel("class label"); ax.set_ylabel("number of images")
    plt.tight_layout(); plt.savefig(out / "class_by_lighting.png", dpi=150); plt.close()

    # Figure 2 - blur and brightness distributions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, g in ok.groupby("lighting_group"):
        axes[0].hist(g["blur_score"], bins=30, alpha=0.55, label=name)
        axes[1].hist(g["brightness"], bins=30, alpha=0.55, label=name)
    axes[0].axvline(config.BLUR_THRESHOLD, color="k", ls="--"); axes[0].set_xlabel("blur score (variance of Laplacian)")
    axes[1].axvline(config.DARK_THRESHOLD, color="k", ls="--"); axes[1].axvline(config.BRIGHT_THRESHOLD, color="k", ls="--")
    axes[1].set_xlabel("mean brightness (0-255)")
    for a in axes:
        a.set_ylabel("images"); a.legend(title="lighting")
    fig.suptitle("Fig 2. Image-quality distributions (dashed = thresholds in config.py)")
    plt.tight_layout(); plt.savefig(out / "quality_distributions.png", dpi=150); plt.close()

    # Figure 3 - colour shift: mean RGB per lighting group x device
    key = ok["lighting_group"] + " | " + ok["capture_device"].astype(str)
    mean_rgb = ok.groupby(key)[["mean_r", "mean_g", "mean_b"]].mean()
    ax = mean_rgb.plot.bar(color=["tab:red", "tab:green", "tab:blue"], figsize=(8, 4.5))
    ax.set_title("Fig 3. Mean colour channel by lighting group | device (evidence of domain shift)")
    ax.set_ylabel("mean channel value (0-255)"); ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout()
    plt.savefig(out / "mean_color_by_condition.png", dpi=150); plt.close()

    # Summary / validity notes
    key_cols = ["plant_species", "label", "capture_device", "location_group", "lighting_group", "annotator", "license"]
    L = ["# EDA summary (T3)\n", "## Missing / unknown values (schema fields)\n```",
         pd.DataFrame({"missing": df[key_cols].isna().sum(),
                       "'unknown'": (df[key_cols] == "unknown").sum()}).to_string(), "```\n",
         "## Class counts\n```", ok["label"].value_counts().to_string(), "```\n",
         "## Quality statistics by lighting group\n```",
         ok.groupby("lighting_group")[["blur_score", "brightness", "contrast"]].describe().T.round(1).to_string(), "```\n",
         "## Outliers", f"- blurry images: {int(ok['is_blurry'].sum())}; "
         f"too dark: {int(ok['quality_flags'].fillna('').str.contains('too_dark').sum())}; "
         f"too bright: {int(ok['quality_flags'].fillna('').str.contains('too_bright').sum())}\n"]
    gs = ok.groupby("group_id").size()
    cross = ok.groupby("group_id")["label"].nunique()
    imb = ok["label"].value_counts()
    L += ["## Grouping & leakage risks",
          f"- {len(gs)} plant groups; {int((gs > 1).sum())} groups hold several photos (largest = {gs.max()}). "
          "Random image-level splitting would leak these into test -> splits are by group_id.",
          f"- groups with near-duplicate photos across different plant ids merged: {int(ok['is_near_duplicate'].sum())} images involved.",
          f"- groups containing more than one label (check these by hand): {int((cross > 1).sum())}",
          f"- class imbalance ratio (largest/smallest): {imb.max() / max(imb.min(), 1):.1f}",
          "- feature leakage: the model only sees pixels. lighting_group / device are NEVER model inputs, "
          "but they can correlate with the label (see Fig 1) - a classifier may learn 'warm = diseased'. "
          "Check Fig 1 and report any class that was only photographed in one lighting condition.",
          f"- time ordering: capture_time found for {int((ok['capture_time'].fillna('') != '').sum())} images "
          "(EXIF). If photos of one class were all taken on one day, mention it as a limitation."]
    (out / "eda_summary.md").write_text("\n".join(L), encoding="utf-8")
    print("EDA written to", out)


if __name__ == "__main__":
    main()
