"""FR-01 / T2: build the image manifest and flag duplicates, blur and label uncertainty.

Expected layout (one <source> folder per licence + device + location combination):
    data/raw/<source>/<lighting_group>/<label>/<plant_id>__<anything>.jpg
e.g. data/raw/own_phoneA/daylight/tomato_healthy/plant07__2.jpg
Same physical plant -> same <plant_id> (text before '__'), even across lighting folders.
Raw images are only READ, never modified.

Run:  python -m src.manifest
"""
import hashlib
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from . import config
from .preprocess import load_rgb, quality_flags, quality_metrics, resize_square

SCHEMA_COLS = ["image_id", "plant_species", "label", "capture_device", "location_group",
               "lighting_group", "annotator", "license"]


def parse_path(path: Path):
    """data/raw/<source>/<lighting>/<label>/<file> -> dict or None if the layout is wrong."""
    rel = path.relative_to(config.RAW_DIR)
    if len(rel.parts) != 4:
        return None
    source, lighting, label, fname = rel.parts
    stem = Path(fname).stem
    plant = stem.split("__")[0] if "__" in stem else stem
    return dict(image_id=rel.as_posix(), path=rel.as_posix(), source=source, lighting_group=lighting,
                label=label, plant_id=f"{source}:{plant}", plant_species=label.split("_")[0])


def _hash_variants(img: np.ndarray):
    """pHash of the image and of its flipped versions (public datasets often contain flips)."""
    small = resize_square(img, 128)
    out = []
    for v in (small, small[:, ::-1], small[::-1, :], small[::-1, ::-1]):
        out.append(int(str(imagehash.phash(Image.fromarray(np.ascontiguousarray(v)))), 16))
    return out


def _popcount(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(len(x), 8), axis=1).sum(1)


def build_groups(plant_ids, hash_variants, max_dist=config.NEAR_DUP_HAMMING):
    """Union-find: images of the same plant_id, or near-duplicates of each other, share a group_id.
    hash_variants[i] = list of 4 ints (or None for corrupt images). Returns (group_ids, near_dup_flags)."""
    n = len(plant_ids)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first = {}
    for i, p in enumerate(plant_ids):
        if p in first:
            union(i, first[p])
        else:
            first[p] = i

    near = np.zeros(n, dtype=bool)
    ok = [i for i in range(n) if hash_variants[i] is not None]
    if len(ok) > 1:
        base = np.array([hash_variants[i][0] for i in ok], dtype=np.uint64)
        variants = [np.array([hash_variants[i][k] for i in ok], dtype=np.uint64) for k in range(4)]
        for a in range(len(ok)):
            best = np.full(len(ok), 64)
            for v in variants:
                best = np.minimum(best, _popcount(base[a] ^ v))
            for b in np.where(best <= max_dist)[0]:
                if b > a:
                    union(ok[a], ok[b])
                    near[ok[a]] = near[ok[b]] = True

    roots = [find(i) for i in range(n)]
    name = {}
    for i in range(n):  # readable group name = first plant_id in the group
        name.setdefault(roots[i], plant_ids[roots[i]])
    return [name[r] for r in roots], near.tolist()


def build_manifest() -> pd.DataFrame:
    if not config.RAW_DIR.exists():
        raise SystemExit(f"{config.RAW_DIR} not found. See README: data layout.")
    files = sorted(p for p in config.RAW_DIR.rglob("*") if p.suffix.lower() in config.IMG_EXTS)
    rows, bad_layout = [], []
    for p in files:
        meta = parse_path(p)
        (rows if meta else bad_layout).append(meta or p)
    if not rows:
        raise SystemExit("No images found in the expected layout (see README).")

    sources = (pd.read_csv(config.SOURCES_CSV).set_index("source")
               if config.SOURCES_CSV.exists() else pd.DataFrame())
    missing_sources = set()
    for r in rows:
        s = sources.loc[r["source"]] if r["source"] in sources.index else None
        if s is None:
            missing_sources.add(r["source"])
        for col in ("license", "capture_device", "location_group", "annotator"):
            v = s[col] if s is not None and col in s and pd.notna(s[col]) else "unknown"
            r[col] = v

    hashes, exif_time = [], []
    for r in rows:
        full = config.RAW_DIR / r["path"]
        try:
            with Image.open(full) as im:
                exif_time.append(str(im.getexif().get(306, "")))
            img = load_rgb(full)
            m = quality_metrics(img)
            small = resize_square(img)
            r.update(m, width=img.shape[1], height=img.shape[0], corrupt=False,
                     mean_r=float(small[..., 0].mean()), mean_g=float(small[..., 1].mean()),
                     mean_b=float(small[..., 2].mean()),
                     quality_flags=";".join(quality_flags(m)),
                     sha256=hashlib.sha256(full.read_bytes()).hexdigest())
            hashes.append(_hash_variants(img))
        except Exception as e:  # corrupt / unreadable file
            r.update(corrupt=True, quality_flags="corrupt", sha256="", error=str(e)[:80])
            hashes.append(None)
    df = pd.DataFrame(rows)
    df["capture_time"] = exif_time
    df["annotator"] = df["annotator"].astype(str)

    df["group_id"], df["is_near_duplicate"] = build_groups(df["plant_id"].tolist(), hashes)
    df["is_exact_duplicate"] = df.duplicated("sha256", keep="first") & (df["sha256"] != "")
    df["is_blurry"] = df["quality_flags"].str.contains("blurry")

    df["label_uncertain"] = False
    if config.LABEL_REVIEW_CSV.exists():
        rev = pd.read_csv(config.LABEL_REVIEW_CSV).set_index("image_id")["annotator2_label"]
        second = df["image_id"].map(rev)
        df["label_uncertain"] = second.notna() & (second != df["label"])
    df["usable"] = ~df["corrupt"] & ~df["is_exact_duplicate"]

    cols = SCHEMA_COLS + ["path", "source", "plant_id", "group_id", "width", "height", "capture_time",
                          "blur_score", "brightness", "contrast", "mean_r", "mean_g", "mean_b",
                          "quality_flags", "is_blurry", "sha256", "is_exact_duplicate",
                          "is_near_duplicate", "label_uncertain", "corrupt", "usable"]
    df = df.reindex(columns=cols)
    write_report(df, bad_layout, missing_sources)
    return df


def write_report(df, bad_layout, missing_sources):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    L = ["# Manifest report (FR-01)\n",
         f"- images found: **{len(df)}**, usable for training/eval: **{int(df.usable.sum())}**",
         f"- exact duplicates (dropped): {int(df.is_exact_duplicate.sum())}",
         f"- images with a near-duplicate partner (kept, forced into one group): {int(df.is_near_duplicate.sum())}",
         f"- corrupt files: {int(df.corrupt.sum())}",
         f"- blurry (blur_score < {config.BLUR_THRESHOLD}): {int(df.is_blurry.fillna(False).sum())}",
         f"- label-uncertain (annotators disagree): {int(df.label_uncertain.sum())}",
         f"- plant groups: {df.group_id.nunique()}  (images per group: median "
         f"{int(df.groupby('group_id').size().median())})", "",
         "## Images per class x lighting", "```",
         df.pivot_table(index="label", columns="lighting_group", values="image_id",
                        aggfunc="count", fill_value=0).to_string(), "```", ""]
    low = df.groupby("label").size()
    low = low[low < 150]
    if len(low):
        L += [f"> Classes under the 150-image target: {', '.join(f'{k} ({v})' for k, v in low.items())}. "
              "Document this small-data limit in the report.", ""]
    if missing_sources:
        L += [f"> WARNING: no row in sources.csv for: {sorted(missing_sources)} (license/device set to 'unknown')", ""]
    if bad_layout:
        L += [f"> WARNING: {len(bad_layout)} files ignored (wrong folder depth), e.g. {bad_layout[0]}", ""]
    dups = df[df.is_exact_duplicate]
    if len(dups):
        L += ["## Exact duplicates removed", *[f"- {p}" for p in dups.path.head(20)], ""]
    (config.RESULTS_DIR / "manifest_report.md").write_text("\n".join(L), encoding="utf-8")


def main():
    df = build_manifest()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.MANIFEST_CSV, index=False)
    print(f"Wrote {config.MANIFEST_CSV} ({len(df)} rows). Report: {config.RESULTS_DIR / 'manifest_report.md'}")


if __name__ == "__main__":
    main()
