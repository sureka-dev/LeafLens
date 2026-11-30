"""Creates FAKE leaf images (coloured ellipses) ONLY to smoke-test the pipeline.
Never use or report results from this data.   python tools/make_synthetic_data.py --out smoke_test/data"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def leaf(cls, rng, warm=False, size=256):
    bg = rng.integers(60, 200, 3).astype(np.uint8)
    img = np.full((size, size, 3), bg, np.uint8)
    for _ in range(6):
        cv2.circle(img, tuple(int(v) for v in rng.integers(0, size, 2)), int(rng.integers(10, 50)),
                   tuple(int(v) for v in rng.integers(40, 220, 3)), -1)
    base = {"healthy": (40, 160, 50), "spotted": (50, 140, 60), "yellowing": (170, 180, 40)}[cls]
    col = tuple(int(np.clip(c + rng.integers(-20, 20), 0, 255)) for c in base)
    cv2.ellipse(img, (size // 2, size // 2), (int(size * .38), int(size * .22)), int(rng.integers(0, 180)), 0, 360, col, -1)
    if cls == "spotted":
        for _ in range(int(rng.integers(8, 16))):
            cv2.circle(img, (int(size / 2 + rng.integers(-60, 60)), int(size / 2 + rng.integers(-30, 30))),
                       int(rng.integers(3, 8)), (110, 70, 30), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    if warm:
        img = np.clip(img.astype(np.float32) * (1.15, 1.0, 0.85), 0, 255).astype(np.uint8)
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="smoke_test/data")
    out = Path(ap.parse_args().out)
    rng = np.random.default_rng(0)
    setups = [("synth_phoneA", "daylight", False), ("synth_phoneB", "warm", True)]
    for src, light, warm in setups:
        for cls in ("healthy", "spotted", "yellowing"):
            d = out / "raw" / src / light / f"tomato_{cls}"
            d.mkdir(parents=True, exist_ok=True)
            for p in range(14):
                for k in range(2):
                    # SAME plant id in both lighting folders (own photos taken twice)
                    img = leaf(cls, np.random.default_rng(hash((cls, p, k, light)) % 2**32), warm)
                    cv2.imwrite(str(d / f"plant{p:02d}__{k}.jpg"), img[..., ::-1])
    (out / "sources.csv").write_text(
        "source,license,capture_device,location_group,annotator,notes\n"
        "synth_phoneA,synthetic,phoneA,garden,me,fake data\nsynth_phoneB,synthetic,phoneB,indoor,me,fake data\n")
    print("synthetic data in", out)


if __name__ == "__main__":
    main()
