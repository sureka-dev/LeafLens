"""Image perturbations used for the acceptance tests (AT-02 dim+cluttered, AT-03 warm colours,
CP-5 motion blur / clutter). All take and return RGB uint8 arrays."""
import cv2
import numpy as np


def dim(img, factor=0.35, gamma=1.6):
    x = (img.astype(np.float32) / 255.0) ** gamma * factor
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def clutter(img, seed=0, n=14):
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(n):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = min(w, x0 + int(rng.integers(w // 12, w // 4))), min(h, y0 + int(rng.integers(h // 12, h // 4)))
        out[y0:y1, x0:x1] = rng.integers(0, 255, 3)
    for _ in range(n):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(out, p1, p2, tuple(int(v) for v in rng.integers(0, 255, 3)), max(2, w // 80))
    return out


def noise(img, sigma=12, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def dim_cluttered(img, seed=0):
    return noise(dim(clutter(img, seed)), seed=seed)


def warm(img, gains=(1.25, 1.0, 0.75)):
    return np.clip(img.astype(np.float32) * np.array(gains, dtype=np.float32), 0, 255).astype(np.uint8)


def motion_blur(img, k=21):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def gray_world(img):
    """Simple white-balance mitigation: scale each channel so channel means match."""
    x = img.astype(np.float32)
    means = x.reshape(-1, 3).mean(0) + 1e-6
    return np.clip(x * (means.mean() / means), 0, 255).astype(np.uint8)
