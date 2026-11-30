"""Hand-crafted image features for the simple baseline (FR-02): colour + edge texture."""
import cv2
import numpy as np

from .preprocess import resize_square


def extract(img: np.ndarray) -> np.ndarray:
    img = resize_square(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    parts = []
    for ch, upper in ((0, 180), (1, 256), (2, 256)):          # H, S, V histograms
        h = cv2.calcHist([hsv], [ch], None, [16], [0, upper]).ravel()
        parts.append(h / (h.sum() + 1e-8))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    parts += [lab.mean(0) / 255.0, lab.std(0) / 255.0]       # colour statistics
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    eh = np.histogram(mag, bins=8, range=(0, 400))[0].astype(np.float32)
    parts += [eh / (eh.sum() + 1e-8), np.array([gray.std() / 255.0, mag.mean() / 400.0])]
    return np.concatenate(parts).astype(np.float32)
