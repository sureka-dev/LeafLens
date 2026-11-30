"""Shared preprocessing. Training AND inference both call these functions (NFR-02).

Pipeline: open -> fix EXIF rotation -> RGB -> resize to IMG_SIZE x IMG_SIZE (aspect ratio is
squashed, no crop, so no part of the leaf is lost) -> [model-specific: features or
ImageNet normalisation].
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_rgb(source) -> np.ndarray:
    """Path, file-like object or PIL image -> RGB uint8 array (H, W, 3)."""
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.asarray(img)


def resize_square(img: np.ndarray, size: int = config.IMG_SIZE) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def normalize_chw(img_u8: np.ndarray) -> np.ndarray:
    """Resized uint8 RGB (H,W,3) -> float32 (3,H,W) with ImageNet statistics."""
    x = img_u8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def quality_metrics(img: np.ndarray) -> dict:
    """Blur / exposure metrics, always measured on the resized image so they are comparable."""
    small = resize_square(img)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return {
        "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "min_side": int(min(img.shape[:2])),
    }


def quality_flags(m: dict) -> list:
    flags = []
    if m["blur_score"] < config.BLUR_THRESHOLD:
        flags.append("blurry")
    if m["brightness"] < config.DARK_THRESHOLD:
        flags.append("too_dark")
    if m["brightness"] > config.BRIGHT_THRESHOLD:
        flags.append("too_bright")
    if m["contrast"] < config.LOW_CONTRAST_STD:
        flags.append("low_contrast")
    if m["min_side"] < config.MIN_SIDE:
        flags.append("small_image")
    return flags


FLAG_TEXT = {
    "blurry": "The image looks blurry or out of focus.",
    "too_dark": "The image is very dark.",
    "too_bright": "The image is over-exposed.",
    "low_contrast": "The image has very low contrast (washed out).",
    "small_image": "The image resolution is low.",
}
