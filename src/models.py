"""Uniform wrappers so evaluate/predict/app treat both models the same way.
Every model exposes:  .classes (list[str])  and  .predict_proba(list_of_RGB_uint8_arrays) -> (n, k)."""
import hashlib
from pathlib import Path

import joblib
import numpy as np

from . import config
from .features import extract
from .preprocess import normalize_chw, resize_square

MODEL_FILES = {"baseline": "baseline.joblib", "transfer": "transfer.pt"}


def available_models():
    return [m for m, f in MODEL_FILES.items() if (config.MODELS_DIR / f).exists()]


def model_version(name: str) -> str:
    f = config.MODELS_DIR / MODEL_FILES[name]
    return f"{name}-{hashlib.sha1(f.read_bytes()).hexdigest()[:8]}"


class BaselineModel:
    def __init__(self, path):
        d = joblib.load(path)
        self.pipe, self.classes = d["pipeline"], list(d["classes"])

    def predict_proba(self, imgs):
        X = np.stack([extract(i) for i in imgs])
        return self.pipe.predict_proba(X)


def build_mobilenet(n_classes, pretrained=True):
    import torch.nn as nn
    from torchvision import models
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v2(weights=weights)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.last_channel, n_classes))
    return m


class TransferModel:
    def __init__(self, path):
        import torch
        self.torch = torch
        ck = torch.load(path, map_location="cpu")
        self.classes = list(ck["classes"])
        self.net = build_mobilenet(len(self.classes), pretrained=False)
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()

    def predict_proba(self, imgs, batch=32):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(imgs), batch):
                x = np.stack([normalize_chw(resize_square(im)) for im in imgs[i:i + batch]])
                out.append(self.torch.softmax(self.net(self.torch.from_numpy(x)), 1).numpy())
        return np.concatenate(out)


def load_model(name: str):
    path = config.MODELS_DIR / MODEL_FILES[name]
    if not path.exists():
        raise SystemExit(f"{path} not found. Train it first (python -m src.train_{name}).")
    return BaselineModel(path) if name == "baseline" else TransferModel(path)
