"""Inference with quality warnings, calibrated confidence and abstention (FR-04, FR-05, NFR-03).

CLI:  python -m src.predict path/to/leaf.jpg [--model baseline|transfer]
"""
import argparse
import json

import numpy as np

from . import config
from .evaluate import calibrate
from .models import available_models, load_model, model_version
from .preprocess import FLAG_TEXT, load_rgb, quality_flags, quality_metrics


class LeafLensPredictor:
    def __init__(self, model_name="auto"):
        avail = available_models()
        if not avail:
            raise RuntimeError("No trained model found in models/. Run src.train_baseline or src.train_transfer first.")
        if model_name == "auto":
            model_name = "transfer" if "transfer" in avail else "baseline"
        self.name, self.model = model_name, load_model(model_name)
        self.version = model_version(model_name)
        cal_path = config.MODELS_DIR / f"{model_name}_calibration.json"
        cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
        self.T = cal.get("temperature", 1.0)
        self.threshold = cal.get("threshold", config.DEFAULT_ABSTAIN_THRESHOLD)
        self.calibrated = cal_path.exists()

    def predict(self, source) -> dict:
        """source: path, file-like or PIL image. Never raises for bad input - returns status 'error'."""
        base = dict(model=self.version, scope_notice=config.SCOPE_NOTICE)
        try:
            img = load_rgb(source)
        except Exception as e:
            return dict(base, status="error", label=None, warnings=[f"Could not read this image ({type(e).__name__})."])
        m = quality_metrics(img)
        flags = quality_flags(m)
        warnings = [FLAG_TEXT[f] for f in flags]
        probs = calibrate(self.model.predict_proba([img]), self.T)[0]
        order = np.argsort(-probs)
        top, conf = self.model.classes[order[0]], float(probs[order[0]])
        reasons = []
        if set(flags) & config.HARD_QUALITY_FLAGS:
            reasons.append("poor image quality")
        if conf < self.threshold:
            reasons.append(f"confidence {conf:.2f} is below the threshold {self.threshold:.2f}")
        return dict(base, status="abstained" if reasons else "predicted",
                    label=None if reasons else top, best_guess=top, confidence=conf,
                    probabilities={c: float(p) for c, p in zip(self.model.classes, probs)},
                    quality=dict(m, flags=flags), warnings=warnings, abstain_reasons=reasons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="auto", choices=["auto", "baseline", "transfer"])
    a = ap.parse_args()
    print(json.dumps(LeafLensPredictor(a.model).predict(a.image), indent=2))


if __name__ == "__main__":
    main()
