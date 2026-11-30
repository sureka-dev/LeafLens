"""Central settings for LeafLens. Change values here, never inside other modules.

Paths can be redirected with environment variables (used by tools/smoke_test.py):
LEAFLENS_DATA_DIR, LEAFLENS_RESULTS_DIR, LEAFLENS_MODELS_DIR
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("LEAFLENS_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("LEAFLENS_RESULTS_DIR", ROOT / "results"))
MODELS_DIR = Path(os.environ.get("LEAFLENS_MODELS_DIR", ROOT / "models"))

RAW_DIR = DATA_DIR / "raw"                   # data/raw/<source>/<lighting>/<label>/<plant_id>__<n>.jpg
SOURCES_CSV = DATA_DIR / "sources.csv"       # one row per <source> folder (license, device, ...)
LABEL_REVIEW_CSV = DATA_DIR / "label_review.csv"  # optional 2nd-annotator labels
MANIFEST_CSV = DATA_DIR / "manifest.csv"
SPLITS_CSV = DATA_DIR / "splits.csv"

SEED = 42
IMG_SIZE = 224
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---- image-quality thresholds (look at results/eda/quality_distributions.png, then tune) ----
BLUR_THRESHOLD = 60.0        # variance of Laplacian on a 224x224 grey image; below = blurry
DARK_THRESHOLD = 60.0        # mean grey level (0-255); below = too dark
BRIGHT_THRESHOLD = 215.0     # above = over-exposed
LOW_CONTRAST_STD = 20.0      # grey-level std; below = washed out
MIN_SIDE = 128               # pixels; smaller original images get a warning
HARD_QUALITY_FLAGS = {"blurry", "too_dark", "too_bright"}  # these make the app abstain

NEAR_DUP_HAMMING = 4         # perceptual-hash distance (of 64 bits) counted as "same photo/leaf"

# ---- abstention / calibration ----
TARGET_ANSWERED_ACC = 0.90   # abstention threshold is chosen on VALIDATION data to reach this
MIN_COVERAGE = 0.30          # ...while still answering at least this share of images
DEFAULT_ABSTAIN_THRESHOLD = 0.60

SCOPE_NOTICE = (
    "LeafLens is an educational demo that sorts a leaf photo into a few visual categories. "
    "It is NOT an agricultural diagnosis: similar-looking nutrient stress and disease marks "
    "can be confused, and one photo can never prove a disease. Ask a local agriculture "
    "officer before acting on any result."
)
PRIVACY_NOTICE = "Your image is processed in memory only. It is not saved or uploaded anywhere."
