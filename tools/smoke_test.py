"""One-command end-to-end check on FAKE data (never use its numbers in your report).
    python tools/smoke_test.py [--with-transfer]"""
import argparse, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--with-transfer", action="store_true")
a = ap.parse_args()
base = ROOT / "smoke_test"
env = dict(os.environ, LEAFLENS_DATA_DIR=str(base / "data"), LEAFLENS_RESULTS_DIR=str(base / "results"),
           LEAFLENS_MODELS_DIR=str(base / "models"))


def run(*args):
    print("\n$ python", *args)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


run("tools/make_synthetic_data.py", "--out", str(base / "data"))
for m in ("src.manifest", "src.eda", "src.split", "src.train_baseline"):
    run("-m", m)
run("-m", "src.evaluate", "--model", "baseline")
run("-m", "src.acceptance", "--model", "baseline")
if a.with_transfer:
    run("-m", "src.train_transfer", "--weights", "none", "--epochs", "2", "--aug", "color")
    run("-m", "src.evaluate", "--model", "transfer")
    run("-m", "src.acceptance", "--model", "transfer")
first = next((base / "data" / "raw").rglob("*.jpg"))
run("-m", "src.predict", str(first), "--model", "baseline")
print("\nSMOKE TEST PASSED")
