# Dataset licence / permission statement

| Dataset | URL | Licence (copy exact text) | Date accessed | How used | Cleaning applied |
|---|---|---|---|---|---|
| (public leaf dataset) | | | | training / lighting-shift test | duplicates removed by sha256; flipped copies grouped by perceptual hash |
| Own photos | - | Own work, consented | | training + held-out lighting test | none (raw files unchanged) |

Raw files in `data/raw/` are never edited; every cleaning step is recorded in `results/manifest_report.md`.
Note: some public leaf datasets contain rotated/flipped copies of the same leaf - `src/manifest.py` groups these automatically so they cannot straddle train/test.
