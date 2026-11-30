# LeafLens Under Changing Light (ML-08)

Leaf-image classifier (3-5 visual classes) that stays honest when camera, lighting and background change:
plant-level splits, a simple baseline vs MobileNetV2, calibration, abstention, and a Streamlit upload app.
**Educational demo - not an agricultural diagnosis.**

## 1. Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU build, smaller
pip install -r requirements.txt
```
Check everything works on **fake** data first (never report these numbers):
```bash
python tools/smoke_test.py            # add --with-transfer to test the PyTorch path too
pytest -q
```

## 2. Data layout
```
data/raw/<source>/<lighting_group>/<label>/<plant_id>__<n>.jpg
data/sources.csv         # one row per <source>: license, capture_device, location_group, annotator
data/label_review.csv    # optional: image_id,annotator2_label  (second annotator)
```
Read `docs/photo_collection_protocol.md` for the photo rules (15+ leaves, two lighting setups, consent).
Public dataset images: copy them into `data/raw/public_<name>/<lighting>/<label>/` (use the dataset's own labels, 3-5 classes, 150+ images per class where feasible). Raw files are never edited.

## 3. Run order (each step produces evidence for the report)
```bash
python -m src.manifest                         # FR-01  manifest, duplicates, blur       -> results/manifest_report.md
python -m src.eda                              # T3     3 labelled figures + summary     -> results/eda/
python -m src.split                            # FR-03  plant-level split (CP-2)
python -m src.train_baseline                   # FR-02  baseline + label suspects
python -m src.train_transfer --aug basic       # FR-02  MobileNetV2 candidate
python -m src.evaluate --model baseline        # FR-04  recall, confusion matrix, calibration, abstention
python -m src.evaluate --model transfer
python -m src.acceptance --model transfer      # AT-01..03, CP-5 evidence -> results/acceptance/
streamlit run app.py                           # FR-05  prototype UI
```
**Lighting-shift experiment (the core of the project):**
```bash
python -m src.split --train-lighting daylight        # train/val on daylight only; test keeps the other lighting
python -m src.train_transfer --aug basic             # does it drop on unseen lighting?
python -m src.train_transfer --aug color             # mitigation: colour / white-balance augmentation
python -m src.evaluate --model transfer              # compare 'lighting_group=...' rows
```
Mentor's withheld device/location: `python -m src.split --holdout-col capture_device --holdout-values <device>`.

## 4. Preprocessing (NFR-02)
`src/preprocess.py` is the single place for: EXIF rotation fix -> RGB -> resize 224x224 -> ImageNet normalisation (transfer) or colour/edge features (baseline). Training, evaluation and the app all import it.

## 5. Folder map
`src/` code, `app.py` UI, `tests/` unit tests, `tools/` smoke test, `data/` data + manifest + splits, `models/` trained models + calibration, `results/` all evidence, `docs/` T1 definition, protocol, journal, report template, checklists, SRS.pdf.

## 6. Submission checklist (SRS section 13)
- [ ] `docs/SRS.pdf` (included)  - [ ] `final_report.pdf` (from `docs/final_report_template.md`)  - [ ] this README
- [ ] `requirements.txt` / `environment.yml`  - [ ] source code  - [ ] `data/manifest.csv`, `data/sources.csv`, consent log
- [ ] results table (`results/*_results.csv`) and acceptance evidence (`results/acceptance/`) + screenshots
- [ ] 3-5 minute demo video (`docs/DEMO_SCRIPT.md`)  - [ ] experiment journal, AI disclosure, repo link

## 7. Honest limits
Small data, few devices, 3-5 classes. Quality thresholds in `src/config.py` must be tuned on YOUR data (look at `results/eda/quality_distributions.png`). Results from `smoke_test/` are fake.
