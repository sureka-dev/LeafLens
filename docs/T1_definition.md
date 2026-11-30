# T1 - Definition: LeafLens (ML-08)

**Team / student IDs:** ______________  **Mentor:** ______________

## Use case
A small educational crop-advisory demo. A student, farmer-in-training or teacher photographs ONE leaf with a phone; LeafLens says which of a few *visual categories* it resembles, how sure it is, or that it cannot tell.

## Target / output definition
- Input: one RGB photo of a single leaf (JPG/PNG), any phone camera, any lighting, any background.
- Output: one of **K = 3-5 classes** (fill in: `________`, `________`, `________`) **or ABSTAIN**, plus a calibrated confidence and quality warnings.
- Classes describe *appearance* (e.g. "healthy-looking", "spotted", "yellowing"), never a confirmed disease.

## Decision user
Learner / teacher in a classroom demo who decides whether to retake the photo or ask an agriculture officer. The tool never triggers treatment decisions.

## Exclusions (what LeafLens does NOT do)
Agricultural diagnosis; pest/disease certainty from one photo; plants or classes outside the training list; multiple leaves per photo; any photo of people.

## Stakeholders
Students (users), mentor/evaluators, farmers (indirect), plant-dataset owners (licences).

## Requirement traceability

| Req | What | Implemented in | Evidence file |
|---|---|---|---|
| FR-01 | Manifest; duplicates, blur, label uncertainty | `src/manifest.py`, `src/train_baseline.py` (label suspects) | `data/manifest.csv`, `results/manifest_report.md`, `results/label_suspects.csv` |
| FR-02 | Baseline + transfer-learning candidate | `src/train_baseline.py`, `src/train_transfer.py` | `results/experiments.csv`, `models/` |
| FR-03 | Plant/location split; separate lighting condition | `src/split.py` (`--train-lighting`, `--holdout-col`) | `data/splits.csv`, `results/*_results.csv` (lighting rows) |
| FR-04 | Per-class recall, confusion matrix, calibration/abstention | `src/evaluate.py` | `results/*_per_class_recall.csv`, `*_cm_*.png`, `*_calibration_abstention.png` |
| FR-05 | Upload + quality warning + scope notice | `app.py`, `src/predict.py` | screenshots in `docs/screenshots/` |
| NFR-01 | No upload/storage without permission | app processes in memory only; no network calls; photos consent log | `docs/photo_consent_log.md`, code review |
| NFR-02 | Identical, documented preprocessing | `src/preprocess.py` used by training + inference | README "Preprocessing" |
| NFR-03 | No disease certainty from one photo | `config.SCOPE_NOTICE`, wording in `app.py` | app screenshots |
| AT-01 | Same leaf, several photos -> one partition | `src/acceptance.py` | `results/acceptance/AT-01_grouping.txt` |
| AT-02 | Dim cluttered image -> confidence / abstain | `src/acceptance.py` | `results/acceptance/AT-02_CP-5_robustness.csv`, `AT-02_examples.png` |
| AT-03 | Warmer device colours | `src/acceptance.py` | `results/acceptance/AT-03_warm_shift.csv` |
