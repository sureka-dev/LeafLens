# LeafLens Under Changing Light - Final Report (ML-08)

*Fill every section with YOUR numbers. Export to final_report.pdf (Word -> Save as PDF, or `pandoc`).*

## 1. Cover & abstract
Project code/title: ML-08 LeafLens Under Changing Light | Team/student IDs: ____ | Mentor: ____

**Abstract (150-200 words):** problem (classifier trained on clean images, used with other cameras/lighting) - data (sources, size, classes) - methods (baseline + MobileNetV2, plant-level split, lighting holdout, temperature scaling, abstention) - main result (e.g. accuracy fell from __% to __% on unseen lighting; colour augmentation recovered __ points; abstention answers __% of images at __% accuracy) - limits (small data, not a diagnosis).

## 2. Problem & objectives
Local context; the 5 measurable outcomes FR-01..FR-05; scope; exclusions (not agricultural diagnosis); stakeholders. (Use docs/T1_definition.md.)

## 3. Literature & sources
Minimum 3 references, e.g. (verify and cite properly):
1. Hughes & Salathé (2015), *An open access repository of images on plant health...* (PlantVillage).
2. Mohanty, Hughes & Salathé (2016), *Using deep learning for image-based plant disease detection*, Frontiers in Plant Science - note its lab-vs-field accuracy gap.
3. Sandler et al. (2018), *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR.
4. Guo et al. (2017), *On Calibration of Modern Neural Networks*, ICML (temperature scaling).
Dataset licence/permission statement: paste docs/data_license_statement.md.

## 4. Data & EDA
Schema table; cleaning log (from `results/manifest_report.md`); statistics; **Fig 1-3** from `results/eda/` each with a caption and one-sentence takeaway; leakage risks discussed (grouping, lighting-label correlation).

## 5. Design & methods
Architecture diagram (data -> manifest -> grouped split -> models -> calibration/abstention -> app). Train/val/test strategy and lighting holdout (state the exact `src.split` command). Baseline features vs MobileNetV2: why. Preprocessing (identical in training and inference). Experiment settings (`results/experiments.csv`).

## 6. Results & experiments
- Model table: majority / logreg / random forest / transfer / transfer+colour-aug on val, test (same lighting) and unseen lighting.
- Per-class recall + confusion matrices; ECE before/after calibration; abstention curve (coverage vs accuracy).
- **3 error examples** (`*_error_examples.png`) with explanations.
- Acceptance tests AT-01..AT-03 with screenshots/logs; CP-5 robustness table.

## 7. Safety & limitations
Privacy (in-memory only, consent log); data suitability (few plants, few devices, class-lighting correlations); failure modes (look-alike stress vs disease, clutter, blur); confidence and abstention policy; known constraints; not an agricultural diagnosis.

## 8. Conclusion & appendix
Practical findings; future improvements (more devices, field images, segmentation of the leaf, test-time white balance); source file list; app screenshots; repo link: ______; AI-usage disclosure.
