# Mentor checkpoints - what to bring

| CP | Bring | Command / file |
|---|---|---|
| CP-1 | Licences, grouping, label reliability | `docs/data_license_statement.md`, `results/manifest_report.md`, `results/label_suspects.csv` |
| CP-2 | Plant-level split proof | `python -m src.split`, `results/acceptance/AT-01_grouping.txt` |
| CP-3 | Model vs simple baseline | `results/experiments.csv`, `results/*_results.csv` (majority < logreg/RF < transfer?) |
| CP-4 | Errors across cameras/light | `results/*_errors.csv`, `*_error_examples.png`, `AT-03_by_device.csv` |
| CP-5 | New image with motion blur/clutter | `python -m src.acceptance --model transfer --mentor-image <file>` |

Record mentor feedback + resulting changes in `docs/experiment_journal.md`.
