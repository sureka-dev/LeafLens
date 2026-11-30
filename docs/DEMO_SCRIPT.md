# 3-5 minute demo script

1. (0:00) Problem: classifier trained on clean images, used in the field. Show scope notice.
2. (0:30) Data: show `manifest_report.md` + EDA Fig 3 (colour shift between lighting/devices).
3. (1:00) Split: show `AT-01_grouping.txt` - same leaf, one partition.
4. (1:30) Results: baseline vs transfer table; in-distribution vs unseen lighting (the drop is the finding).
5. (2:15) Per-class recall + confusion matrix; one error example and why it happens.
6. (2:45) Live app: sharp photo -> prediction; dim/cluttered photo -> quality warning + abstain; non-image file -> graceful error.
7. (3:45) Limits: small data, 3-5 classes, not a diagnosis. Next steps.
