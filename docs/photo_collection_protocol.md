# Own-photo collection protocol (SRS section 08 - unique team constraint)

Goal: **15+ NEW non-personal leaves, each photographed in TWO lighting setups**, ideally on 2 devices/locations. The mentor withholds one device/location set for the final test.

1. **Consent / privacy:** photograph only leaves from plants you own or have permission to photograph. No people, faces, house numbers, or screens in frame. Record each permission in `docs/photo_consent_log.md`.
2. **Plants:** give every physical plant an ID (`plant01`, `plant02`, ...). Put 3-5 photos of the same leaf/plant under that ID (different angle/distance) - this is what makes AT-01 testable.
3. **Lighting setups (examples):** A = bright daylight near a window, B = warm indoor bulb in the evening. Name the folders e.g. `daylight`, `warm_bulb`. Keep the camera settings on auto and note the device.
4. **Backgrounds:** take some on plain paper and some on cluttered backgrounds (soil, table, hand-held) - do NOT only photograph on white paper.
5. **Cover each class** in BOTH lighting setups. Otherwise "warm = this class" becomes a shortcut the model can learn (check Fig 1 in EDA).
6. **File names / folders:**
   `data/raw/own_phoneA/daylight/tomato_spotted/plant03__1.jpg`
   (`<source>/<lighting>/<label>/<plant_id>__<n>.jpg`; same `plant_id` in both lighting folders)
7. Add one row per source folder to `data/sources.csv` (device, location, licence, annotator).
8. Second opinion for labels: ask a friend to label 30-50 images independently into `data/label_review.csv` (`image_id,annotator2_label`). Disagreements become `label_uncertain` in the manifest.
