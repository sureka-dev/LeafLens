import json
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

classes = ["Tomato___healthy", "Tomato___Early_blight", "Tomato___Septoria_leaf_spot"]

mp = hf_hub_download(repo_id="mohanty/PlantVillage", filename="leaf_grouping/leaf-map.json", repo_type="dataset")
leaf_map = json.load(open(mp, encoding="utf-8"))

for split in ["color_train.txt", "color_test.txt"]:
    p = hf_hub_download(repo_id="mohanty/PlantVillage", filename="splits/" + split, repo_type="dataset")
    print("\n", split)
    for c in classes:
        missing = []
        for line in open(p, encoding="utf-8"):
            path = line.strip()
            if Path(path).parent.name != c:
                continue
            key = os.path.splitext(Path(path).name.rsplit("___", 1)[-1])[0].lower()
            if not any(x.startswith(c + ":::") for x in leaf_map.get(key, [])):
                missing.append(Path(path).name)
        print(c, "- unmatched:", len(missing))
        for name in missing[:3]:
            print(" ", name)
