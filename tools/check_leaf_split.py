import json
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

classes = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Septoria_leaf_spot",
]

map_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="leaf_grouping/leaf-map.json",
    repo_type="dataset",
)

train_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="splits/color_train.txt",
    repo_type="dataset",
)

test_path = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="splits/color_test.txt",
    repo_type="dataset",
)

leaf_map = json.load(open(map_path, encoding="utf-8"))

def inspect_split(path):
    groups = {c: set() for c in classes}
    counts = {c: 0 for c in classes}
    mapped = {c: 0 for c in classes}

    for line in open(path, encoding="utf-8"):
        image_path = line.strip()
        class_name = Path(image_path).parent.name

        if class_name not in classes:
            continue

        counts[class_name] += 1
        filename = Path(image_path).name
        key = os.path.splitext(filename.rsplit("___", 1)[-1])[0].lower()

        records = leaf_map.get(key, [])
        matching = [
            item for item in records
            if item.startswith(class_name + ":::")
        ]

        if matching:
            mapped[class_name] += 1
            groups[class_name].add(matching[0])

    return counts, mapped, groups

train_counts, train_mapped, train_groups = inspect_split(train_path)
test_counts, test_mapped, test_groups = inspect_split(test_path)

print("\nCLASS-WISE SPLIT CHECK")
for c in classes:
    overlap = train_groups[c] & test_groups[c]
    print(f"\n{c}")
    print("Train images:", train_counts[c])
    print("Test images:", test_counts[c])
    print("Mapped train images:", train_mapped[c])
    print("Mapped test images:", test_mapped[c])
    print("Overlapping leaf groups:", len(overlap))
