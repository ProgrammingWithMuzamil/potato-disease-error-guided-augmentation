"""Notebook cell 4 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from io import BytesIO
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import requests
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
plant_zip = PROJECT / "data/plantvillage_archive/plantdisease.zip"
field_dir = PROJECT / "data/irish_potato_archives"
manifest_dir = PROJECT / "manifests"
state_file = PROJECT / "state/progress.json"
manifest_dir.mkdir(parents=True, exist_ok=True)

CLASSES = ("healthy", "early_blight", "late_blight")
folder_to_label = {
    "potato___healthy": "healthy",
    "potato___early_blight": "early_blight",
    "potato___late_blight": "late_blight",
}

def save_csv_atomic(frame, path):
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)

# 1. Official leaf grouping metadata download and save.
leaf_map_path = manifest_dir / "plantvillage_leaf_map.json"
if not leaf_map_path.exists():
    url = (
        "https://huggingface.co/datasets/mohanty/PlantVillage/"
        "resolve/main/leaf_grouping/leaf-map.json"
    )
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    leaf_map = response.json()
    if not isinstance(leaf_map, dict):
        raise RuntimeError("Leaf map format is unexpected.")
    leaf_map_path.write_text(json.dumps(leaf_map))
else:
    leaf_map = json.loads(leaf_map_path.read_text())

def leaf_lookup(filename, class_folder):
    identifier = filename.replace("_final_masked", "")
    if "___" in identifier:
        identifier = identifier.split("___")[-1]
    identifier = identifier.split("copy")[0]
    identifier = Path(identifier).stem.strip().lower()

    suggestions = leaf_map.get(identifier, [])
    if len(suggestions) == 1:
        return suggestions[0]
    for suggestion in suggestions:
        if class_folder.lower() in suggestion.lower():
            return suggestion
    return None

# 2. Inspect both copies and confirm they contain identical image bytes.
groups = defaultdict(list)
with zipfile.ZipFile(plant_zip) as z:
    for item in z.infolist():
        if item.is_dir():
            continue
        parts = PurePosixPath(item.filename).parts
        if "__MACOSX" in parts or parts[-1].startswith("._"):
            continue
        if not item.filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        class_folder = next(
            (part for part in parts if part.lower() in folder_to_label),
            None
        )
        if class_folder is not None:
            key = (class_folder.lower(), parts[-1].lower())
            groups[key].append(item)

    print("Potato image entries in ZIP:", sum(map(len, groups.values())))
    print("Distinct class + filename pairs:", len(groups))

    rows, missing_leaf_ids = [], []
    for (class_folder, filename), copies in sorted(groups.items()):
        hashes = [
            hashlib.sha256(z.read(item)).hexdigest()
            for item in copies
        ]
        if len(set(hashes)) != 1:
            raise RuntimeError(
                f"Copies differ for {class_folder}/{filename}. "
                "Send me this error."
            )

        chosen = min(copies, key=lambda item: len(item.filename))
        raw = z.read(chosen)

        # Check that selected bytes decode as an image.
        with Image.open(BytesIO(raw)) as image:
            image.verify()

        leaf_id = leaf_lookup(
            PurePosixPath(chosen.filename).name,
            class_folder
        )
        if leaf_id is None:
            missing_leaf_ids.append(chosen.filename)

        rows.append({
            "archive": str(plant_zip),
            "member": chosen.filename,
            "label": folder_to_label[class_folder],
            "leaf_id": leaf_id,
            "sha256": hashes[0],
            "copies_in_zip": len(copies),
        })

plant = pd.DataFrame(rows)

print("Unique PlantVillage class counts:")
print(plant["label"].value_counts().reindex(CLASSES, fill_value=0))
print("Images without a matched leaf ID:", len(missing_leaf_ids))

if missing_leaf_ids:
    print("First unmatched paths:", missing_leaf_ids[:5])
    raise RuntimeError(
        "Leaf IDs are incomplete. Send me this output; "
        "we will fix the mapping before splitting."
    )

expected_plant = {
    "healthy": 152,
    "early_blight": 1000,
    "late_blight": 1000
}
if plant["label"].value_counts().to_dict() != expected_plant:
    raise RuntimeError(
        "PlantVillage class counts differ from expected. "
        "Send me the counts above."
    )

if plant["sha256"].duplicated().any():
    raise RuntimeError(
        "Identical images remain under different filenames. "
        "Send me this message before splitting."
    )

# 3. Keep all images of one physical leaf in one split.
splitter = StratifiedGroupKFold(
    n_splits=20, shuffle=True, random_state=42
)
fold_number = np.full(len(plant), -1, dtype=int)

for fold, (_, held_indices) in enumerate(
    splitter.split(
        plant,
        y=plant["label"],
        groups=plant["leaf_id"]
    )
):
    fold_number[held_indices] = fold

if (fold_number < 0).any():
    raise RuntimeError("Some images did not receive a fold.")

plant["split"] = np.select(
    [
        fold_number < 12,
        fold_number < 15,
        fold_number < 17
    ],
    ["train", "feedback", "selection"],
    default="test"
)

split_order = ["train", "feedback", "selection", "test"]
counts = pd.crosstab(
    plant["split"], plant["label"]
).reindex(index=split_order, columns=CLASSES, fill_value=0)

if (counts < 5).any().any():
    print(counts)
    raise RuntimeError(
        "A split has fewer than five images in a class. "
        "Send me this output before training."
    )

if plant.groupby("leaf_id")["split"].nunique().max() != 1:
    raise RuntimeError("Leaf leakage detected across splits.")

print("\nPlantVillage split counts:")
print(counts)

# 4. Index field ZIPs without extracting 7.2 GB again.
field_rows = []
field_files = {
    "healthy.zip": ("healthy", 20438),
    "earlyblt.zip": ("early_blight", 17772),
    "lateblt.zip": ("late_blight", 20499),
}

for archive_name, (label, expected) in field_files.items():
    archive_path = field_dir / archive_name
    with zipfile.ZipFile(archive_path) as z:
        members = [
            item.filename for item in z.infolist()
            if not item.is_dir()
            and item.filename.lower().endswith((".jpg", ".jpeg", ".png"))
            and "__MACOSX" not in PurePosixPath(item.filename).parts
            and not PurePosixPath(item.filename).name.startswith("._")
        ]

    if len(members) != expected:
        raise RuntimeError(f"{archive_name}: unexpected image count.")

    field_rows.extend({
        "archive": str(archive_path),
        "member": member,
        "label": label
    } for member in members)

field = pd.DataFrame(field_rows)

plant_path = manifest_dir / "plantvillage_split.csv"
field_path = manifest_dir / "irish_field_test.csv"
save_csv_atomic(plant, plant_path)
save_csv_atomic(field, field_path)
save_csv_atomic(
    counts.reset_index().rename(columns={"split": "subset"}),
    manifest_dir / "plantvillage_split_counts.csv"
)

state = json.loads(state_file.read_text())
state["plant_manifest"] = str(plant_path)
state["field_manifest"] = str(field_path)
state["plant_unique_images"] = len(plant)
state["field_test_images"] = len(field)
if 4 not in state["completed_cells"]:
    state["completed_cells"].append(4)

temporary = state_file.with_suffix(".tmp")
temporary.write_text(json.dumps(state, indent=2))
temporary.replace(state_file)

print("\nCell 4 complete")
print("PlantVillage unique images:", len(plant))
print("Field test images:", len(field))
print("Completed cells:", state["completed_cells"])
