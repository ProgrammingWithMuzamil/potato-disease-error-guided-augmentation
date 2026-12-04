"""Notebook cell 14 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M1 — Read-only checks before multi-seed experiments
from pathlib import Path
from google.colab import drive
import json
import shutil
import pandas as pd
import torch
import torchvision

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
CLASSES = ["healthy", "early_blight", "late_blight"]

required = {
    "PlantVillage archive":
        PROJECT / "data/plantvillage_archive/plantdisease.zip",
    "PlantVillage split":
        PROJECT / "manifests/plantvillage_split.csv",
    "Valid field manifest":
        PROJECT / "manifests/irish_field_valid.csv",
    "Corrected augmentation plan":
        PROJECT / "state/corrected_augmentation_plan.json",
    "Original baseline":
        PROJECT / "checkpoints/vit_base/best.pt",
}

missing = []
print("PROJECT:", PROJECT)
for name, path in required.items():
    exists = path.is_file()
    print(f"{'OK' if exists else 'MISSING'} — {name}")
    if not exists:
        missing.append(str(path))

if missing:
    raise FileNotFoundError(
        "Required files missing:\n" + "\n".join(missing)
    )

plant = pd.read_csv(required["PlantVillage split"])
field = pd.read_csv(required["Valid field manifest"])

for column in ["member", "label", "leaf_id", "split"]:
    assert column in plant.columns, f"Plant manifest missing: {column}"
assert {"member", "label"}.issubset(field.columns)

assert not plant[["member", "label", "leaf_id", "split"]].isna().any().any()
assert not field[["member", "label"]].isna().any().any()
assert len(plant) == 2152, f"Unexpected PlantVillage size: {len(plant)}"
assert len(field) == 58707, f"Unexpected field size: {len(field)}"
assert plant.groupby("leaf_id")["split"].nunique().max() == 1, \
    "Leaf overlap between partitions!"

expected_splits = {
    "train": 1296, "feedback": 324,
    "selection": 216, "test": 316,
}
assert plant["split"].value_counts().to_dict() == expected_splits

expected_field = {
    "healthy": 20438,
    "early_blight": 17770,
    "late_blight": 20499,
}
assert field["label"].value_counts().to_dict() == expected_field

print("\nPlantVillage split counts:")
print(pd.crosstab(plant["split"], plant["label"]).reindex(
    index=["train", "feedback", "selection", "test"],
    columns=CLASSES
))
print("\nField counts:", field["label"].value_counts().to_dict())

for filename in ["healthy.zip", "earlyblt.zip", "lateblt.zip"]:
    path = PROJECT / "data/irish_potato_archives" / filename
    print(f"{filename}:",
          f"{path.stat().st_size / 1e9:.2f} GB" if path.is_file()
          else "MISSING")

print("\nPyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("GPU:", torch.cuda.get_device_name(0)
      if torch.cuda.is_available() else "Not available")

runtime_free = shutil.disk_usage("/content").free / 1e9
print(f"Runtime free disk: {runtime_free:.2f} GB")
print("Note: runtime free disk does not measure Google Drive quota.")

print("\nExisting multi-seed folder:",
      (PROJECT / "multiseed").exists())
print("M1 checks passed — existing results preserved.")
