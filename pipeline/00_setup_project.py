"""Notebook cell 1 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone
import json

drive.mount("/content/drive")

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
for folder in [
    "data", "manifests", "checkpoints", "results",
    "graphs", "logs", "exports", "state"
]:
    (PROJECT / folder).mkdir(parents=True, exist_ok=True)

state_file = PROJECT / "state" / "progress.json"

if state_file.exists():
    state = json.loads(state_file.read_text())
else:
    state = {
        "title": "A Transformer-Based Framework for Data Augmentation and Potato Disease Detection in Precision Agriculture",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "completed_cells": []
    }

if 1 not in state["completed_cells"]:
    state["completed_cells"].append(1)

temporary_file = state_file.with_suffix(".tmp")
temporary_file.write_text(json.dumps(state, indent=2))
temporary_file.replace(state_file)

print("Cell 1 complete")
print("Project folder:", PROJECT)
print("Completed cells:", state["completed_cells"])
