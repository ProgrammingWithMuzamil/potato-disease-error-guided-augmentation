"""Notebook cell 15 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M2 — Freeze supplementary experiment plan
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import torch
import torchvision

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
MULTISEED = PROJECT / "multiseed"
MULTISEED.mkdir(parents=True, exist_ok=True)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

inputs = {
    "plantvillage_split": PROJECT / "manifests/plantvillage_split.csv",
    "irish_field_valid": PROJECT / "manifests/irish_field_valid.csv",
}

plan = {
    "protocol_version": "supplementary_multiseed_v1",
    "title": (
        "A Transformer-Based Framework for Data Augmentation "
        "and Potato Disease Detection in Precision Agriculture"
    ),
    "seeds": [42, 123, 2026],
    "split": "existing fixed leaf-grouped split",
    "input_sha256": {
        name: sha256_file(path) for name, path in inputs.items()
    },
    "model": "torchvision ViT-B/16, IMAGENET1K_V1",
    "baseline": {
        "independent_training_per_seed": True,
        "reuse_original_seed42_checkpoint": False,
        "trainable": "all parameters",
        "optimizer": "AdamW",
        "learning_rate": 2e-5,
        "weight_decay": 0.05,
        "batch_size": 8,
        "max_epochs": 12,
        "patience": 3,
        "gradient_clip": 1.0,
        "checkpoint_metric": "selection macro-F1",
        "ties": "retain earlier checkpoint",
    },
    "refinement": {
        "initialize": "same seed's selected baseline",
        "trainable": "last two encoder blocks, final norm, head",
        "optimizer": "AdamW",
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "batch_size": 8,
        "max_epochs": 5,
        "patience": 2,
        "gradient_clip": 1.0,
        "rows_per_epoch": 1680,
        "checkpoint_metric": "selection macro-F1",
        "ties": "retain earlier checkpoint",
    },
    "augmentation": {
        "budget": 384,
        "hard_pool_fraction": 0.25,
        "max_variants_per_source": 4,
        "horizontal_flip_probability": 0.5,
        "rotation_degrees": [-10, 10],
        "brightness_factor": [0.92, 1.08],
        "contrast_factor": [0.92, 1.08],
        "deterministic_variants": True,
    },
    "arms": [
        "vit_base",
        "continued_no_aug",
        "uniform",
        "inverse_frequency",
        "class_only",
        "proposed_pair_aware",
        "random_pool_matched",
    ],
    "feedback_policy": {
        "recompute_per_seed": True,
        "rule": "existing corrected missed-rate/directional-error rule",
        "target_classes": "at most two positive-score classes",
        "integer_allocation": "largest remainder",
        "no_positive_scores_or_capacity_failure": (
            "record failure and stop affected seed; "
            "do not invent a replacement allocation"
        ),
    },
    "random_pool_matched": {
        "allocation": "same as proposed within each seed",
        "pool_size": "same ceil(0.25 * class training count)",
        "selection": "random, without margin ranking",
        "reuse": "same cyclic assignment and repetition counts",
        "other_settings": "matched to proposed",
    },
    "evaluation": {
        "internal_test_images": 316,
        "field_images": 58707,
        "primary_metric": "field macro-F1",
        "comparisons": [
            "proposed_pair_aware - class_only",
            "proposed_pair_aware - uniform",
            "proposed_pair_aware - random_pool_matched",
        ],
        "reporting": (
            "all per-seed outcomes; mean and sample SD; "
            "paired per-seed differences; failures disclosed"
        ),
        "restriction": (
            "no tuning using internal-test or field results; "
            "this is supplementary analysis after original evaluation"
        ),
    },
    "storage_policy": {
        "original_results": "preserve",
        "resume": "save after each completed epoch",
        "refinement_checkpoints": (
            "save trainable-parameter deltas plus baseline identity"
        ),
        "completed_resume_files": (
            "remove only after verified final checkpoint and history"
        ),
    },
}

plan_path = MULTISEED / "experiment_plan.json"

def atomic_json(payload, destination):
    temporary = destination.with_name(destination.name + ".tmp")
    with open(temporary, "w") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, destination)

if plan_path.exists():
    saved = json.loads(plan_path.read_text())
    if saved["plan"] != plan:
        raise RuntimeError(
            "Saved plan differs. Stop here; do not overwrite it."
        )
    print("Existing identical plan found — preserved.")
else:
    atomic_json({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "plan": plan,
    }, plan_path)
    print("Experiment plan saved.")

environment = {
    "recorded_utc": datetime.now(timezone.utc).isoformat(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.version.cuda,
    "gpu": (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available() else None
    ),
}
env_name = datetime.now(timezone.utc).strftime(
    "environment_%Y%m%dT%H%M%S%f.json"
)
atomic_json(environment, MULTISEED / env_name)

for seed in plan["seeds"]:
    folder = MULTISEED / f"seed_{seed}"
    for subfolder in [
        "checkpoints", "manifests", "results", "logs", "state"
    ]:
        (folder / subfolder).mkdir(parents=True, exist_ok=True)

print("\nM2 COMPLETE")
print("Seeds:", plan["seeds"])
print("Models/arms per seed:", len(plan["arms"]))
print("Plan:", plan_path)
print("Original checkpoints/results preserved.")
print("Training has not started.")
