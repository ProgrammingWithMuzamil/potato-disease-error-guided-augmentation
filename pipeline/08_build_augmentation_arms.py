"""Notebook cell 9 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from pathlib import Path
import hashlib
import json
import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from PIL import Image
from IPython.display import display

if "PotatoZipDataset" not in globals():
    raise RuntimeError(
        "Runtime restart hua hai. Pehle Cell 1 aur Cell 5 rerun karo."
    )

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
arm_dir = PROJECT / "manifests/augmentation_arms"
arm_dir.mkdir(parents=True, exist_ok=True)

plan = json.loads(
    (PROJECT / "state/corrected_augmentation_plan.json").read_text()
)
plant = pd.read_csv(
    PROJECT / "manifests/plantvillage_split.csv"
)
train = plant[
    plant["split"] == "train"
].reset_index(drop=True)

CLASSES = ["healthy", "early_blight", "late_blight"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
budget = plan["fixed_budget_all_augmentation_arms"]
assert budget == 384

# Show the previously saved visual preview again.
preview_path = PROJECT / "graphs/augmentation_preview.png"
print("Training transformations preview:")
display(Image.open(preview_path))

# Rank ORIGINAL training images using the frozen base checkpoint.
checkpoint = torch.load(
    PROJECT / "checkpoints/vit_base/best.pt",
    map_location="cpu",
    weights_only=False
)
model = models.vit_b_16(weights=None)
model.heads.head = nn.Linear(
    model.heads.head.in_features, 3
)
model.load_state_dict(checkpoint["model"])
model = model.cuda().eval()

loader = DataLoader(
    PotatoZipDataset(train, local_zip, augment=False),
    batch_size=8,
    shuffle=False,
    num_workers=2
)

logit_rows = []
with torch.inference_mode():
    for images, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(images.cuda())
        logit_rows.extend(logits.float().cpu().tolist())

assert len(logit_rows) == len(train)

ranked = train[["member", "label"]].copy()
for i, label in enumerate(CLASSES):
    ranked[f"logit_{label}"] = [
        row[i] for row in logit_rows
    ]

ranked["confusion_partner"] = ranked["label"].map(
    plan["confusion_partner"]
)

def margin_against_partner(row):
    partner = row["confusion_partner"]
    if pd.isna(partner):
        return np.nan
    return (
        row[f"logit_{row['label']}"]
        - row[f"logit_{partner}"]
    )

ranked["pair_margin"] = ranked.apply(
    margin_against_partner, axis=1
)

margins_path = arm_dir / "training_pair_margins.csv"
ranked.to_csv(margins_path, index=False)

# Largest-remainder allocation keeps every arm at exactly 384.
def integer_allocation(weights, total):
    weight_sum = sum(weights.values())
    raw = {
        label: total * weights[label] / weight_sum
        for label in CLASSES
    }
    result = {
        label: math.floor(raw[label])
        for label in CLASSES
    }
    remaining = total - sum(result.values())
    order = sorted(
        CLASSES,
        key=lambda label: (
            -(raw[label] - math.floor(raw[label])),
            CLASSES.index(label)
        )
    )
    for label in order[:remaining]:
        result[label] += 1
    return result

counts = train["label"].value_counts().to_dict()
arm_allocations = {
    "continued_no_aug": {label: 0 for label in CLASSES},
    "uniform": integer_allocation(
        {label: 1 for label in CLASSES}, budget
    ),
    "inverse_frequency": integer_allocation(
        {label: 1 / counts[label] for label in CLASSES},
        budget
    ),
    "class_only": plan["proposed_allocation"],
    "proposed_pair_aware": plan["proposed_allocation"],
}

def stable_variant_seed(member, repetition):
    text = f"{member}|variant{repetition}".encode()
    digest = hashlib.blake2b(text, digest_size=8).digest()
    return (int.from_bytes(digest, "big") % (2**31 - 1)) + 1

def selected_sources(label, amount, pair_aware):
    if amount == 0:
        return []

    class_rows = train[train["label"] == label]
    if pair_aware:
        ranking = ranked[
            ranked["label"] == label
        ].sort_values("pair_margin")
        pool_size = math.ceil(
            len(ranking) * plan["hard_training_fraction"]
        )
        pool = ranking.head(pool_size)["member"].tolist()
    else:
        pool = class_rows["member"].tolist()

    rng = random.Random(
        700 + CLASS_TO_INDEX[label]
    )
    rng.shuffle(pool)

    capacity = (
        len(pool) * plan["max_variants_per_original"]
    )
    if amount > capacity:
        raise RuntimeError(
            f"{label}: {amount} requested, capacity {capacity}"
        )

    chosen = []
    for index in range(amount):
        member = pool[index % len(pool)]
        repetition = index // len(pool) + 1
        chosen.append((member, repetition))
    return chosen

source_by_member = train.set_index("member")
summary_rows = []

for arm, allocation in arm_allocations.items():
    original = train.copy()
    original["variant_seed"] = 0
    original["variant_of"] = original["member"]
    original["arm"] = arm

    extra_rows = []
    for label in CLASSES:
        sources = selected_sources(
            label,
            allocation[label],
            pair_aware=(arm == "proposed_pair_aware")
        )
        for member, repetition in sources:
            new_row = source_by_member.loc[member].to_dict()
            new_row["variant_seed"] = stable_variant_seed(
                member, repetition
            )
            new_row["variant_of"] = member
            new_row["arm"] = arm
            extra_rows.append(new_row)

    extra = pd.DataFrame(extra_rows)
    full = (
        pd.concat([original, extra], ignore_index=True)
        if len(extra_rows) else original
    )

    if arm != "continued_no_aug":
        assert len(extra) == budget
        assert extra["variant_of"].value_counts().max() <= 4

    path = arm_dir / f"{arm}.csv"
    full.to_csv(path, index=False)

    summary_rows.append({
        "arm": arm,
        "original_images": len(original),
        "added_variants": len(extra),
        "total_rows": len(full),
        "healthy_variants": allocation["healthy"],
        "early_variants": allocation["early_blight"],
        "late_variants": allocation["late_blight"],
        "manifest": str(path)
    })

summary_table = pd.DataFrame(summary_rows)
summary_path = arm_dir / "comparison_plan.csv"
summary_table.to_csv(summary_path, index=False)

state_file = PROJECT / "state/progress.json"
state = json.loads(state_file.read_text())
state["comparison_plan"] = str(summary_path)
state["training_pair_margins"] = str(margins_path)
if 8 not in state["completed_cells"]:
    state["completed_cells"].append(8)

temporary = state_file.with_suffix(".tmp")
temporary.write_text(json.dumps(state, indent=2))
temporary.replace(state_file)

print("\nSaved comparison plan:")
print(summary_table.drop(columns="manifest").to_string(index=False))
print("\nHard-source margin ranges:")
for label in plan["selected_source_classes"]:
    values = ranked[
        ranked["label"] == label
    ]["pair_margin"]
    print(
        label,
        "minimum:", round(values.min(), 3),
        "median:", round(values.median(), 3)
    )
print("Cell 8 complete")
print("Completed cells:", state["completed_cells"])

del model
torch.cuda.empty_cache()
