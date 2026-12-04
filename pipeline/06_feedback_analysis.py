"""Notebook cell 7 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from pathlib import Path
from io import BytesIO
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support
)
from torch.utils.data import DataLoader
from torchvision import models

if "PotatoZipDataset" not in globals():
    raise RuntimeError(
        "Runtime restart hua hai. Pehle Cell 1 aur Cell 5 rerun karo."
    )

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
result_dir = PROJECT / "results/feedback"
result_dir.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(
    PROJECT / "manifests/plantvillage_split.csv"
)
feedback_rows = manifest[
    manifest["split"] == "feedback"
].reset_index(drop=True)
train_rows = manifest[
    manifest["split"] == "train"
].reset_index(drop=True)

best_path = PROJECT / "checkpoints/vit_base/best.pt"
saved = torch.load(
    best_path, map_location="cpu", weights_only=False
)

model = models.vit_b_16(weights=None)
model.heads.head = nn.Linear(
    model.heads.head.in_features, 3
)
model.load_state_dict(saved["model"])
model = model.cuda().eval()

loader = DataLoader(
    PotatoZipDataset(feedback_rows, local_zip),
    batch_size=8,
    shuffle=False,
    num_workers=2
)

actual, predicted = [], []
probabilities = []

with torch.inference_mode():
    for images, labels in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(images.cuda())

        probs = torch.softmax(logits.float(), dim=1)
        actual.extend(labels.tolist())
        predicted.extend(probs.argmax(dim=1).cpu().tolist())
        probabilities.extend(probs.cpu().tolist())

cm = confusion_matrix(
    actual, predicted, labels=[0, 1, 2]
)
precision, recall, f1, support = (
    precision_recall_fscore_support(
        actual, predicted,
        labels=[0, 1, 2],
        zero_division=0
    )
)

metrics = pd.DataFrame({
    "class": CLASSES,
    "support": support.astype(int),
    "precision": precision,
    "recall": recall,
    "f1": f1
})

prediction_table = feedback_rows[
    ["member", "label", "leaf_id"]
].copy()
prediction_table["prediction"] = [
    CLASSES[index] for index in predicted
]
for index, label in enumerate(CLASSES):
    prediction_table[f"prob_{label}"] = [
        row[index] for row in probabilities
    ]

prediction_table.to_csv(
    result_dir / "predictions.csv", index=False
)
metrics.to_csv(
    result_dir / "class_metrics.csv", index=False
)
pd.DataFrame(
    cm, index=CLASSES, columns=CLASSES
).to_csv(result_dir / "confusion_matrix.csv")

fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
ax.set(
    xticks=range(3), yticks=range(3),
    xticklabels=CLASSES, yticklabels=CLASSES,
    xlabel="Predicted", ylabel="Actual",
    title="PlantVillage feedback confusion matrix"
)
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]),
                ha="center", va="center")
fig.tight_layout()
fig.savefig(
    PROJECT / "graphs/feedback_confusion.png",
    dpi=200
)
plt.show()

# Proposed rule: class F1 + largest directional confusion.
difficulty = {}
for i, label in enumerate(CLASSES):
    directional_errors = [
        cm[i, j] / support[i]
        for j in range(3) if j != i
    ]
    difficulty[label] = (
        0.5 * (1.0 - float(f1[i]))
        + 0.5 * max(directional_errors)
    )

budget = len(train_rows)
allocation = {label: 0 for label in CLASSES}
eligible = sorted(
    [label for label in CLASSES if difficulty[label] > 0],
    key=lambda label: (-difficulty[label], CLASSES.index(label))
)[:2]

if eligible:
    total = sum(difficulty[label] for label in eligible)
    raw = {
        label: budget * difficulty[label] / total
        for label in eligible
    }
    for label in eligible:
        allocation[label] = int(np.floor(raw[label]))

    remaining = budget - sum(allocation.values())
    order = sorted(
        eligible,
        key=lambda label: (
            -(raw[label] - np.floor(raw[label])),
            CLASSES.index(label)
        )
    )
    for label in order[:remaining]:
        allocation[label] += 1

# Extra audit: possible visually similar images across splits.
# dHash matches are candidates for review, NOT proof of duplicates.
def dhash(image):
    small = ImageOps.grayscale(image).resize(
        (9, 8), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(small)
    bits = (pixels[:, :-1] > pixels[:, 1:]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value

with zipfile.ZipFile(local_zip) as z:
    hashes = []
    for member in manifest["member"]:
        with Image.open(BytesIO(z.read(member))) as image:
            hashes.append(dhash(image))

audit = manifest[["member", "label", "split"]].copy()
audit["dhash"] = hashes
training = audit[audit["split"] == "train"]
held_out = audit[audit["split"] != "train"]

candidates = []
training_hashes = training["dhash"].tolist()
training_members = training["member"].tolist()

for row in held_out.itertuples():
    distances = [
        (int(row.dhash) ^ int(value)).bit_count()
        for value in training_hashes
    ]
    nearest = int(np.argmin(distances))
    if distances[nearest] <= 2:
        candidates.append({
            "split": row.split,
            "member": row.member,
            "closest_train_member": training_members[nearest],
            "dhash_distance": distances[nearest]
        })

pd.DataFrame(
    candidates,
    columns=[
        "split", "member",
        "closest_train_member", "dhash_distance"
    ]
).to_csv(
    result_dir / "visual_similarity_candidates.csv",
    index=False
)

summary = {
    "checkpoint_epoch": int(saved["epoch"]),
    "feedback_images": len(feedback_rows),
    "confusion_matrix": cm.tolist(),
    "difficulty": difficulty,
    "augmentation_budget": budget,
    "allocation": allocation,
    "visual_similarity_candidates": len(candidates),
    "has_feedback_errors": bool(np.sum(cm) - np.trace(cm))
}
summary_path = result_dir / "summary.json"
temporary = summary_path.with_suffix(".tmp")
temporary.write_text(json.dumps(summary, indent=2))
temporary.replace(summary_path)

state_file = PROJECT / "state/progress.json"
state = json.loads(state_file.read_text())
state["feedback_summary"] = str(summary_path)
state["feedback_has_errors"] = summary["has_feedback_errors"]
if 7 not in state["completed_cells"]:
    state["completed_cells"].append(7)
temporary = state_file.with_suffix(".tmp")
temporary.write_text(json.dumps(state, indent=2))
temporary.replace(state_file)

print("\nClass metrics:")
print(metrics.to_string(index=False))
print("\nConfusion matrix:\n", cm)
print("Difficulty scores:", difficulty)
print("Proposed allocation:", allocation)
print("Visual similarity candidates for review:", len(candidates))

if not summary["has_feedback_errors"]:
    print(
        "NO FEEDBACK ERRORS: current confusion-guided rule "
        "has no target. Do not run augmentation training yet."
    )

print("Cell 7 complete")
print("Completed cells:", state["completed_cells"])

del model
torch.cuda.empty_cache()
