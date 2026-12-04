"""Notebook cell 12 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# REVISED CELL 11 — resume external field evaluation after image audit
from pathlib import Path
from io import BytesIO
import os, gc, json, math, shutil, zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import vit_b_16, resnet50, efficientnet_b0
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
)

ImageFile.LOAD_TRUNCATED_IMAGES = True
root = Path(PROJECT)
classes = ["healthy", "early_blight", "late_blight"]
class_id = {name: i for i, name in enumerate(classes)}
names = [
    "vit_base", "continued_no_aug", "uniform", "inverse_frequency",
    "class_only", "proposed_pair_aware", "resnet50", "efficientnet_b0",
]
device = torch.device("cuda")
assert torch.cuda.is_available(), "GPU runtime select karein."

original = pd.read_csv(root / "manifests" / "irish_field_test.csv")
valid = pd.read_csv(root / "manifests" / "irish_field_valid.csv")
assert len(original) == 58709 and len(valid) == 58707

audit_dir = root / "state" / "field_image_audit"
audits = {
    label: json.loads((audit_dir / f"{label}.json").read_text())
    for label in classes
}
assert all(report["complete"] for report in audits.values())
bad = {
    (label, entry["member"])
    for label, report in audits.items()
    for entry in report["unreadable"]
}
expected_valid = original.loc[
    [(label, member) not in bad
     for label, member in zip(original["label"], original["member"])]
].reset_index(drop=True)
assert valid[["archive", "member", "label"]].reset_index(drop=True).equals(
    expected_valid[["archive", "member", "label"]]
), "Valid manifest audit se match nahi karta."
assert len(bad) == 2

def checkpoint_path(name):
    if name == "vit_base":
        path = root / "checkpoints" / "vit_base" / "best.pt"
    elif name in ("resnet50", "efficientnet_b0"):
        path = root / "checkpoints" / f"cnn_{name}" / "best.pt"
    else:
        path = root / "checkpoints" / "comparison_arms" / name / "best.pt"
    assert path.exists(), f"Checkpoint missing: {path}"
    return path

def get_model_weights(checkpoint):
    for key in ("model_state", "model_state_dict", "model", "state_dict", "net"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value and all(
            isinstance(item, torch.Tensor) for item in value.values()
        ):
            return value
    if checkpoint and all(
        isinstance(item, torch.Tensor) for item in checkpoint.values()
    ):
        return checkpoint
    raise RuntimeError(f"Model weights not found: {list(checkpoint)[:20]}")

def frozen_model(name):
    if name == "resnet50":
        model = resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 3)
    elif name == "efficientnet_b0":
        model = efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)
    else:
        model = vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, 3)

    checkpoint = torch.load(
        checkpoint_path(name), map_location="cpu", weights_only=False
    )
    model.load_state_dict(get_model_weights(checkpoint), strict=True)
    del checkpoint
    return model.to(device).eval()

class FieldImages(Dataset):
    def __init__(self, rows, archive):
        self.rows = rows.reset_index(drop=True)
        self.archive = str(archive)
        self._zip = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.archive)
        row = self.rows.iloc[index]
        with Image.open(BytesIO(self._zip.read(row["member"]))) as image:
            tensor = normalize(
                to_tensor(prepare_image(image.convert("RGB")))
            )
        return tensor, class_id[row["label"]], row["member"]

def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)

def atomic_json(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)

PART_SIZE = 512
pred_root = root / "results" / "predictions" / "irish_field"
backup_root = root / "state" / "superseded_field_prediction_parts"

def predict_resumable(name, label, rows, archive):
    folder = pred_root / name / label
    folder.mkdir(parents=True, exist_ok=True)
    total_parts = math.ceil(len(rows) / PART_SIZE)

    # Har existing part ko corrected valid manifest se match karein.
    first_needed = total_parts
    for part in range(total_parts):
        path = folder / f"part_{part:05d}.csv"
        if not path.exists():
            first_needed = part
            break
        saved = pd.read_csv(path)
        expected = rows.iloc[part * PART_SIZE : (part + 1) * PART_SIZE]
        if (
            len(saved) != len(expected)
            or saved["member"].tolist() != expected["member"].tolist()
            or saved["label"].tolist() != expected["label"].tolist()
        ):
            first_needed = part
            break

    if first_needed == total_parts:
        print(f"{name} / {label}: already saved", flush=True)
        return

    # Changed row order ke baad wale parts ko backup mein rakhein.
    superseded = [
        p for p in folder.glob("part_*.csv")
        if int(p.stem.split("_")[-1]) >= first_needed
    ]
    if superseded:
        backup = backup_root / name / label
        backup.mkdir(parents=True, exist_ok=True)
        for path in superseded:
            os.replace(path, backup / path.name)
        print(
            f"{name} / {label}: {len(superseded)} changed parts backed up",
            flush=True,
        )

    model = frozen_model(name)
    remaining = rows.iloc[first_needed * PART_SIZE:].reset_index(drop=True)
    loader = DataLoader(
        FieldImages(remaining, archive),
        batch_size=32 if name in ("resnet50", "efficientnet_b0") else 16,
        shuffle=False, num_workers=2, pin_memory=True,
    )
    buffer = []
    part = first_needed
    completed = first_needed * PART_SIZE

    def save_part():
        nonlocal buffer, part
        if buffer:
            atomic_csv(
                pd.DataFrame(buffer),
                folder / f"part_{part:05d}.csv",
            )
            buffer = []
            part += 1

    with torch.inference_mode():
        for images, labels, members in loader:
            with torch.amp.autocast("cuda"):
                logits = model(images.to(device, non_blocking=True))
            probabilities = torch.softmax(
                logits.float(), dim=1
            ).cpu().numpy()

            for truth, member, prob in zip(
                labels.tolist(), members, probabilities
            ):
                guess = int(np.argmax(prob))
                buffer.append({
                    "member": member,
                    "label": classes[truth],
                    "pred": classes[guess],
                    "p_healthy": float(prob[0]),
                    "p_early_blight": float(prob[1]),
                    "p_late_blight": float(prob[2]),
                })
                completed += 1
                if len(buffer) == PART_SIZE:
                    save_part()
                    if part % 8 == 0:
                        print(
                            f"{name} / {label}: "
                            f"{completed}/{len(rows)} saved",
                            flush=True,
                        )
    save_part()
    del model, loader
    gc.collect()
    torch.cuda.empty_cache()
    print(f"{name} / {label}: {len(rows)}/{len(rows)} saved", flush=True)

cache_dir = Path("/content/potato_research_cache/field")
cache_dir.mkdir(parents=True, exist_ok=True)

for label in classes:
    rows = valid[valid["label"].eq(label)].reset_index(drop=True)
    source = Path(rows["archive"].iloc[0])
    assert source.exists()
    cached = cache_dir / source.name

    if cached.exists() and cached.stat().st_size != source.stat().st_size:
        cached.unlink()
    if not cached.exists() and shutil.disk_usage(cache_dir).free > (
        source.stat().st_size * 1.3
    ):
        temporary = cached.with_name(cached.name + ".tmp")
        print(f"\nCopying {label} archive locally...", flush=True)
        shutil.copyfile(source, temporary)
        os.replace(temporary, cached)

    archive = cached if cached.exists() else source
    for name in names:
        predict_resumable(name, label, rows, archive)

    if cached.exists():
        cached.unlink()
    print(f"{label}: all models complete\n", flush=True)

field_results = []
for name in names:
    chunks = []
    for label in classes:
        rows = valid[valid["label"].eq(label)].reset_index(drop=True)
        folder = pred_root / name / label
        parts = sorted(folder.glob("part_*.csv"))
        assert len(parts) == math.ceil(len(rows) / PART_SIZE)
        pred = pd.concat(
            [pd.read_csv(path) for path in parts],
            ignore_index=True,
        )
        assert pred["member"].tolist() == rows["member"].tolist()
        chunks.append(pred)

    all_predictions = pd.concat(chunks, ignore_index=True)
    assert len(all_predictions) == 58707
    true, predicted = all_predictions["label"], all_predictions["pred"]
    cm = confusion_matrix(true, predicted, labels=classes)

    result = {
        "model": name,
        "split": "irish_field",
        "images": len(all_predictions),
        "accuracy": float(accuracy_score(true, predicted)),
        "balanced_accuracy": float(
            balanced_accuracy_score(true, predicted)
        ),
        "macro_f1": float(f1_score(
            true, predicted, labels=classes,
            average="macro", zero_division=0,
        )),
    }
    for i, label in enumerate(classes):
        result[f"{label}_recall"] = float(cm[i, i] / cm[i].sum())
        result[f"{label}_support"] = int(cm[i].sum())
    field_results.append(result)

atomic_csv(
    pd.DataFrame(field_results),
    root / "results" / "irish_field_metrics.csv",
)
atomic_json({
    "original_image_entries": 58709,
    "valid_evaluated_images": 58707,
    "unreadable_excluded": 2,
    "tolerant_decode_recovered": 2,
    "unreadable_by_class": {
        label: len(audits[label]["unreadable"]) for label in classes
    },
    "evaluation_uses_same_valid_images_for_all_models": True,
}, root / "results" / "field_image_quality_summary.json")

for path in (root / "state").glob("*.json"):
    try:
        progress = json.loads(path.read_text())
    except (ValueError, OSError):
        continue
    if isinstance(progress, dict) and isinstance(
        progress.get("completed_cells"), list
    ):
        progress["completed_cells"] = sorted(
            set(progress["completed_cells"]) | {11}
        )
        atomic_json(progress, path)
        break

print("\nCELL 11 COMPLETE — 58,707 valid field images")
print(pd.DataFrame(field_results)[[
    "model", "accuracy", "macro_f1",
    "healthy_recall", "early_blight_recall", "late_blight_recall",
]].to_string(index=False))
