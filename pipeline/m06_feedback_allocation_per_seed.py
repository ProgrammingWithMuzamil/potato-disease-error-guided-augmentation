"""Notebook cell 19 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M6 — Per-seed feedback analysis and allocation
from pathlib import Path
from io import BytesIO
import gc, hashlib, json, math, os, shutil, zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models, transforms
from sklearn.metrics import confusion_matrix

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
ROOT = PROJECT / "multiseed"
CLASSES = ["healthy", "early_blight", "late_blight"]

protocol = json.loads(
    (ROOT / "experiment_plan.json").read_text()
)["plan"]
plan_hash = hashlib.sha256(
    json.dumps(protocol, sort_keys=True).encode()
).hexdigest()

split_path = PROJECT / "manifests/plantvillage_split.csv"
assert hashlib.sha256(split_path.read_bytes()).hexdigest() == \
    protocol["input_sha256"]["plantvillage_split"]
plant = pd.read_csv(split_path)
feedback = plant[plant["split"] == "feedback"].reset_index(drop=True)
counts = plant[plant["split"] == "train"]["label"].value_counts()
assert len(feedback) == 324
assert torch.cuda.is_available(), "GPU enable karein."

cache = Path("/content/potato_multiseed_cache")
cache.mkdir(parents=True, exist_ok=True)
local_zip = cache / "plantdisease.zip"
source_zip = PROJECT / "data/plantvillage_archive/plantdisease.zip"
if (not local_zip.exists()
    or local_zip.stat().st_size != source_zip.stat().st_size
    or not zipfile.is_zipfile(local_zip)):
    temp = cache / "plantdisease.zip.tmp"
    shutil.copyfile(source_zip, temp)
    os.replace(temp, local_zip)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def atomic_json(payload, path):
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

summaries = []
for seed in protocol["seeds"]:
    folder = ROOT / f"seed_{seed}"
    checkpoint = folder / "checkpoints/vit_base/best.pt"
    status = json.loads(
        (folder / "state/baseline_status.json").read_text()
    )
    assert status["complete"] and status["plan_hash"] == plan_hash
    assert checkpoint.is_file(), f"Seed {seed}: best.pt missing."
    checkpoint_hash = file_hash(checkpoint)

    output = folder / "state/feedback_plan.json"
    prediction_path = folder / "results/feedback_predictions.csv"

    if output.exists():
        result = json.loads(output.read_text())
        assert result["plan_hash"] == plan_hash
        assert result["baseline_sha256"] == checkpoint_hash
        assert prediction_path.is_file(), "Feedback predictions missing."
        assert file_hash(prediction_path) == result["predictions_sha256"]
        print(f"\nSeed {seed}: saved feedback plan found.")
    else:
        saved = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        assert saved["seed"] == seed
        assert saved["plan_hash"] == plan_hash

        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(768, 3)
        model.load_state_dict(saved["model"], strict=True)
        model = model.cuda().eval()
        del saved

        predictions = []
        with zipfile.ZipFile(local_zip) as archive:
            with torch.inference_mode():
                for start in range(0, len(feedback), 8):
                    rows = feedback.iloc[start:start + 8]
                    batch = []
                    for member in rows["member"]:
                        with Image.open(BytesIO(
                            archive.read(member)
                        )) as im:
                            image = ImageOps.pad(
                                im.convert("RGB"), (224, 224),
                                method=Image.Resampling.BILINEAR,
                                color=(128, 128, 128)
                            )
                            batch.append(transform(image))
                    images = torch.stack(batch).cuda()
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(images)
                    predictions.extend(
                        logits.argmax(1).cpu().tolist()
                    )

        actual = feedback["label"].map(
            {name: i for i, name in enumerate(CLASSES)}
        ).to_numpy()
        cm = confusion_matrix(
            actual, predictions, labels=[0, 1, 2]
        )
        scores, partners = {}, {}
        for i, name in enumerate(CLASSES):
            support = int(cm[i].sum())
            off = cm[i].copy()
            off[i] = 0
            missed = int(off.sum())
            scores[name] = float(
                0.5 * (missed / support + off.max() / support)
            )
            partners[name] = (
                CLASSES[int(off.argmax())] if missed else None
            )

        budget = min(int(counts.sum()), 4 * int(counts.min()))
        targets = sorted(
            [name for name in CLASSES if scores[name] > 0],
            key=lambda name: (-scores[name], CLASSES.index(name))
        )[:2]
        allocation = {name: 0 for name in CLASSES}
        failure = None

        if not targets:
            failure = "No positive feedback scores."
        else:
            total = sum(scores[name] for name in targets)
            shares = {
                name: budget * scores[name] / total
                for name in targets
            }
            for name in targets:
                allocation[name] = math.floor(shares[name])
            remainder = budget - sum(allocation.values())
            ordered = sorted(
                targets,
                key=lambda name: (
                    -(shares[name] - allocation[name]),
                    CLASSES.index(name)
                )
            )
            for name in ordered[:remainder]:
                allocation[name] += 1
            for name in targets:
                capacity = 4 * math.ceil(0.25 * int(counts[name]))
                if allocation[name] > capacity:
                    failure = f"{name}: hard-pool capacity exceeded."

        frame = feedback[["member", "label", "leaf_id"]].copy()
        frame["predicted_label"] = [
            CLASSES[i] for i in predictions
        ]
        temp = prediction_path.with_name(
            prediction_path.name + ".tmp"
        )
        frame.to_csv(temp, index=False)
        os.replace(temp, prediction_path)

        result = {
            "seed": seed,
            "plan_hash": plan_hash,
            "baseline_sha256": checkpoint_hash,
            "predictions_sha256": file_hash(prediction_path),
            "confusion_matrix": cm.tolist(),
            "scores": scores,
            "partners": partners,
            "budget": budget,
            "allocation": allocation,
            "eligible_for_refinement": failure is None,
            "failure_reason": failure,
        }
        atomic_json(result, output)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("Confusion matrix:", result["confusion_matrix"])
    print("Scores:", result["scores"])
    print("Partners:", result["partners"])
    print("Allocation:", result["allocation"])
    print("Eligible:", result["eligible_for_refinement"])
    if result["failure_reason"]:
        print("Recorded issue:", result["failure_reason"])

    summaries.append({
        "seed": seed,
        **result["allocation"],
        "eligible": result["eligible_for_refinement"]
    })

print("\nM6 COMPLETE")
print(pd.DataFrame(summaries).to_string(index=False))
print("Feedback plans saved. Refinement has not started.")
