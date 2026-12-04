"""Notebook cell 25 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M12 — Resumable internal-test evaluation of all 21 models
from pathlib import Path
from io import BytesIO
import gc, hashlib, json, os, shutil, zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    precision_recall_fscore_support
)

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
ROOT = PROJECT / "multiseed"
CLASSES = ["healthy", "early_blight", "late_blight"]
freeze_path = ROOT / "frozen_checkpoints.json"
frozen = json.loads(freeze_path.read_text())
assert torch.cuda.is_available(), "GPU enable karein."

def eval_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def eval_json(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)

split_path = PROJECT / "manifests/plantvillage_split.csv"
assert eval_hash(split_path) == \
    frozen["evaluation_inputs"]["plantvillage_split_sha256"]
plant = pd.read_csv(split_path)
test = plant[plant["split"] == "test"].reset_index(drop=True)
assert len(test) == 316
actual = test["label"].map(
    {name: i for i, name in enumerate(CLASSES)}
).to_numpy(dtype=np.int64)
assert not test["member"].isna().any()

cache = Path("/content/potato_multiseed_cache")
cache.mkdir(parents=True, exist_ok=True)
local_zip = cache / "plantdisease.zip"
source_zip = PROJECT / "data/plantvillage_archive/plantdisease.zip"
if (not local_zip.is_file()
    or local_zip.stat().st_size != source_zip.stat().st_size
    or not zipfile.is_zipfile(local_zip)):
    temporary = cache / "plantdisease.zip.tmp"
    shutil.copyfile(source_zip, temporary)
    os.replace(temporary, local_zip)

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def load_frozen_model(record):
    base_path = Path(record["baseline"])
    assert eval_hash(base_path) == record["baseline_sha256"]
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    assert base["seed"] == record["seed"]
    assert base["plan_hash"] == frozen["plan_hash"]

    net = models.vit_b_16(weights=None)
    net.heads.head = nn.Linear(768, 3)
    net.load_state_dict(base["model"], strict=True)
    del base

    if record["arm"] != "vit_base":
        path = Path(record["checkpoint"])
        assert eval_hash(path) == record["checkpoint_sha256"]
        saved = torch.load(path, map_location="cpu", weights_only=False)
        identity = saved["identity"]
        assert identity["seed"] == record["seed"]
        assert identity["arm"] == record["arm"]
        assert identity["plan_hash"] == frozen["plan_hash"]
        assert identity["baseline_sha256"] == record["baseline_sha256"]
        state = net.state_dict()
        expected = {
            name for name, _ in net.named_parameters()
            if name.startswith((
                "encoder.layers.encoder_layer_10.",
                "encoder.layers.encoder_layer_11.",
                "encoder.ln.", "heads."
            ))
        }
        assert set(saved["delta"]) == expected
        for name, value in saved["delta"].items():
            assert state[name].shape == value.shape
            state[name] = value
        net.load_state_dict(state, strict=True)
        del state, saved

    for p in net.parameters():
        p.requires_grad = False
    return net.cuda().eval()

summary = []
for record in frozen["models"]:
    seed, arm = record["seed"], record["arm"]
    out = ROOT / f"seed_{seed}" / "results/internal_test" / arm
    out.mkdir(parents=True, exist_ok=True)
    prediction_path = out / "predictions.npz"
    completion_path = out / "complete.json"

    identity = {
        "seed": seed, "arm": arm,
        "plan_hash": frozen["plan_hash"],
        "checkpoint_sha256": record["checkpoint_sha256"],
        "baseline_sha256": record["baseline_sha256"],
        "split_sha256":
            frozen["evaluation_inputs"]["plantvillage_split_sha256"],
        "dataset": "plantvillage_internal_test",
        "n": 316,
        "batch_size": 8,
        "inference": "float16 autocast; float32 softmax",
    }

    if completion_path.exists():
        completion = json.loads(completion_path.read_text())
        assert completion["identity"] == identity
        assert eval_hash(prediction_path) == completion["predictions_sha256"]
        print(f"{seed} / {arm}: already saved")
    else:
        model = load_frozen_model(record)
        probabilities = []
        with zipfile.ZipFile(local_zip) as archive:
            with torch.inference_mode():
                for start in range(0, len(test), 8):
                    tensors = []
                    for member in test.iloc[start:start + 8]["member"]:
                        with Image.open(BytesIO(
                            archive.read(member)
                        )) as image:
                            padded = ImageOps.pad(
                                image.convert("RGB"), (224, 224),
                                method=Image.Resampling.BILINEAR,
                                color=(128, 128, 128)
                            )
                            tensors.append(eval_transform(padded))
                    images = torch.stack(tensors).cuda()
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(images)
                    probabilities.extend(
                        torch.softmax(logits.float(), dim=1).cpu().tolist()
                    )

        probabilities = np.asarray(probabilities, dtype=np.float32)
        assert probabilities.shape == (316, 3)
        assert np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
        temporary = prediction_path.with_name("predictions.npz.tmp")
        with open(temporary, "wb") as f:
            np.savez_compressed(
                f,
                member=test["member"].to_numpy(dtype=str),
                true=actual,
                predicted=probabilities.argmax(axis=1),
                probabilities=probabilities
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, prediction_path)
        eval_json({
            "identity": identity,
            "predictions_sha256": eval_hash(prediction_path)
        }, completion_path)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{seed} / {arm}: 316/316 saved")

    with np.load(prediction_path, allow_pickle=False) as saved:
        assert np.array_equal(saved["true"], actual)
        assert np.array_equal(
            saved["member"], test["member"].to_numpy(dtype=str)
        )
        predicted = saved["predicted"]
        precision, recall, per_class_f1, support = \
            precision_recall_fscore_support(
                actual, predicted, labels=[0, 1, 2], zero_division=0
            )
        metric = {
            "seed": seed, "arm": arm, "n": len(actual),
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(f1_score(
                actual, predicted, labels=[0, 1, 2],
                average="macro", zero_division=0
            )),
            "balanced_accuracy": float(recall.mean()),
            **{
                f"{name}_recall": float(recall[i])
                for i, name in enumerate(CLASSES)
            },
        }
        eval_json({
            **metric,
            "confusion_matrix": confusion_matrix(
                actual, predicted, labels=[0, 1, 2]
            ).tolist(),
            "class_metrics": [
                {
                    "class": name, "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(per_class_f1[i]),
                    "support": int(support[i])
                }
                for i, name in enumerate(CLASSES)
            ]
        }, out / "metrics.json")
        summary.append(metric)

assert len(summary) == 21
summary_dir = ROOT / "results"
summary_dir.mkdir(parents=True, exist_ok=True)
metrics_path = summary_dir / "internal_test_metrics.csv"
temporary = metrics_path.with_name(metrics_path.name + ".tmp")
frame = pd.DataFrame(summary)
frame.to_csv(temporary, index=False)
os.replace(temporary, metrics_path)

print("\nM12 COMPLETE — internal test only")
print(frame[["seed", "arm", "accuracy", "macro_f1"]].to_string(index=False))
print("Saved:", metrics_path)
print("Field evaluation has not started.")
