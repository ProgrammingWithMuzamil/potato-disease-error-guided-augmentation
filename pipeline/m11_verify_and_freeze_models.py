"""Notebook cell 24 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M11 — Verify and freeze all 21 models before evaluation
from pathlib import Path
import gc, hashlib, json, os
import pandas as pd
import torch
from torch import nn
from torchvision import models

ROOT = Path(
    "/content/drive/MyDrive/Potato_Disease_Research/multiseed"
)
PROJECT = ROOT.parent
protocol = json.loads(
    (ROOT / "experiment_plan.json").read_text()
)["plan"]
plan_hash = hashlib.sha256(
    json.dumps(protocol, sort_keys=True).encode()
).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

records = []
for seed in protocol["seeds"]:
    folder = ROOT / f"seed_{seed}"
    base_path = folder / "checkpoints/vit_base/best.pt"
    base_status = json.loads(
        (folder / "state/baseline_status.json").read_text()
    )
    assert base_status["complete"]
    assert base_status["plan_hash"] == plan_hash
    base_hash = file_hash(base_path)
    feedback = json.loads(
        (folder / "state/feedback_plan.json").read_text()
    )
    assert base_hash == feedback["baseline_sha256"]

    base = torch.load(
        base_path, map_location="cpu", weights_only=False
    )
    assert base["seed"] == seed
    assert base["plan_hash"] == plan_hash
    assert base["epoch"] == base_status["best_epoch"]
    assert base["selection_macro_f1"] == base_status["best_f1"]

    model = models.vit_b_16(weights=None)
    model.heads.head = nn.Linear(768, 3)
    model.load_state_dict(base["model"], strict=True)
    expected_delta_names = {
        name for name, _ in model.named_parameters()
        if name.startswith((
            "encoder.layers.encoder_layer_10.",
            "encoder.layers.encoder_layer_11.",
            "encoder.ln.",
            "heads."
        ))
    }

    for arm in protocol["arms"]:
        model.load_state_dict(base["model"], strict=True)

        if arm == "vit_base":
            path, checksum = base_path, base_hash
            epoch = base["epoch"]
            score = base["selection_macro_f1"]
        else:
            path = folder / "checkpoints" / arm / "best_delta.pt"
            status = json.loads(
                (path.parent / "status.json").read_text()
            )
            assert status["complete"]
            checksum = file_hash(path)
            assert checksum == status["best_sha256"]
            saved = torch.load(
                path, map_location="cpu", weights_only=False
            )
            identity = saved["identity"]
            assert identity == status["identity"]
            assert identity["seed"] == seed
            assert identity["arm"] == arm
            assert identity["plan_hash"] == plan_hash
            assert identity["baseline_sha256"] == base_hash
            assert identity["manifest_sha256"] == file_hash(
                folder / "manifests" / f"{arm}.csv"
            )
            assert set(saved["delta"]) == expected_delta_names

            state = model.state_dict()
            for name, value in saved["delta"].items():
                assert value.shape == state[name].shape
                assert value.dtype == state[name].dtype
                state[name] = value
            model.load_state_dict(state, strict=True)

            epoch = saved["epoch"]
            score = saved["selection_macro_f1"]
            assert epoch == status["best_epoch"]
            assert score == status["best_f1"]
            del saved, state

        assert all(
            torch.isfinite(value).all().item()
            for value in model.state_dict().values()
            if value.is_floating_point()
        ), f"Non-finite weights: seed {seed}, {arm}"

        records.append({
            "seed": seed,
            "arm": arm,
            "checkpoint": str(path),
            "checkpoint_sha256": checksum,
            "baseline": str(base_path),
            "baseline_sha256": base_hash,
            "best_epoch": epoch,
            "selection_macro_f1": score,
        })
        print(f"Verified: seed {seed} / {arm}")

    del model, base
    gc.collect()

assert len(records) == 21

frozen = {
    "plan_hash": plan_hash,
    "evaluation_inputs": {
        "plantvillage_split_sha256": file_hash(
            PROJECT / "manifests/plantvillage_split.csv"
        ),
        "irish_field_valid_sha256": file_hash(
            PROJECT / "manifests/irish_field_valid.csv"
        ),
    },
    "models": records,
}
assert frozen["evaluation_inputs"]["plantvillage_split_sha256"] == \
    protocol["input_sha256"]["plantvillage_split"]
assert frozen["evaluation_inputs"]["irish_field_valid_sha256"] == \
    protocol["input_sha256"]["irish_field_valid"]

freeze_path = ROOT / "frozen_checkpoints.json"
if freeze_path.exists():
    assert json.loads(freeze_path.read_text()) == frozen, \
        "Frozen checkpoint/input identities changed — stop here."
    print("\nExisting identical freeze record preserved.")
else:
    temporary = freeze_path.with_name(freeze_path.name + ".tmp")
    temporary.write_text(json.dumps(frozen, indent=2))
    os.replace(temporary, freeze_path)

print("\nM11 COMPLETE — 21 models verified and hashes frozen")
print(pd.DataFrame(records)[[
    "seed", "arm", "best_epoch", "selection_macro_f1"
]].to_string(index=False))
print("No internal-test or field evaluation performed.")
