"""Notebook cell 10 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from pathlib import Path
from io import BytesIO
import json
import os
import random
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import Dataset, DataLoader
from torchvision import models

if "augment_image" not in globals():
    raise RuntimeError(
        "Runtime restart hua hai. Pehle Cell 1 aur Cell 5 rerun karo."
    )

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
arm_dir = PROJECT / "manifests/augmentation_arms"
output_dir = PROJECT / "checkpoints/comparison_arms"
output_dir.mkdir(parents=True, exist_ok=True)

base_checkpoint = torch.load(
    PROJECT / "checkpoints/vit_base/best.pt",
    map_location="cpu",
    weights_only=False
)

ARMS = [
    "continued_no_aug",
    "uniform",
    "inverse_frequency",
    "class_only",
    "proposed_pair_aware",
]

MAX_EPOCHS = 5
PATIENCE = 2
BATCH_SIZE = 8
LR = 1e-5
EXTRA_IMAGES = 384
SEED = 42

class ArmDataset(Dataset):
    def __init__(self, frame, archive_path):
        self.frame = frame.reset_index(drop=True)
        self.archive_path = str(archive_path)
        self._zip = None
        self._pid = None

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        if self._zip is None or self._pid != os.getpid():
            self._zip = zipfile.ZipFile(self.archive_path)
            self._pid = os.getpid()

        row = self.frame.iloc[index]
        with Image.open(
            BytesIO(self._zip.read(row["member"]))
        ) as opened:
            image = opened.convert("RGB")

        variant_seed = int(row["variant_seed"])
        if variant_seed > 0:
            image = augment_image(image, variant_seed)

        tensor = normalize(to_tensor(prepare_image(image)))
        label = CLASS_TO_INDEX[row["label"]]
        return tensor, label

selection_rows = manifest[
    manifest["split"] == "selection"
].copy()
selection_loader = DataLoader(
    PotatoZipDataset(selection_rows, local_zip),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

def save_checkpoint(payload, path):
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)

def save_json(payload, path):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2))
    os.replace(temp, path)

def make_model():
    net = models.vit_b_16(weights=None)
    net.heads.head = nn.Linear(
        net.heads.head.in_features, 3
    )
    net.load_state_dict(base_checkpoint["model"])

    # Same refinement policy for all five arms.
    for parameter in net.parameters():
        parameter.requires_grad = False
    for parameter in net.encoder.layers[-2:].parameters():
        parameter.requires_grad = True
    for parameter in net.encoder.ln.parameters():
        parameter.requires_grad = True
    for parameter in net.heads.parameters():
        parameter.requires_grad = True

    return net.cuda()

def selection_score(net):
    net.eval()
    truth, guesses = [], []

    with torch.inference_mode():
        for images, labels in selection_loader:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = net(images.cuda())

            truth.extend(labels.tolist())
            guesses.extend(
                logits.argmax(dim=1).cpu().tolist()
            )

    return f1_score(
        truth, guesses,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

all_results = []

for arm in ARMS:
    folder = output_dir / arm
    folder.mkdir(parents=True, exist_ok=True)

    latest_path = folder / "latest.pt"
    best_path = folder / "best.pt"
    status_path = folder / "status.json"
    history_path = folder / "history.csv"

    if status_path.exists() and best_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("completed"):
            print(
                f"{arm}: already complete; "
                f"best F1 {status['best_selection_f1']:.4f}"
            )
            all_results.append(status)
            continue

    arm_rows = pd.read_csv(arm_dir / f"{arm}.csv")
    assert len(arm_rows) in (1296, 1680)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    net = make_model()
    optimizer = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad),
        lr=LR,
        weight_decay=0.01
    )
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss()

    start_epoch = 1
    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []

    if latest_path.exists():
        saved = torch.load(
            latest_path, map_location="cuda",
            weights_only=False
        )
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])

        start_epoch = saved["epoch"] + 1
        best_f1 = saved["best_f1"]
        best_epoch = saved["best_epoch"]
        bad_epochs = saved["bad_epochs"]
        history = saved["history"]
        torch.set_rng_state(saved["cpu_rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"])

        print(
            f"\n{arm}: resuming after epoch "
            f"{saved['epoch']}"
        )
    else:
        print(f"\n{arm}: starting refinement")

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        if bad_epochs >= PATIENCE:
            break

        if arm == "continued_no_aug":
            # All 1,296 originals + 384 repeated originals.
            # This matches 1,680 rows and training steps.
            repeats = arm_rows.sample(
                n=EXTRA_IMAGES,
                replace=False,
                random_state=SEED + epoch
            )
            epoch_rows = pd.concat(
                [arm_rows, repeats],
                ignore_index=True
            )
        else:
            epoch_rows = arm_rows

        assert len(epoch_rows) == 1680

        generator = torch.Generator().manual_seed(
            SEED + epoch
        )
        train_loader = DataLoader(
            ArmDataset(epoch_rows, local_zip),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
            num_workers=2
        )

        net.train()
        running_loss = 0.0
        seen = 0

        for images, labels in train_loader:
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = net(images)
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                (p for p in net.parameters()
                 if p.requires_grad),
                max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * len(labels)
            seen += len(labels)

        macro_f1 = selection_score(net)
        train_loss = running_loss / seen

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_epoch = epoch
            bad_epochs = 0

            save_checkpoint({
                "model": net.state_dict(),
                "arm": arm,
                "epoch": epoch,
                "selection_macro_f1": macro_f1,
                "classes": CLASSES
            }, best_path)
        else:
            bad_epochs += 1

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "selection_macro_f1": macro_f1
        })

        save_checkpoint({
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
            "history": history,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state()
        }, latest_path)

        pd.DataFrame(history).to_csv(
            history_path, index=False
        )

        print(
            f"{arm} | epoch {epoch}/{MAX_EPOCHS} | "
            f"loss {train_loss:.4f} | "
            f"selection macro F1 {macro_f1:.4f} | "
            f"best epoch {best_epoch} | saved"
        )

        if bad_epochs >= PATIENCE:
            print(f"{arm}: early stopping")
            break

    if not best_path.exists():
        raise RuntimeError(f"{arm}: best checkpoint missing")

    status = {
        "arm": arm,
        "completed": True,
        "best_epoch": best_epoch,
        "best_selection_f1": float(best_f1),
        "best_checkpoint": str(best_path),
        "training_rows_per_epoch": 1680,
        "last_completed_epoch": history[-1]["epoch"]
    }
    save_json(status, status_path)
    all_results.append(status)

    # Finished arm needs only its best model; free Drive space.
    if latest_path.exists():
        latest_path.unlink()

    del net, optimizer, scaler
    torch.cuda.empty_cache()

summary = pd.DataFrame(all_results)
summary.to_csv(
    output_dir / "comparison_training_summary.csv",
    index=False
)

state_file = PROJECT / "state/progress.json"
state = json.loads(state_file.read_text())
state["comparison_training_summary"] = str(
    output_dir / "comparison_training_summary.csv"
)
if 9 not in state["completed_cells"]:
    state["completed_cells"].append(9)
save_json(state, state_file)

print("\nCell 9 complete")
print(
    summary[
        ["arm", "best_epoch", "best_selection_f1"]
    ].to_string(index=False)
)
print("Completed cells:", state["completed_cells"])
