"""Notebook cell 6 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from pathlib import Path
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import f1_score

if "PotatoZipDataset" not in globals():
    raise RuntimeError(
        "Cell 5 is runtime mein run nahi hua. "
        "Runtime restart ke baad pehle Cell 1 aur Cell 5 rerun karo."
    )

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
CHECKPOINT_DIR = PROJECT / "checkpoints" / "vit_base"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

latest_path = CHECKPOINT_DIR / "latest.pt"
best_path = CHECKPOINT_DIR / "best.pt"
history_path = CHECKPOINT_DIR / "history.csv"
state_file = PROJECT / "state/progress.json"

SEED = 42
MAX_EPOCHS = 12
PATIENCE = 3
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.05

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

train_rows = manifest[manifest["split"] == "train"].copy()
selection_rows = manifest[manifest["split"] == "selection"].copy()

assert len(train_rows) == 1296
assert len(selection_rows) == 216

train_dataset = PotatoZipDataset(
    train_rows, local_zip, augment=False
)
selection_dataset = PotatoZipDataset(
    selection_rows, local_zip, augment=False
)
selection_loader = DataLoader(
    selection_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

torch.hub.set_dir(
    str(PROJECT / "checkpoints/torch_cache")
)

model = models.vit_b_16(
    weights=models.ViT_B_16_Weights.IMAGENET1K_V1
)
model.heads.head = nn.Linear(
    model.heads.head.in_features, 3
)
model = model.cuda()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)
scaler = torch.amp.GradScaler("cuda")
loss_fn = nn.CrossEntropyLoss()

def atomic_torch_save(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)

def save_history(rows):
    temporary = history_path.with_name(history_path.name + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, history_path)

history = []
start_epoch = 1
best_f1 = -1.0
best_epoch = 0
bad_epochs = 0

if latest_path.exists():
    saved = torch.load(
        latest_path, map_location="cuda", weights_only=False
    )
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])

    start_epoch = saved["epoch"] + 1
    best_f1 = saved["best_f1"]
    best_epoch = saved["best_epoch"]
    bad_epochs = saved["bad_epochs"]
    history = saved["history"]

    torch.set_rng_state(saved["cpu_rng"].cpu())
    torch.cuda.set_rng_state(saved["cuda_rng"])

    print(f"Resuming after completed epoch {saved['epoch']}")
else:
    print("Starting baseline training from pretrained ViT weights")

for epoch in range(start_epoch, MAX_EPOCHS + 1):
    if bad_epochs >= PATIENCE:
        print("Early stopping was already reached.")
        break

    # Same reproducible training order after a restart.
    generator = torch.Generator().manual_seed(SEED + epoch)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=2
    )

    model.train()
    running_loss = 0.0
    seen = 0

    for images, labels in train_loader:
        images = images.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(images)
            loss = loss_fn(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * len(labels)
        seen += len(labels)

    model.eval()
    actual, predicted = [], []

    with torch.inference_mode():
        for images, labels in selection_loader:
            images = images.cuda(non_blocking=True)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)

            actual.extend(labels.tolist())
            predicted.extend(
                logits.argmax(dim=1).cpu().tolist()
            )

    macro_f1 = f1_score(
        actual, predicted,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )
    train_loss = running_loss / seen

    improved = macro_f1 > best_f1
    if improved:
        best_f1 = macro_f1
        best_epoch = epoch
        bad_epochs = 0

        atomic_torch_save({
            "model": model.state_dict(),
            "epoch": epoch,
            "selection_macro_f1": macro_f1,
            "classes": CLASSES
        }, best_path)
    else:
        bad_epochs += 1

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "selection_macro_f1": macro_f1,
        "best_epoch": best_epoch
    })

    atomic_torch_save({
        "model": model.state_dict(),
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
    save_history(history)

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"train loss {train_loss:.4f} | "
        f"selection macro F1 {macro_f1:.4f} | "
        f"best epoch {best_epoch} | "
        f"saved"
    )

    if bad_epochs >= PATIENCE:
        print("Early stopping: 3 epochs without improvement.")
        break

if not best_path.exists():
    raise RuntimeError("Best model checkpoint was not saved.")

state = json.loads(state_file.read_text())
state["base_best_checkpoint"] = str(best_path)
state["base_latest_checkpoint"] = str(latest_path)
state["base_best_epoch"] = best_epoch
state["base_selection_macro_f1"] = best_f1
if 6 not in state["completed_cells"]:
    state["completed_cells"].append(6)

temporary = state_file.with_suffix(".tmp")
temporary.write_text(json.dumps(state, indent=2))
temporary.replace(state_file)

print("\nCell 6 complete")
print("Best epoch:", best_epoch)
print("Best selection macro F1:", round(best_f1, 4))
print("Completed cells:", state["completed_cells"])

del model
torch.cuda.empty_cache()
