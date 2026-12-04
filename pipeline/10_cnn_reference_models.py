"""Notebook cell 11 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL 10 — CNN reference models; resumable after every epoch
from pathlib import Path
from io import BytesIO
import os, json, random, zipfile
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import (
    resnet50, ResNet50_Weights,
    efficientnet_b0, EfficientNet_B0_Weights,
)
from sklearn.metrics import f1_score

root = Path(PROJECT)
os.environ["TORCH_HOME"] = str(root / "checkpoints" / "torch_cache")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "GPU runtime select karein."

train_manifest = pd.read_csv(root / "manifests" / "plantvillage_split.csv")
class_names = ["healthy", "early_blight", "late_blight"]
class_index = {name: i for i, name in enumerate(class_names)}
zip_path = Path(local_zip)
assert zip_path.exists(), "Pehle Cell 5 rerun karein: local PlantVillage ZIP missing hai."

class CNNZipDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows.reset_index(drop=True)
        self._zip = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self._zip is None:
            self._zip = zipfile.ZipFile(zip_path)
        row = self.rows.iloc[index]
        with Image.open(BytesIO(self._zip.read(row["member"]))) as im:
            image = prepare_image(im.convert("RGB"))
            tensor = normalize(to_tensor(image))
        return tensor, class_index[row["label"]]

train_rows = train_manifest[train_manifest["split"].eq("train")].copy()
selection_rows = train_manifest[train_manifest["split"].eq("selection")].copy()
assert len(train_rows) == 1296 and len(selection_rows) == 216
assert train_rows["member"].notna().all()
assert selection_rows["member"].notna().all()

selection_loader = DataLoader(
    CNNZipDataset(selection_rows), batch_size=32, shuffle=False,
    num_workers=2, pin_memory=True,
)

def atomic_torch_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)

def atomic_json_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)

def build_cnn(name, pretrained):
    if name == "resnet50":
        model = resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        model.fc = nn.Linear(model.fc.in_features, 3)
    elif name == "efficientnet_b0":
        model = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)
    else:
        raise ValueError(name)
    return model.to(device)

def selection_macro_f1(model):
    model.eval()
    actual, predicted = [], []
    with torch.inference_mode():
        for images, labels in selection_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                guesses = model(images).argmax(dim=1).cpu().tolist()
            predicted.extend(guesses)
            actual.extend(labels.tolist())
    return float(f1_score(
        actual, predicted, labels=[0, 1, 2],
        average="macro", zero_division=0,
    ))

MAX_EPOCHS = 12
PATIENCE = 3
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01

cnn_results = []
for model_number, name in enumerate(["resnet50", "efficientnet_b0"]):
    out = root / "checkpoints" / f"cnn_{name}"
    out.mkdir(parents=True, exist_ok=True)
    latest_path = out / "latest.pt"
    best_path = out / "best.pt"
    status_path = out / "status.json"

    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("complete") and best_path.exists():
            print(f"{name}: already complete; best F1 {status['best_f1']:.4f}")
            cnn_results.append(status)
            continue

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # Download once; subsequent runs load pretrained weights from Drive cache.
    model = build_cnn(name, pretrained=not latest_path.exists())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()

    start_epoch, best_f1, best_epoch, stale = 1, -1.0, 0, 0
    history = []
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt["best_f1"]
        best_epoch = ckpt["best_epoch"]
        stale = ckpt["stale"]
        history = ckpt["history"]
        torch.set_rng_state(ckpt["torch_rng"])
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        print(f"{name}: resuming at epoch {start_epoch}")
    else:
        print(f"{name}: starting from ImageNet weights")

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        # Same shuffle order if this epoch must be rerun after an interruption.
        generator = torch.Generator().manual_seed(42000 + epoch)
        train_loader = DataLoader(
            CNNZipDataset(train_rows), batch_size=BATCH_SIZE, shuffle=True,
            generator=generator, num_workers=2, pin_memory=True,
        )

        model.train()
        total_loss, seen = 0.0, 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * len(labels)
            seen += len(labels)

        score = selection_macro_f1(model)
        improved = score > best_f1 + 1e-8
        if improved:
            best_f1, best_epoch, stale = score, epoch, 0
            atomic_torch_save({
                "model_state": model.state_dict(),
                "architecture": name,
                "classes": class_names,
                "epoch": epoch,
                "selection_macro_f1": score,
            }, best_path)
        else:
            stale += 1

        history.append({
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "selection_macro_f1": score,
        })
        atomic_torch_save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "epoch": epoch,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "stale": stale,
            "history": history,
            "architecture": name,
            "classes": class_names,
        }, latest_path)

        print(
            f"{name} | epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"loss {total_loss/seen:.4f} | selection F1 {score:.4f} | "
            f"best epoch {best_epoch} | saved",
            flush=True,
        )
        if stale >= PATIENCE:
            print(f"{name}: early stopping")
            break

    status = {
        "architecture": name,
        "complete": True,
        "best_epoch": best_epoch,
        "best_f1": best_f1,
        "epochs_run": len(history),
        "training_images": len(train_rows),
        "selection_images": len(selection_rows),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "pretrained": True,
        "augmentation": "none",
        "history": history,
    }
    atomic_json_save(status, status_path)
    if latest_path.exists():
        latest_path.unlink()  # Complete model ka best checkpoint retained hai.
    cnn_results.append(status)

summary = pd.DataFrame([{
    "architecture": item["architecture"],
    "best_epoch": item["best_epoch"],
    "best_selection_f1": item["best_f1"],
} for item in cnn_results])
summary.to_csv(root / "results" / "cnn_selection_summary.csv", index=False)

# Existing progress file mein Cell 10 record karein, agar woh milti hai.
for progress_path in (root / "state").glob("*.json"):
    try:
        progress = json.loads(progress_path.read_text())
    except (ValueError, OSError):
        continue
    if isinstance(progress, dict) and isinstance(progress.get("completed_cells"), list):
        if 10 not in progress["completed_cells"]:
            progress["completed_cells"].append(10)
            progress["completed_cells"] = sorted(set(progress["completed_cells"]))
            atomic_json_save(progress, progress_path)
        break

print("\nCell 10 complete")
print(summary.to_string(index=False))
