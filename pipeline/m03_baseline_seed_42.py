"""Notebook cell 16 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M3 — Independent seed-42 baseline, resumable by epoch
from pathlib import Path
from io import BytesIO
import gc, hashlib, json, os, random, shutil, zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import f1_score

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
MULTISEED = PROJECT / "multiseed"
SEED = 42

def run_baseline(seed):
    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU enable karein.")

    saved_plan = json.loads(
        (MULTISEED / "experiment_plan.json").read_text()
    )["plan"]
    assert seed in saved_plan["seeds"]
    cfg = saved_plan["baseline"]
    plan_hash = hashlib.sha256(
        json.dumps(saved_plan, sort_keys=True).encode()
    ).hexdigest()

    split_path = PROJECT / "manifests/plantvillage_split.csv"
    assert hashlib.sha256(split_path.read_bytes()).hexdigest() == \
        saved_plan["input_sha256"]["plantvillage_split"]

    folder = MULTISEED / f"seed_{seed}"
    ckpt_dir = folder / "checkpoints/vit_base"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "resume.pt"
    best = ckpt_dir / "best.pt"
    status_path = folder / "state/baseline_status.json"
    history_path = folder / "logs/baseline_history.csv"
    classes = ["healthy", "early_blight", "late_blight"]

    def atomic_save(payload, path):
        temp = path.with_name(path.name + ".tmp")
        with open(temp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)

    def write_json(payload, path):
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(payload, indent=2))
        os.replace(temp, path)

    def write_history(history):
        temp = history_path.with_name(history_path.name + ".tmp")
        pd.DataFrame(history).to_csv(temp, index=False)
        os.replace(temp, history_path)

    if status_path.exists():
        status = json.loads(status_path.read_text())
        assert status["plan_hash"] == plan_hash
        if status.get("complete"):
            if not best.is_file():
                raise RuntimeError("Complete status but best.pt missing.")
            check = torch.load(best, map_location="cpu",
                               weights_only=False)
            assert check["seed"] == seed
            assert check["plan_hash"] == plan_hash
            print(f"Seed {seed}: already complete; "
                  f"best epoch {status['best_epoch']}, "
                  f"selection F1 {status['best_f1']:.4f}")
            return

    plant = pd.read_csv(split_path)
    source_zip = PROJECT / "data/plantvillage_archive/plantdisease.zip"
    cache = Path("/content/potato_multiseed_cache")
    cache.mkdir(parents=True, exist_ok=True)
    local_zip = cache / "plantdisease.zip"

    if (not local_zip.exists()
        or local_zip.stat().st_size != source_zip.stat().st_size
        or not zipfile.is_zipfile(local_zip)):
        print("Copying PlantVillage archive locally...")
        temporary = cache / "plantdisease.zip.tmp"
        shutil.copyfile(source_zip, temporary)
        os.replace(temporary, local_zip)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    class OriginalDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows.reset_index(drop=True)
            self.archive = None

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            if self.archive is None:
                self.archive = zipfile.ZipFile(local_zip)
            row = self.rows.iloc[index]
            with Image.open(BytesIO(
                self.archive.read(row["member"])
            )) as im:
                image = ImageOps.pad(
                    im.convert("RGB"), (224, 224),
                    method=Image.Resampling.BILINEAR,
                    color=(128, 128, 128)
                )
                tensor = transform(image)
            return tensor, classes.index(row["label"])

        def close(self):
            if self.archive is not None:
                self.archive.close()

    train_data = OriginalDataset(plant[plant["split"] == "train"])
    selection_data = OriginalDataset(
        plant[plant["split"] == "selection"]
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

    # Reuse downloaded ImageNet weights, not the trained baseline.
    torch.hub.set_dir(str(PROJECT / "checkpoints/torch_cache"))
    model = models.vit_b_16(
        weights=models.ViT_B_16_Weights.IMAGENET1K_V1
    )
    model.heads.head = nn.Linear(model.heads.head.in_features, 3)
    model = model.cuda()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()

    start_epoch = 1
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    best_model, history = None, []

    if latest.exists():
        saved = torch.load(latest, map_location="cpu",
                           weights_only=False)
        assert saved["seed"] == seed
        assert saved["plan_hash"] == plan_hash
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch = saved["epoch"] + 1
        best_f1 = saved["best_f1"]
        best_epoch = saved["best_epoch"]
        bad_epochs = saved["bad_epochs"]
        best_model = saved["best_model"]
        history = saved["history"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
        print(f"Seed {seed}: resuming at epoch {start_epoch}")
    else:
        print(f"Seed {seed}: independent ImageNet initialization")

    selection_loader = DataLoader(
        selection_data, batch_size=cfg["batch_size"],
        shuffle=False, num_workers=0
    )

    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        if bad_epochs >= cfg["patience"]:
            break

        loader = DataLoader(
            train_data, batch_size=cfg["batch_size"],
            shuffle=True, num_workers=0,
            generator=torch.Generator().manual_seed(seed + epoch)
        )

        model.train()
        loss_sum, seen = 0.0, 0
        for images, labels in loader:
            images, labels = images.cuda(), labels.cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["gradient_clip"]
            )
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)

        model.eval()
        actual, predicted = [], []
        with torch.inference_mode():
            for images, labels in selection_loader:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(images.cuda())
                actual.extend(labels.tolist())
                predicted.extend(logits.argmax(1).cpu().tolist())

        score = float(f1_score(
            actual, predicted, labels=[0, 1, 2],
            average="macro", zero_division=0
        ))
        if score > best_f1:
            best_f1, best_epoch, bad_epochs = score, epoch, 0
            best_model = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            bad_epochs += 1

        history.append({
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "selection_macro_f1": score,
            "best_epoch": best_epoch,
        })

        # Best weights and resume state committed together.
        atomic_save({
            "seed": seed, "plan_hash": plan_hash,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch, "best_f1": best_f1,
            "best_epoch": best_epoch, "bad_epochs": bad_epochs,
            "best_model": best_model, "history": history,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        }, latest)
        write_history(history)

        print(f"Seed {seed} | epoch {epoch:02d}/"
              f"{cfg['max_epochs']} | loss {loss_sum/seen:.4f} | "
              f"selection F1 {score:.4f} | best {best_epoch} | saved")

    assert best_model is not None
    atomic_save({
        "model": best_model,
        "seed": seed, "plan_hash": plan_hash,
        "epoch": best_epoch,
        "selection_macro_f1": best_f1,
        "classes": classes,
    }, best)

    verified = torch.load(best, map_location="cpu",
                          weights_only=False)
    assert verified["epoch"] == best_epoch
    assert verified["plan_hash"] == plan_hash
    for key, value in best_model.items():
        assert torch.equal(value, verified["model"][key])
    del verified
    write_history(history)
    write_json({
        "complete": True, "seed": seed, "plan_hash": plan_hash,
        "best_epoch": best_epoch, "best_f1": best_f1,
        "completed_epochs": len(history),
    }, status_path)

    # Remove only this completed run's verified resume checkpoint.
    if latest.exists():
        latest.unlink()

    train_data.close()
    selection_data.close()
    del model, optimizer, scaler, best_model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\nM3 COMPLETE — seed {seed}")
    print("Best epoch:", best_epoch)
    print("Best selection macro-F1:", best_f1)
    print("Checkpoint:", best)

run_baseline(SEED)
