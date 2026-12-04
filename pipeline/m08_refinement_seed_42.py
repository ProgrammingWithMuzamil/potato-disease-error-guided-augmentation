"""Notebook cell 21 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M8 — Resumable refinement; compact checkpoints; seed 42
from pathlib import Path
from io import BytesIO
import gc, hashlib, json, os, random, shutil, zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageEnhance
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import f1_score

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
ROOT = PROJECT / "multiseed"
CLASSES = ["healthy", "early_blight", "late_blight"]

def ms_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def ms_save(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)

def ms_json(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    os.replace(temporary, path)

def ms_history(rows, path):
    temporary = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, path)

MS_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def ms_augment(image, variant_seed):
    rng = random.Random(int(variant_seed))
    if rng.random() < 0.5:
        image = ImageOps.mirror(image)
    image = image.rotate(
        rng.uniform(-10, 10),
        resample=Image.Resampling.BILINEAR,
        expand=True, fillcolor=(128, 128, 128)
    )
    image = ImageEnhance.Brightness(image).enhance(
        rng.uniform(0.92, 1.08)
    )
    return ImageEnhance.Contrast(image).enhance(
        rng.uniform(0.92, 1.08)
    )

class MSArmDataset(Dataset):
    def __init__(self, rows, archive_path):
        self.rows = rows.reset_index(drop=True)
        self.archive_path = archive_path
        self.archive = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.archive is None:
            self.archive = zipfile.ZipFile(self.archive_path)
        row = self.rows.iloc[index]
        with Image.open(BytesIO(
            self.archive.read(row["member"])
        )) as im:
            image = im.convert("RGB")
            variant = int(row.get("variant_seed", 0))
            if variant > 0:
                image = ms_augment(image, variant)
            image = ImageOps.pad(
                image, (224, 224),
                method=Image.Resampling.BILINEAR,
                color=(128, 128, 128)
            )
            tensor = MS_TRANSFORM(image)
        return tensor, CLASSES.index(row["label"])

    def close(self):
        if self.archive is not None:
            self.archive.close()

def run_refinements(seed):
    assert torch.cuda.is_available(), "GPU enable karein."
    protocol = json.loads(
        (ROOT / "experiment_plan.json").read_text()
    )["plan"]
    assert seed in protocol["seeds"]
    plan_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    cfg = protocol["refinement"]
    folder = ROOT / f"seed_{seed}"
    manifest_dir = folder / "manifests"
    completed = json.loads(
        (folder / "state/manifests_complete.json").read_text()
    )
    assert completed["complete"]
    assert completed["plan_hash"] == plan_hash
    assert completed["feedback_sha256"] == ms_hash(
        folder / "state/feedback_plan.json"
    )
    for name, expected in completed["files"].items():
        assert ms_hash(manifest_dir / name) == expected, name

    split_path = PROJECT / "manifests/plantvillage_split.csv"
    assert ms_hash(split_path) == \
        protocol["input_sha256"]["plantvillage_split"]
    plant = pd.read_csv(split_path)
    selection = plant[plant["split"] == "selection"].copy()
    selection["variant_seed"] = 0

    baseline_path = folder / "checkpoints/vit_base/best.pt"
    baseline_hash = ms_hash(baseline_path)
    feedback_plan = json.loads(
        (folder / "state/feedback_plan.json").read_text()
    )
    assert baseline_hash == feedback_plan["baseline_sha256"]
    baseline = torch.load(
        baseline_path, map_location="cpu", weights_only=False
    )
    assert baseline["seed"] == seed
    assert baseline["plan_hash"] == plan_hash

    cache = Path("/content/potato_multiseed_cache")
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "plantdisease.zip"
    source_archive = PROJECT / "data/plantvillage_archive/plantdisease.zip"
    if (not archive.is_file()
        or archive.stat().st_size != source_archive.stat().st_size
        or not zipfile.is_zipfile(archive)):
        temp = cache / "plantdisease.zip.tmp"
        shutil.copyfile(source_archive, temp)
        os.replace(temp, archive)

    selection_data = MSArmDataset(selection, archive)
    selection_loader = DataLoader(
        selection_data, batch_size=cfg["batch_size"],
        shuffle=False, num_workers=0
    )
    summaries = []

    for arm in protocol["arms"]:
        if arm == "vit_base":
            continue

        manifest_path = manifest_dir / f"{arm}.csv"
        manifest_hash = ms_hash(manifest_path)
        identity = {
            "seed": seed,
            "arm": arm,
            "plan_hash": plan_hash,
            "baseline_sha256": baseline_hash,
            "manifest_sha256": manifest_hash,
        }
        out = folder / "checkpoints" / arm
        out.mkdir(parents=True, exist_ok=True)
        best_path = out / "best_delta.pt"
        resume_path = out / "resume.pt"
        status_path = out / "status.json"
        history_path = folder / "logs" / f"{arm}_history.csv"

        if status_path.exists():
            status = json.loads(status_path.read_text())
            assert status["identity"] == identity
            if status.get("complete") and best_path.is_file():
                assert ms_hash(best_path) == status["best_sha256"]
                print(f"{seed} / {arm}: already complete; "
                      f"best F1 {status['best_f1']:.4f}")
                summaries.append({
                    "seed": seed, "arm": arm,
                    "best_epoch": status["best_epoch"],
                    "selection_macro_f1": status["best_f1"],
                })
                continue
            if status.get("complete") and not resume_path.is_file():
                raise RuntimeError(
                    f"{arm}: best file missing and no resume. "
                    "Stop and send this output."
                )

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False

        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(768, 3)
        model.load_state_dict(baseline["model"], strict=True)
        for p in model.parameters():
            p.requires_grad = False
        for block in list(model.encoder.layers.children())[-2:]:
            for p in block.parameters():
                p.requires_grad = True
        for module in [model.encoder.ln, model.heads]:
            for p in module.parameters():
                p.requires_grad = True
        model = model.cuda()
        parameters = [p for p in model.parameters() if p.requires_grad]
        parameter_names = [
            name for name, p in model.named_parameters()
            if p.requires_grad
        ]

        def snapshot():
            state = model.state_dict()
            return {
                name: state[name].detach().cpu().clone()
                for name in parameter_names
            }

        def apply_delta(delta):
            assert set(delta) == set(parameter_names)
            result = model.load_state_dict(delta, strict=False)
            assert not result.unexpected_keys

        optimizer = torch.optim.AdamW(
            parameters, lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"]
        )
        scaler = torch.amp.GradScaler("cuda")
        criterion = nn.CrossEntropyLoss()
        start_epoch, best_epoch, bad_epochs = 1, 0, 0
        best_f1, best_delta, history = -1.0, None, []

        if resume_path.exists():
            if resume_path.stat().st_size == 0:
                raise RuntimeError(
                    f"{resume_path}: empty checkpoint. "
                    "Stop and send this error; do not delete files."
                )
            saved = torch.load(
                resume_path, map_location="cpu", weights_only=False
            )
            assert saved["identity"] == identity
            apply_delta(saved["delta"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            start_epoch = saved["epoch"] + 1
            best_epoch = saved["best_epoch"]
            best_f1 = saved["best_f1"]
            bad_epochs = saved["bad_epochs"]
            best_delta = saved["best_delta"]
            history = saved["history"]
            random.setstate(saved["python_rng"])
            np.random.set_state(saved["numpy_rng"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            del saved
            print(f"\n{seed} / {arm}: resume epoch {start_epoch}")
        else:
            print(f"\n{seed} / {arm}: starting refinement")

        base_rows = pd.read_csv(manifest_path)
        assert not base_rows["member"].isna().any()
        assert (base_rows["split"] == "train").all()

        for epoch in range(start_epoch, cfg["max_epochs"] + 1):
            if bad_epochs >= cfg["patience"]:
                break

            if arm == "continued_no_aug":
                extras = base_rows.sample(
                    n=384, replace=False, random_state=seed + epoch
                )
                epoch_rows = pd.concat(
                    [base_rows, extras], ignore_index=True
                )
            else:
                epoch_rows = base_rows

            assert len(epoch_rows) == cfg["rows_per_epoch"]
            training_data = MSArmDataset(epoch_rows, archive)
            loader = DataLoader(
                training_data, batch_size=cfg["batch_size"],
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
                    parameters, cfg["gradient_clip"]
                )
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item() * len(labels)
                seen += len(labels)
            training_data.close()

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
                best_delta = snapshot()
            else:
                bad_epochs += 1

            history.append({
                "epoch": epoch, "train_loss": loss_sum / seen,
                "selection_macro_f1": score,
                "best_epoch": best_epoch,
            })
            ms_save({
                "identity": identity,
                "delta": snapshot(),
                "best_delta": best_delta,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch, "best_epoch": best_epoch,
                "best_f1": best_f1, "bad_epochs": bad_epochs,
                "history": history,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            }, resume_path)
            ms_history(history, history_path)

            print(f"{seed} / {arm} | epoch {epoch}/"
                  f"{cfg['max_epochs']} | loss {loss_sum/seen:.4f} | "
                  f"selection F1 {score:.4f} | saved")

        assert best_delta is not None
        ms_save({
            "identity": identity,
            "delta": best_delta,
            "classes": CLASSES,
            "epoch": best_epoch,
            "selection_macro_f1": best_f1,
        }, best_path)

        check = torch.load(
            best_path, map_location="cpu", weights_only=False
        )
        assert check["identity"] == identity
        for name, value in best_delta.items():
            assert torch.equal(value, check["delta"][name])
        del check
        ms_history(history, history_path)
        ms_json({
            "complete": True, "identity": identity,
            "best_epoch": best_epoch, "best_f1": best_f1,
            "best_sha256": ms_hash(best_path),
            "completed_epochs": len(history),
        }, status_path)
        if resume_path.exists():
            resume_path.unlink()

        summaries.append({
            "seed": seed, "arm": arm,
            "best_epoch": best_epoch,
            "selection_macro_f1": best_f1,
        })
        del model, optimizer, scaler, parameters
        del loader, training_data, best_delta
        gc.collect()
        torch.cuda.empty_cache()

    selection_data.close()
    del baseline
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\nREFINEMENT COMPLETE — seed {seed}")
    print(pd.DataFrame(summaries).to_string(index=False))

run_refinements(42)
