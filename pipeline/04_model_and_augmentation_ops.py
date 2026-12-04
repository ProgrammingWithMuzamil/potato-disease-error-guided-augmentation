"""Notebook cell 5 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from pathlib import Path
from io import BytesIO
import json
import os
import random
import shutil
import zipfile

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageOps, ImageEnhance
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
manifest = pd.read_csv(PROJECT / "manifests/plantvillage_split.csv")
state_file = PROJECT / "state/progress.json"

CLASSES = ["healthy", "early_blight", "late_blight"]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

if not torch.cuda.is_available():
    raise RuntimeError(
        "GPU enabled nahi hai. Colab: Runtime > Change runtime type > GPU "
        "select karo, phir Cell 1 aur yeh Cell 5 run karo."
    )

device = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)

# Original ZIP Drive mein safe rahegi; training speed ke liye runtime copy.
source_zip = Path(manifest.iloc[0]["archive"])
local_dir = Path("/content/potato_research_cache")
local_dir.mkdir(parents=True, exist_ok=True)
local_zip = local_dir / "plantdisease.zip"

if (
    not local_zip.exists()
    or local_zip.stat().st_size != source_zip.stat().st_size
    or not zipfile.is_zipfile(local_zip)
):
    print("Copying PlantVillage ZIP to Colab runtime...")
    shutil.copy2(source_zip, local_zip)

# Padding leaf ko crop ya stretch kiye baghair 224x224 banati hai.
to_tensor = transforms.ToTensor()
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

def prepare_image(image):
    return ImageOps.pad(
        image.convert("RGB"),
        (224, 224),
        method=Image.Resampling.BILINEAR,
        color=(128, 128, 128)
    )

def augment_image(image, variant_seed):
    """Conservative, repeatable transform; training copies only."""
    rng = random.Random(int(variant_seed))
    image = image.convert("RGB")

    if rng.random() < 0.5:
        image = ImageOps.mirror(image)

    angle = rng.uniform(-10, 10)
    image = image.rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        expand=True,
        fillcolor=(128, 128, 128)
    )
    image = ImageEnhance.Brightness(image).enhance(
        rng.uniform(0.92, 1.08)
    )
    image = ImageEnhance.Contrast(image).enhance(
        rng.uniform(0.92, 1.08)
    )
    return image

class PotatoZipDataset(Dataset):
    def __init__(self, frame, archive_path, augment=False):
        self.frame = frame.reset_index(drop=True)
        self.archive_path = str(archive_path)
        self.augment = augment
        self._zip = None
        self._pid = None

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        # Each DataLoader process gets its own ZIP handle.
        if self._zip is None or self._pid != os.getpid():
            self._zip = zipfile.ZipFile(self.archive_path)
            self._pid = os.getpid()

        row = self.frame.iloc[index]
        raw = self._zip.read(row["member"])
        image = Image.open(BytesIO(raw)).convert("RGB")

        if self.augment:
            image = augment_image(image, row["variant_seed"])

        image = prepare_image(image)
        tensor = normalize(to_tensor(image))
        label = CLASS_TO_INDEX[row["label"]]
        return tensor, label

# Preview uses ONLY the training split.
fig, axes = plt.subplots(3, 4, figsize=(12, 9))
with zipfile.ZipFile(local_zip) as z:
    for row_index, label in enumerate(CLASSES):
        row = manifest[
            (manifest["split"] == "train") &
            (manifest["label"] == label)
        ].iloc[0]
        original = Image.open(
            BytesIO(z.read(row["member"]))
        ).convert("RGB")

        versions = [original] + [
            augment_image(original, SEED + row_index * 10 + j)
            for j in (1, 2, 3)
        ]

        for col, image in enumerate(versions):
            axes[row_index, col].imshow(prepare_image(image))
            axes[row_index, col].axis("off")
            if col == 0:
                axes[row_index, col].set_title(label + " — original")
            else:
                axes[row_index, col].set_title(f"Variant {col}")

fig.tight_layout()
preview_path = PROJECT / "graphs/augmentation_preview.png"
fig.savefig(preview_path, dpi=160, bbox_inches="tight")
plt.show()

# Pretrained weights cache bhi Drive mein rahega.
torch.hub.set_dir(str(PROJECT / "checkpoints/torch_cache"))
model = models.vit_b_16(
    weights=models.ViT_B_16_Weights.IMAGENET1K_V1
)
model.heads.head = nn.Linear(model.heads.head.in_features, 3)
model = model.to(device).eval()

train_rows = manifest[manifest["split"] == "train"]
sample_loader = DataLoader(
    PotatoZipDataset(train_rows, local_zip),
    batch_size=2,
    shuffle=False,
    num_workers=0
)

sample_images, sample_labels = next(iter(sample_loader))
with torch.inference_mode():
    output = model(sample_images.to(device))

assert tuple(output.shape) == (2, 3)
print("Model forward pass:", tuple(output.shape), "— OK")

del model
torch.cuda.empty_cache()

config = {
    "title": "A Transformer-Based Framework for Data Augmentation and Potato Disease Detection in Precision Agriculture",
    "seed": SEED,
    "classes": CLASSES,
    "input_size": 224,
    "model": "torchvision vit_b_16",
    "weights": "IMAGENET1K_V1",
    "preprocessing": "RGB, aspect-preserving padding, ImageNet normalization",
    "augmentation": "horizontal flip; rotation ±10 degrees; brightness and contrast 0.92–1.08",
    "torch_version": torch.__version__,
    "torchvision_version": torchvision.__version__,
}
config_path = PROJECT / "state/experiment_config.json"
temp = config_path.with_suffix(".tmp")
temp.write_text(json.dumps(config, indent=2))
temp.replace(config_path)

state = json.loads(state_file.read_text())
state["augmentation_preview"] = str(preview_path)
state["experiment_config"] = str(config_path)
if 5 not in state["completed_cells"]:
    state["completed_cells"].append(5)
temp = state_file.with_suffix(".tmp")
temp.write_text(json.dumps(state, indent=2))
temp.replace(state_file)

print("Cell 5 complete")
print("Preview saved:", preview_path)
print("Completed cells:", state["completed_cells"])
