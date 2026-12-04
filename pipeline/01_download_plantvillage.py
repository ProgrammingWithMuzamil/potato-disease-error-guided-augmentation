"""Notebook cell 2 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from google.colab import files, drive
from pathlib import Path
import json
import subprocess
import sys
import zipfile

# Runtime restart ke baad bhi cell dobara chal sakta hai.
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
state_file = PROJECT / "state" / "progress.json"
archive_dir = PROJECT / "data" / "plantvillage_archive"
archive_dir.mkdir(parents=True, exist_ok=True)

# Kaggle credential sirf Colab runtime mein rakhenge, Drive mein nahi.
credential = Path.home() / ".kaggle" / "kaggle.json"
credential.parent.mkdir(parents=True, exist_ok=True)

if not credential.exists():
    print("Apni kaggle.json file select karo:")
    uploaded = files.upload()
    if "kaggle.json" not in uploaded:
        raise ValueError("Please upload the file named kaggle.json")
    credential.write_bytes(uploaded["kaggle.json"])
    del uploaded

credential.chmod(0o600)
account = json.loads(credential.read_text())
if not {"username", "key"}.issubset(account):
    raise ValueError("This is not a legacy Kaggle kaggle.json credential.")
del account

subprocess.run(
    [sys.executable, "-m", "pip", "-q", "install", "kaggle"],
    check=True
)

archive = archive_dir / "plantdisease.zip"

# Complete archive ho to dobara download nahi hoga.
if archive.exists() and zipfile.is_zipfile(archive):
    print("Saved PlantVillage archive found; download skipped.")
else:
    if archive.exists():
        archive.unlink()  # Sirf incomplete archive remove hota hai.
    print("Downloading PlantVillage to Google Drive...")
    subprocess.run(
        [
            "kaggle", "datasets", "download",
            "-d", "emmarex/plantdisease",
            "-p", str(archive_dir),
            "--force"
        ],
        check=True
    )

if not archive.exists() or not zipfile.is_zipfile(archive):
    raise RuntimeError("Download finished, but the archive is missing or invalid.")

with zipfile.ZipFile(archive) as z:
    image_names = [
        name for name in z.namelist()
        if "potato" in name.lower()
        and name.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

if not image_names:
    raise RuntimeError("Archive is valid, but no potato images were found.")

state = json.loads(state_file.read_text())
if 2 not in state["completed_cells"]:
    state["completed_cells"].append(2)
state["plantvillage_archive"] = str(archive)
state["potato_image_entries"] = len(image_names)

temporary = state_file.with_suffix(".tmp")
temporary.write_text(json.dumps(state, indent=2))
temporary.replace(state_file)

print("Cell 2 complete")
print("Archive:", archive)
print("Archive size (GB):", round(archive.stat().st_size / 1e9, 2))
print("Potato image entries:", len(image_names))
print("Completed cells:", state["completed_cells"])
