"""Notebook cell 3 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import zipfile

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
save_dir = PROJECT / "data" / "irish_potato_archives"
state_file = PROJECT / "state" / "progress.json"
save_dir.mkdir(parents=True, exist_ok=True)

archives = {
    "earlyblt.zip": ("b548e41ecf600700d75ec51ac5bdd293", 17772),
    "healthy.zip":  ("06d7c7f1c0ef778bb8dd0dd4786ef57f", 20438),
    "lateblt.zip":  ("59f0e1dbe4a223bc7921e1766edd4f23", 20499),
}

def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def real_image_count(archive):
    with zipfile.ZipFile(archive) as z:
        return sum(
            not item.is_dir()
            and item.filename.lower().endswith((".jpg", ".jpeg", ".png"))
            and "__MACOSX" not in Path(item.filename).parts
            and not Path(item.filename).name.startswith("._")
            for item in z.infolist()
        )

for name, (expected_md5, expected_count) in archives.items():
    destination = save_dir / name
    partial = save_dir / (name + ".part")

    if destination.exists() and md5_of(destination) == expected_md5:
        print(f"{name}: saved archive found")
    else:
        if destination.exists():
            raise RuntimeError(f"{name} exists but checksum failed. Send me this error.")

        print(f"\nDownloading {name}...")
        url = f"https://zenodo.org/records/8286529/files/{name}?download=1"
        result = subprocess.run([
            "curl", "--location", "--fail",
            "--retry", "5", "--retry-delay", "10",
            "--connect-timeout", "30",
            "--continue-at", "-",
            "--output", str(partial),
            url
        ])

        if result.returncode != 0:
            raise RuntimeError(
                f"{name} download interrupted. Run this cell again to resume. "
                f"curl exit code: {result.returncode}"
            )

        if md5_of(partial) != expected_md5:
            raise RuntimeError(
                f"{name} checksum failed. Send me this error before rerunning."
            )

        partial.replace(destination)

    count = real_image_count(destination)
    if count != expected_count:
        raise RuntimeError(
            f"{name}: expected {expected_count} real images, found {count}."
        )

    # Save progress immediately after EACH class.
    state = json.loads(state_file.read_text())
    state.setdefault("irish_archives", {})[name] = {
        "path": str(destination),
        "real_images": count,
        "md5_verified": True
    }

    if len(state["irish_archives"]) == 3:
        if 3 not in state["completed_cells"]:
            state["completed_cells"].append(3)

    temp = state_file.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2))
    temp.replace(state_file)

    print(f"{name}: verified — {count:,} real images")

print("\nCell 3 complete")
print("Total real field images:", sum(x[1] for x in archives.values()))
print("Completed cells:", state["completed_cells"])
