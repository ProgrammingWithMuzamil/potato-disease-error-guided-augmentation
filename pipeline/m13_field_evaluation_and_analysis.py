"""Notebook cell 26 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# FINAL CELL — Field evaluation, multi-seed analysis, graphs and ZIP
from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import gc, hashlib, json, os, shutil, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageFile
import torch
import torchvision
from torch import nn
from torchvision import models, transforms
from sklearn.metrics import precision_recall_fscore_support
from google.colab import drive, files

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
ROOT = PROJECT / "multiseed"
RESULTS = ROOT / "results"
GRAPHS = ROOT / "graphs"
EXPORTS = ROOT / "exports"
CACHE = Path("/content/potato_multiseed_cache")
for folder in [RESULTS, GRAPHS, EXPORTS, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)

CLASSES = ["healthy", "early_blight", "late_blight"]
BATCH = 32
CHUNK = 2048
BOOTSTRAPS = 3000
ImageFile.LOAD_TRUNCATED_IMAGES = True
assert torch.cuda.is_available(), "Colab GPU enable karein."

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def atomic_json(data, path):
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def atomic_csv(frame, path):
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)

def atomic_npz(path, **arrays):
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

frozen_path = ROOT / "frozen_checkpoints.json"
frozen = json.loads(frozen_path.read_text())
protocol = json.loads((ROOT / "experiment_plan.json").read_text())["plan"]
plan_hash = hashlib.sha256(
    json.dumps(protocol, sort_keys=True).encode()
).hexdigest()
assert plan_hash == frozen["plan_hash"]
assert len(frozen["models"]) == 21
SEEDS = protocol["seeds"]
ARMS = protocol["arms"]

field_path = PROJECT / "manifests/irish_field_valid.csv"
split_path = PROJECT / "manifests/plantvillage_split.csv"
assert sha(field_path) == frozen["evaluation_inputs"]["irish_field_valid_sha256"]
assert sha(split_path) == frozen["evaluation_inputs"]["plantvillage_split_sha256"]

field = pd.read_csv(field_path)
assert len(field) == 58707
assert not field[["archive", "member", "label"]].isna().any().any()
assert field["label"].value_counts().to_dict() == {
    "healthy": 20438, "early_blight": 17770, "late_blight": 20499
}
assert not field.duplicated(["archive", "member"]).any()
field["image_id"] = np.arange(len(field), dtype=np.int64)
field["true"] = field["label"].map(
    {name: i for i, name in enumerate(CLASSES)}
).astype(int)

# Verify every frozen file before doing any evaluation.
print("Verifying frozen checkpoints...")
checked = {}
for record in frozen["models"]:
    for path_key, hash_key in [
        ("baseline", "baseline_sha256"),
        ("checkpoint", "checkpoint_sha256")
    ]:
        path = Path(record[path_key])
        if str(path) not in checked:
            checked[str(path)] = sha(path)
        assert checked[str(path)] == record[hash_key], str(path)
print("All 21 frozen models verified.")

environment = {
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
}
evaluation_config = {
    "freeze_sha256": sha(frozen_path),
    "field_sha256": sha(field_path),
    "batch_size": BATCH, "chunk_size": CHUNK,
    "decode": "PIL RGB; tolerant truncated decoding",
    "preprocessing": "ImageOps.pad 224x224 bilinear grey128; ImageNet normalization",
    "inference": "float16 autocast; float32 softmax",
    "environment": environment,
}
config_path = ROOT / "field_evaluation_config.json"
if config_path.exists():
    assert json.loads(config_path.read_text()) == evaluation_config, (
        "Evaluation configuration/environment changed. "
        "Stop and send this message; do not overwrite saved predictions."
    )
else:
    atomic_json(evaluation_config, config_path)
config_hash = sha(config_path)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def load_model(record):
    saved = torch.load(
        record["baseline"], map_location="cpu", weights_only=False
    )
    assert saved["seed"] == record["seed"]
    assert saved["plan_hash"] == plan_hash
    net = models.vit_b_16(weights=None)
    net.heads.head = nn.Linear(768, 3)
    net.load_state_dict(saved["model"], strict=True)
    del saved
    if record["arm"] != "vit_base":
        saved = torch.load(
            record["checkpoint"], map_location="cpu", weights_only=False
        )
        identity = saved["identity"]
        assert identity["seed"] == record["seed"]
        assert identity["arm"] == record["arm"]
        assert identity["baseline_sha256"] == record["baseline_sha256"]
        assert identity["plan_hash"] == plan_hash
        expected = {
            name for name, _ in net.named_parameters()
            if name.startswith((
                "encoder.layers.encoder_layer_10.",
                "encoder.layers.encoder_layer_11.",
                "encoder.ln.", "heads."
            ))
        }
        assert set(saved["delta"]) == expected
        state = net.state_dict()
        for name, value in saved["delta"].items():
            assert state[name].shape == value.shape
            state[name] = value
        net.load_state_dict(state, strict=True)
        del saved, state
    for parameter in net.parameters():
        parameter.requires_grad = False
    return net.cuda().eval()

def chunk_path(record, label, start):
    folder = (
        ROOT / f"seed_{record['seed']}" / "results/field_chunks"
        / record["arm"] / label
    )
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"part_{start:06d}.npz"

def identity_for(record, label, start, stop):
    return json.dumps({
        "config_sha256": config_hash,
        "seed": record["seed"], "arm": record["arm"],
        "checkpoint_sha256": record["checkpoint_sha256"],
        "baseline_sha256": record["baseline_sha256"],
        "class": label, "start": start, "stop": stop,
    }, sort_keys=True)

def check_part(path, record, label, rows, start, stop):
    expected = rows.iloc[start:stop]
    with np.load(path, allow_pickle=False) as saved:
        assert saved["identity"].item() == identity_for(
            record, label, start, stop
        )
        assert np.array_equal(saved["image_id"], expected["image_id"].to_numpy())
        assert np.array_equal(saved["true"], expected["true"].to_numpy())
        probabilities = saved["probabilities"]
        assert probabilities.shape == (len(expected), 3)
        assert np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(1), 1, atol=1e-5)

archive_info = {
    "healthy": ("healthy.zip", "06d7c7f1c0ef778bb8dd0dd4786ef57f"),
    "early_blight": ("earlyblt.zip", "b548e41ecf600700d75ec51ac5bdd293"),
    "late_blight": ("lateblt.zip", "59f0e1dbe4a223bc7921e1766edd4f23"),
}

# Class outer loop: one archive copy serves all 21 models.
for label in CLASSES:
    rows = field[field["label"] == label].reset_index(drop=True)
    pending = {}
    for record in frozen["models"]:
        missing = []
        for start in range(0, len(rows), CHUNK):
            stop = min(start + CHUNK, len(rows))
            path = chunk_path(record, label, start)
            if path.exists():
                check_part(path, record, label, rows, start, stop)
            else:
                missing.append((start, stop))
        pending[(record["seed"], record["arm"])] = missing

    if not any(pending.values()):
        print(f"\n{label}: all 21 models already saved.")
        continue

    filename, expected_md5 = archive_info[label]
    source = PROJECT / "data/irish_potato_archives" / filename
    assert source.is_file(), f"Missing archive: {source}"
    assert {Path(x).name for x in rows["archive"]} == {filename}
    local = CACHE / filename

    if not local.exists() or md5(local) != expected_md5:
        print(f"\nCopying and verifying {filename}...")
        temporary = CACHE / (filename + ".copy.tmp")
        shutil.copyfile(source, temporary)
        assert md5(temporary) == expected_md5, "Archive checksum failed."
        os.replace(temporary, local)

    for record in frozen["models"]:
        missing = pending[(record["seed"], record["arm"])]
        if not missing:
            print(f"{record['seed']} / {record['arm']} / {label}: already saved")
            continue

        model = load_model(record)
        with zipfile.ZipFile(local) as archive:
            with torch.inference_mode():
                for start, stop in missing:
                    probabilities = []
                    subset = rows.iloc[start:stop]
                    for batch_start in range(0, len(subset), BATCH):
                        tensors = []
                        batch_rows = subset.iloc[batch_start:batch_start+BATCH]
                        for member in batch_rows["member"]:
                            try:
                                with Image.open(BytesIO(
                                    archive.read(member)
                                )) as image:
                                    padded = ImageOps.pad(
                                        image.convert("RGB"), (224, 224),
                                        method=Image.Resampling.BILINEAR,
                                        color=(128, 128, 128)
                                    )
                                    tensors.append(transform(padded))
                            except Exception as exc:
                                raise RuntimeError(
                                    f"Audited image failed: {label}/{member}. "
                                    "No new image exclusions were made."
                                ) from exc

                        images = torch.stack(tensors).cuda()
                        with torch.autocast("cuda", dtype=torch.float16):
                            logits = model(images)
                        probabilities.extend(
                            logits.float().softmax(1).cpu().tolist()
                        )

                    probabilities = np.asarray(probabilities, dtype=np.float32)
                    assert probabilities.shape == (stop-start, 3)
                    assert np.isfinite(probabilities).all()
                    path = chunk_path(record, label, start)
                    atomic_npz(
                        path,
                        image_id=subset["image_id"].to_numpy(dtype=np.int64),
                        true=subset["true"].to_numpy(dtype=np.int64),
                        probabilities=probabilities,
                        identity=np.asarray(identity_for(
                            record, label, start, stop
                        ))
                    )
                    check_part(path, record, label, rows, start, stop)
                    print(f"{record['seed']} / {record['arm']} / "
                          f"{label}: {stop}/{len(rows)} saved", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()
    print(f"{label}: all 21 models complete.")

# ---------- Final metrics ----------
def macro_from_cm(cm):
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denominator = cm.sum(axis=-1) + cm.sum(axis=-2)
    per_class = np.divide(
        2*tp, denominator,
        out=np.zeros_like(tp), where=denominator > 0
    )
    return per_class.mean(axis=-1)

def calibration(true, probabilities):
    confidence = probabilities.max(1)
    predicted = probabilities.argmax(1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    records = []
    ece = 0.0
    for b in range(10):
        mask = bins == b
        count = int(mask.sum())
        avg_conf = float(confidence[mask].mean()) if count else None
        accuracy = float((predicted[mask] == true[mask]).mean()) if count else None
        if count:
            ece += count / len(true) * abs(avg_conf - accuracy)
        records.append({
            "bin": b, "count": count,
            "mean_confidence": avg_conf, "accuracy": accuracy
        })
    return float(ece), records

predictions = {}
confusions = {}
metric_rows, class_rows, calibration_rows = [], [], []
target = field["true"].to_numpy()

for record in frozen["models"]:
    probability = np.empty((len(field), 3), dtype=np.float32)
    seen = np.zeros(len(field), dtype=bool)
    for label in CLASSES:
        rows = field[field["label"] == label].reset_index(drop=True)
        for start in range(0, len(rows), CHUNK):
            stop = min(start+CHUNK, len(rows))
            path = chunk_path(record, label, start)
            check_part(path, record, label, rows, start, stop)
            with np.load(path, allow_pickle=False) as saved:
                indices = saved["image_id"]
                assert not seen[indices].any()
                probability[indices] = saved["probabilities"]
                seen[indices] = True
    assert seen.all()
    predicted = probability.argmax(1)
    key = (record["seed"], record["arm"])
    predictions[key] = predicted
    cm = np.bincount(
        target*3 + predicted, minlength=9
    ).reshape(3, 3)
    confusions[key] = cm
    precision, recall, f1, support = precision_recall_fscore_support(
        target, predicted, labels=[0, 1, 2], zero_division=0
    )
    ece, reliability = calibration(target, probability)
    metric_rows.append({
        "seed": key[0], "arm": key[1], "n": len(target),
        "accuracy": float((predicted == target).mean()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "ece": ece,
        **{f"{c}_recall": float(recall[i]) for i, c in enumerate(CLASSES)}
    })
    for i, c in enumerate(CLASSES):
        class_rows.append({
            "seed": key[0], "arm": key[1], "class": c,
            "support": int(support[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]), "f1": float(f1[i])
        })
    for row in reliability:
        calibration_rows.append({"seed": key[0], "arm": key[1], **row})

metrics = pd.DataFrame(metric_rows)
class_metrics = pd.DataFrame(class_rows)
calibration_table = pd.DataFrame(calibration_rows)
atomic_csv(metrics, RESULTS / "field_metrics_per_seed.csv")
atomic_csv(class_metrics, RESULTS / "field_class_metrics.csv")
atomic_csv(calibration_table, RESULTS / "field_calibration_bins.csv")
atomic_json({
    f"{seed}/{arm}": cm.tolist()
    for (seed, arm), cm in confusions.items()
}, RESULTS / "field_confusion_counts.json")

summary = metrics.groupby("arm", sort=False)[[
    "accuracy", "macro_f1", "balanced_accuracy", "ece",
    *[f"{c}_recall" for c in CLASSES]
]].agg(["mean", "std"])
summary.columns = [f"{a}_{b}" for a, b in summary.columns]
summary = summary.reset_index()
atomic_csv(summary, RESULTS / "field_mean_sd.csv")

# Paired class-stratified image bootstrap:
# sampling joint prediction counts is equivalent to resampling paired
# images within each true class for confusion-matrix-based macro-F1.
comparators = [arm for arm in ARMS if arm != "proposed_pair_aware"]
comparison_rows, transition_rows = [], []

for seed in SEEDS:
    proposed = predictions[(seed, "proposed_pair_aware")]
    for comparator in comparators:
        other = predictions[(seed, comparator)]
        rng = np.random.default_rng(42)
        cms_proposed = np.zeros((BOOTSTRAPS, 3, 3), dtype=np.int64)
        cms_other = np.zeros_like(cms_proposed)
        for c in range(3):
            mask = target == c
            joint = np.bincount(
                proposed[mask]*3 + other[mask], minlength=9
            )
            sampled = rng.multinomial(
                int(mask.sum()), joint / joint.sum(),
                size=BOOTSTRAPS
            ).reshape(BOOTSTRAPS, 3, 3)
            cms_proposed[:, c, :] = sampled.sum(axis=2)
            cms_other[:, c, :] = sampled.sum(axis=1)

        differences = macro_from_cm(cms_proposed) - macro_from_cm(cms_other)
        observed = float(
            macro_from_cm(confusions[(seed, "proposed_pair_aware")])
            - macro_from_cm(confusions[(seed, comparator)])
        )
        low, high = np.quantile(differences, [0.025, 0.975])
        comparison_rows.append({
            "seed": seed,
            "comparison": f"proposed_pair_aware - {comparator}",
            "comparator": comparator,
            "delta_macro_f1": observed,
            "ci_95_low": float(low), "ci_95_high": float(high),
            "bootstrap_replicates": BOOTSTRAPS,
            "method": "paired class-stratified image bootstrap via joint outcomes",
            "scope": "conditional on trained models; not training-seed uncertainty"
        })
        for c, label in enumerate(CLASSES):
            mask = target == c
            rescued = int((mask & (other != target) & (proposed == target)).sum())
            lost = int((mask & (other == target) & (proposed != target)).sum())
            transition_rows.append({
                "seed": seed, "comparator": comparator, "class": label,
                "rescued": rescued, "lost": lost, "net": rescued-lost
            })

comparisons = pd.DataFrame(comparison_rows)
transitions = pd.DataFrame(transition_rows)
atomic_csv(comparisons, RESULTS / "paired_comparisons_per_seed.csv")
atomic_csv(transitions, RESULTS / "paired_error_transitions.csv")

seed_differences = comparisons.groupby("comparator", sort=False).agg(
    seeds=("seed", "count"),
    mean_delta=("delta_macro_f1", "mean"),
    sd_delta=("delta_macro_f1", "std"),
    minimum_delta=("delta_macro_f1", "min"),
    maximum_delta=("delta_macro_f1", "max"),
    positive_seeds=("delta_macro_f1", lambda x: int((x > 0).sum()))
).reset_index()
atomic_csv(seed_differences, RESULTS / "paired_differences_across_seeds.csv")

# ---------- Graphs ----------
plt.rcParams.update({
    "font.size": 11, "pdf.fonttype": 42, "font.family": "DejaVu Sans"
})
pretty = {
    "vit_base": "ViT baseline",
    "continued_no_aug": "Continued no augmentation",
    "uniform": "Uniform",
    "inverse_frequency": "Inverse frequency",
    "class_only": "Class only",
    "proposed_pair_aware": "Proposed",
    "random_pool_matched": "Random pool matched",
}

def save_figure(fig, name):
    fig.savefig(GRAPHS / f"{name}.png", dpi=400, bbox_inches="tight")
    fig.savefig(GRAPHS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 6))
ordered = summary.set_index("arm").loc[ARMS]
x = np.arange(len(ARMS))
ax.bar(x, ordered["macro_f1_mean"]*100,
       yerr=ordered["macro_f1_std"]*100, capsize=5,
       color=["#287b65" if a == "proposed_pair_aware" else "#46779b" for a in ARMS])
for j, seed in enumerate(SEEDS):
    vals = metrics[metrics["seed"] == seed].set_index("arm").loc[ARMS]
    ax.scatter(x + (j-1)*0.08, vals["macro_f1"]*100,
               s=32, label=f"Seed {seed}", zorder=3)
ax.set_xticks(x, [pretty[a] for a in ARMS], rotation=25, ha="right")
ax.set_ylabel("Field macro-F1 (%)")
ax.set_title("External field performance: mean ± sample SD, three seeds")
ax.legend()
ax.grid(axis="y", alpha=.2)
save_figure(fig, "01_field_mean_sd")

fig, ax = plt.subplots(figsize=(10, 6))
for seed in SEEDS:
    vals = comparisons[comparisons["seed"] == seed].set_index("comparator").loc[comparators]
    ax.plot(range(len(comparators)), vals["delta_macro_f1"]*100,
            marker="o", label=f"Seed {seed}")
ax.axhline(0, color="black", linestyle="--", linewidth=1)
ax.set_xticks(range(len(comparators)),
              [pretty[a] for a in comparators], rotation=25, ha="right")
ax.set_ylabel("Proposed minus comparator macro-F1 (percentage points)")
ax.set_title("Paired differences by training seed")
ax.legend(); ax.grid(alpha=.2)
save_figure(fig, "02_paired_seed_differences")

fig, ax = plt.subplots(figsize=(9, 5))
for arm, color in [("class_only", "#8a8a8a"),
                   ("random_pool_matched", "#dc9b36"),
                   ("proposed_pair_aware", "#287b65")]:
    vals = metrics[metrics["arm"] == arm].set_index("seed").loc[SEEDS]
    ax.plot(range(3), vals["macro_f1"]*100, marker="o",
            color=color, label=pretty[arm])
ax.set_xticks(range(3), [str(s) for s in SEEDS])
ax.set_xlabel("Training seed"); ax.set_ylabel("Field macro-F1 (%)")
ax.set_title("Source-selection and source-reuse ablation")
ax.legend(); ax.grid(alpha=.2)
save_figure(fig, "03_source_reuse_ablation")

recall_mean = class_metrics.groupby(["arm", "class"])["recall"].mean()
fig, ax = plt.subplots(figsize=(8, 6))
matrix = np.array([[recall_mean.loc[(a, c)]*100 for c in CLASSES] for a in ARMS])
heat = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
ax.set_xticks(range(3), ["Healthy", "Early blight", "Late blight"])
ax.set_yticks(range(len(ARMS)), [pretty[a] for a in ARMS])
for i in range(len(ARMS)):
    for j in range(3):
        ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                color="white" if matrix[i,j] > 60 else "black")
fig.colorbar(heat, ax=ax, label="Mean recall (%)")
ax.set_title("Class recall averaged across three seeds")
save_figure(fig, "04_class_recall")

for seed in SEEDS:
    fig, axs = plt.subplots(2, 4, figsize=(14, 8), layout="constrained")
    for i, arm in enumerate(ARMS):
        ax = axs.flat[i]
        cm = confusions[(seed, arm)]
        values = cm / cm.sum(1, keepdims=True) * 100
        heat = ax.imshow(values, vmin=0, vmax=100, cmap="Blues")
        ax.set_title(pretty[arm], fontsize=11)
        ax.set_xticks(range(3), ["H", "EB", "LB"])
        ax.set_yticks(range(3), ["H", "EB", "LB"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for r in range(3):
            for c in range(3):
                ax.text(c, r, f"{values[r,c]:.1f}%", ha="center", va="center",
                        color="white" if values[r,c] > 60 else "black")
    axs.flat[-1].axis("off")
    fig.colorbar(heat, ax=list(axs.flat[:-1]), shrink=.7,
                 label="Within-class proportion (%)")
    fig.suptitle(f"Field confusion matrices — seed {seed}; n = 58,707")
    save_figure(fig, f"05_confusion_seed_{seed}")

fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
for ax, seed in zip(axs, SEEDS):
    ax.plot([0,1], [0,1], "--", color="grey", label="Ideal")
    for arm in ["class_only", "random_pool_matched", "proposed_pair_aware"]:
        rows = calibration_table[
            (calibration_table["seed"] == seed)
            & (calibration_table["arm"] == arm)
            & (calibration_table["count"] > 0)
        ]
        ax.plot(rows["mean_confidence"], rows["accuracy"],
                marker="o", label=pretty[arm])
    ax.set_title(f"Seed {seed}")
    ax.set_xlabel("Mean confidence"); ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.grid(alpha=.2)
axs[-1].legend(fontsize=9)
save_figure(fig, "06_field_calibration")

internal_path = RESULTS / "internal_test_metrics.csv"
assert internal_path.is_file(), "M12 internal metrics missing."
internal = pd.read_csv(internal_path)
assert len(internal) == 21

fig, ax = plt.subplots(figsize=(11, 6))
internal_mean = internal.groupby("arm")["macro_f1"].mean().reindex(ARMS)
ax.bar(x-.18, internal_mean*100, width=.36, label="Internal test")
ax.bar(x+.18, ordered["macro_f1_mean"]*100, width=.36,
       yerr=ordered["macro_f1_std"]*100, capsize=4, label="External field")
ax.set_xticks(x, [pretty[a] for a in ARMS], rotation=25, ha="right")
ax.set_ylabel("Macro-F1 (%)")
ax.set_title("Internal versus field performance: three-seed means")
ax.legend()
save_figure(fig, "07_internal_vs_field")

fig, axs = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
for ax, seed in zip(axs, SEEDS):
    log_dir = ROOT / f"seed_{seed}" / "logs"
    for arm in ARMS:
        history_path = log_dir / (
            "baseline_history.csv" if arm == "vit_base"
            else f"{arm}_history.csv"
        )
        history = pd.read_csv(history_path)
        ax.plot(history["epoch"], history["selection_macro_f1"],
                marker=".", label=pretty[arm])
    ax.set_title(f"Seed {seed}")
    ax.set_xlabel("Epoch within stage")
    ax.set_ylabel("Selection macro-F1"); ax.grid(alpha=.2)
axs[-1].legend(fontsize=8)
save_figure(fig, "08_selection_histories")

# ---------- Evidence notes and reproducibility exports ----------
atomic_csv(field[["image_id", "archive", "member", "label", "true"]],
           RESULTS / "field_image_index.csv")

notes = """Supplementary multi-seed evaluation
Three training seeds use the same fixed leaf-grouped split.
Each seed has an independently trained baseline and feedback-derived plan.
All outcomes are reported; field results were not used for checkpoint selection.
Random-pool control matches proposed source-pool size and cyclic reuse.
Mean ± SD describes observed variation across three seeds; it is not an
across-farm confidence interval. Three seeds provide limited precision.
Bootstrap intervals are conditional image-level uncertainty for each pair of
trained models. Joint-outcome multinomial resampling is equivalent to paired,
class-stratified image resampling for confusion-matrix-based macro-F1.
Possible within-plant/farm dependence is not accounted for.
Original single-seed results remain separate and unchanged.
The supplementary runs use the recorded current software environment and
must not be presented as exact replicas of the original runtime.
Internal test n=316. External valid field n=58,707.
Two original unreadable early-blight entries were previously excluded;
two healthy images use tolerant decoding. No further exclusions were made.
Checkpoint files and dataset archives are excluded from the export ZIP.
Predictions, protocols, manifests, histories and outputs are included.
"""
(ROOT / "supplementary_analysis_notes.txt").write_text(notes)

zip_path = EXPORTS / "Potato_Multiseed_Final_Results.zip"
zip_temp = EXPORTS / "Potato_Multiseed_Final_Results.zip.tmp"
print("\nCreating final ZIP...")
with zipfile.ZipFile(zip_temp, "w", zipfile.ZIP_DEFLATED) as z:
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if "checkpoints" in relative.parts or "exports" in relative.parts:
            continue
        if path.name.endswith(".tmp") or path.suffix == ".pt":
            continue
        z.write(path, str(relative))
os.replace(zip_temp, zip_path)

with zipfile.ZipFile(zip_path) as z:
    assert z.testzip() is None, "ZIP integrity check failed."

print("\nFINAL CELL COMPLETE")
print("\nField results by seed:")
print(metrics[["seed", "arm", "accuracy", "macro_f1"]].to_string(index=False))
print("\nMean ± SD:")
print(summary[["arm", "macro_f1_mean", "macro_f1_std"]].to_string(index=False))
print("\nPaired differences across seeds:")
print(seed_differences.to_string(index=False))
print(f"\nZIP: {zip_path}")
print(f"ZIP size: {zip_path.stat().st_size / 1e6:.1f} MB")
files.download(str(zip_path))
