"""Notebook cell 13 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL 12 — paper figures, paired comparisons, tables, ZIP download
from pathlib import Path
from io import BytesIO
import os, json, math, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageFile
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from google.colab import files

root = Path(PROJECT)
figure_dir = root / "graphs" / "paper_figures"
figure_dir.mkdir(parents=True, exist_ok=True)
results_dir = root / "results"
classes = ["healthy", "early_blight", "late_blight"]
models = [
    "vit_base", "continued_no_aug", "uniform", "inverse_frequency",
    "class_only", "proposed_pair_aware", "resnet50", "efficientnet_b0",
]
short = {
    "vit_base": "ViT baseline",
    "continued_no_aug": "No augmentation",
    "uniform": "Uniform",
    "inverse_frequency": "Inverse frequency",
    "class_only": "Class only",
    "proposed_pair_aware": "Proposed",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
}
colors = {
    "vit_base": "#64748b",
    "continued_no_aug": "#94a3b8",
    "uniform": "#2563eb",
    "inverse_frequency": "#0891b2",
    "class_only": "#f59e0b",
    "proposed_pair_aware": "#15803d",
    "resnet50": "#a855f7",
    "efficientnet_b0": "#db2777",
}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 250,
    "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False,
})

def save_figure(fig, name):
    fig.savefig(figure_dir / f"{name}.png", dpi=250, bbox_inches="tight")
    fig.savefig(figure_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved figure:", name, flush=True)

def atomic_csv(frame, path):
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)

def atomic_json(value, path):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)

internal = pd.read_csv(results_dir / "plantvillage_test_metrics.csv")
external = pd.read_csv(results_dir / "irish_field_metrics.csv")
valid = pd.read_csv(root / "manifests" / "irish_field_valid.csv")
assert len(valid) == 58707
assert set(internal["model"]) == set(models)
assert set(external["model"]) == set(models)

# Predictions load once. All models must have identical image order and labels.
predictions = {}
for model in models:
    frames = []
    for label in classes:
        folder = results_dir / "predictions" / "irish_field" / model / label
        paths = sorted(folder.glob("part_*.csv"))
        assert paths, f"Missing predictions: {model} / {label}"
        frame = pd.concat(
            [pd.read_csv(path) for path in paths], ignore_index=True
        )
        expected = valid[valid["label"].eq(label)]
        assert frame["member"].tolist() == expected["member"].tolist()
        assert frame["label"].tolist() == expected["label"].tolist()
        frames.append(frame)

    predictions[model] = pd.concat(frames, ignore_index=True)
    assert len(predictions[model]) == 58707

reference = predictions["proposed_pair_aware"]
for model in models:
    assert predictions[model]["member"].equals(reference["member"])
    assert predictions[model]["label"].equals(reference["label"])

# Table: precision, recall, F1 and support for every model/class.
class_rows = []
for model in models:
    frame = predictions[model]
    precision, recall, f1, support = precision_recall_fscore_support(
        frame["label"], frame["pred"],
        labels=classes, zero_division=0,
    )
    for i, label in enumerate(classes):
        class_rows.append({
            "model": model, "class": label,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        })
class_table = pd.DataFrame(class_rows)
atomic_csv(class_table, results_dir / "irish_field_class_metrics.csv")

# Figure 1: experimental design.
fig, ax = plt.subplots(figsize=(13, 3.1))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
steps = [
    ("PlantVillage", "leaf-grouped splits"),
    ("Pretrained ViT", "baseline training"),
    ("Feedback errors", "class + confusion partner"),
    ("384 variants", "hard-source selection"),
    ("Frozen models", "Irish field test"),
]
centers = np.linspace(0.1, 0.9, len(steps))
for i, ((heading, detail), x) in enumerate(zip(steps, centers)):
    face = "#dcfce7" if i == 3 else "#e8eef8"
    ax.text(
        x, 0.52, f"{heading}\n{detail}",
        ha="center", va="center", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.6", fc=face, ec="#64748b"),
    )
    if i < len(steps) - 1:
        ax.annotate(
            "", xy=(centers[i + 1] - 0.075, 0.52),
            xytext=(x + 0.075, 0.52),
            arrowprops=dict(arrowstyle="->", lw=1.7, color="#475569"),
        )
ax.set_title("Evaluation workflow", fontsize=14, weight="bold", pad=14)
save_figure(fig, "01_framework")

# Figure 2: dataset sizes.
split = pd.read_csv(root / "manifests" / "plantvillage_split.csv")
split_counts = split.groupby(["split", "label"]).size().unstack(fill_value=0)
split_counts = split_counts.reindex(
    ["train", "feedback", "selection", "test"]
)[classes]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
split_counts.plot(
    kind="bar", ax=axes[0],
    color=["#16a34a", "#f59e0b", "#6366f1"],
)
axes[0].set_title("PlantVillage: unique original images")
axes[0].set_ylabel("Images")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=0)
axes[0].legend(title="Class", fontsize=8)
field_counts = valid["label"].value_counts().reindex(classes)
axes[1].bar(
    ["Healthy", "Early blight", "Late blight"],
    field_counts.values,
    color=["#16a34a", "#f59e0b", "#6366f1"],
)
axes[1].set_title("Irish field: valid test images")
axes[1].set_ylabel("Images")
for i, value in enumerate(field_counts):
    axes[1].text(i, value + 300, f"{value:,}", ha="center")
fig.tight_layout()
save_figure(fig, "02_dataset_counts")

# Figure 3: exact augmentation budget per arm.
arm_labels = [
    "uniform", "inverse_frequency", "class_only", "proposed_pair_aware"
]
alloc = []
for arm in arm_labels:
    rows = pd.read_csv(
        root / "manifests" / "augmentation_arms" / f"{arm}.csv"
    )
    added = rows[rows["variant_seed"].ne(0)]
    counts = added["label"].value_counts().reindex(classes, fill_value=0)
    assert len(added) == 384
    alloc.append(counts.to_numpy())
alloc = np.asarray(alloc)
fig, ax = plt.subplots(figsize=(10, 4.5))
x = np.arange(len(arm_labels))
bottom = np.zeros(len(x))
for j, label in enumerate(classes):
    ax.bar(
        x, alloc[:, j], bottom=bottom,
        label=label, color=["#16a34a", "#f59e0b", "#6366f1"][j],
    )
    bottom += alloc[:, j]
ax.set_xticks(x, [short[name] for name in arm_labels])
ax.set_ylabel("Added variants (384 per arm)")
ax.set_title("Controlled augmentation allocations")
ax.legend()
fig.tight_layout()
save_figure(fig, "03_augmentation_budget")

# Figure 4: internal-to-field comparison.
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(models))
inside = internal.set_index("model").loc[models, "macro_f1"].to_numpy()
outside = external.set_index("model").loc[models, "macro_f1"].to_numpy()
ax.bar(x - 0.19, inside, width=0.38, label="PlantVillage test", color="#94a3b8")
ax.bar(
    x + 0.19, outside, width=0.38, label="Irish field test",
    color=[colors[name] for name in models],
)
ax.set_xticks(x, [short[name] for name in models], rotation=32, ha="right")
ax.set_ylim(0, 1.08)
ax.set_ylabel("Macro F1")
ax.set_title("Controlled images and independent field images")
ax.legend()
fig.tight_layout()
save_figure(fig, "04_internal_vs_field")

# Figure 5: confusion matrices, row-normalized.
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, model in zip(axes.flat, models):
    frame = predictions[model]
    cm = confusion_matrix(frame["label"], frame["pred"], labels=classes)
    proportion = cm / cm.sum(axis=1, keepdims=True)
    image = ax.imshow(proportion, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(short[model])
    ax.set_xticks(range(3), ["Healthy", "Early", "Late"], rotation=35)
    ax.set_yticks(range(3), ["Healthy", "Early", "Late"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for r in range(3):
        for c in range(3):
            ax.text(
                c, r, f"{100 * proportion[r, c]:.1f}%",
                ha="center", va="center",
                color="white" if proportion[r, c] > 0.57 else "#111827",
                fontsize=9,
            )
fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.7, label="Row proportion")
fig.suptitle("Irish field confusion matrices", fontsize=15, weight="bold")
fig.subplots_adjust(top=0.9, wspace=0.38, hspace=0.43, right=0.9)
save_figure(fig, "05_field_confusion_matrices")

# Figure 6: class recalls.
recalls = (
    class_table.pivot(index="model", columns="class", values="recall")
    .loc[models, classes]
)
fig, ax = plt.subplots(figsize=(8, 5.2))
image = ax.imshow(recalls.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1)
ax.set_xticks(range(3), ["Healthy", "Early blight", "Late blight"])
ax.set_yticks(range(len(models)), [short[name] for name in models])
for r in range(len(models)):
    for c in range(3):
        value = recalls.iloc[r, c]
        ax.text(
            c, r, f"{value:.3f}", ha="center", va="center",
            color="white" if value > 0.75 else "#111827",
        )
fig.colorbar(image, ax=ax, label="Recall")
ax.set_title("Per-class recall on independent field data")
fig.tight_layout()
save_figure(fig, "06_field_class_recall")

# Paired, class-stratified bootstrap on the SAME images for both methods.
# CIs describe this dataset; image dependence may make them optimistic.
truth = reference["label"].map(
    {label: i for i, label in enumerate(classes)}
).to_numpy(dtype=np.int8)
proposed = reference["pred"].map(
    {label: i for i, label in enumerate(classes)}
).to_numpy(dtype=np.int8)
counts_by_class = np.bincount(truth, minlength=3)
rng = np.random.default_rng(42)
B = 3000

def macro_from_confusions(cm):
    diag = np.stack([cm[:, k, k] for k in range(3)], axis=1)
    denominator = cm.sum(axis=2) + cm.sum(axis=1)
    class_f1 = np.divide(
        2 * diag, denominator,
        out=np.zeros_like(diag, dtype=float),
        where=denominator != 0,
    )
    return class_f1.mean(axis=1)

comparators = [
    "class_only", "uniform", "inverse_frequency",
    "continued_no_aug", "vit_base",
]
bootstrap_rows = []
for comparator in comparators:
    other = predictions[comparator]["pred"].map(
        {label: i for i, label in enumerate(classes)}
    ).to_numpy(dtype=np.int8)
    proposed_cm = np.zeros((B, 3, 3), dtype=np.int32)
    other_cm = np.zeros((B, 3, 3), dtype=np.int32)

    for true_class in range(3):
        mask = truth == true_class
        joint = np.bincount(
            proposed[mask] * 3 + other[mask], minlength=9
        ).reshape(3, 3)
        sampled = rng.multinomial(
            counts_by_class[true_class],
            (joint / joint.sum()).ravel(),
            size=B,
        ).reshape(B, 3, 3)
        proposed_cm[:, true_class, :] = sampled.sum(axis=2)
        other_cm[:, true_class, :] = sampled.sum(axis=1)

    differences = (
        macro_from_confusions(proposed_cm)
        - macro_from_confusions(other_cm)
    )
    point = float(
        external.set_index("model").loc["proposed_pair_aware", "macro_f1"]
        - external.set_index("model").loc[comparator, "macro_f1"]
    )
    low, high = np.quantile(differences, [0.025, 0.975])
    bootstrap_rows.append({
        "comparison": f"proposed_pair_aware - {comparator}",
        "delta_macro_f1": point,
        "ci_95_low": float(low),
        "ci_95_high": float(high),
        "bootstrap_replicates": B,
        "method": "paired class-stratified image bootstrap",
    })

bootstrap = pd.DataFrame(bootstrap_rows)
atomic_csv(bootstrap, results_dir / "paired_macro_f1_bootstrap.csv")

fig, ax = plt.subplots(figsize=(9, 4.7))
y = np.arange(len(bootstrap))
points = bootstrap["delta_macro_f1"].to_numpy() * 100
left = (bootstrap["delta_macro_f1"] - bootstrap["ci_95_low"]).to_numpy() * 100
right = (bootstrap["ci_95_high"] - bootstrap["delta_macro_f1"]).to_numpy() * 100
ax.errorbar(
    points, y, xerr=np.vstack([left, right]),
    fmt="o", capsize=4, color="#15803d", ecolor="#334155",
)
ax.axvline(0, color="#64748b", linestyle="--")
ax.set_yticks(y, [short[name] for name in comparators])
ax.invert_yaxis()
ax.set_xlabel("Proposed minus comparator: macro F1 (percentage points)")
ax.set_title("Paired field comparison; 95% image bootstrap intervals")
fig.tight_layout()
save_figure(fig, "07_paired_macro_f1_differences")

# Figure 8: which errors changed? Rescue and loss are both shown.
transition_rows = []
for competitor in ["uniform", "class_only"]:
    comparison = predictions[competitor]
    for label in classes:
        mask = reference["label"].eq(label)
        proposed_right = reference.loc[mask, "pred"].eq(label).to_numpy()
        other_right = comparison.loc[mask, "pred"].eq(label).to_numpy()
        transition_rows.append({
            "comparison": competitor,
            "class": label,
            "rescued": int((proposed_right & ~other_right).sum()),
            "lost": int((~proposed_right & other_right).sum()),
        })
transitions = pd.DataFrame(transition_rows)
atomic_csv(transitions, results_dir / "paired_error_transitions.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, competitor in zip(axes, ["uniform", "class_only"]):
    subset = transitions[transitions["comparison"].eq(competitor)]
    x = np.arange(3)
    ax.bar(x - 0.18, subset["rescued"], width=0.36,
           label="Proposed correct; other wrong", color="#15803d")
    ax.bar(x + 0.18, subset["lost"], width=0.36,
           label="Proposed wrong; other correct", color="#dc2626")
    ax.set_xticks(x, ["Healthy", "Early", "Late"])
    ax.set_title(f"Proposed versus {short[competitor]}")
    ax.set_ylabel("Images")
axes[0].legend(fontsize=8)
fig.tight_layout()
save_figure(fig, "08_paired_error_changes")

# Figure 9: confidence calibration on field data.
calibration_rows = []
fig, ax = plt.subplots(figsize=(6.5, 5.3))
ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Ideal")
for model in ["proposed_pair_aware", "uniform", "class_only"]:
    frame = predictions[model]
    probability = frame[
        ["p_healthy", "p_early_blight", "p_late_blight"]
    ].to_numpy()
    confidence = probability.max(axis=1)
    correct = frame["pred"].eq(frame["label"]).to_numpy()
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = 0.0
    xs, ys = [], []
    for b in range(10):
        chosen = bins == b
        if chosen.any():
            xval = float(confidence[chosen].mean())
            yval = float(correct[chosen].mean())
            xs.append(xval)
            ys.append(yval)
            ece += chosen.mean() * abs(yval - xval)
    calibration_rows.append({
        "model": model, "ece_10_bins": float(ece)
    })
    ax.plot(xs, ys, marker="o", markersize=4,
            label=f"{short[model]} (ECE {ece:.3f})",
            color=colors[model])
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Mean prediction confidence")
ax.set_ylabel("Observed accuracy")
ax.set_title("Field confidence calibration")
ax.legend(fontsize=8)
fig.tight_layout()
save_figure(fig, "09_field_calibration")
atomic_csv(
    pd.DataFrame(calibration_rows),
    results_dir / "field_calibration.csv",
)

# Figure 10: representative high-confidence proposed errors.
# These examples illustrate errors; they are not a random sample.
ImageFile.LOAD_TRUNCATED_IMAGES = True
examples = []
for label in classes:
    errors = reference[
        reference["label"].eq(label)
        & reference["pred"].ne(label)
    ].copy()
    errors["confidence"] = errors[
        ["p_healthy", "p_early_blight", "p_late_blight"]
    ].max(axis=1)
    examples.extend(errors.nlargest(3, "confidence").to_dict("records"))

archive_map = {
    label: Path(valid.loc[valid["label"].eq(label), "archive"].iloc[0])
    for label in classes
}
fig, axes = plt.subplots(3, 3, figsize=(10, 11))
for row_number, label in enumerate(classes):
    with zipfile.ZipFile(archive_map[label]) as z:
        for column_number in range(3):
            example = examples[row_number * 3 + column_number]
            with Image.open(BytesIO(z.read(example["member"]))) as im:
                display_image = ImageOps.pad(
                    im.convert("RGB"), (320, 320),
                    method=Image.Resampling.BILINEAR,
                    color=(235, 238, 242),
                )
            ax = axes[row_number, column_number]
            ax.imshow(display_image)
            ax.set_title(
                f"Actual: {label.replace('_', ' ')}\n"
                f"Predicted: {example['pred'].replace('_', ' ')} "
                f"({example['confidence']:.1%})",
                fontsize=9,
            )
            ax.axis("off")
fig.suptitle(
    "High-confidence field errors of the proposed model",
    fontsize=14, weight="bold",
)
fig.tight_layout()
save_figure(fig, "10_field_error_examples")

# Figure 11: training histories when saved by the training cells.
histories = {}
for model in models[1:]:
    status = (
        root / "checkpoints" /
        (f"cnn_{model}" if model in ("resnet50", "efficientnet_b0")
         else f"comparison_arms/{model}") /
        "status.json"
    )
    if status.exists():
        content = json.loads(status.read_text())
        history = content.get("history", [])
        if isinstance(history, list) and history:
            frame = pd.DataFrame(history)
            score_col = next(
                (key for key in [
                    "selection_macro_f1", "selection_f1", "val_f1"
                ] if key in frame.columns), None
            )
            if score_col and "epoch" in frame.columns:
                histories[model] = (
                    frame["epoch"].to_numpy(),
                    frame[score_col].to_numpy(),
                )

if histories:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for model, (epochs, scores) in histories.items():
        ax.plot(
            epochs, scores, marker="o", markersize=4,
            label=short[model], color=colors[model],
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Selection macro F1")
    ax.set_ylim(0, 1.03)
    ax.set_title("Recorded checkpoint-selection histories")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, "11_training_histories")

# Reproducibility notes and downloadable ZIP.
quality = json.loads(
    (results_dir / "field_image_quality_summary.json").read_text()
)
notes = f"""# Figure and results package

Paper title: A Transformer-Based Framework for Data Augmentation and Potato Disease Detection in Precision Agriculture

PlantVillage test images: 316. Irish field original entries: 58,709.
Field images evaluated by every model: 58,707.
Unreadable early-blight entries excluded from all models: 2.
Healthy images recovered by tolerant Pillow decoding: 2.

Primary comparison: proposed_pair_aware versus class_only.
All trained model checkpoints were frozen before Irish field evaluation.
Bootstrap: 3,000 paired, class-stratified image resamples (seed 42).
Bootstrap intervals describe uncertainty from images in this dataset;
related images from the same plants or farms can make these intervals optimistic.

The allocation and training curves refer to their saved manifests/logs.
The field error montage shows selected high-confidence errors and is
not a representative random sample.

Paper figures: PNG (250 dpi) and vector PDF, plus augmentation preview.
Tables: original test metrics, field metrics, class metrics, paired
bootstrap, error transitions, and calibration.
"""
(root / "graphs" / "paper_figures" / "README.md").write_text(
    notes, encoding="utf-8"
)

zip_path = Path("/content/potato_research_cache/exports")
zip_path.mkdir(parents=True, exist_ok=True)
zip_path = zip_path / "potato_paper_graphs_and_results.zip"

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(figure_dir.rglob("*")):
        if path.is_file():
            z.write(path, Path("figures") / path.relative_to(figure_dir))
    preview = root / "graphs" / "augmentation_preview.png"
    if preview.exists():
        z.write(preview, "figures/augmentation_preview.png")

    for filename in [
        "plantvillage_test_metrics.csv",
        "irish_field_metrics.csv",
        "irish_field_class_metrics.csv",
        "paired_macro_f1_bootstrap.csv",
        "paired_error_transitions.csv",
        "field_calibration.csv",
        "evaluation_protocol.json",
        "field_image_quality_summary.json",
    ]:
        path = results_dir / filename
        if path.exists():
            z.write(path, f"tables/{filename}")

    for label in classes:
        audit_path = (
            root / "state" / "field_image_audit" / f"{label}.json"
        )
        z.write(audit_path, f"quality_audit/{label}.json")

# Mark completed only after figures and ZIP have been created.
for state_path in (root / "state").glob("*.json"):
    try:
        state = json.loads(state_path.read_text())
    except (ValueError, OSError):
        continue
    if isinstance(state, dict) and isinstance(
        state.get("completed_cells"), list
    ):
        state["completed_cells"] = sorted(
            set(state["completed_cells"]) | {12}
        )
        atomic_json(state, state_path)
        break

print("\nCELL 12 COMPLETE")
print("\nPrimary and supporting paired comparisons:")
print(bootstrap.to_string(index=False))
print("\nField image quality:", quality)
print(f"\nFigures saved: {figure_dir}")
print(f"ZIP size: {zip_path.stat().st_size / 1e6:.1f} MB")
files.download(str(zip_path))
