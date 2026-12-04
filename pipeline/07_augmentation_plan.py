"""Notebook cell 8 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
from pathlib import Path
import json
import math
import pandas as pd

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
feedback_dir = PROJECT / "results/feedback"
state_file = PROJECT / "state/progress.json"

summary = json.loads(
    (feedback_dir / "summary.json").read_text()
)
plant = pd.read_csv(
    PROJECT / "manifests/plantvillage_split.csv"
)

CLASSES = ["healthy", "early_blight", "late_blight"]
cm = summary["confusion_matrix"]
train_counts = (
    plant[plant["split"] == "train"]["label"]
    .value_counts()
    .to_dict()
)

# A class gets targeted when its OWN images are misclassified.
scores = {}
confusion_partner = {}

for i, label in enumerate(CLASSES):
    class_total = sum(cm[i])
    errors_by_destination = {
        CLASSES[j]: cm[i][j]
        for j in range(3) if j != i
    }

    missed_rate = (
        sum(errors_by_destination.values()) / class_total
    )
    largest_pair_rate = (
        max(errors_by_destination.values()) / class_total
    )

    scores[label] = (
        0.5 * missed_rate + 0.5 * largest_pair_rate
    )
    confusion_partner[label] = (
        max(errors_by_destination,
            key=errors_by_destination.get)
        if max(errors_by_destination.values()) > 0
        else None
    )

# Same budget for every augmentation method.
MAX_VARIANTS_PER_ORIGINAL = 4
budget = min(
    len(plant[plant["split"] == "train"]),
    MAX_VARIANTS_PER_ORIGINAL * min(train_counts.values())
)

selected = sorted(
    [label for label in CLASSES if scores[label] > 0],
    key=lambda label: (-scores[label], CLASSES.index(label))
)[:2]

allocation = {label: 0 for label in CLASSES}

if selected:
    total_score = sum(scores[label] for label in selected)
    raw = {
        label: budget * scores[label] / total_score
        for label in selected
    }

    for label in selected:
        allocation[label] = math.floor(raw[label])

    remaining = budget - sum(allocation.values())
    by_fraction = sorted(
        selected,
        key=lambda label: (
            -(raw[label] - math.floor(raw[label])),
            CLASSES.index(label)
        )
    )
    for label in by_fraction[:remaining]:
        allocation[label] += 1

# Pair-aware method will select the hardest 25% of training
# images using margin against each class's confusion partner.
hard_fraction = 0.25
for label in selected:
    pool_size = math.ceil(
        train_counts[label] * hard_fraction
    )
    capacity = pool_size * MAX_VARIANTS_PER_ORIGINAL
    if allocation[label] > capacity:
        raise RuntimeError(
            f"{label}: allocation exceeds hard-image pool capacity."
        )

plan = {
    "status": "corrected_before_augmented_training",
    "reason": (
        "Previous F1 score gave healthy a high priority because "
        "late-blight images were predicted healthy, although "
        "healthy recall was 1.0."
    ),
    "class_order": CLASSES,
    "class_scores": scores,
    "confusion_partner": confusion_partner,
    "selected_source_classes": selected,
    "fixed_budget_all_augmentation_arms": budget,
    "proposed_allocation": allocation,
    "hard_training_fraction": hard_fraction,
    "max_variants_per_original": MAX_VARIANTS_PER_ORIGINAL,
    "source_selection": (
        "Among original training images of each selected class, "
        "rank by smallest model logit margin against its "
        "confusion partner; sample from the hardest 25%."
    ),
    "comparison_rule": (
        "Use the same 384-image budget, transformation menu "
        "and refinement schedule in every augmentation arm."
    ),
    "untouched_sets": ["internal_test", "irish_field"]
}

plan_path = PROJECT / "state/corrected_augmentation_plan.json"
temporary = plan_path.with_suffix(".tmp")
temporary.write_text(json.dumps(plan, indent=2))
temporary.replace(plan_path)

state = json.loads(state_file.read_text())
state["corrected_augmentation_plan"] = str(plan_path)
temporary = state_file.with_suffix(".tmp")
temporary.write_text(json.dumps(state, indent=2))
temporary.replace(state_file)

print("Corrected class scores:", scores)
print("Confusion partners:", confusion_partner)
print("Selected classes:", selected)
print("Fixed budget for each method:", budget)
print("Proposed allocation:", allocation)
print("Plan saved:", plan_path)
