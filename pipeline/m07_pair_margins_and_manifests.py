"""Notebook cell 20 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M7 — Training margins and validated augmentation manifests
from pathlib import Path
from io import BytesIO
from collections import Counter
import gc, hashlib, json, math, os, random, shutil, zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import models, transforms

PROJECT = Path("/content/drive/MyDrive/Potato_Disease_Research")
ROOT = PROJECT / "multiseed"
CLASSES = ["healthy", "early_blight", "late_blight"]
protocol = json.loads(
    (ROOT / "experiment_plan.json").read_text()
)["plan"]
plan_hash = hashlib.sha256(
    json.dumps(protocol, sort_keys=True).encode()
).hexdigest()

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def save_json(data, path):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    os.replace(temp, path)

def save_csv(data, path):
    temp = path.with_name(path.name + ".tmp")
    data.to_csv(temp, index=False)
    os.replace(temp, path)

split_path = PROJECT / "manifests/plantvillage_split.csv"
assert digest(split_path) == \
    protocol["input_sha256"]["plantvillage_split"]
plant = pd.read_csv(split_path)
train = plant[plant["split"] == "train"].reset_index(drop=True)
assert len(train) == 1296
assert train["member"].is_unique
source = train.set_index("member", drop=False)
counts = train["label"].value_counts().to_dict()
budget = protocol["augmentation"]["budget"]
fraction = protocol["augmentation"]["hard_pool_fraction"]
max_copies = protocol["augmentation"]["max_variants_per_source"]

# Record implementation details without changing the frozen M2 plan.
details = {
    "plan_hash": plan_hash,
    "pool_shuffle_seed": "700 + class_index",
    "random_pool_sampling_seed": "1700 + training_seed + class_index",
    "margin_sort": "pandas sort_values('pair_margin')",
    "variant_seed": "BLAKE2b-64(member|variantN) modulo (2^31-1) + 1",
    "continued_no_aug": (
        "manifest stores originals; trainer adds 384 originals "
        "sampled without replacement each epoch"
    ),
}
details_path = ROOT / "manifest_implementation.json"
if details_path.exists():
    assert json.loads(details_path.read_text()) == details
else:
    save_json(details, details_path)

cache = Path("/content/potato_multiseed_cache")
cache.mkdir(parents=True, exist_ok=True)
local_zip = cache / "plantdisease.zip"
original_zip = PROJECT / "data/plantvillage_archive/plantdisease.zip"
if (not local_zip.exists()
    or local_zip.stat().st_size != original_zip.stat().st_size
    or not zipfile.is_zipfile(local_zip)):
    temp = cache / "plantdisease.zip.tmp"
    shutil.copyfile(original_zip, temp)
    os.replace(temp, local_zip)

assert torch.cuda.is_available(), "GPU enable karein."
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def allocation(weights):
    total = sum(weights.values())
    raw = {c: budget * weights[c] / total for c in CLASSES}
    result = {c: math.floor(raw[c]) for c in CLASSES}
    order = sorted(
        CLASSES,
        key=lambda c: (-(raw[c] - result[c]), CLASSES.index(c))
    )
    for c in order[:budget - sum(result.values())]:
        result[c] += 1
    return result

def variant_seed(member, repetition):
    h = hashlib.blake2b(
        f"{member}|variant{repetition}".encode(), digest_size=8
    ).digest()
    return int.from_bytes(h, "big") % (2**31 - 1) + 1

all_summaries = []

for seed in protocol["seeds"]:
    folder = ROOT / f"seed_{seed}"
    feedback_path = folder / "state/feedback_plan.json"
    feedback_plan = json.loads(feedback_path.read_text())
    assert feedback_plan["plan_hash"] == plan_hash

    if not feedback_plan["eligible_for_refinement"]:
        print(f"Seed {seed}: ineligible — recorded failure preserved.")
        continue

    checkpoint = folder / "checkpoints/vit_base/best.pt"
    assert digest(checkpoint) == feedback_plan["baseline_sha256"]

    out = folder / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    done_path = folder / "state/manifests_complete.json"

    if done_path.exists():
        done = json.loads(done_path.read_text())
        assert done["plan_hash"] == plan_hash
        assert done["feedback_sha256"] == digest(feedback_path)
        for name, expected in done["files"].items():
            assert digest(out / name) == expected, \
                f"Changed/missing manifest: {name}"
        all_summaries.extend(
            pd.read_csv(out / "arm_summary.csv").to_dict("records")
        )
        print(f"Seed {seed}: validated saved manifests — skipped.")
        continue

    margin_path = out / "training_pair_margins.csv"
    margin_meta = out / "training_pair_margins_meta.json"
    identity = {
        "plan_hash": plan_hash,
        "baseline_sha256": feedback_plan["baseline_sha256"],
        "feedback_sha256": digest(feedback_path),
    }

    if margin_path.exists() and margin_meta.exists():
        meta = json.loads(margin_meta.read_text())
        assert meta["identity"] == identity
        assert meta["csv_sha256"] == digest(margin_path)
        ranked = pd.read_csv(margin_path)
        assert ranked["member"].tolist() == train["member"].tolist()
        print(f"Seed {seed}: saved training margins reused.")
    else:
        saved = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        assert saved["seed"] == seed
        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(768, 3)
        model.load_state_dict(saved["model"], strict=True)
        model = model.cuda().eval()
        del saved
        logits_all = []

        with zipfile.ZipFile(local_zip) as archive:
            with torch.inference_mode():
                for start in range(0, len(train), 8):
                    batch = []
                    for member in train.iloc[start:start+8]["member"]:
                        with Image.open(BytesIO(
                            archive.read(member)
                        )) as im:
                            padded = ImageOps.pad(
                                im.convert("RGB"), (224, 224),
                                method=Image.Resampling.BILINEAR,
                                color=(128, 128, 128)
                            )
                            batch.append(transform(padded))
                    images = torch.stack(batch).cuda()
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(images)
                    logits_all.extend(logits.float().cpu().tolist())

        values = np.asarray(logits_all)
        ranked = train[["member", "label"]].copy()
        ranked["confusion_partner"] = ranked["label"].map(
            feedback_plan["partners"]
        )
        ranked["pair_margin"] = np.nan
        for i, label in enumerate(CLASSES):
            ranked[f"logit_{label}"] = values[:, i]
            partner = feedback_plan["partners"][label]
            if partner is not None:
                mask = ranked["label"] == label
                ranked.loc[mask, "pair_margin"] = (
                    values[mask.to_numpy(), i]
                    - values[mask.to_numpy(), CLASSES.index(partner)]
                )
        save_csv(ranked, margin_path)
        save_json({
            "identity": identity,
            "csv_sha256": digest(margin_path)
        }, margin_meta)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    allocations = {
        "continued_no_aug": {c: 0 for c in CLASSES},
        "uniform": allocation({c: 1 for c in CLASSES}),
        "inverse_frequency": allocation(
            {c: 1 / counts[c] for c in CLASSES}
        ),
        "class_only": feedback_plan["allocation"],
        "proposed_pair_aware": feedback_plan["allocation"],
        "random_pool_matched": feedback_plan["allocation"],
    }

    frames, summary = {}, []
    for arm, amounts in allocations.items():
        originals = train.copy()
        originals["variant_seed"] = 0
        originals["variant_of"] = originals["member"]
        originals["variant_repetition"] = 0
        originals["arm"] = arm
        originals["training_seed"] = seed
        extras = []

        for index, label in enumerate(CLASSES):
            amount = amounts[label]
            if not amount:
                continue
            members = train.loc[
                train["label"] == label, "member"
            ].tolist()
            pool_size = math.ceil(fraction * len(members))

            if arm == "proposed_pair_aware":
                ranking = ranked[ranked["label"] == label]
                assert ranking["pair_margin"].notna().all()
                pool = ranking.sort_values("pair_margin").head(
                    pool_size
                )["member"].tolist()
            elif arm == "random_pool_matched":
                pool = random.Random(1700 + seed + index).sample(
                    members, pool_size
                )
            else:
                pool = members.copy()

            random.Random(700 + index).shuffle(pool)
            assert amount <= len(pool) * max_copies

            for q in range(amount):
                member = pool[q % len(pool)]
                repetition = q // len(pool) + 1
                # Keep member explicitly: avoids the previous NaN bug.
                row = source.loc[member].to_dict()
                row.update({
                    "member": member,
                    "variant_of": member,
                    "variant_repetition": repetition,
                    "variant_seed": variant_seed(member, repetition),
                    "arm": arm,
                    "training_seed": seed,
                })
                extras.append(row)

        full = pd.concat(
            [originals, pd.DataFrame(extras)], ignore_index=True
        ) if extras else originals
        assert not full["member"].isna().any()
        assert set(full["member"]).issubset(set(train["member"]))
        assert (full["split"] == "train").all()
        assert len(full) == (
            1296 if arm == "continued_no_aug" else 1680
        )
        assert len(extras) == sum(amounts.values())
        for label in CLASSES:
            assert sum(r["label"] == label for r in extras) == \
                amounts[label]
        frames[arm] = full

        summary.append({
            "seed": seed, "arm": arm,
            "manifest_rows": len(full),
            "rows_per_epoch": 1680,
            "variants": len(extras),
            **{
                f"{c}_variants": amounts[c]
                for c in CLASSES
            },
            **{
                f"{c}_sources": len({
                    r["member"] for r in extras if r["label"] == c
                })
                for c in CLASSES
            },
        })

    # Verify proposed/control have identical source-reuse patterns.
    for label in CLASSES:
        patterns = []
        for arm in ["proposed_pair_aware", "random_pool_matched"]:
            extra = frames[arm]
            extra = extra[
                (extra["variant_seed"] > 0) & (extra["label"] == label)
            ]
            patterns.append(sorted(
                Counter(extra["member"]).values()
            ))
        assert patterns[0] == patterns[1], \
            f"{label}: source-reuse mismatch"

    for arm, frame in frames.items():
        save_csv(frame, out / f"{arm}.csv")
    save_csv(pd.DataFrame(summary), out / "arm_summary.csv")

    names = [
        "training_pair_margins.csv",
        "training_pair_margins_meta.json",
        "arm_summary.csv",
        *[f"{arm}.csv" for arm in frames],
    ]
    save_json({
        "complete": True,
        "plan_hash": plan_hash,
        "feedback_sha256": digest(feedback_path),
        "files": {name: digest(out / name) for name in names},
    }, done_path)
    all_summaries.extend(summary)
    print(f"Seed {seed}: margins and six manifests saved.")

print("\nM7 COMPLETE")
print(pd.DataFrame(all_summaries).to_string(index=False))
print("No test/field evaluation or refinement performed.")
