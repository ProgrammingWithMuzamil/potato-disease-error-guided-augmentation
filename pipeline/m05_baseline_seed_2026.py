"""Notebook cell 18 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M5 — Independent baseline for seed 2026
if "run_baseline" not in globals():
    raise RuntimeError(
        "Runtime restart hua hai. M1 aur M3 dobara run karein; "
        "completed seed 42 automatically skip ho jayega."
    )

run_baseline(2026)
