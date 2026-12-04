"""Notebook cell 23 of notebooks/potato_error_guided_augmentation.ipynb.

Exported as-is for reading and review. The cells were written for Google Colab and
share runtime state, so run them in order inside the notebook rather than as
stand-alone scripts.
"""
# CELL M10 — Refinement arms for seed 2026
if "run_refinements" not in globals():
    raise RuntimeError(
        "Runtime restart hua hai. M1 aur M8 dobara run karein; "
        "completed seed-42 arms automatically skip ho jayenge."
    )

run_refinements(2026)
