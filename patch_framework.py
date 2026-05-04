"""
patch_framework.py
─────────────────────────────────────────────────────────────────────────────
Automatically patches the CL framework's utils/training.py to add SPS computation.
Run once after cloning: python3 patch_framework.py

Safe to run multiple times — checks if patch is already applied.
"""

import os
import shutil
from pathlib import Path

FRAMEWORK_DIR = Path("cl_framework")
TRAINING_PY = FRAMEWORK_DIR / "utils" / "training.py"
METRICS_PY  = FRAMEWORK_DIR / "utils" / "metrics.py"

SPS_IMPORT = "from sps.cl_hook import compute_and_log_sps"

SPS_CALL = """
            # ── SPS: Stability-Plasticity Score ──────────────────────────
            import sys
            sys.path.insert(0, str(Path(__file__).parent.parent.parent))
            from sps.cl_hook import compute_and_log_sps
            compute_and_log_sps(results, results_mask_classes, args, logger, t)
            # ─────────────────────────────────────────────────────────────
"""

# The line in training.py after which we insert the SPS call
ANCHOR = "log_extra_metrics(args, fwt, fwt_mask_class, 'Forward Transfer', t)"
ANCHOR_ALT = "logging.warning(\"Forward Transfer metric incompatible"


def patch_training():
    if not TRAINING_PY.exists():
        print(f"  ERROR: {TRAINING_PY} not found.")
        print("  Make sure you ran: git submodule update --init")
        return False

    content = TRAINING_PY.read_text()

    # Check if already patched
    if "compute_and_log_sps" in content:
        print(f"  {TRAINING_PY}: already patched — skipping.")
        return True

    # Backup original
    backup = TRAINING_PY.with_suffix(".py.bak")
    if not backup.exists():
        shutil.copy(TRAINING_PY, backup)
        print(f"  Backup: {backup}")

    # Find insertion point — after the FWT logging block
    if ANCHOR in content:
        insert_after = ANCHOR
    elif ANCHOR_ALT in content:
        insert_after = ANCHOR_ALT
    else:
        print(f"  WARNING: Could not find anchor in {TRAINING_PY}.")
        print("  Please add manually — see README for 3-line patch.")
        return False

    # Find the line and insert SPS call after it
    lines = content.split('\n')
    new_lines = []
    inserted = False
    for line in lines:
        new_lines.append(line)
        if not inserted and insert_after in line:
            # Find indentation of this line
            indent = len(line) - len(line.lstrip())
            sps_lines = [
                "",
                " " * indent + "# ── SPS: Stability-Plasticity Score ──────────────────────",
                " " * indent + "import sys, pathlib",
                " " * indent + "sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))",
                " " * indent + "from sps.cl_hook import compute_and_log_sps",
                " " * indent + "compute_and_log_sps(results, results_mask_classes, args, logger, t)",
                " " * indent + "# ────────────────────────────────────────────────────────",
                "",
            ]
            new_lines.extend(sps_lines)
            inserted = True

    if not inserted:
        print(f"  WARNING: Anchor found in content check but not in line scan.")
        return False

    TRAINING_PY.write_text('\n'.join(new_lines))
    print(f"  Patched: {TRAINING_PY}")
    return True


def check_cl_framework():
    if not FRAMEWORK_DIR.exists():
        print("\nERROR: cl_framework/ directory not found.")
        print("Run: git submodule update --init --recursive")
        return False
    if not TRAINING_PY.exists():
        print(f"\nERROR: {TRAINING_PY} not found.")
        return False
    print(f"  CL framework found: {FRAMEWORK_DIR}")
    return True


if __name__ == "__main__":
    print("\nPatching the CL framework for SPS integration...")
    if check_cl_framework():
        ok = patch_training()
        if ok:
            print("\nPatch complete. SPS will run automatically with --enable_other_metrics 1")
        else:
            print("\nPartial patch — see README for manual steps.")
    else:
        print("\nSetup incomplete.")
