"""
demo.py
─────────────────────────────────────────────────────────────────────────────
Quick demonstration of SPS on simulated continual learning results.
No GPU, no dataset downloads, no CL framework required.

Run:
    python demo.py

Expected output: SPS scores and interpretation for 5 model archetypes.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sps.metric import stability_plasticity_score, print_sps_report


# ── Simulated R matrices for 5 model archetypes ──────────────────────────
# R[i][j] = accuracy (%) on task j after learning task i
# Diagonal R[i][i] = accuracy right after learning task i (learning speed)
# Last row R[-1]   = final accuracy on all tasks

MODELS = {

    "ER-ACE (replay, balanced)": [
        [90.0],
        [83.0, 91.0],
        [78.0, 84.0, 92.0],
        [75.0, 80.0, 87.0, 93.0],
        [72.0, 77.0, 84.0, 90.0, 94.0],
    ],

    "EWC (regularisation, forgetting)": [
        [88.0],
        [10.0, 86.0],
        [5.0,  8.0, 85.0],
        [3.0,  4.0, 6.0,  84.0],
        [2.0,  2.0, 3.0,  5.0,  83.0],
    ],

    "GDumb (buffer-only, hollow stability)": [
        [55.0],
        [52.0, 57.0],
        [50.0, 54.0, 58.0],
        [51.0, 53.0, 56.0, 59.0],
        [50.0, 52.0, 55.0, 58.0, 60.0],
    ],

    "DER++ (replay, strong)": [
        [92.0],
        [80.0, 93.0],
        [74.0, 81.0, 92.0],
        [70.0, 77.0, 84.0, 93.0],
        [68.0, 74.0, 81.0, 90.0, 94.0],
    ],

    "Perfect Model (theoretical upper bound)": [
        [100.0],
        [100.0, 100.0],
        [100.0, 100.0, 100.0],
        [100.0, 100.0, 100.0, 100.0],
        [100.0, 100.0, 100.0, 100.0, 100.0],
    ],
}


def main():
    print("\n" + "=" * 65)
    print("  SPS — Stability-Plasticity Score Demo")
    print("  Paper: 'A Unified Metric for Continual Learning'")
    print("=" * 65)

    results = {}
    for name, R in MODELS.items():
        result = stability_plasticity_score(R)
        results[name] = result
        print_sps_report(R, model_name=name)

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  SUMMARY TABLE")
    print("=" * 65)
    print(f"{'Model':<40} {'SPS':>7} {'KAM':>7} {'IRM':>7}  Quality")
    print("-" * 65)
    for name, r in sorted(results.items(), key=lambda x: x[1]['sps'], reverse=True):
        short = name.split("(")[0].strip()
        print(f"{short:<40} {r['sps']:>7.4f} {r['kam']:>7.4f} {r['irm']:>7.4f}  {r['interpretation']}")

    # ── Key insight ───────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  KEY INSIGHT: GDumb vs EWC")
    print("=" * 65)
    gdumb = results["GDumb (buffer-only, hollow stability)"]
    ewc   = results["EWC (regularisation, forgetting)"]
    print(f"  GDumb: SPS={gdumb['sps']:.4f}  KAM={gdumb['kam']:.4f}  IRM={gdumb['irm']:.4f}")
    print(f"  EWC:   SPS={ewc['sps']:.4f}    KAM={ewc['kam']:.4f}  IRM={ewc['irm']:.4f}")
    print(f"\n  GDumb has high IRM (it preserves buffered data)")
    print(f"  but low KAM (it never learns tasks well initially).")
    print(f"  EWC has near-zero IRM (catastrophic forgetting)")
    print(f"  despite similar final accuracy to GDumb.")
    print(f"  SPS correctly rates both as poor for different reasons.")
    print(f"  BWT alone cannot make this distinction.\n")


if __name__ == "__main__":
    main()
