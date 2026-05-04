"""
run.py
─────────────────────────────────────────────────────────────────────────────
Single entry point for running continual learning experiments with SPS.
Wraps the CL framework's main.py — all CL framework arguments are supported.

Usage
-----
# Quick test (1 epoch):
python3 run.py --model derpp --dataset seq-mnist --n_epochs 1

# Full paper experiment:
python3 run.py --model derpp --dataset seq-cifar100 --n_epochs 50

# Any CL framework model/dataset works:
python3 run.py --model er-ace --dataset seq-tinyimg --n_epochs 50

# Disable SPS (run the CL framework without SPS):
python3 run.py --model derpp --dataset seq-mnist --no-sps

Supported quick-launch models (args auto-filled):
    derpp, der, er, er-ace, ewc-on, si, lwf, gdumb, icarl, hal, mer, fdr

For models not in the list, pass all args manually.
"""

import sys
import os
import argparse
import subprocess

# ── Auto-fill args per model ─────────────────────────────────────────────
MODEL_DEFAULTS = {
    "derpp":  ["--alpha", "0.5", "--beta", "0.5", "--lr", "0.1", "--buffer_size", "200"],
    "der":    ["--alpha", "0.5",                  "--lr", "0.1", "--buffer_size", "200"],
    "er":     [                                    "--lr", "0.1", "--buffer_size", "200"],
    "er-ace": [                                    "--lr", "0.1", "--buffer_size", "200"],
    "ewc-on": ["--e_lambda", "0.7", "--gamma", "1.0", "--lr", "0.1"],
    "si":     ["--c", "0.5", "--xi", "0.5",       "--lr", "0.1"],
    "lwf":    ["--alpha", "0.5", "--softmax_temp", "2.0", "--lr", "0.1"],
    "hal":    ["--hal_lambda", "0.1",              "--lr", "0.1", "--buffer_size", "200"],
    "gdumb":  [                                    "--lr", "0.1", "--buffer_size", "200"],
    "icarl":  [                                    "--lr", "0.1", "--buffer_size", "200"],
    "mer":    ["--beta", "0.5", "--gamma", "0.1", "--batch_num", "1",
               "--lr", "0.1", "--buffer_size", "200"],
    "fdr":    ["--alpha", "0.5",                  "--lr", "0.1", "--buffer_size", "200"],
}

# Datasets that need lower lr to avoid NaN
LR_OVERRIDES = {
    "seq-cub200":  "0.01",
    "seq-cars196": "0.01",
    "seq-chestx":  "0.001",
}


def build_cl_framework_cmd(args, extra_unknown):
    """Build the command to pass to the CL framework's main.py."""
    framework_main = os.path.join("cl_framework", "utils", "main.py")
    if not os.path.exists(framework_main):
        print("ERROR: cl_framework/utils/main.py not found.")
        print("Run: bash setup.sh")
        sys.exit(1)

    cmd = [sys.executable, framework_main,
           "--model",   args.model,
           "--dataset", args.dataset,
           "--n_epochs", str(args.n_epochs),
           "--num_workers", str(args.num_workers),
           "--enable_other_metrics", "1",
           "--nowand", "1",
           ]

    # Add model-specific defaults (only if not already in extra_unknown)
    if args.model in MODEL_DEFAULTS:
        for i in range(0, len(MODEL_DEFAULTS[args.model]), 2):
            flag = MODEL_DEFAULTS[args.model][i]
            val  = MODEL_DEFAULTS[args.model][i+1] if i+1 < len(MODEL_DEFAULTS[args.model]) else None
            if flag not in extra_unknown and flag not in cmd:
                cmd.append(flag)
                if val:
                    # Override lr for datasets known to cause NaN
                    if flag == "--lr" and args.dataset in LR_OVERRIDES:
                        cmd.append(LR_OVERRIDES[args.dataset])
                    else:
                        cmd.append(val)

    # Pass through any unknown args directly to CL framework
    cmd.extend(extra_unknown)

    return cmd


def print_header(args):
    print("\n" + "=" * 60)
    print(f"  SPS Benchmark Experiment")
    print(f"  Model:    {args.model}")
    print(f"  Dataset:  {args.dataset}")
    print(f"  Epochs:   {args.n_epochs} per task")
    print(f"  Workers:  {args.num_workers}")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run a CL experiment with SPS evaluation",
        add_help=False,   # pass --help through to CL framework
    )
    parser.add_argument("--model",       required=True)
    parser.add_argument("--dataset",     required=True)
    parser.add_argument("--n_epochs",    default=50,   type=int)
    parser.add_argument("--num_workers", default=0,    type=int)
    parser.add_argument("--no-sps",      action="store_true",
                        help="Disable SPS, run the CL framework without SPS")

    args, unknown = parser.parse_known_args()

    if args.no_sps:
        # Remove SPS injection from cmd
        cmd = build_cl_framework_cmd(args, unknown)
        cmd = [c for c in cmd if c not in ["--enable_other_metrics","1"]]
    else:
        print_header(args)
        cmd = build_cl_framework_cmd(args, unknown)

    print(f"Command: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
