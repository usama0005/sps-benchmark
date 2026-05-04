"""
experiments/reproduce_paper_results.py
─────────────────────────────────────────────────────────────────────────────
Reproduces the main results table from the SPS paper.
Runs all model-dataset combinations and saves SPS values to results/.

Usage
-----
# Quick test (1 epoch per task — fast but not paper-quality):
python experiments/reproduce_paper_results.py --quick

# Full paper results (50 epochs per task — ~14 hours on RTX 4090):
python experiments/reproduce_paper_results.py

Results saved to: results/sps_results.csv
"""

import subprocess, sys, os, re, csv, json
from datetime import datetime

CL_FRAMEWORK_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cl_framework")
RESULTS_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_CONFIGS = {
    "derpp":  {"extra": ["--alpha","0.5","--beta","0.5","--lr","0.1"], "buffer": 200},
    "der":    {"extra": ["--alpha","0.5","--lr","0.1"],                 "buffer": 200},
    "er":     {"extra": ["--lr","0.1"],                                 "buffer": 200},
    "er-ace": {"extra": ["--lr","0.1"],                                 "buffer": 200},
    "ewc-on": {"extra": ["--lr","0.1","--e_lambda","0.7","--gamma","1.0"], "buffer": None},
    "lwf":    {"extra": ["--lr","0.1","--alpha","0.5","--softmax_temp","2.0"], "buffer": None},
    "gdumb":  {"extra": ["--lr","0.1"],                                 "buffer": 200},
    "icarl":  {"extra": ["--lr","0.1"],                                 "buffer": 200},
}

DATASET_MODELS = {
    "seq-mnist":    ["derpp","der","er","er-ace","ewc-on","lwf","gdumb","icarl"],
    "seq-cifar100": ["derpp","der","er","er-ace","ewc-on","lwf","gdumb","icarl"],
    "seq-tinyimg":  ["derpp","der","er","er-ace","ewc-on","lwf","gdumb","icarl"],
    "seq-cub200":   ["derpp","der","er","er-ace","ewc-on","gdumb"],
    "seq-cars196":  ["derpp","der","er","ewc-on","gdumb"],
    "seq-chestx":   ["derpp","der","er","er-ace","ewc-on","gdumb"],
    "perm-mnist":   ["derpp","der","er","ewc-on"],
    "rot-mnist":    ["derpp","der","er","ewc-on"],
}


def extract_sps(text):
    results = {}
    for setting, tag in [("class-il","Class-IL"), ("task-il","Task-IL"),
                         ("domain-il","Domain-IL")]:
        m = re.search(
            rf'\[{tag}\]\s+SPS=([\d.]+)\s+KAM=([\d.]+)\s+IRM=([\d.]+)', text)
        if m:
            results[setting] = {
                'sps': float(m.group(1)),
                'kam': float(m.group(2)),
                'irm': float(m.group(3)),
            }
    # also grab ACC
    m = re.search(r'Accuracy for \d+ task.*?\[Class-IL\]:\s*([\d.]+)\s*%', text)
    if m:
        results['acc'] = float(m.group(1))
    m = re.search(r'Backward Transfer.*?Class-IL.*?([-\d.]+)', text)
    if m:
        results['bwt'] = float(m.group(1))
    return results


def run_one(model, dataset, n_epochs, num_workers=0):
    cfg = MODEL_CONFIGS.get(model, {"extra": ["--lr","0.1"], "buffer": None})
    cmd = [
        sys.executable,
        os.path.join(CL_FRAMEWORK_ROOT, "utils", "main.py"),
        "--model", model,
        "--dataset", dataset,
        "--n_epochs", str(n_epochs),
        "--num_workers", str(num_workers),
        "--enable_other_metrics", "1",
        "--nowand", "1",
    ] + cfg["extra"]

    if cfg["buffer"] is not None:
        cmd += ["--buffer_size", str(cfg["buffer"])]

    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=CL_FRAMEWORK_ROOT)
    return extract_sps(proc.stdout + proc.stderr), proc.returncode == 0


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="1 epoch per task (fast test, not paper quality)")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_MODELS.keys()),
                        help="Subset of datasets to run")
    args = parser.parse_args()

    n_epochs    = 1 if args.quick else 50
    num_workers = 0

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path  = os.path.join(RESULTS_DIR, f"sps_results_{timestamp}.csv")

    print("=" * 65)
    print(f"  SPS Paper Results Reproduction")
    print(f"  Mode: {'QUICK (1 epoch)' if args.quick else 'FULL (50 epochs)'}")
    print(f"  Results: {csv_path}")
    print("=" * 65)

    fieldnames = ["dataset","model","acc","bwt",
                  "sps_classil","kam_classil","irm_classil",
                  "sps_taskil","kam_taskil","irm_taskil",
                  "sps_domainil","success"]

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for dataset in args.datasets:
            if dataset not in DATASET_MODELS: continue
            for model in DATASET_MODELS[dataset]:
                print(f"\n>>> {model} on {dataset}  (epochs={n_epochs})")
                result, success = run_one(model, dataset, n_epochs, num_workers)

                row = {"dataset": dataset, "model": model, "success": success}
                row["acc"] = result.get("acc", "")
                row["bwt"] = result.get("bwt", "")

                for setting, key in [("class-il","classil"),
                                     ("task-il","taskil"),
                                     ("domain-il","domainil")]:
                    d = result.get(setting, {})
                    row[f"sps_{key}"] = d.get("sps", "")
                    row[f"kam_{key}"] = d.get("kam", "")
                    row[f"irm_{key}"] = d.get("irm", "")

                writer.writerow(row)
                f.flush()

                if success and "class-il" in result:
                    r = result["class-il"]
                    print(f"    ✓  SPS={r['sps']:.4f}  KAM={r['kam']:.4f}  IRM={r['irm']:.4f}")
                else:
                    print(f"    ✗  FAILED or no SPS output")

    print(f"\n{'='*65}")
    print(f"  All results saved to: {csv_path}")
    print(f"  To view: python experiments/print_results.py {csv_path}")


if __name__ == "__main__":
    main()
