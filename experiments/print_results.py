"""
experiments/print_results.py
─────────────────────────────────────────────────────────────────────────────
Print a formatted results table from the CSV produced by reproduce_paper_results.py

Usage:
    python experiments/print_results.py results/sps_results_TIMESTAMP.csv
"""

import csv, sys, os

MODEL_ORDER = ["derpp","der","er","er-ace","ewc-on","lwf","gdumb","icarl"]
LABELS = {
    "derpp":"DER++","der":"DER","er":"ER","er-ace":"ER-ACE",
    "ewc-on":"EWC","lwf":"LwF","gdumb":"GDumb","icarl":"iCaRL",
}


def fmt(v):
    if v == "" or v is None: return "  ---"
    try: return f"{float(v):>6.4f}"
    except: return str(v)[:6]


def main():
    if len(sys.argv) < 2:
        # Find most recent CSV
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "..", "results")
        csvs = sorted([f for f in os.listdir(results_dir) if f.endswith(".csv")])
        if not csvs:
            print("No results CSV found. Run reproduce_paper_results.py first.")
            sys.exit(1)
        path = os.path.join(results_dir, csvs[-1])
    else:
        path = sys.argv[1]

    print(f"Reading: {path}\n")

    rows = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], row["model"])
            rows[key] = row

    datasets = sorted(set(r[0] for r in rows))

    for ds in datasets:
        print(f"\n{'='*70}")
        print(f"  {ds.upper()}  —  Class-IL")
        print(f"{'='*70}")
        print(f"{'Model':<10} {'ACC%':>7} {'SPS':>8} {'KAM':>8} {'IRM':>8}  Quality")
        print("-"*55)

        ds_rows = [(m, rows.get((ds,m),{})) for m in MODEL_ORDER
                   if (ds,m) in rows]

        for model, row in sorted(ds_rows,
                                  key=lambda x: float(x[1].get("sps_classil",0) or 0),
                                  reverse=True):
            label = LABELS.get(model, model)
            sps = row.get("sps_classil","")
            try:
                v = float(sps)
                q = "excellent" if v>=0.80 else "good" if v>=0.60 else \
                    "moderate" if v>=0.40 else "poor"
            except:
                q = ""
            print(f"{label:<10} {fmt(row.get('acc')):>7} "
                  f"{fmt(sps):>8} {fmt(row.get('kam_classil','')):>8} "
                  f"{fmt(row.get('irm_classil','')):>8}  {q}")

    print(f"\n{'='*70}")
    print("  SUMMARY — Best SPS per dataset (Class-IL)")
    print(f"{'='*70}")
    print(f"{'Dataset':<18} {'Best SPS':>9} {'Best Model':<12}")
    print("-"*42)
    for ds in datasets:
        ds_rows = [(m, rows.get((ds,m),{})) for m in MODEL_ORDER
                   if (ds,m) in rows]
        if not ds_rows: continue
        best_m, best_r = max(ds_rows,
                             key=lambda x: float(x[1].get("sps_classil",0) or 0))
        sps = best_r.get("sps_classil","")
        print(f"{ds:<18} {fmt(sps):>9} {LABELS.get(best_m,best_m):<12}")


if __name__ == "__main__":
    main()
