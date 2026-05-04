# SPS — Stability-Plasticity Score for Continual Learning

**A unified, bounded [0,1] evaluation metric that captures both learning speed and forgetting.**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Paper:** *"Stability-Plasticity Score: A Unified Metric for Continual Learning"*

---

## The Problem with Existing Metrics

Two models can have **identical BWT** yet behave completely differently:

| Model | BWT | Forgetting | ACC | **SPS** | Correct rank? |
|-------|-----|------------|-----|---------|---------------|
| GDumb | **+68.9** ✓ | **0.0** ✓ | 81.1% | 0.70 | ✗ BWT says: **best** |
| ER-ACE | -9.5 | 9.5 | 86.4% | **0.90** | ✓ SPS says: **best** |
| DER++ | -24.9 | 24.9 | 79.6% | 0.82 | ✓ SPS says: second |

GDumb trains only on its replay buffer — it never forgets buffered data (BWT=+68.9). But it **never learns tasks properly**. A practitioner using BWT alone would deploy GDumb. SPS prevents this error.

---

## How SPS Works

```
SPS = 2 × KAM × IRM / (KAM + IRM)    ∈ [0, 1]
```

**KAM** — Knowledge Amplification Module (plasticity side):
1. Mean final accuracy across all tasks
2. Mean diagonal accuracy R[i][i] — **how fast the model initially learns each task** ← novel, not in any existing metric

**IRM** — Interference Resilience Mechanism (stability side):
- Relative forgetting = forgetting / peak performance ← novel, distinct from BWT which uses absolute values

| SPS | Meaning |
|-----|---------|
| ≥ 0.80 | Excellent stability-plasticity balance |
| 0.60–0.80 | Good, minor weakness |
| 0.40–0.60 | Moderate, clear trade-off |
| < 0.40 | Poor, one extreme dominates |
| = 0 | Complete failure on one component |
| = 1 | Perfect |

---

## Quick Start

### 1. Clone the repository

```bash
git clone --recurse-submodules https://github.com/YOUR_USERNAME/sps-benchmark.git
cd sps-benchmark
```

### 2. One-command setup

```bash
bash setup.sh
```

This initialises the CL evaluation framework, installs dependencies, patches it for SPS, and runs a smoke test.

### 3. Demo — no GPU needed (runs in 2 seconds)

```bash
python3 demo.py
```

### 4. Real experiment (GPU required)

```bash
# Quick test — 1 epoch
python3 run.py --model derpp --dataset seq-mnist --n_epochs 1

# Paper quality — 50 epochs
python3 run.py --model derpp --dataset seq-cifar100 --n_epochs 50
```

**SPS prints automatically at the end of every run:**
```
════════════════════════════════════════════════════════════
  Stability-Plasticity Score (SPS)  [0,1]
════════════════════════════════════════════════════════════
  [Class-IL]  SPS=0.8166  KAM=0.8959  IRM=0.7503
              → excellent stability-plasticity balance
  [Task-IL]   SPS=0.9828  KAM=0.9884  IRM=0.9774
              → excellent stability-plasticity balance
════════════════════════════════════════════════════════════
```

---

## Supported Models and Datasets

### Models (hyperparameters auto-configured)
```bash
python3 run.py --model derpp    --dataset seq-mnist   # DER++
python3 run.py --model der      --dataset seq-mnist   # DER
python3 run.py --model er       --dataset seq-mnist   # ER
python3 run.py --model er-ace   --dataset seq-mnist   # ER-ACE
python3 run.py --model ewc-on   --dataset seq-mnist   # EWC
python3 run.py --model lwf      --dataset seq-mnist   # LwF
python3 run.py --model gdumb    --dataset seq-mnist   # GDumb
python3 run.py --model icarl    --dataset seq-mnist   # iCaRL
python3 run.py --model hal      --dataset seq-mnist   # HAL
python3 run.py --model si       --dataset seq-mnist   # SI
```

### Datasets
```bash
# Class-IL and Task-IL settings
seq-mnist       # MNIST — 5 tasks, MLP backbone
seq-cifar100    # CIFAR-100 — 10 tasks, ResNet18
seq-tinyimg     # Tiny ImageNet — 20 tasks, ResNet18
seq-cub200      # CUB-200 fine-grained birds — ResNet18
seq-cars196     # Stanford Cars — ResNet18
seq-chestx      # ChestX medical imaging — ResNet18

# Domain Incremental Learning
perm-mnist      # Permuted MNIST — 20 domains
rot-mnist       # Rotated MNIST — 20 domains
```

---

## Use SPS in Your Own Code

The `sps/` folder is **completely standalone** — only `numpy` required:

```python
from sps.metric import stability_plasticity_score

# R[i][j] = accuracy (%) on task j after learning task i
R = [
    [95.0],
    [80.0, 92.0],
    [70.0, 75.0, 91.0],
]

result = stability_plasticity_score(R)
print(result)
# {
#   'sps': 0.8297,
#   'kam': 0.8822,
#   'irm': 0.7826,
#   'mean_acc': 78.67,
#   'mean_diag': 92.67,
#   'rel_forg': 0.2174,
#   'interpretation': 'excellent'
# }
```

---

## Integrate SPS into an Existing CL Setup

**Step 1** — Copy the `sps/` folder into your CL project root.

**Step 2** — Run the patcher:
```bash
python3 patch_framework.py
```

Or add manually to your training loop after computing BWT and FWT:
```python
from sps.cl_hook import compute_and_log_sps
compute_and_log_sps(results, results_mask_classes, args, logger, t)
```

**Step 3** — Add `--enable_other_metrics 1` to your run command.

---

## Reproduce Paper Results

```bash
# Full results — all models and datasets (~14 hours on RTX 4090)
python3 experiments/reproduce_paper_results.py

# Quick check — 1 epoch per task
python3 experiments/reproduce_paper_results.py --quick

# Specific datasets only
python3 experiments/reproduce_paper_results.py --datasets seq-mnist seq-cifar100

# Print results table from saved CSV
python3 experiments/print_results.py
```

### Paper Results (Class-IL, 50 epochs)

| Dataset | Best Model | SPS | KAM | IRM |
|---------|-----------|-----|-----|-----|
| MNIST | ER-ACE | 0.9013 | 0.9017 | 0.9009 |
| CIFAR-100 | X-DER | 0.5143 | 0.4173 | 0.6701 |
| Tiny ImageNet | iCaRL | 0.3616 | 0.2842 | 0.4970 |
| CUB-200 | DER | 0.8199 | 0.8136 | 0.8263 |
| Cars-196 | DER++ | 0.6440 | 0.6927 | 0.6016 |
| ChestX | ER-ACE | 0.4765 | 0.4699 | 0.4833 |
| Perm-MNIST | DER | 0.6306 | 0.7588 | 0.5395 |
| Rot-MNIST | DER++ | 0.8844 | 0.9112 | 0.8591 |

---

## Repository Structure

```
sps-benchmark/
│
├── sps/                        ← SPS metric (standalone, numpy only)
│   ├── __init__.py
│   ├── metric.py               ← stability_plasticity_score(), KAM, IRM
│   └── cl_hook.py              ← auto-logs SPS in experiment runs
│
├── experiments/
│   ├── reproduce_paper_results.py
│   └── print_results.py
│
├── cl_framework/               ← CL evaluation framework (submodule)
│
├── results/                    ← auto-created, stores CSV outputs
│
├── run.py                      ← single entry point
├── demo.py                     ← no-GPU demo, runs in 2 seconds
├── patch_framework.py          ← auto-patches the framework for SPS
├── setup.sh                    ← one-command setup
├── requirements.txt
└── README.md
```
<!--
---

## Citation

```bibtex
#@article{sps2025,
  title   = {Stability-Plasticity Score: A Unified Metric for Continual Learning},
  author  = {YOUR_NAME et al.},
  journal = {YOUR_JOURNAL},
  year    = {2025},
}
```-->

---

## License

MIT License. See [LICENSE](LICENSE).
