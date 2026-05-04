"""
sps/cl_hook.py
─────────────────────────────────────────────────────────────────────────────
Drop-in integration hook for the CL evaluation framework.
https://github.com/aimagelab/cl_framework

HOW TO USE
----------
1. Copy sps/ folder into your the framework root directory.
2. In utils/training.py, after the existing metric computation block,
   add three lines (marked with # SPS below).

   if args.enable_other_metrics:
       bwt, bwt_mask_class = logger.add_bwt(results, results_mask_classes)
       ...
       # SPS ── add these three lines ────────────────────────────────────
       from sps.cl_hook import compute_and_log_sps
       compute_and_log_sps(results, results_mask_classes, args, logger, t)
       # ──────────────────────────────────────────────────────────────────

That's it. SPS will appear in your terminal output and be saved to logs.pyd.
"""

import sys
import numpy as np
from sps.metric import stability_plasticity_score, interpret_sps

try:
    import wandb
    _WANDB = True
except ImportError:
    _WANDB = False


def compute_and_log_sps(
    results,
    results_mask_classes,
    args,
    logger,
    t: int,
    prefix: str = "RESULT"
) -> dict:
    """
    Compute SPS from the CL framework's results matrix and log it.

    Parameters
    ----------
    results              : list of lists — results[i][j] = acc on task j after task i (Class-IL)
    results_mask_classes : list of lists — same for Task-IL
    args                 : CL framework args namespace
    logger               : CL framework Logger object
    t                    : current task index (for wandb logging)
    prefix               : wandb metric prefix

    Returns
    -------
    dict with keys: sps_classil, sps_taskil (each a full SPS result dict)
    """
    sps_c = stability_plasticity_score(results)
    sps_t = stability_plasticity_score(results_mask_classes)

    # ── print to stderr ──────────────────────────────────────────────────
    sep = "=" * 65
    print(f'\n{sep}', file=sys.stderr)
    print(f'  Stability-Plasticity Score (SPS)  [0,1]', file=sys.stderr)
    print(sep, file=sys.stderr)
    print(f'  [Class-IL]  SPS={sps_c["sps"]:.4f}  '
          f'KAM={sps_c["kam"]:.4f}  IRM={sps_c["irm"]:.4f}', file=sys.stderr)
    print(f'              → {interpret_sps(sps_c["sps"])}', file=sys.stderr)
    print(f'  [Task-IL]   SPS={sps_t["sps"]:.4f}  '
          f'KAM={sps_t["kam"]:.4f}  IRM={sps_t["irm"]:.4f}', file=sys.stderr)
    print(f'              → {interpret_sps(sps_t["sps"])}', file=sys.stderr)
    print(f'  Thresholds: ≥0.80 excellent | 0.60–0.80 good | '
          f'0.40–0.60 moderate | <0.40 poor', file=sys.stderr)
    print(f'{sep}\n', file=sys.stderr)

    # ── store in logger ──────────────────────────────────────────────────
    if hasattr(logger, '__dict__'):
        logger.__dict__['sps']             = sps_c['sps']
        logger.__dict__['kam']             = sps_c['kam']
        logger.__dict__['irm']             = sps_c['irm']
        logger.__dict__['sps_mask_classes'] = sps_t['sps']
        logger.__dict__['kam_mask_classes'] = sps_t['kam']
        logger.__dict__['irm_mask_classes'] = sps_t['irm']

    # ── log to wandb ─────────────────────────────────────────────────────
    if _WANDB and not args.nowand:
        wandb.log({
            f'{prefix}_class_SPS': sps_c['sps'],
            f'{prefix}_class_KAM': sps_c['kam'],
            f'{prefix}_class_IRM': sps_c['irm'],
            f'{prefix}_task_SPS':  sps_t['sps'],
            f'{prefix}_task_KAM':  sps_t['kam'],
            f'{prefix}_task_IRM':  sps_t['irm'],
            'Task': t,
        })

    return {'sps_classil': sps_c, 'sps_taskil': sps_t}
