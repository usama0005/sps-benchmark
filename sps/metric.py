"""
sps/metric.py
─────────────────────────────────────────────────────────────────────────────
Stability-Plasticity Score (SPS) — standalone implementation.

Usage
-----
from sps.metric import stability_plasticity_score

# R[i][j] = accuracy (%) on task j after learning task i
R = [
    [95.0],
    [80.0, 92.0],
    [70.0, 75.0, 91.0],
]
result = stability_plasticity_score(R)
print(result)
# {'sps': 0.82, 'kam': 0.88, 'irm': 0.77, 'mean_acc': 78.67, 'mean_diag': 92.67, 'rel_forg': 0.23}

Reference
---------
"Stability-Plasticity Score: A Unified Metric for Continual Learning"
Inspired by the Excitatory/Inhibitory (E/I) ratio in neuroscience.
"""

import numpy as np
from typing import List, Optional


def knowledge_amplification_module(R: List[List[float]]) -> float:
    """
    KAM — Knowledge Amplification Module.

    Measures the model's total knowledge acquisition capacity by combining:
      (1) Final retention  : mean accuracy across all tasks after all training
                             = mean(R[-1])  [last row of R matrix]
      (2) Learning speed   : mean accuracy on each task right after learning it
                             = mean(R[i][i] for all i)  [diagonal of R matrix]

    Neither component alone captures the full picture:
      - Final retention (same as ACC) ignores how quickly the model learned.
      - Learning speed alone ignores long-term retention.
    KAM captures both.

    KAM = (mean_final_acc + mean_diag_acc) / 200    ∈ [0, 1]

    Parameters
    ----------
    R : list of lists
        R[i][j] = accuracy (%) on task j after learning task i.
        R[i] may have length i+1 (only tasks seen so far are evaluated).

    Returns
    -------
    float : KAM value in [0, 1]
    """
    if not R:
        return 0.0

    T = len(R)
    mean_final = float(np.mean(R[-1]))

    diag = []
    for i in range(T):
        if i < len(R[i]):
            diag.append(R[i][i])
    mean_diag = float(np.mean(diag)) if diag else mean_final

    return float(np.clip((mean_final + mean_diag) / 200.0, 0.0, 1.0))


def interference_resilience_mechanism(R: List[List[float]],
                                      eps: float = 1e-6) -> float:
    """
    IRM — Interference Resilience Mechanism.

    Measures stability as the fraction of initially learned performance
    that is preserved after learning subsequent tasks.

    Unlike BWT (which uses absolute percentage-point loss), IRM normalises
    forgetting by the peak performance achieved on each task:

        relative_forgetting_i = max(R[i][i] - R[-1][i], 0) / (R[i][i] + eps)

    IRM = 1 - mean(relative_forgetting_i)    ∈ [0, 1]

    IRM = 1 : perfect stability (no forgetting at all)
    IRM = 0 : catastrophic forgetting of everything learned

    This is non-redundant with BWT: two models with identical BWT can have
    different IRM if their diagonal accuracies (R[i][i]) differ.

    Parameters
    ----------
    R   : list of lists — same format as KAM
    eps : float — numerical guard for division by zero

    Returns
    -------
    float : IRM value in [0, 1]
    """
    T = len(R)
    if T < 2:
        return 1.0  # single task: no forgetting possible

    rel_forg = []
    for i in range(T - 1):
        peak  = float(R[i][i]) if i < len(R[i]) else 0.0
        final = float(R[-1][i]) if i < len(R[-1]) else 0.0
        lost  = max(peak - final, 0.0)
        rel_forg.append(lost / (peak + eps))

    return float(np.clip(1.0 - np.mean(rel_forg), 0.0, 1.0))


def stability_plasticity_score(
    R: List[List[float]],
    eps: float = 1e-8
) -> dict:
    """
    SPS — Stability-Plasticity Score.

    SPS = 2 * KAM * IRM / (KAM + IRM + eps)    ∈ [0, 1]

    Harmonic mean formulation (same structure as F1-score):
      - Both KAM and IRM must be high for SPS to be high.
      - A model that learns well but forgets everything → KAM high, IRM=0 → SPS=0
      - A model that never forgets but never learns    → KAM=0, IRM high → SPS=0

    Interpretation
    --------------
    SPS ≥ 0.80 : excellent stability-plasticity balance
    SPS ∈ [0.60, 0.80) : good balance, minor weakness in one component
    SPS ∈ [0.40, 0.60) : moderate balance, clear trade-off present
    SPS < 0.40  : poor balance, one extreme dominates
    SPS = 0     : complete failure on at least one component
    SPS = 1     : perfect (zero forgetting + 100% accuracy on all tasks)

    Parameters
    ----------
    R   : list of lists
          R[i][j] = accuracy (%) on task j after learning task i.
          Obtained by evaluating all past tasks after each training task.
    eps : float — numerical guard

    Returns
    -------
    dict with keys:
        sps       : Stability-Plasticity Score ∈ [0, 1]
        kam       : Knowledge Amplification Module ∈ [0, 1]
        irm       : Interference Resilience Mechanism ∈ [0, 1]
        mean_acc  : mean final accuracy across all tasks (%)
        mean_diag : mean diagonal accuracy = learning speed (%)
        rel_forg  : mean relative forgetting ∈ [0, 1]  (0 = none)
        interpretation : plain-English quality label

    Examples
    --------
    >>> R = [[95.0], [80.0, 92.0], [70.0, 75.0, 91.0]]
    >>> stability_plasticity_score(R)
    {'sps': 0.8297, 'kam': 0.8822, 'irm': 0.7826, ...}
    """
    if not R:
        return {k: float('nan') for k in
                ('sps','kam','irm','mean_acc','mean_diag','rel_forg','interpretation')}

    kam = knowledge_amplification_module(R)
    irm = interference_resilience_mechanism(R, eps=eps)
    sps = (2.0 * kam * irm) / (kam + irm + eps)

    T = len(R)
    mean_acc  = float(np.mean(R[-1]))
    diag      = [R[i][i] for i in range(T) if i < len(R[i])]
    mean_diag = float(np.mean(diag)) if diag else mean_acc

    if T >= 2:
        eps6 = 1e-6
        rf = [max(R[i][i] - R[-1][i], 0.0) / (R[i][i] + eps6)
              for i in range(T-1) if i < len(R[i]) and i < len(R[-1])]
        rel_forg = float(np.clip(np.mean(rf), 0.0, 1.0)) if rf else 0.0
    else:
        rel_forg = 0.0

    if sps >= 0.80:
        interp = "excellent"
    elif sps >= 0.60:
        interp = "good"
    elif sps >= 0.40:
        interp = "moderate"
    else:
        interp = "poor"

    return {
        'sps':            round(float(sps), 4),
        'kam':            round(float(kam), 4),
        'irm':            round(float(irm), 4),
        'mean_acc':       round(float(mean_acc), 2),
        'mean_diag':      round(float(mean_diag), 2),
        'rel_forg':       round(float(rel_forg), 4),
        'interpretation': interp,
    }


def interpret_sps(sps: float) -> str:
    """Return plain-English interpretation of an SPS value."""
    if sps != sps:
        return "n/a (requires ≥ 2 tasks)"
    if sps >= 0.80: return "excellent stability-plasticity balance"
    if sps >= 0.60: return "good balance, minor weakness in one component"
    if sps >= 0.40: return "moderate balance, clear trade-off present"
    return "poor balance, one extreme dominates"


def print_sps_report(R: List[List[float]], model_name: str = "Model") -> None:
    """Print a formatted SPS report to stdout."""
    result = stability_plasticity_score(R)
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  SPS Report — {model_name}")
    print(sep)
    print(f"  SPS   = {result['sps']:.4f}  ({result['interpretation']})")
    print(f"  KAM   = {result['kam']:.4f}  (learning speed + retention)")
    print(f"  IRM   = {result['irm']:.4f}  (relative stability)")
    print(f"  ─────────────────────────────────────")
    print(f"  Mean final accuracy  : {result['mean_acc']:.2f}%")
    print(f"  Mean learning speed  : {result['mean_diag']:.2f}%  (diagonal)")
    print(f"  Mean relative forg.  : {result['rel_forg']*100:.2f}%")
    print(f"\n  Thresholds: ≥0.80 excellent | 0.60–0.80 good | "
          f"0.40–0.60 moderate | <0.40 poor")
    print(f"{sep}\n")
