"""
SPS — Stability-Plasticity Score
A unified evaluation metric for continual learning.
"""

from sps.metric import (
    stability_plasticity_score,
    knowledge_amplification_module,
    interference_resilience_mechanism,
    interpret_sps,
    print_sps_report,
)

__version__ = "1.0.0"
__all__ = [
    "stability_plasticity_score",
    "knowledge_amplification_module",
    "interference_resilience_mechanism",
    "interpret_sps",
    "print_sps_report",
]
