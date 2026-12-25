"""Quantitative identifiability in neural representations, Derrag Mariya."""
from .grid import GridReport, grid, grid_from_rows
from .metrics import (JacobianReport, RankReport, change_accuracy,
                      correlation_condition, jacobian, spearman)
from .pairs import PairReport, alignment_energy, pairs, q_squared, sparse_loss
from .theory import (GeometricBounds, geometric_bounds, hoeffding_upper,
                     log_threshold, threshold)

__version__ = "0.1.0"
__all__ = [
    "grid", "grid_from_rows", "pairs", "q_squared", "sparse_loss",
    "alignment_energy", "change_accuracy", "correlation_condition",
    "jacobian", "spearman", "geometric_bounds", "hoeffding_upper",
    "log_threshold", "threshold", "GridReport", "PairReport",
    "JacobianReport", "RankReport", "GeometricBounds",
]
