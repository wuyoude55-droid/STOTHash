"""Shared components for the foundation-model/adaptor ablations.

The package deliberately leaves the original Chronos V3, CoRA, and AdaPTS
implementations untouched.  It supplies small bridges around their public
interfaces so every new backbone can use the same experiment runner.
"""

from .protocol import TrainOnlyStandardizer, standardized_mse_mae

__all__ = ["TrainOnlyStandardizer", "standardized_mse_mae"]
