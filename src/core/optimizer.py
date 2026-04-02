"""Nonlinear least-squares optimisation wrapper (scipy back-end)."""

import numpy as np
from scipy.optimize import least_squares
from typing import Callable, Dict, Any, Optional, Tuple


class CalibrationOptimizer:
    """Thin wrapper around scipy.optimize.least_squares."""

    def __init__(self, method: str = "lm", verbose: bool = True):
        """
        Args:
            method  : 'lm'  – Levenberg-Marquardt (unbounded, fast for small problems)
                      'trf' – Trust-Region Reflective (supports bounds)
                      'dogbox' – Dogleg box (supports bounds)
            verbose : Print scipy progress (verbose=2).
        """
        assert method in ("lm", "trf", "dogbox"), f"Unknown method: {method}"
        self.method  = method
        self.verbose = verbose

    # ------------------------------------------------------------------ #

    def optimize(self,
                 residual_fn: Callable[[np.ndarray], np.ndarray],
                 x0: np.ndarray,
                 bounds: Tuple = (-np.inf, np.inf),
                 jac: str = "2-point",
                 ftol: float = 1e-8,
                 xtol: float = 1e-8,
                 gtol: float = 1e-8,
                 max_nfev: Optional[int] = None,
                 **kwargs) -> Dict[str, Any]:
        """
        Run optimisation.

        Args:
            residual_fn : function(x) → residual vector (length M).
            x0          : Initial parameter vector (length N).
            bounds      : (lb, ub) arrays or scalars. Ignored for 'lm'.
            jac         : Jacobian estimation scheme.

        Returns:
            dict with keys:
              params, cost, residuals, jacobian, covariance, std_dev,
              success, message, n_iter
        """
        if self.method == "lm":
            # LM does not support bounds
            bounds = (-np.inf, np.inf)

        result = least_squares(
            residual_fn,
            x0,
            method=self.method,
            bounds=bounds,
            jac=jac,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
            max_nfev=max_nfev,
            verbose=2 if self.verbose else 0,
            **kwargs,
        )

        cov, std_dev = self._compute_covariance(result)

        return {
            "params"     : result.x,
            "cost"       : result.cost,
            "residuals"  : result.fun,
            "jacobian"   : result.jac,
            "covariance" : cov,
            "std_dev"    : std_dev,
            "success"    : result.success,
            "message"    : result.message,
            "n_iter"     : result.njev,
        }

    # ------------------------------------------------------------------ #
    # Covariance estimation                                                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_covariance(result) -> Tuple[np.ndarray, np.ndarray]:
        """Estimate parameter covariance from Jacobian (first-order)."""
        J   = result.jac
        res = result.fun

        try:
            JtJ = J.T @ J
            sigma2 = (res ** 2).sum() / max(len(res) - len(result.x), 1)
            cov    = np.linalg.inv(JtJ) * sigma2
            std_dev = np.sqrt(np.abs(np.diag(cov)))
        except np.linalg.LinAlgError:
            n   = len(result.x)
            cov = np.full((n, n), np.nan)
            std_dev = np.full(n, np.nan)

        return cov, std_dev

    # ------------------------------------------------------------------ #
    # Convenience: compute RMS from residual vector                       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def rms(residuals: np.ndarray) -> float:
        return float(np.sqrt(np.mean(residuals ** 2)))

    @staticmethod
    def rmse_per_block(residuals: np.ndarray,
                       block_size: int) -> np.ndarray:
        """Split residual vector into blocks and compute per-block RMSE."""
        n_blocks = len(residuals) // block_size
        blocks   = residuals[: n_blocks * block_size].reshape(n_blocks, block_size)
        return np.sqrt(np.mean(blocks ** 2, axis=1))
