"""LiDAR intrinsic / range-error characterisation."""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional


class LiDARCalibrator:
    """
    Simple LiDAR range-error characterisation.

    Method: place a flat calibration plane at known distances and compare
    measured range vs ground-truth.  Fit a linear range-correction model:
        range_corrected = a * range_measured + b

    Also detects per-beam (vertical-angle) systematic offsets for
    multi-layer (3-D) LiDARs.
    """

    def __init__(self):
        self._observations: List[Dict] = []

    # ------------------------------------------------------------------ #
    # Data ingestion                                                       #
    # ------------------------------------------------------------------ #

    def add_plane_observation(self,
                               points: np.ndarray,
                               ground_truth_distance: float,
                               beam_ids: Optional[np.ndarray] = None):
        """
        Add one observation of a flat target at a known distance.

        Args:
            points               : (N, 3) LiDAR points on the plane [m].
            ground_truth_distance: True perpendicular distance [m].
            beam_ids             : (N,) integer beam/layer indices (optional).
        """
        normal, d = self._fit_plane(points)
        measured_distance = abs(d)  # |n·0 + d| assuming sensor at origin

        self._observations.append({
            "points"            : points,
            "ground_truth"      : ground_truth_distance,
            "measured"          : measured_distance,
            "normal"            : normal,
            "beam_ids"          : beam_ids,
        })

    # ------------------------------------------------------------------ #
    # Calibration                                                          #
    # ------------------------------------------------------------------ #

    def calibrate(self) -> Dict[str, Any]:
        """
        Fit a linear range-correction model (a, b) and per-beam offsets.

        Returns dict with:
          'a', 'b'           – correction coefficients
          'beam_offsets'     – dict {beam_id: mean_offset}
          'rms_before'       – RMS range error before correction [m]
          'rms_after'        – RMS range error after correction [m]
          'observations'     – per-observation details
        """
        if len(self._observations) < 2:
            raise ValueError("Need ≥ 2 observations.")

        gt  = np.array([o["ground_truth"] for o in self._observations])
        meas = np.array([o["measured"]    for o in self._observations])

        # Linear fit: gt = a * meas + b
        A = np.column_stack([meas, np.ones_like(meas)])
        coeffs, res, _, _ = np.linalg.lstsq(A, gt, rcond=None)
        a, b = coeffs

        corrected = a * meas + b
        rms_before = float(np.sqrt(np.mean((meas - gt) ** 2)))
        rms_after  = float(np.sqrt(np.mean((corrected - gt) ** 2)))

        # Per-beam offset analysis
        beam_offsets = self._compute_beam_offsets(a, b)

        obs_details = []
        for i, obs in enumerate(self._observations):
            obs_details.append({
                "ground_truth" : gt[i],
                "measured"     : meas[i],
                "corrected"    : corrected[i],
                "error_before" : float(meas[i] - gt[i]),
                "error_after"  : float(corrected[i] - gt[i]),
            })

        return {
            "a"            : float(a),
            "b"            : float(b),
            "beam_offsets" : beam_offsets,
            "rms_before"   : rms_before,
            "rms_after"    : rms_after,
            "observations" : obs_details,
        }

    def correct_range(self, points: np.ndarray,
                       a: float, b: float) -> np.ndarray:
        """Apply (a, b) range correction to (N, 3) points."""
        ranges = np.linalg.norm(points, axis=1, keepdims=True)
        ranges_corrected = a * ranges + b
        scale = np.where(ranges > 1e-6, ranges_corrected / ranges, 1.0)
        return points * scale

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _fit_plane(points: np.ndarray) -> Tuple[np.ndarray, float]:
        """Fit a plane to (N, 3) points using SVD. Returns (normal, d)."""
        centroid = points.mean(axis=0)
        _, _, Vt = np.linalg.svd(points - centroid)
        normal = Vt[-1]
        d = -normal @ centroid
        if normal[2] < 0:
            normal, d = -normal, -d
        return normal, d

    def _compute_beam_offsets(self, a: float, b: float
                               ) -> Dict[int, float]:
        """Compute per-beam systematic range offset."""
        beam_errors: Dict[int, List[float]] = {}

        for obs in self._observations:
            if obs["beam_ids"] is None:
                continue
            pts = obs["points"]
            ids = obs["beam_ids"]
            gt  = obs["ground_truth"]
            for beam_id, pt in zip(ids, pts):
                r = float(np.linalg.norm(pt))
                r_corr = a * r + b
                err = r_corr - gt
                beam_errors.setdefault(int(beam_id), []).append(err)

        return {bid: float(np.mean(errs))
                for bid, errs in beam_errors.items()}
