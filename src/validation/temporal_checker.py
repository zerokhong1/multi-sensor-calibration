"""Temporal alignment validation between sensor streams."""

import numpy as np
from typing import Dict, Any, Tuple


class TemporalChecker:
    """Validate temporal alignment between two sensor streams."""

    @staticmethod
    def compute_sync_error(timestamps_a: np.ndarray,
                            timestamps_b: np.ndarray,
                            max_offset_ms: float = 5.0) -> Dict[str, Any]:
        """
        For each timestamp in *a*, find the closest in *b* and report the
        time difference.

        Args:
            timestamps_a: (N,) array of timestamps [s].
            timestamps_b: (M,) array of timestamps [s].
            max_offset_ms: threshold for flagging as unsynchronised [ms].

        Returns dict with mean, max, std sync errors and a per-pair list.
        """
        errors_ms = []
        for ta in timestamps_a:
            idx = int(np.argmin(np.abs(timestamps_b - ta)))
            errors_ms.append(abs(timestamps_b[idx] - ta) * 1000.0)

        arr = np.array(errors_ms)
        return {
            "mean_ms"     : float(arr.mean()),
            "max_ms"      : float(arr.max()),
            "std_ms"      : float(arr.std()),
            "median_ms"   : float(np.median(arr)),
            "well_synced" : bool(arr.mean() < max_offset_ms),
            "per_pair_ms" : errors_ms,
        }

    @staticmethod
    def estimate_time_offset_xcorr(signal_a: np.ndarray,
                                    signal_b: np.ndarray,
                                    dt: float) -> Tuple[float, np.ndarray]:
        """
        Estimate time offset between two 1-D signals via cross-correlation.

        Args:
            signal_a, signal_b: 1-D signals (same sampling rate).
            dt                : sample period [s].

        Returns:
            (time_offset_s, correlation_curve)
        """
        def normalise(s):
            mu, sigma = s.mean(), s.std() + 1e-10
            return (s - mu) / sigma

        corr = np.correlate(normalise(signal_a), normalise(signal_b), mode="full")
        lag  = np.argmax(corr) - (len(signal_b) - 1)
        return float(lag * dt), corr

    @staticmethod
    def check_imu_camera_alignment(omega_cam: np.ndarray,
                                    omega_imu: np.ndarray,
                                    dt: float) -> Dict[str, Any]:
        """
        Check angular-velocity alignment between camera-derived and IMU angular
        velocities (useful for Camera-IMU calibration validation).

        Args:
            omega_cam: (N, 3) angular velocities from visual odometry.
            omega_imu: (N, 3) IMU gyro readings (at same timestamps).
            dt        : time step between samples [s].

        Returns dict with time_offset_ms, correlation_peak, rmse.
        """
        # Per-axis best offset
        offsets = []
        for axis in range(3):
            t_off, _ = TemporalChecker.estimate_time_offset_xcorr(
                omega_cam[:, axis], omega_imu[:, axis], dt
            )
            offsets.append(t_off)

        time_offset_ms = float(np.median(offsets) * 1000.0)

        # RMSE after approximate alignment
        rmse = float(np.sqrt(np.mean((omega_cam - omega_imu)**2)))

        return {
            "time_offset_ms"  : time_offset_ms,
            "per_axis_offset_ms": [float(o*1000) for o in offsets],
            "rmse_rad_s"      : rmse,
            "well_aligned"    : abs(time_offset_ms) < 5.0,
        }
