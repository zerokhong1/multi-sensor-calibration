"""Camera-IMU extrinsic calibration (spatial + temporal alignment)."""

import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

from ..core.transforms import SE3
from ..core.optimizer import CalibrationOptimizer


class CameraIMUCalibrator:
    """
    Camera-IMU calibration: find T_CI (IMU → Camera) and time offset t_d.

    Two back-ends are provided:
      1. 'kalibr'  – shell out to Kalibr (requires ROS1 or Kalibr Docker).
      2. 'custom'  – angular-velocity alignment (no Kalibr dependency).

    Usage (custom)::

        cal = CameraIMUCalibrator(method='custom')
        result = cal.calibrate_custom(
            camera_poses, cam_stamps,
            imu_accel, imu_gyro, imu_stamps
        )
    """

    def __init__(self, method: str = "custom"):
        assert method in ("kalibr", "custom"), f"Unknown method: {method}"
        self.method = method

    # ------------------------------------------------------------------ #
    # Kalibr wrapper                                                       #
    # ------------------------------------------------------------------ #

    def calibrate_with_kalibr(self,
                               bag_path: str,
                               cam_yaml: str,
                               imu_yaml: str,
                               target_yaml: str,
                               output_dir: str) -> Dict[str, Any]:
        """
        Run ``kalibr_calibrate_imu_camera`` and parse the output YAML.

        Prerequisites:
          - Kalibr installed (ROS1) or via Docker.
          - ROS bag with camera and IMU topics.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        cmd = [
            "rosrun", "kalibr", "kalibr_calibrate_imu_camera",
            "--bag",    str(bag_path),
            "--cam",    str(cam_yaml),
            "--imu",    str(imu_yaml),
            "--target", str(target_yaml),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(out))
        if proc.returncode != 0:
            raise RuntimeError(
                f"Kalibr failed (exit {proc.returncode}):\n{proc.stderr}"
            )

        # Kalibr writes results-imucam-<timestamp>.yaml
        results_files = sorted(out.glob("results-imucam*.yaml"))
        if not results_files:
            raise FileNotFoundError("Kalibr output YAML not found.")
        return self._parse_kalibr_results(str(results_files[-1]))

    @staticmethod
    def _parse_kalibr_results(yaml_path: str) -> Dict[str, Any]:
        import yaml
        with open(yaml_path) as f:
            data = yaml.safe_load(f)

        cam0 = data.get("cam0", {})
        T_ci = np.array(cam0.get("T_cam_imu", np.eye(4)))
        td   = cam0.get("timeshift_cam_imu", 0.0)

        return {
            "T_CI"       : SE3.from_matrix(T_ci),
            "time_offset": float(td),
            "raw"        : data,
            "method"     : "kalibr",
        }

    # ------------------------------------------------------------------ #
    # Custom solver                                                        #
    # ------------------------------------------------------------------ #

    def calibrate_custom(self,
                          camera_poses:      np.ndarray,
                          camera_timestamps: np.ndarray,
                          imu_accel:         np.ndarray,
                          imu_gyro:          np.ndarray,
                          imu_timestamps:    np.ndarray) -> Dict[str, Any]:
        """
        Angular-velocity alignment method.

        Steps:
          1. Compute camera angular velocity from consecutive poses.
          2. Find IMU-to-camera time offset via cross-correlation.
          3. Estimate R_CI via SVD on matched angular-velocity pairs.
          4. Nonlinear refinement of R_CI (and t_d).

        Args:
            camera_poses     : (N, 4, 4) absolute camera poses.
            camera_timestamps: (N,) timestamps in seconds.
            imu_accel        : (M, 3) accelerometer readings [m/s²].
            imu_gyro         : (M, 3) gyroscope readings   [rad/s].
            imu_timestamps   : (M,) timestamps in seconds.

        Returns dict with T_CI (SE3), time_offset, method.
        """
        # --- Step 1: camera angular velocity ---
        omega_cam, t_cam_mid = self._camera_angular_velocity(
            camera_poses, camera_timestamps
        )

        # --- Step 2: interpolate IMU gyro to camera midpoints ---
        gyro_at_cam = interp1d(
            imu_timestamps, imu_gyro, axis=0,
            bounds_error=False, fill_value="extrapolate"
        )(t_cam_mid)

        # --- Step 3: time offset via cross-correlation ---
        dt_imu     = float(np.median(np.diff(imu_timestamps)))
        time_offset = self._find_time_offset(omega_cam, gyro_at_cam, dt_imu)
        print(f"[CameraIMU] Estimated time offset: {time_offset*1000:.2f} ms")

        # Re-interpolate with time offset applied
        gyro_shifted = interp1d(
            imu_timestamps - time_offset, imu_gyro, axis=0,
            bounds_error=False, fill_value="extrapolate"
        )(t_cam_mid)

        # --- Step 4: SVD rotation estimate ---
        H       = gyro_shifted.T @ omega_cam
        U, _, Vt = np.linalg.svd(H)
        R_CI    = Vt.T @ U.T
        if np.linalg.det(R_CI) < 0:
            Vt[-1] *= -1
            R_CI = Vt.T @ U.T

        # --- Step 5: nonlinear refinement ---
        R_CI = self._refine_rotation(R_CI, gyro_shifted, omega_cam)

        return {
            "T_CI"        : SE3(R=R_CI),   # translation unknown without more data
            "R_CI"        : R_CI,
            "time_offset" : time_offset,
            "method"      : "angular_velocity_alignment",
        }

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _camera_angular_velocity(poses: np.ndarray,
                                   timestamps: np.ndarray
                                   ):
        """Compute angular velocity from consecutive pose matrices."""
        omegas = []
        t_mid  = []
        for i in range(len(poses) - 1):
            dt = float(timestamps[i+1] - timestamps[i])
            if dt < 1e-9:
                continue
            dR   = poses[i, :3, :3].T @ poses[i+1, :3, :3]
            rvec = Rotation.from_matrix(dR).as_rotvec()
            omegas.append(rvec / dt)
            t_mid.append(0.5 * (timestamps[i] + timestamps[i+1]))
        return np.array(omegas), np.array(t_mid)

    @staticmethod
    def _find_time_offset(sig_cam: np.ndarray,
                           sig_imu: np.ndarray,
                           dt: float) -> float:
        """Cross-correlate norms of angular-velocity signals."""
        s1 = np.linalg.norm(sig_cam, axis=1)
        s2 = np.linalg.norm(sig_imu, axis=1)

        def normalise(s):
            mu, sigma = s.mean(), s.std() + 1e-10
            return (s - mu) / sigma

        corr = np.correlate(normalise(s1), normalise(s2), mode="full")
        lag  = np.argmax(corr) - (len(s2) - 1)
        return float(lag * dt)

    @staticmethod
    def _refine_rotation(R_init: np.ndarray,
                          gyro: np.ndarray,
                          omega_cam: np.ndarray) -> np.ndarray:
        """Refine R_CI by minimising ||R·ω_imu - ω_cam||²."""
        rvec0 = Rotation.from_matrix(R_init).as_rotvec()

        def residuals(rv):
            R_ = Rotation.from_rotvec(rv).as_matrix()
            diff = (R_ @ gyro.T).T - omega_cam
            return diff.flatten()

        opt = CalibrationOptimizer(method="lm", verbose=False)
        res = opt.optimize(residuals, rvec0)
        return Rotation.from_rotvec(res["params"]).as_matrix()
