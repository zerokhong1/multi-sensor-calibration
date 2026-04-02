"""Cross-sensor consistency validation (transformation chain closure)."""

import numpy as np
from typing import Dict, Any


class CrossSensorChecker:
    """Check global consistency of a set of calibration transforms."""

    @staticmethod
    def check_chain_closure(transforms: Dict[str, np.ndarray]
                             ) -> Dict[str, Any]:
        """
        Verify that composed transform chains are internally consistent.

        Supported checks (keys are 4×4 numpy matrices):
          'T_cam_lidar' + 'T_lidar_imu' + 'T_cam_imu'
          'T_cam_left_right' + individual intrinsics

        Args:
            transforms: mapping of name → 4×4 homogeneous matrix.

        Returns dict of chain-name → {'rotation_error_deg', 'translation_error_m', 'consistent'}.
        """
        results: Dict[str, Any] = {}

        # --- Camera ← LiDAR ← IMU vs direct Camera ← IMU ---
        need1 = ("T_cam_lidar", "T_lidar_imu", "T_cam_imu")
        if all(k in transforms for k in need1):
            T_composed = transforms["T_cam_lidar"] @ transforms["T_lidar_imu"]
            T_direct   = transforms["T_cam_imu"]
            results["cam_lidar_imu"] = _pose_error(T_composed, T_direct)

        # --- Camera ← IMU vs (Camera ← LiDAR ← IMU) ---
        need2 = ("T_cam_lidar", "T_lidar_imu", "T_cam_imu")
        # (same as above – left as placeholder for extension)

        # --- Stereo: left ← right should be consistent with individual calibs ---
        need3 = ("T_cam_left_right_direct", "T_cam_left_right_from_intrinsic")
        if all(k in transforms for k in need3):
            results["stereo_consistency"] = _pose_error(
                transforms["T_cam_left_right_direct"],
                transforms["T_cam_left_right_from_intrinsic"],
            )

        return results

    @staticmethod
    def check_symmetry(T_AB: np.ndarray, T_BA: np.ndarray) -> Dict[str, Any]:
        """
        Check that T_AB · T_BA ≈ I.

        Useful to verify that calibrations measured in both directions are consistent.
        """
        product = T_AB @ T_BA
        return _pose_error(product, np.eye(4))

    @staticmethod
    def summarize(results: Dict[str, Any]) -> str:
        lines = ["=== Cross-Sensor Consistency ==="]
        for name, r in results.items():
            status = "✓ OK" if r.get("consistent", False) else "✗ FAIL"
            lines.append(
                f"  {name:35s} {status}  "
                f"rot={r.get('rotation_error_deg', -1):.3f}°  "
                f"trans={r.get('translation_error_m', -1)*1000:.1f}mm"
            )
        return "\n".join(lines)


# ------------------------------------------------------------------ #
# Helper                                                               #
# ------------------------------------------------------------------ #

def _pose_error(T1: np.ndarray, T2: np.ndarray,
                rot_tol_deg: float = 2.0,
                trans_tol_m: float = 0.02) -> Dict[str, Any]:
    diff = np.linalg.inv(T1) @ T2
    rot_err = float(np.degrees(
        np.arccos(np.clip((np.trace(diff[:3, :3]) - 1) / 2, -1, 1))
    ))
    trans_err = float(np.linalg.norm(diff[:3, 3]))
    return {
        "rotation_error_deg"  : rot_err,
        "translation_error_m" : trans_err,
        "consistent"          : rot_err < rot_tol_deg and trans_err < trans_tol_m,
    }
