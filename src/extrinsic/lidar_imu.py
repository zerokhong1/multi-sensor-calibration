"""LiDAR-IMU extrinsic calibration via motion-based hand-eye formulation."""

import cv2
import numpy as np
from typing import List, Dict, Any

from ..core.transforms import SE3


class LiDARIMUCalibrator:
    """
    Estimate T_LI: the rigid transformation from IMU frame to LiDAR frame.

    Formulation is identical to hand-eye (AX = XB):
      A = relative LiDAR motion  (from ICP / NDT scan-matching)
      B = relative IMU motion    (from pre-integrated IMU)
      X = T_LI

    Usage::

        cal = LiDARIMUCalibrator()
        for T_lid_rel, T_imu_rel in pairs:
            cal.add_motion_pair(T_lid_rel, T_imu_rel)
        result = cal.calibrate()
    """

    def __init__(self, min_motions: int = 5,
                 hand_eye_method: str = "park"):
        self.min_motions    = min_motions
        self.hand_eye_method = hand_eye_method.upper()

        self._lidar_motions: List[SE3] = []
        self._imu_motions:   List[SE3] = []

    # ------------------------------------------------------------------ #
    # Data ingestion                                                       #
    # ------------------------------------------------------------------ #

    def add_motion_pair(self,
                         T_lidar_relative: np.ndarray,
                         T_imu_relative:   np.ndarray):
        """
        Add one relative-motion pair.

        Args:
            T_lidar_relative: (4,4) relative LiDAR motion (ICP output).
            T_imu_relative  : (4,4) relative IMU motion   (pre-integration).
        """
        self._lidar_motions.append(SE3.from_matrix(T_lidar_relative))
        self._imu_motions.append(SE3.from_matrix(T_imu_relative))

    def reset(self):
        self._lidar_motions.clear()
        self._imu_motions.clear()

    # ------------------------------------------------------------------ #
    # Calibration                                                          #
    # ------------------------------------------------------------------ #

    def calibrate(self) -> Dict[str, Any]:
        """
        Solve AX = XB for T_LI.

        Returns dict with T_LI (SE3), R, t, consistency_error.
        """
        n = len(self._lidar_motions)
        if n < self.min_motions:
            raise ValueError(f"Need ≥ {self.min_motions} motions, have {n}.")

        R_A = [m.R                   for m in self._lidar_motions]
        t_A = [m.t.reshape(3, 1)     for m in self._lidar_motions]
        R_B = [m.R                   for m in self._imu_motions]
        t_B = [m.t.reshape(3, 1)     for m in self._imu_motions]

        method_map = {
            "TSAI"     : cv2.CALIB_HAND_EYE_TSAI,
            "PARK"     : cv2.CALIB_HAND_EYE_PARK,
            "HORAUD"   : cv2.CALIB_HAND_EYE_HORAUD,
            "ANDREFF"  : cv2.CALIB_HAND_EYE_ANDREFF,
            "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
        }
        cv2_method = method_map.get(self.hand_eye_method,
                                    cv2.CALIB_HAND_EYE_PARK)

        R_LI, t_LI = cv2.calibrateHandEye(
            R_A, t_A, R_B, t_B, method=cv2_method
        )
        T_LI = SE3(R=R_LI, t=t_LI.flatten())

        consistency = self._consistency_error(T_LI)

        return {
            "T_LI"                        : T_LI,
            "R"                           : R_LI,
            "t"                           : t_LI.flatten(),
            "num_motions"                 : n,
            "rotation_consistency_deg"    : consistency["rotation_deg"],
            "translation_consistency_m"   : consistency["translation_m"],
            "method"                      : self.hand_eye_method,
        }

    # ------------------------------------------------------------------ #
    # Consistency check (AX ≈ XB)                                         #
    # ------------------------------------------------------------------ #

    def _consistency_error(self, X: SE3) -> Dict[str, float]:
        rot_errs, trans_errs = [], []
        for A, B in zip(self._lidar_motions, self._imu_motions):
            AX = A.compose(X)
            XB = X.compose(B)
            rot_errs.append(np.degrees(AX.angular_distance(XB)))
            trans_errs.append(AX.translation_distance(XB))
        return {
            "rotation_deg"   : float(np.mean(rot_errs)),
            "translation_m"  : float(np.mean(trans_errs)),
        }
