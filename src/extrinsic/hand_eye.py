"""Hand-eye calibration: AX = XB solver."""

import cv2
import numpy as np
from typing import List, Dict, Any

from ..core.transforms import SE3


class HandEyeCalibrator:
    """
    Solve AX = XB (eye-in-hand) or the equivalent eye-to-hand problem.

    Eye-in-hand:
        A = relative gripper motion  (from forward kinematics)
        B = relative target motion   (from solvePnP + board in camera)
        X = T_gripper_camera         (what we want)

    Eye-to-hand:
        Pass eye_in_hand=False; the solver inverts the gripper poses internally.

    All five OpenCV solvers are available and can be run simultaneously
    for comparison.

    Usage::

        cal = HandEyeCalibrator()
        for T_base_gripper, T_camera_target in zip(robot_poses, cam_poses):
            cal.add_measurement(T_base_gripper, T_camera_target)
        result = cal.calibrate(method='park')
        # or
        results = cal.calibrate_all_methods()
    """

    METHODS = {
        "tsai"      : cv2.CALIB_HAND_EYE_TSAI,
        "park"      : cv2.CALIB_HAND_EYE_PARK,
        "horaud"    : cv2.CALIB_HAND_EYE_HORAUD,
        "andreff"   : cv2.CALIB_HAND_EYE_ANDREFF,
        "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }

    def __init__(self, min_measurements: int = 5):
        self.min_measurements  = min_measurements
        self._gripper_poses: List[SE3] = []
        self._target_poses:  List[SE3] = []

    # ------------------------------------------------------------------ #
    # Data ingestion                                                       #
    # ------------------------------------------------------------------ #

    def add_measurement(self,
                         T_base_gripper: np.ndarray,
                         T_camera_target: np.ndarray):
        """
        Add one measurement pair.

        Args:
            T_base_gripper  : (4,4) gripper pose in robot base frame.
            T_camera_target : (4,4) calibration target pose in camera frame
                              (from solvePnP / cv2.Rodrigues).
        """
        self._gripper_poses.append(SE3.from_matrix(np.asarray(T_base_gripper)))
        self._target_poses.append(SE3.from_matrix(np.asarray(T_camera_target)))

    def reset(self):
        self._gripper_poses.clear()
        self._target_poses.clear()

    # ------------------------------------------------------------------ #
    # Calibration – single method                                          #
    # ------------------------------------------------------------------ #

    def calibrate(self,
                  method: str = "park",
                  eye_in_hand: bool = True) -> Dict[str, Any]:
        """
        Solve AX = XB with one of the five OpenCV methods.

        Returns dict with X (SE3), R, t, consistency errors, method.
        """
        n = len(self._gripper_poses)
        if n < self.min_measurements:
            raise ValueError(f"Need ≥ {self.min_measurements} measurements, have {n}.")

        R_grip = [p.R             for p in self._gripper_poses]
        t_grip = [p.t.reshape(3,1) for p in self._gripper_poses]
        R_tgt  = [p.R             for p in self._target_poses]
        t_tgt  = [p.t.reshape(3,1) for p in self._target_poses]

        cv2_method = self.METHODS.get(method.lower(),
                                       cv2.CALIB_HAND_EYE_PARK)

        if eye_in_hand:
            R_X, t_X = cv2.calibrateHandEye(
                R_grip, t_grip, R_tgt, t_tgt, method=cv2_method
            )
        else:
            # Eye-to-hand: invert gripper poses (base is fixed, gripper moves)
            R_inv = [p.inverse().R              for p in self._gripper_poses]
            t_inv = [p.inverse().t.reshape(3,1) for p in self._gripper_poses]
            R_X, t_X = cv2.calibrateHandEye(
                R_inv, t_inv, R_tgt, t_tgt, method=cv2_method
            )

        X = SE3(R=R_X, t=t_X.flatten())
        consistency = self._consistency_errors(X, eye_in_hand)

        return {
            "X"                              : X,
            "R"                              : R_X,
            "t"                              : t_X.flatten(),
            "method"                         : method,
            "eye_in_hand"                    : eye_in_hand,
            "num_measurements"               : n,
            "rotation_consistency_error_deg" : float(np.mean(consistency["rotation"])),
            "translation_consistency_error_m": float(np.mean(consistency["translation"])),
            "consistency_errors"             : consistency,
        }

    # ------------------------------------------------------------------ #
    # Calibration – all methods                                            #
    # ------------------------------------------------------------------ #

    def calibrate_all_methods(self,
                               eye_in_hand: bool = True) -> Dict[str, Any]:
        """
        Run all five methods and pick the one with lowest rotation consistency.

        Returns dict keyed by method name + 'best_method' + 'best_result'.
        """
        results = {}
        for name in self.METHODS:
            try:
                results[name] = self.calibrate(name, eye_in_hand)
            except Exception as exc:
                results[name] = {"error": str(exc)}

        valid  = {k: v for k, v in results.items() if "error" not in v}
        if valid:
            best = min(valid,
                       key=lambda k: valid[k]["rotation_consistency_error_deg"])
            results["best_method"] = best
            results["best_result"] = valid[best]

        return results

    # ------------------------------------------------------------------ #
    # Coverage / suggestion                                                #
    # ------------------------------------------------------------------ #

    def suggest_next_pose(self) -> str:
        """Heuristic advice for the next robot pose."""
        n = len(self._gripper_poses)
        if n < 3:
            return "Thu thập thêm poses cơ bản: xoay gripper ±30° quanh mỗi trục."

        rotations = [p.R for p in self._gripper_poses]
        axes = []
        for i in range(len(rotations) - 1):
            dR    = rotations[i].T @ rotations[i+1]
            angle = float(np.arccos(
                np.clip((np.trace(dR) - 1) / 2, -1, 1)
            ))
            if angle > 0.01:
                v = np.array([
                    dR[2,1]-dR[1,2],
                    dR[0,2]-dR[2,0],
                    dR[1,0]-dR[0,1],
                ]) / (2 * np.sin(angle) + 1e-10)
                axes.append(v)

        if len(axes) < 2:
            return "Cần thêm rotation diversity. Thử xoay quanh trục khác."

        _, S, _ = np.linalg.svd(np.array(axes))
        if S[-1] / (S[0] + 1e-10) < 0.1:
            return "Rotations gần planar. Cần xoay quanh trục thứ 3."

        return f"Coverage tốt với {n} poses. Có thể calibrate."

    # ------------------------------------------------------------------ #
    # Consistency check AX ≈ XB                                           #
    # ------------------------------------------------------------------ #

    def _consistency_errors(self, X: SE3,
                              eye_in_hand: bool) -> Dict[str, list]:
        """
        Verify A·X = X·B where (following OpenCV's internal convention):
          A = T_grip[i]^{-1} · T_grip[j]   (relative motion in gripper-i frame)
          B = T_ct[i] · T_ct[j]^{-1}        (inverse target-pair order)

        This is the pairing consistent with the physical formula
          T_ct = X^{-1} · T_grip^{-1} · T_base_target
        used when building the calibration dataset.
        """
        rot_errs, trans_errs = [], []
        poses_g = (self._gripper_poses if eye_in_hand
                   else [p.inverse() for p in self._gripper_poses])

        for i in range(len(poses_g) - 1):
            for j in range(i + 1, len(poses_g)):
                A  = poses_g[i].inverse().compose(poses_g[j])
                B  = self._target_poses[i].compose(self._target_poses[j].inverse())
                AX = A.compose(X)
                XB = X.compose(B)
                rot_errs.append(np.degrees(AX.angular_distance(XB)))
                trans_errs.append(AX.translation_distance(XB))

        return {"rotation": rot_errs, "translation": trans_errs}
