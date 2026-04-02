"""Stereo camera extrinsic calibration."""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, List, Optional

from ..core.feature_detector import PatternDetector, DetectionResult


class StereoCalibrator:
    """
    Stereo camera calibration.

    Finds the relative pose T_LR (right camera expressed in left camera frame)
    plus stereo rectification maps.

    Typical usage::

        cal = StereoCalibrator(pattern_size=(9, 6), square_size=0.025)
        for left_img, right_img in pairs:
            cal.add_stereo_pair(left_img, right_img)
        result = cal.calibrate(K_left, D_left, K_right, D_right, (w, h))
    """

    def __init__(self,
                 pattern_type: str = "checkerboard",
                 pattern_size: Tuple[int, int] = (9, 6),
                 square_size: float = 0.025,
                 min_pairs: int = 10):
        self.detector  = PatternDetector(pattern_type, pattern_size, square_size)
        self.min_pairs = min_pairs

        self.left_detections:  List[DetectionResult] = []
        self.right_detections: List[DetectionResult] = []

    # ------------------------------------------------------------------ #
    # Data ingestion                                                       #
    # ------------------------------------------------------------------ #

    def add_stereo_pair(self, left_img: np.ndarray,
                         right_img: np.ndarray,
                         paths: Tuple[str, str] = (None, None)) -> bool:
        """
        Add a synchronised stereo pair.
        Both images must have the pattern visible.
        Returns True if both were accepted.
        """
        det_l = self.detector.detect(left_img,  image_path=paths[0])
        det_r = self.detector.detect(right_img, image_path=paths[1])

        if det_l is None or det_r is None:
            return False

        self.left_detections.append(det_l)
        self.right_detections.append(det_r)
        return True

    def reset(self):
        self.left_detections.clear()
        self.right_detections.clear()

    # ------------------------------------------------------------------ #
    # Calibration                                                          #
    # ------------------------------------------------------------------ #

    def calibrate(self,
                  K_left:  np.ndarray, D_left:  np.ndarray,
                  K_right: np.ndarray, D_right: np.ndarray,
                  image_size: Tuple[int, int],
                  fix_intrinsics: bool = True,
                  alpha: float = 0.0) -> Dict[str, Any]:
        """
        Run stereo calibration.

        Args:
            K_left, D_left   : Left camera intrinsics (from CameraCalibrator).
            K_right, D_right : Right camera intrinsics.
            image_size       : (width, height).
            fix_intrinsics   : Hold intrinsics fixed during joint optimisation.
            alpha            : Rectification free-scaling (0 = no black borders).

        Returns dict with R, T, E, F, rms_error, baseline, rectification maps.
        """
        n = len(self.left_detections)
        if n < self.min_pairs:
            raise ValueError(f"Need ≥ {self.min_pairs} pairs, have {n}.")

        obj_pts   = [d.object_points for d in self.left_detections]
        img_pts_l = [d.corners.reshape(-1, 1, 2).astype(np.float32)
                     for d in self.left_detections]
        img_pts_r = [d.corners.reshape(-1, 1, 2).astype(np.float32)
                     for d in self.right_detections]

        flags    = cv2.CALIB_FIX_INTRINSIC if fix_intrinsics else 0
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)

        rms, K_l, D_l, K_r, D_r, R, T, E, F = cv2.stereoCalibrate(
            obj_pts, img_pts_l, img_pts_r,
            K_left.copy(), D_left.copy(),
            K_right.copy(), D_right.copy(),
            image_size,
            criteria=criteria,
            flags=flags,
        )

        # Stereo rectification
        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            K_l, D_l, K_r, D_r,
            image_size, R, T,
            alpha=alpha,
        )

        # Rectification maps (for remap)
        map1_left,  map2_left  = cv2.initUndistortRectifyMap(
            K_l, D_l, R1, P1, image_size, cv2.CV_16SC2
        )
        map1_right, map2_right = cv2.initUndistortRectifyMap(
            K_r, D_r, R2, P2, image_size, cv2.CV_16SC2
        )

        baseline = float(np.linalg.norm(T))

        epipolar_err = self.compute_epipolar_error(K_l, D_l, K_r, D_r, F)

        return {
            "R": R, "T": T.flatten(), "E": E, "F": F,
            "rms_error"      : float(rms),
            "epipolar_error" : epipolar_err,
            "baseline"       : baseline,
            "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q,
            "roi_left"       : roi1,
            "roi_right"      : roi2,
            "map1_left"      : map1_left,
            "map2_left"      : map2_left,
            "map1_right"     : map1_right,
            "map2_right"     : map2_right,
            "K_left"         : K_l,
            "D_left"         : D_l.flatten(),
            "K_right"        : K_r,
            "D_right"        : D_r.flatten(),
            "image_size"     : image_size,
            "num_pairs"      : n,
        }

    # ------------------------------------------------------------------ #
    # Validation                                                           #
    # ------------------------------------------------------------------ #

    def compute_epipolar_error(self,
                                K_l, D_l, K_r, D_r,
                                F: np.ndarray) -> float:
        """Mean Sampson / algebraic epipolar distance after undistortion."""
        errors = []
        for det_l, det_r in zip(self.left_detections, self.right_detections):
            pts_l = cv2.undistortPoints(
                det_l.corners.reshape(-1, 1, 2).astype(np.float32), K_l, D_l
            ).reshape(-1, 2)
            pts_r = cv2.undistortPoints(
                det_r.corners.reshape(-1, 1, 2).astype(np.float32), K_r, D_r
            ).reshape(-1, 2)

            for pl, pr in zip(pts_l, pts_r):
                l  = F @ np.array([pl[0], pl[1], 1.0])
                denom = np.sqrt(l[0]**2 + l[1]**2) + 1e-10
                d  = abs(l[0]*pr[0] + l[1]*pr[1] + l[2]) / denom
                errors.append(d)

        return float(np.mean(errors)) if errors else 0.0

    def rectify_pair(self,
                      left_img: np.ndarray, right_img: np.ndarray,
                      result: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """Apply rectification maps to a new stereo pair."""
        rect_l = cv2.remap(left_img,
                            result["map1_left"], result["map2_left"],
                            cv2.INTER_LINEAR)
        rect_r = cv2.remap(right_img,
                            result["map1_right"], result["map2_right"],
                            cv2.INTER_LINEAR)
        return rect_l, rect_r
