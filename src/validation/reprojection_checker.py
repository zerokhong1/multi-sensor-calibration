"""Reprojection-error validation for camera and camera-LiDAR calibrations."""

import cv2
import numpy as np
from typing import Dict, Any, List, Optional

from ..core.transforms import SE3


class ReprojectionChecker:
    """Static helpers for reprojection-error analysis."""

    # ------------------------------------------------------------------ #
    # Camera intrinsic                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def check_camera_intrinsic(K: np.ndarray, D: np.ndarray,
                                object_points: List[np.ndarray],
                                image_points:  List[np.ndarray],
                                rvecs: List,   tvecs: List
                                ) -> Dict[str, Any]:
        """
        Compute per-corner and per-image reprojection errors.

        Returns dict with rms, mean, max, std, median, percentile_95,
        per_image (list of dicts), quality label.
        """
        all_errors: List[float] = []
        per_image:  List[Dict]  = []

        for i in range(len(object_points)):
            proj, _ = cv2.projectPoints(
                object_points[i], rvecs[i], tvecs[i], K, D
            )
            errs = np.linalg.norm(
                image_points[i].reshape(-1, 2) - proj.reshape(-1, 2),
                axis=1
            )
            all_errors.extend(errs.tolist())
            per_image.append({
                "mean"  : float(errs.mean()),
                "max"   : float(errs.max()),
                "std"   : float(errs.std()),
                "median": float(np.median(errs)),
            })

        arr = np.array(all_errors)

        if arr.mean() < 0.3:
            quality = "excellent"
        elif arr.mean() < 0.5:
            quality = "good"
        elif arr.mean() < 1.0:
            quality = "acceptable"
        else:
            quality = "poor"

        return {
            "rms"           : float(np.sqrt(np.mean(arr**2))),
            "mean"          : float(arr.mean()),
            "max"           : float(arr.max()),
            "std"           : float(arr.std()),
            "median"        : float(np.median(arr)),
            "percentile_95" : float(np.percentile(arr, 95)),
            "per_image"     : per_image,
            "quality"       : quality,
            "outlier_images": [i for i, pe in enumerate(per_image)
                               if pe["mean"] > 1.0],
        }

    # ------------------------------------------------------------------ #
    # Stereo (epipolar)                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def check_stereo(F: np.ndarray,
                     pts_left:  List[np.ndarray],
                     pts_right: List[np.ndarray]) -> Dict[str, Any]:
        """Compute mean epipolar error (Sampson distance) across all pairs."""
        errors: List[float] = []
        for pl_arr, pr_arr in zip(pts_left, pts_right):
            for pl, pr in zip(pl_arr.reshape(-1, 2), pr_arr.reshape(-1, 2)):
                l     = F @ np.array([pl[0], pl[1], 1.0])
                denom = np.sqrt(l[0]**2 + l[1]**2) + 1e-12
                errors.append(abs(l[0]*pr[0] + l[1]*pr[1] + l[2]) / denom)

        arr = np.array(errors)
        return {
            "mean"  : float(arr.mean()),
            "max"   : float(arr.max()),
            "rms"   : float(np.sqrt(np.mean(arr**2))),
            "quality": "good" if arr.mean() < 0.5 else "poor",
        }

    # ------------------------------------------------------------------ #
    # Camera-LiDAR                                                         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def check_camera_lidar(T_CL: SE3,
                            K: np.ndarray,
                            D: np.ndarray,
                            lidar_points_3d: np.ndarray,
                            image_points_2d: Optional[np.ndarray] = None,
                            image: Optional[np.ndarray] = None
                            ) -> Dict[str, Any]:
        """
        Validate camera-LiDAR calibration by projecting LiDAR points.

        If *image_points_2d* is provided, compute reprojection errors.
        If *image* is provided, return a visualisation.
        """
        pts_cam = T_CL.transform_points(lidar_points_3d)
        valid   = pts_cam[:, 2] > 0.1
        pts_cam = pts_cam[valid]

        proj, _ = cv2.projectPoints(
            pts_cam, np.zeros(3), np.zeros(3), K, D
        )
        proj = proj.reshape(-1, 2)

        result: Dict[str, Any] = {"projected_points": proj}

        if image_points_2d is not None:
            gt    = image_points_2d[valid]
            errs  = np.linalg.norm(proj - gt, axis=1)
            result.update({
                "rms"    : float(np.sqrt(np.mean(errs**2))),
                "mean"   : float(errs.mean()),
                "max"    : float(errs.max()),
                "quality": "good" if errs.mean() < 5.0 else "poor",
            })

        if image is not None:
            vis = image.copy()
            h, w = image.shape[:2]
            for px in proj.astype(int):
                if 0 <= px[0] < w and 0 <= px[1] < h:
                    cv2.circle(vis, tuple(px), 3, (0, 255, 0), -1)
            result["visualization"] = vis

        return result

    # ------------------------------------------------------------------ #
    # Hand-eye                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def check_hand_eye(X: SE3,
                        gripper_poses: List,
                        target_poses:  List) -> Dict[str, Any]:
        """AX = XB consistency check for a hand-eye result."""
        rot_errs, trans_errs = [], []
        for i in range(len(gripper_poses) - 1):
            A  = gripper_poses[i+1].compose(gripper_poses[i].inverse())
            B  = target_poses[i+1].compose(target_poses[i].inverse())
            AX = A.compose(X)
            XB = X.compose(B)
            rot_errs.append(np.degrees(AX.angular_distance(XB)))
            trans_errs.append(AX.translation_distance(XB) * 1000)  # mm

        return {
            "rotation_mean_deg"    : float(np.mean(rot_errs)),
            "rotation_max_deg"     : float(np.max(rot_errs)),
            "translation_mean_mm"  : float(np.mean(trans_errs)),
            "translation_max_mm"   : float(np.max(trans_errs)),
            "quality"              : ("good"
                                      if np.mean(rot_errs) < 1.0 and
                                         np.mean(trans_errs) < 5.0
                                      else "poor"),
        }
