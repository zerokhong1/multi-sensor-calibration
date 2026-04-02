"""Camera-LiDAR extrinsic calibration (target-based, plane correspondence)."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from typing import List, Dict, Any, Tuple, Optional

from ..core.transforms import SE3
from ..core.optimizer import CalibrationOptimizer


class CameraLiDARCalibrator:
    """
    Estimate T_CL: the rigid transformation from LiDAR frame to Camera frame,
    i.e.  p_camera = T_CL · p_lidar.

    Method: target-based (flat calibration board).
      1. Detect board plane in both camera (via solvePnP) and LiDAR (SVD fit).
      2. Use plane-normal correspondences for an initial rotation estimate.
      3. Refine with full nonlinear optimisation (point + normal residuals).

    Usage::

        cal = CameraLiDARCalibrator()
        for (rvec, tvec, lidar_board_pts) in observations:
            cal.add_observation(rvec, tvec, lidar_board_pts, K, D)
        result = cal.calibrate()
    """

    def __init__(self, min_observations: int = 6):
        self.min_observations = min_observations

        self._camera_planes:  List[Tuple[np.ndarray, float]] = []
        self._lidar_planes:   List[Tuple[np.ndarray, float]] = []
        self._camera_centers: List[np.ndarray] = []
        self._lidar_centers:  List[np.ndarray] = []

    # ------------------------------------------------------------------ #
    # Data ingestion                                                       #
    # ------------------------------------------------------------------ #

    def add_observation(self,
                         camera_rvec: np.ndarray,
                         camera_tvec: np.ndarray,
                         lidar_points_on_board: np.ndarray,
                         K: Optional[np.ndarray] = None,
                         D: Optional[np.ndarray] = None):
        """
        Add one paired board observation.

        Args:
            camera_rvec          : (3,1) Rodrigues rotation vector from solvePnP.
            camera_tvec          : (3,1) translation vector from solvePnP.
            lidar_points_on_board: (N,3) LiDAR points on the board surface.
            K, D                 : Camera intrinsics (unused here, kept for API compatibility).
        """
        R_cam, _ = cv2.Rodrigues(camera_rvec)
        t_cam    = camera_tvec.flatten()

        # Board plane in camera frame: Z-axis of board = board normal
        normal_cam = R_cam[:, 2]
        d_cam      = -float(normal_cam @ t_cam)
        self._camera_planes.append((normal_cam, d_cam))
        self._camera_centers.append(t_cam.copy())

        # Fit plane to LiDAR points
        if len(lidar_points_on_board) < 3:
            raise ValueError("Need ≥ 3 LiDAR points to fit a plane.")
        normal_lid, d_lid = self._fit_plane(lidar_points_on_board)
        self._lidar_planes.append((normal_lid, d_lid))
        self._lidar_centers.append(lidar_points_on_board.mean(axis=0))

    def reset(self):
        self._camera_planes.clear()
        self._lidar_planes.clear()
        self._camera_centers.clear()
        self._lidar_centers.clear()

    # ------------------------------------------------------------------ #
    # Calibration                                                          #
    # ------------------------------------------------------------------ #

    def calibrate(self, method: str = "plane_based") -> Dict[str, Any]:
        """
        Estimate T_CL.

        Args:
            method: 'point_to_point' | 'plane_based'

        Returns dict with T_CL (SE3), R, t, rms_error.
        """
        n = len(self._camera_planes)
        if n < self.min_observations:
            raise ValueError(f"Need ≥ {self.min_observations} observations, have {n}.")

        if method == "point_to_point":
            return self._calibrate_point_to_point()
        elif method == "plane_based":
            return self._calibrate_plane_based()
        else:
            raise ValueError(f"Unknown method: {method}")

    # ------------------------------------------------------------------ #
    # Method 1: SVD point registration                                    #
    # ------------------------------------------------------------------ #

    def _calibrate_point_to_point(self) -> Dict[str, Any]:
        src = np.array(self._lidar_centers)   # (N,3) in lidar frame
        dst = np.array(self._camera_centers)  # (N,3) in camera frame

        src_c = src.mean(axis=0)
        dst_c = dst.mean(axis=0)

        H      = (src - src_c).T @ (dst - dst_c)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T

        t = dst_c - R @ src_c
        T_CL = SE3(R=R, t=t)

        residuals = np.linalg.norm(
            T_CL.transform_points(src) - dst, axis=1
        )
        return {
            "T_CL"     : T_CL,
            "R"        : R, "t": t,
            "rms_error": float(np.sqrt(np.mean(residuals**2))),
            "max_error": float(residuals.max()),
            "method"   : "point_to_point",
        }

    # ------------------------------------------------------------------ #
    # Method 2: Plane-normal correspondence + nonlinear refinement        #
    # ------------------------------------------------------------------ #

    def _calibrate_plane_based(self) -> Dict[str, Any]:
        normals_cam = np.array([p[0] for p in self._camera_planes])
        normals_lid = np.array([p[0] for p in self._lidar_planes])
        src         = np.array(self._lidar_centers)
        dst         = np.array(self._camera_centers)

        # --- Initial rotation from normal correspondences (SVD) ---
        H_n        = normals_lid.T @ normals_cam
        U, _, Vt   = np.linalg.svd(H_n)
        R_init     = Vt.T @ U.T
        if np.linalg.det(R_init) < 0:
            Vt[-1] *= -1
            R_init = Vt.T @ U.T

        t_init = (dst - (R_init @ src.T).T).mean(axis=0)

        # --- Nonlinear refinement ---
        rvec_init = Rotation.from_matrix(R_init).as_rotvec()
        x0        = np.concatenate([rvec_init, t_init])

        w_point  = 1.0
        w_normal = 0.5

        def residual_fn(x):
            R_ = Rotation.from_rotvec(x[:3]).as_matrix()
            t_ = x[3:]
            res = []
            for s, d in zip(src, dst):
                res.extend(w_point * (R_ @ s + t_ - d))
            for nl, nc in zip(normals_lid, normals_cam):
                res.extend(w_normal * (R_ @ nl - nc))
            return np.array(res)

        opt    = CalibrationOptimizer(method="lm", verbose=False)
        result = opt.optimize(residual_fn, x0)

        R_opt = Rotation.from_rotvec(result["params"][:3]).as_matrix()
        t_opt = result["params"][3:]
        T_CL  = SE3(R=R_opt, t=t_opt)

        # Final residuals (point only)
        res_pts = np.linalg.norm(T_CL.transform_points(src) - dst, axis=1)

        return {
            "T_CL"               : T_CL,
            "R"                  : R_opt,
            "t"                  : t_opt,
            "rms_error"          : float(np.sqrt(np.mean(res_pts**2))),
            "max_error"          : float(res_pts.max()),
            "method"             : "plane_based",
            "optimization_result": result,
        }

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _fit_plane(points: np.ndarray) -> Tuple[np.ndarray, float]:
        centroid = points.mean(axis=0)
        _, _, Vt = np.linalg.svd(points - centroid)
        normal   = Vt[-1]
        d        = -float(normal @ centroid)
        if normal[2] < 0:  # ensure normal roughly towards +z (sensor)
            normal, d = -normal, -d
        return normal, d

    # ------------------------------------------------------------------ #
    # Projection visualisation                                             #
    # ------------------------------------------------------------------ #

    def project_lidar_to_image(self,
                                lidar_points: np.ndarray,
                                T_CL: SE3,
                                K: np.ndarray,
                                D: np.ndarray,
                                image: np.ndarray) -> np.ndarray:
        """Overlay projected LiDAR points onto *image* (copy)."""
        pts_cam  = T_CL.transform_points(lidar_points)
        valid    = pts_cam[:, 2] > 0.1
        pts_cam  = pts_cam[valid]

        proj, _  = cv2.projectPoints(
            pts_cam, np.zeros(3), np.zeros(3), K, D
        )
        proj = proj.reshape(-1, 2).astype(int)

        h, w = image.shape[:2]
        vis  = image.copy()
        for px in proj:
            if 0 <= px[0] < w and 0 <= px[1] < h:
                cv2.circle(vis, tuple(px), 2, (0, 255, 0), -1)
        return vis
