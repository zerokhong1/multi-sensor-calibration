"""Camera intrinsic calibration (pinhole + Brown-Conrady distortion)."""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

from ..core.feature_detector import PatternDetector, DetectionResult


class CameraCalibrator:
    """
    Camera intrinsic calibration with quality analysis and coverage checking.

    Typical usage::

        cal = CameraCalibrator(pattern_size=(9, 6), square_size=0.025)
        cal.add_images_from_folder('/data/images')
        result = cal.calibrate()
        print(result['rms_error'])
    """

    def __init__(self,
                 pattern_type: str = "checkerboard",
                 pattern_size: Tuple[int, int] = (9, 6),
                 square_size: float = 0.025,
                 min_images: int = 15,
                 min_quality: float = 0.3):
        self.detector   = PatternDetector(pattern_type, pattern_size, square_size)
        self.min_images = min_images
        self.min_quality = min_quality

        self.detections: List[DetectionResult] = []
        self.image_size: Optional[Tuple[int, int]] = None  # (width, height)

    # ------------------------------------------------------------------ #
    # Image ingestion                                                      #
    # ------------------------------------------------------------------ #

    def add_image(self, image: np.ndarray,
                  image_path: str = None) -> bool:
        """
        Try to detect the pattern in *image* and add it to the dataset.

        Returns True if the image was accepted (pattern found + quality ok).
        """
        if self.image_size is None:
            self.image_size = (image.shape[1], image.shape[0])

        result = self.detector.detect(image, image_path=image_path)
        if result is None:
            return False
        if result.detection_quality < self.min_quality:
            return False

        self.detections.append(result)
        return True

    def add_images_from_folder(self, folder: str,
                                extensions: List[str] = None) -> int:
        """
        Add all images from *folder*.

        Returns the number of images that were accepted.
        """
        folder = Path(folder)
        exts   = extensions or ["png", "jpg", "jpeg", "bmp", "tiff"]
        count  = 0
        for ext in exts:
            for img_path in sorted(folder.glob(f"*.{ext}")):
                img = cv2.imread(str(img_path))
                if img is not None and self.add_image(img, str(img_path)):
                    count += 1
        return count

    def reset(self):
        """Clear accumulated detections."""
        self.detections.clear()
        self.image_size = None

    # ------------------------------------------------------------------ #
    # Calibration                                                          #
    # ------------------------------------------------------------------ #

    def calibrate(self,
                  fix_aspect_ratio: bool = False,
                  fix_principal_point: bool = False,
                  rational_model: bool = False,
                  fix_k3: bool = False) -> Dict[str, Any]:
        """
        Run OpenCV calibration.

        Returns dict with keys:
          K, D, rvecs, tvecs, rms_error, per_image_errors,
          image_size, num_images, detection_qualities
        """
        n = len(self.detections)
        if n < self.min_images:
            raise ValueError(
                f"Need ≥ {self.min_images} valid images, have {n}."
            )

        object_points = [d.object_points for d in self.detections]
        image_points  = [d.corners.reshape(-1, 1, 2).astype(np.float32)
                         for d in self.detections]

        flags = 0
        if fix_aspect_ratio:
            flags |= cv2.CALIB_FIX_ASPECT_RATIO
        if fix_principal_point:
            flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        if rational_model:
            flags |= cv2.CALIB_RATIONAL_MODEL
        if fix_k3:
            flags |= cv2.CALIB_FIX_K3

        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
            object_points, image_points, self.image_size,
            None, None, flags=flags
        )

        per_image_errors = self._per_image_errors(
            object_points, image_points, K, D, rvecs, tvecs
        )

        return {
            "K"                  : K,
            "D"                  : D.flatten(),
            "rvecs"              : rvecs,
            "tvecs"              : tvecs,
            "rms_error"          : float(rms),
            "per_image_errors"   : per_image_errors,
            "image_size"         : self.image_size,
            "num_images"         : n,
            "detection_qualities": [d.detection_quality for d in self.detections],
        }

    # ------------------------------------------------------------------ #
    # Analysis                                                             #
    # ------------------------------------------------------------------ #

    def analyze_coverage(self, grid_size: int = 5) -> Dict[str, Any]:
        """Analyse spatial coverage of detected patterns (grid heat-map)."""
        if not self.detections or self.image_size is None:
            return {"coverage_score": 0.0, "recommendation": "No images yet."}

        w, h  = self.image_size
        grid  = np.zeros((grid_size, grid_size), dtype=int)

        for det in self.detections:
            cx, cy = det.corners.mean(axis=0)
            gi = int(np.clip(cx / w * grid_size, 0, grid_size - 1))
            gj = int(np.clip(cy / h * grid_size, 0, grid_size - 1))
            grid[gj, gi] += 1

        score = np.count_nonzero(grid) / grid.size

        return {
            "coverage_score" : float(score),
            "coverage_grid"  : grid.tolist(),
            "recommendation" : self._coverage_recommendation(score, grid),
        }

    def filter_outliers(self, max_per_image_error: float = 1.0) -> int:
        """
        Remove detections whose per-image reprojection error exceeds the
        threshold.  Requires that calibrate() has been called first.

        Returns the number of removed images.
        """
        result = self.calibrate()
        keep   = [i for i, e in enumerate(result["per_image_errors"])
                  if e["mean"] <= max_per_image_error]
        removed = len(self.detections) - len(keep)
        self.detections = [self.detections[i] for i in keep]
        return removed

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _per_image_errors(object_points, image_points,
                           K, D, rvecs, tvecs) -> List[Dict[str, float]]:
        errors = []
        for i in range(len(object_points)):
            proj, _ = cv2.projectPoints(
                object_points[i], rvecs[i], tvecs[i], K, D
            )
            err = np.linalg.norm(
                image_points[i].reshape(-1, 2) - proj.reshape(-1, 2),
                axis=1
            )
            errors.append({
                "mean"   : float(err.mean()),
                "max"    : float(err.max()),
                "std"    : float(err.std()),
                "median" : float(np.median(err)),
            })
        return errors

    @staticmethod
    def _coverage_recommendation(score: float, grid: np.ndarray) -> str:
        if score < 0.5:
            empty = np.argwhere(grid == 0).tolist()
            return (f"Coverage thấp ({score:.0%}). Cần thêm ảnh ở vùng: "
                    f"{empty[:5]}{'...' if len(empty) > 5 else ''}.")
        elif score < 0.8:
            return f"Coverage trung bình ({score:.0%}). Nên thêm ảnh diverse hơn."
        else:
            return f"Coverage tốt ({score:.0%})."

    # ------------------------------------------------------------------ #
    # Undistortion utilities                                               #
    # ------------------------------------------------------------------ #

    @staticmethod
    def undistort_image(image: np.ndarray,
                         K: np.ndarray, D: np.ndarray) -> np.ndarray:
        """Return undistorted copy of *image*."""
        h, w = image.shape[:2]
        K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=1)
        return cv2.undistort(image, K, D, None, K_new)

    @staticmethod
    def undistort_points(pts: np.ndarray,
                          K: np.ndarray, D: np.ndarray) -> np.ndarray:
        """Undistort (N, 2) image points to normalised coordinates."""
        pts_u = cv2.undistortPoints(
            pts.reshape(-1, 1, 2).astype(np.float32), K, D
        )
        return pts_u.reshape(-1, 2)
