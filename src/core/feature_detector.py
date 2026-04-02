"""Calibration pattern detection (checkerboard, AprilTag, circle grid)."""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class DetectionResult:
    corners: np.ndarray           # (N, 2) image points
    object_points: np.ndarray     # (N, 3) world points (pattern frame)
    pattern_type: str             # 'checkerboard' | 'apriltag' | 'circles'
    detection_quality: float      # 0–1 quality score
    image_path: Optional[str] = None
    tag_ids: Optional[List[int]] = field(default=None)  # for AprilTag only


class PatternDetector:
    """Detect calibration patterns in images."""

    def __init__(self, pattern_type: str,
                 pattern_size: Tuple[int, int],
                 square_size: float,
                 apriltag_family: str = "tag36h11"):
        """
        Args:
            pattern_type  : 'checkerboard' | 'apriltag' | 'circles' | 'asymmetric_circles'
            pattern_size  : (cols, rows) inner corners for checkerboard;
                            (cols, rows) tag count for AprilTag grid.
            square_size   : spacing in metres.
            apriltag_family: tag family string (only used for 'apriltag').
        """
        self.pattern_type   = pattern_type
        self.pattern_size   = pattern_size
        self.square_size    = square_size
        self.apriltag_family = apriltag_family
        self.object_points  = self._generate_object_points()

    # ------------------------------------------------------------------ #
    # Object-point generation                                              #
    # ------------------------------------------------------------------ #

    def _generate_object_points(self) -> np.ndarray:
        cols, rows = self.pattern_size

        if self.pattern_type in ("checkerboard", "circles"):
            objp = np.zeros((cols * rows, 3), np.float32)
            objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
            objp *= self.square_size
            return objp

        elif self.pattern_type == "asymmetric_circles":
            pts = []
            for r in range(rows):
                for c in range(cols):
                    x = (2 * c + r % 2) * self.square_size
                    y = r * self.square_size
                    pts.append([x, y, 0.0])
            return np.array(pts, dtype=np.float32)

        elif self.pattern_type == "apriltag":
            # Grid of tag centres
            objp = np.zeros((cols * rows, 3), np.float32)
            objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
            objp *= self.square_size
            return objp

        else:
            raise ValueError(f"Unknown pattern_type: {self.pattern_type}")

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def detect(self, image: np.ndarray,
               image_path: str = None) -> Optional[DetectionResult]:
        """Detect pattern in *image*. Returns None if not found."""
        gray = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                if image.ndim == 3 else image.copy())

        if self.pattern_type == "checkerboard":
            result = self._detect_checkerboard(gray)
        elif self.pattern_type == "apriltag":
            result = self._detect_apriltag(gray)
        elif self.pattern_type in ("circles", "asymmetric_circles"):
            result = self._detect_circles(gray)
        else:
            raise ValueError(f"Unknown pattern_type: {self.pattern_type}")

        if result is not None and image_path is not None:
            result.image_path = image_path
        return result

    # ------------------------------------------------------------------ #
    # Checkerboard                                                         #
    # ------------------------------------------------------------------ #

    def _detect_checkerboard(self, gray: np.ndarray) -> Optional[DetectionResult]:
        flags = (cv2.CALIB_CB_ADAPTIVE_THRESH |
                 cv2.CALIB_CB_NORMALIZE_IMAGE |
                 cv2.CALIB_CB_FAST_CHECK)

        ret, corners = cv2.findChessboardCorners(gray, self.pattern_size, flags)
        if not ret:
            return None

        # Sub-pixel refinement
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        quality = self._compute_detection_quality(corners.reshape(-1, 2), gray.shape)

        return DetectionResult(
            corners=corners.reshape(-1, 2),
            object_points=self.object_points.copy(),
            pattern_type="checkerboard",
            detection_quality=quality,
        )

    # ------------------------------------------------------------------ #
    # Circle grids                                                         #
    # ------------------------------------------------------------------ #

    def _detect_circles(self, gray: np.ndarray) -> Optional[DetectionResult]:
        flags = (cv2.CALIB_CB_ASYMMETRIC_GRID
                 if self.pattern_type == "asymmetric_circles"
                 else 0)
        ret, centers = cv2.findCirclesGrid(gray, self.pattern_size, flags=flags)
        if not ret:
            return None

        quality = self._compute_detection_quality(centers.reshape(-1, 2), gray.shape)
        return DetectionResult(
            corners=centers.reshape(-1, 2),
            object_points=self.object_points.copy(),
            pattern_type=self.pattern_type,
            detection_quality=quality,
        )

    # ------------------------------------------------------------------ #
    # AprilTag                                                             #
    # ------------------------------------------------------------------ #

    def _detect_apriltag(self, gray: np.ndarray) -> Optional[DetectionResult]:
        try:
            import apriltag
            detector = apriltag.Detector(
                apriltag.DetectorOptions(families=self.apriltag_family)
            )
            results = detector.detect(gray)
        except ImportError:
            # Fall back to OpenCV's AprilTag detector (OpenCV 4.7+)
            try:
                aruco_dict = cv2.aruco.getPredefinedDictionary(
                    cv2.aruco.DICT_APRILTAG_36h11
                )
                params = cv2.aruco.DetectorParameters()
                det    = cv2.aruco.ArucoDetector(aruco_dict, params)
                corners_list, ids, _ = det.detectMarkers(gray)
                if ids is None or len(ids) == 0:
                    return None
                # Flatten all detected corners to (N*4, 2)
                all_corners = np.vstack([c.reshape(-1, 2) for c in corners_list])
                tag_ids     = ids.flatten().tolist()
                quality     = self._compute_detection_quality(all_corners, gray.shape)
                return DetectionResult(
                    corners=all_corners,
                    object_points=self.object_points[:len(all_corners)].copy(),
                    pattern_type="apriltag",
                    detection_quality=quality,
                    tag_ids=tag_ids,
                )
            except Exception:
                return None

        if len(results) == 0:
            return None

        all_corners = np.vstack([r.corners for r in results])
        tag_ids     = [r.tag_id for r in results]
        quality     = self._compute_detection_quality(all_corners, gray.shape)

        return DetectionResult(
            corners=all_corners,
            object_points=self.object_points[:len(all_corners)].copy(),
            pattern_type="apriltag",
            detection_quality=quality,
            tag_ids=tag_ids,
        )

    # ------------------------------------------------------------------ #
    # Quality heuristic                                                    #
    # ------------------------------------------------------------------ #

    def _compute_detection_quality(self, corners: np.ndarray,
                                    image_shape: tuple) -> float:
        """Score in [0, 1] based on coverage and perspective spread."""
        h, w = image_shape[:2]
        min_xy = corners.min(axis=0)
        max_xy = corners.max(axis=0)
        bbox_area = (max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1])
        coverage  = bbox_area / (w * h)

        # Perspective diversity: std of edge lengths between consecutive corners
        diffs  = np.diff(corners, axis=0)
        dists  = np.linalg.norm(diffs, axis=1)
        spread = dists.std() / (dists.mean() + 1e-8)
        perspective_bonus = min(spread * 0.5, 0.3)

        return float(np.clip(coverage * 1.5 + perspective_bonus, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # Visualisation                                                        #
    # ------------------------------------------------------------------ #

    def draw(self, image: np.ndarray,
             result: DetectionResult) -> np.ndarray:
        """Draw detected corners on *image* (copy)."""
        vis = image.copy()
        if result.pattern_type == "checkerboard":
            pts = result.corners.reshape(-1, 1, 2).astype(np.float32)
            cv2.drawChessboardCorners(vis, self.pattern_size, pts, True)
        else:
            for pt in result.corners:
                cv2.circle(vis, tuple(pt.astype(int)), 4, (0, 255, 0), -1)
        return vis
