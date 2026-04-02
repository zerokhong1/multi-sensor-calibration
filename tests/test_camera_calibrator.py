"""Unit tests for camera intrinsic calibration (synthetic data)."""

import cv2
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.intrinsic.camera_calibrator import CameraCalibrator
from src.core.feature_detector import PatternDetector


# ------------------------------------------------------------------ #
# Synthetic image generator                                            #
# ------------------------------------------------------------------ #

def _make_synthetic_image(K_gt, D_gt, rvec, tvec, pattern_size, square_size,
                            image_size=(640, 480)):
    """Render a synthetic checkerboard image for testing."""
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size

    # Project corners
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K_gt, D_gt)
    pts = proj.reshape(-1, 2)

    # Check all points are within image
    w, h = image_size
    if (pts[:, 0].min() < 10 or pts[:, 0].max() > w - 10 or
            pts[:, 1].min() < 10 or pts[:, 1].max() > h - 10):
        return None, None

    return pts, objp


def _make_calib_dataset(K_gt, D_gt, pattern_size=(9, 6), square_size=0.025,
                          n_images=25, image_size=(640, 480)):
    """Generate n_images synthetic (corners, object_points) pairs."""
    np.random.seed(42)
    dataset = []
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size

    for _ in range(n_images):
        # Random board pose
        rvec = (np.random.randn(3) * 0.3).reshape(3, 1)
        tvec = np.array([[np.random.uniform(-0.1, 0.1)],
                          [np.random.uniform(-0.1, 0.1)],
                          [np.random.uniform(0.4, 0.7)]])
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K_gt, D_gt)
        pts = proj.reshape(-1, 2)
        w, h = image_size
        if (pts[:, 0].min() < 5 or pts[:, 0].max() > w - 5 or
                pts[:, 1].min() < 5 or pts[:, 1].max() > h - 5):
            continue
        dataset.append((pts, objp, rvec, tvec))
    return dataset


class TestCameraCalibrator:

    # Ground-truth intrinsics
    K_GT = np.array([[600, 0, 320],
                      [0, 600, 240],
                      [0,   0,   1]], dtype=float)
    D_GT = np.array([-0.1, 0.02, 0.001, -0.001, 0.0])
    IMG_SIZE = (640, 480)

    def _build_calibrator(self, n_images=20):
        """Inject synthetic detections directly into the calibrator."""
        from src.core.feature_detector import DetectionResult

        cal     = CameraCalibrator(min_images=15)
        cal.image_size = self.IMG_SIZE

        dataset = _make_calib_dataset(
            self.K_GT, self.D_GT, n_images=n_images
        )
        for (pts, objp, _, _) in dataset:
            det = DetectionResult(
                corners=pts,
                object_points=objp,
                pattern_type="checkerboard",
                detection_quality=0.9,
            )
            cal.detections.append(det)

        return cal, dataset

    def test_calibration_runs(self):
        cal, _ = self._build_calibrator(n_images=25)
        result = cal.calibrate()
        assert "K" in result
        assert "D" in result
        assert result["rms_error"] > 0

    def test_rms_below_threshold(self):
        cal, _ = self._build_calibrator(n_images=25)
        result = cal.calibrate()
        # Synthetic data: expect very low RMS
        assert result["rms_error"] < 1.0, \
            f"RMS too high: {result['rms_error']:.4f} px"

    def test_focal_length_close_to_gt(self):
        cal, _ = self._build_calibrator(n_images=25)
        result = cal.calibrate()
        K = result["K"]
        assert abs(K[0, 0] - self.K_GT[0, 0]) / self.K_GT[0, 0] < 0.05, \
            f"fx error too large: {K[0,0]:.1f} vs {self.K_GT[0,0]}"
        assert abs(K[1, 1] - self.K_GT[1, 1]) / self.K_GT[1, 1] < 0.05

    def test_principal_point_close_to_gt(self):
        cal, _ = self._build_calibrator(n_images=25)
        result = cal.calibrate()
        K = result["K"]
        w, h = self.IMG_SIZE
        assert abs(K[0, 2] - self.K_GT[0, 2]) / w < 0.05
        assert abs(K[1, 2] - self.K_GT[1, 2]) / h < 0.05

    def test_coverage_analysis(self):
        cal, _ = self._build_calibrator(n_images=20)
        cov = cal.analyze_coverage()
        assert "coverage_score" in cov
        assert 0 <= cov["coverage_score"] <= 1.0

    def test_too_few_images_raises(self):
        cal, _ = self._build_calibrator(n_images=5)
        cal.detections = cal.detections[:5]  # force fewer
        with pytest.raises(ValueError):
            cal.calibrate()

    def test_num_images_reported(self):
        n = 20
        cal, _ = self._build_calibrator(n_images=n)
        result = cal.calibrate()
        assert result["num_images"] == len(cal.detections)
