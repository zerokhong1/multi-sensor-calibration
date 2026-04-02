"""Integration tests: end-to-end pipeline with synthetic data."""

import tempfile
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.core.transforms import SE3
from src.io.yaml_handler import CalibrationYAML
from src.io.export import CalibrationExporter
from src.validation.cross_sensor_checker import CrossSensorChecker


# ------------------------------------------------------------------ #
# Helper: fake intrinsic result                                        #
# ------------------------------------------------------------------ #

def _fake_cam_result(image_size=(640, 480)):
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], dtype=float)
    D = np.array([-0.1, 0.02, 0.001, -0.001, 0.0])
    return {
        "K"          : K,
        "D"          : D,
        "image_size" : image_size,
        "rms_error"  : 0.28,
        "num_images" : 20,
        "rvecs"      : [],
        "tvecs"      : [],
        "per_image_errors": [],
        "detection_qualities": [],
    }


class TestYAMLRoundtrip:

    def test_save_load_camera(self, tmp_path):
        result = _fake_cam_result()
        out    = str(tmp_path / "calib.yaml")
        CalibrationYAML.save({"camera_intrinsic": result}, out)

        loaded = CalibrationYAML.load(out)
        cam    = loaded["camera_intrinsic"]
        assert np.allclose(np.array(cam["K"]), result["K"])
        assert np.allclose(np.array(cam["D"]), result["D"])


class TestExportFormats:

    def test_orbslam3_creates_file(self, tmp_path):
        result = _fake_cam_result()
        out    = str(tmp_path / "orb.yaml")
        CalibrationExporter.to_orbslam3(result, out)
        assert Path(out).exists()
        content = Path(out).read_text()
        assert "Camera.fx" in content
        assert "Camera.fy" in content

    def test_ros2_camera_info(self, tmp_path):
        result = _fake_cam_result()
        out    = str(tmp_path / "cam_info.yaml")
        CalibrationExporter.to_ros2_camera_info(result, out)
        assert Path(out).exists()
        import yaml
        data = yaml.safe_load(Path(out).read_text())
        assert data["image_width"] == 640
        assert data["image_height"] == 480

    def test_kalibr_camchain(self, tmp_path):
        result = _fake_cam_result()
        out    = str(tmp_path / "camchain.yaml")
        CalibrationExporter.to_kalibr_camchain(result, out)
        import yaml
        data = yaml.safe_load(Path(out).read_text())
        assert "cam0" in data
        assert "intrinsics" in data["cam0"]

    def test_full_report(self, tmp_path):
        cam_result = _fake_cam_result()
        out = str(tmp_path / "report.yaml")
        CalibrationExporter.to_full_calibration_report(
            {"camera_intrinsic": cam_result}, out
        )
        import yaml
        report = yaml.safe_load(Path(out).read_text())
        assert "results" in report
        assert "camera_intrinsic" in report["results"]


class TestCrossSensorChecker:

    def _make_T(self, rpy_deg, t):
        from scipy.spatial.transform import Rotation
        T = np.eye(4)
        T[:3,:3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
        T[:3, 3] = t
        return T

    def test_chain_closure_consistent(self):
        T_cam_lidar = self._make_T([5, -3, 10], [0.1, 0.0, 0.2])
        T_lidar_imu = self._make_T([0, 0, 0],   [0.0, 0.0, 0.05])
        T_cam_imu   = T_cam_lidar @ T_lidar_imu  # exact composition

        transforms = {
            "T_cam_lidar": T_cam_lidar,
            "T_lidar_imu": T_lidar_imu,
            "T_cam_imu"  : T_cam_imu,
        }
        results = CrossSensorChecker.check_chain_closure(transforms)
        r = results["cam_lidar_imu"]
        assert r["consistent"], (
            f"rot={r['rotation_error_deg']:.4f}° "
            f"trans={r['translation_error_m']*1000:.2f}mm"
        )

    def test_chain_closure_inconsistent(self):
        T_cam_lidar = self._make_T([5, -3, 10],  [0.1, 0.0, 0.2])
        T_lidar_imu = self._make_T([0, 0, 0],    [0.0, 0.0, 0.05])
        T_cam_imu   = self._make_T([20, 10, -5], [0.5, 0.2, 0.1])  # wrong

        transforms = {
            "T_cam_lidar": T_cam_lidar,
            "T_lidar_imu": T_lidar_imu,
            "T_cam_imu"  : T_cam_imu,
        }
        results = CrossSensorChecker.check_chain_closure(transforms)
        r = results["cam_lidar_imu"]
        assert not r["consistent"]

    def test_symmetry_identity(self):
        T = self._make_T([10, -20, 30], [0.1, -0.2, 0.3])
        T_inv = np.linalg.inv(T)
        r = CrossSensorChecker.check_symmetry(T, T_inv)
        assert r["consistent"]


class TestOptimizer:

    def test_lm_quadratic(self):
        from src.core.optimizer import CalibrationOptimizer

        # Minimize || x - [3, 4] ||^2
        def residuals(x):
            return x - np.array([3.0, 4.0])

        opt    = CalibrationOptimizer(method="lm", verbose=False)
        result = opt.optimize(residuals, np.zeros(2))
        assert np.allclose(result["params"], [3.0, 4.0], atol=1e-8)
        assert result["success"]

    def test_trf_with_bounds(self):
        from src.core.optimizer import CalibrationOptimizer

        def residuals(x):
            return x - np.array([5.0, 5.0])

        opt    = CalibrationOptimizer(method="trf", verbose=False)
        result = opt.optimize(residuals, np.zeros(2),
                              bounds=(np.zeros(2), np.ones(2) * 3))
        # Clamped to upper bound
        assert np.all(result["params"] <= 3.0 + 1e-6)
