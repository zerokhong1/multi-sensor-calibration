"""Unit tests for src/core/transforms.py"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.core.transforms import SE3, skew, log_SO3, exp_SO3


class TestSE3:

    def test_identity(self):
        T = SE3()
        assert np.allclose(T.to_matrix(), np.eye(4))
        assert T.is_valid()

    def test_from_matrix_roundtrip(self):
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
        t = np.array([1.0, 2.0, 3.0])
        T = SE3(R=R, t=t)
        T2 = SE3.from_matrix(T.to_matrix())
        assert np.allclose(T.R, T2.R)
        assert np.allclose(T.t, T2.t)

    def test_inverse(self):
        from scipy.spatial.transform import Rotation
        R = Rotation.from_euler("xyz", [15, -30, 45], degrees=True).as_matrix()
        t = np.array([1.0, -2.0, 0.5])
        T = SE3(R=R, t=t)
        T_inv = T.inverse()
        result = T.compose(T_inv)
        assert np.allclose(result.to_matrix(), np.eye(4), atol=1e-10)

    def test_compose_associative(self):
        from scipy.spatial.transform import Rotation
        def rand_se3(seed):
            np.random.seed(seed)
            R = Rotation.random().as_matrix()
            t = np.random.randn(3)
            return SE3(R=R, t=t)

        T1, T2, T3 = rand_se3(0), rand_se3(1), rand_se3(2)
        r1 = T1.compose(T2.compose(T3)).to_matrix()
        r2 = T1.compose(T2).compose(T3).to_matrix()
        assert np.allclose(r1, r2, atol=1e-12)

    def test_transform_points(self):
        t = np.array([1.0, 2.0, 3.0])
        T = SE3(R=np.eye(3), t=t)
        pts = np.array([[0, 0, 0], [1, 1, 1], [-1, 0, 1]], dtype=float)
        result = T.transform_points(pts)
        assert np.allclose(result, pts + t)

    def test_from_quaternion(self):
        # q = identity
        q = np.array([1.0, 0, 0, 0])
        t = np.array([1.0, 2.0, 3.0])
        T = SE3.from_quaternion(q, t)
        assert np.allclose(T.R, np.eye(3))
        assert np.allclose(T.t, t)

    def test_from_euler(self):
        T = SE3.from_euler([0, 0, 90], order="xyz", t=np.zeros(3))
        assert T.is_valid()
        # 90° rotation around z: x-axis → y-axis
        v = T.transform_vector(np.array([1.0, 0.0, 0.0]))
        assert np.allclose(v, [0, 1, 0], atol=1e-10)

    def test_angular_distance(self):
        T1 = SE3.from_euler([0, 0, 0],  order="xyz")
        T2 = SE3.from_euler([0, 0, 90], order="xyz")
        dist = T1.angular_distance(T2)
        assert abs(dist - np.pi/2) < 1e-10

    def test_translation_distance(self):
        T1 = SE3(t=np.zeros(3))
        T2 = SE3(t=np.array([3.0, 4.0, 0.0]))
        assert abs(T1.translation_distance(T2) - 5.0) < 1e-10

    def test_is_valid(self):
        # Not a rotation: singular matrix
        bad_R = np.zeros((3, 3))
        T = SE3(R=bad_R)
        assert not T.is_valid()

    def test_to_rotvec_roundtrip(self):
        from scipy.spatial.transform import Rotation
        R_orig = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
        T = SE3(R=R_orig)
        rv = T.to_rotvec()
        R_back = exp_SO3(rv)
        assert np.allclose(R_orig, R_back, atol=1e-10)

    def test_matmul_operator(self):
        T1 = SE3(t=np.array([1, 0, 0]))
        T2 = SE3(t=np.array([0, 1, 0]))
        result = T1 @ T2
        assert np.allclose(result.t, [1, 1, 0])


class TestSkewAndLog:

    def test_skew_antisymmetric(self):
        v = np.array([1.0, 2.0, 3.0])
        S = skew(v)
        assert np.allclose(S, -S.T)

    def test_log_so3_roundtrip(self):
        from scipy.spatial.transform import Rotation
        R = Rotation.from_euler("xyz", [5, 10, 15], degrees=True).as_matrix()
        v = log_SO3(R)
        R2 = exp_SO3(v)
        assert np.allclose(R, R2, atol=1e-10)
