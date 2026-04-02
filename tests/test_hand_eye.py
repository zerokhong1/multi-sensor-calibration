"""Unit tests for hand-eye calibration with synthetic AX=XB data."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.extrinsic.hand_eye import HandEyeCalibrator
from src.core.transforms import SE3


# ------------------------------------------------------------------ #
# Synthetic-data generator                                             #
# ------------------------------------------------------------------ #

def _generate_synthetic_pairs(X_gt: SE3, n: int = 20, noise_deg: float = 0.0,
                                noise_m: float = 0.0, seed: int = 42
                                ):
    """
    Generate n synthetic (T_base_gripper, T_camera_target) pairs.

    Strategy: place the gripper at n random absolute poses; derive the
    corresponding T_camera_target from the fixed target position in the
    base frame and the ground-truth hand-eye transform X_gt.

    Physical relationship (eye-in-hand):
        T_target_in_cam = X_gt^{-1} · T_base_grip^{-1} · T_base_target

    This is the formula OpenCV expects: gripper poses expressed in base, and
    target poses expressed in camera frame.
    """
    from scipy.spatial.transform import Rotation
    np.random.seed(seed)

    # Fixed target in base frame
    T_base_target = SE3.from_euler([5, -10, 15], order="xyz",
                                    t=np.array([0.4, 0.2, 0.8]))
    X_inv = X_gt.inverse()

    gripper_poses = []
    target_poses  = []

    # Build diverse absolute gripper poses spanning multiple rotation axes
    axes   = [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[0,1,1],[1,0,1]]
    angles = [-45,-30,-15,0,15,30,45]
    used   = 0

    while len(gripper_poses) < n:
        axis  = np.array(axes[used % len(axes)], float)
        axis /= np.linalg.norm(axis)
        angle = np.radians(angles[used % len(angles)])
        r     = Rotation.from_rotvec(axis * angle)
        t_g   = np.array([0.05*(used%5), 0.03*(used%4), 0.5 + 0.05*(used%3)])
        T_grip = SE3(R=r.as_matrix(), t=t_g)

        # T_target_in_cam = X^{-1} · T_grip^{-1} · T_base_target
        T_ct = X_inv.compose(T_grip.inverse()).compose(T_base_target)

        if noise_deg > 0 or noise_m > 0:
            dr = Rotation.from_euler(
                "xyz", np.random.randn(3) * noise_deg, degrees=True
            ).as_matrix()
            T_ct = SE3(R=dr @ T_ct.R, t=T_ct.t + np.random.randn(3) * noise_m)

        gripper_poses.append(T_grip.to_matrix())
        target_poses.append(T_ct.to_matrix())
        used += 1

    return gripper_poses, target_poses


class TestHandEyeCalibrator:

    # Ground-truth transform (known)
    R_GT = None
    T_GT = None

    @classmethod
    def setup_class(cls):
        from scipy.spatial.transform import Rotation
        R = Rotation.from_euler("xyz", [15, -20, 35], degrees=True).as_matrix()
        t = np.array([0.05, -0.03, 0.12])
        cls.X_GT = SE3(R=R, t=t)

    def test_park_method_perfect_data(self):
        gripper_poses, target_poses = _generate_synthetic_pairs(
            self.X_GT, n=20, noise_deg=0, noise_m=0
        )
        cal = HandEyeCalibrator()
        for Tg, Tt in zip(gripper_poses, target_poses):
            cal.add_measurement(Tg, Tt)

        result = cal.calibrate(method="park")
        X = result["X"]
        rot_err   = np.degrees(X.angular_distance(self.X_GT))
        trans_err = X.translation_distance(self.X_GT) * 1000  # mm

        assert rot_err   < 0.5,  f"Rotation error: {rot_err:.3f}°"
        assert trans_err < 1.0,  f"Translation error: {trans_err:.2f} mm"

    def test_all_methods_complete(self):
        gripper_poses, target_poses = _generate_synthetic_pairs(
            self.X_GT, n=20
        )
        cal = HandEyeCalibrator()
        for Tg, Tt in zip(gripper_poses, target_poses):
            cal.add_measurement(Tg, Tt)

        results = cal.calibrate_all_methods()
        for name in HandEyeCalibrator.METHODS:
            assert name in results, f"Method {name} not in results"
        assert "best_method" in results

    def test_consistency_error_small(self):
        gripper_poses, target_poses = _generate_synthetic_pairs(
            self.X_GT, n=20, noise_deg=0.1, noise_m=0.001
        )
        cal = HandEyeCalibrator()
        for Tg, Tt in zip(gripper_poses, target_poses):
            cal.add_measurement(Tg, Tt)

        result = cal.calibrate(method="park")
        assert result["rotation_consistency_error_deg"]    < 2.0
        assert result["translation_consistency_error_m"]   < 0.005

    def test_too_few_measurements_raises(self):
        cal = HandEyeCalibrator(min_measurements=5)
        for i in range(3):
            cal.add_measurement(np.eye(4), np.eye(4))
        with pytest.raises(ValueError):
            cal.calibrate()

    def test_suggest_next_pose_with_few(self):
        cal = HandEyeCalibrator()
        msg = cal.suggest_next_pose()
        assert isinstance(msg, str)
        assert len(msg) > 0

    def test_suggest_next_pose_with_enough(self):
        gripper_poses, target_poses = _generate_synthetic_pairs(
            self.X_GT, n=20
        )
        cal = HandEyeCalibrator()
        for Tg, Tt in zip(gripper_poses, target_poses):
            cal.add_measurement(Tg, Tt)
        msg = cal.suggest_next_pose()
        assert isinstance(msg, str)


class TestAXEqualXB:
    """Verify that AX=XB holds for the ground-truth transform."""

    def test_ax_equals_xb(self):
        from scipy.spatial.transform import Rotation
        X_gt = SE3(
            R=Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix(),
            t=np.array([0.1, -0.05, 0.2])
        )
        gripper_poses, target_poses = _generate_synthetic_pairs(X_gt, n=5,
                                                                  noise_deg=0,
                                                                  noise_m=0)
        cal = HandEyeCalibrator()
        for Tg, Tt in zip(gripper_poses, target_poses):
            cal.add_measurement(Tg, Tt)

        # With T_ct = X^{-1} · T_grip^{-1} · T_bt the pairing that satisfies
        # A·X = X·B is:
        #   A = T_grip[i]^{-1} · T_grip[j]   (relative motion in gripper-i frame)
        #   B = T_ct[i]  · T_ct[j]^{-1}       (inverse order compared to A)
        for i in range(len(cal._gripper_poses) - 1):
            j  = i + 1
            A  = cal._gripper_poses[i].inverse().compose(cal._gripper_poses[j])
            B  = cal._target_poses[i].compose(cal._target_poses[j].inverse())
            AX = A.compose(X_gt)
            XB = X_gt.compose(B)
            assert np.allclose(AX.to_matrix(), XB.to_matrix(), atol=1e-6), \
                f"AX≠XB at pair ({i},{j}): max diff = " \
                f"{np.abs(AX.to_matrix()-XB.to_matrix()).max():.2e}"
