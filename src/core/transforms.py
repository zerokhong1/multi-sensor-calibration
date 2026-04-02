"""SE(3) / SO(3) rigid-body transformation utilities."""

import numpy as np
from scipy.spatial.transform import Rotation


class SE3:
    """Rigid-body transformation in SE(3)."""

    def __init__(self, R: np.ndarray = None, t: np.ndarray = None):
        self.R = R if R is not None else np.eye(3)   # 3x3 rotation matrix
        self.t = t if t is not None else np.zeros(3) # 3-vector translation

    # ------------------------------------------------------------------ #
    # Constructors                                                         #
    # ------------------------------------------------------------------ #

    @classmethod
    def identity(cls) -> "SE3":
        return cls()

    @classmethod
    def from_matrix(cls, T: np.ndarray) -> "SE3":
        """Construct from 4×4 homogeneous matrix."""
        assert T.shape == (4, 4), f"Expected (4,4), got {T.shape}"
        return cls(R=T[:3, :3].copy(), t=T[:3, 3].copy())

    @classmethod
    def from_quaternion(cls, q: np.ndarray, t: np.ndarray) -> "SE3":
        """Construct from quaternion [w, x, y, z] + translation."""
        # scipy uses [x, y, z, w] convention
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        return cls(R=R, t=np.asarray(t, dtype=float))

    @classmethod
    def from_rvec_tvec(cls, rvec: np.ndarray, tvec: np.ndarray) -> "SE3":
        """Construct from OpenCV Rodrigues rotation vector + translation."""
        import cv2
        R, _ = cv2.Rodrigues(rvec)
        return cls(R=R, t=tvec.flatten())

    @classmethod
    def from_euler(cls, angles_deg, order: str = "xyz",
                   t: np.ndarray = None) -> "SE3":
        """Construct from Euler angles (degrees)."""
        R = Rotation.from_euler(order, angles_deg, degrees=True).as_matrix()
        return cls(R=R, t=t if t is not None else np.zeros(3))

    # ------------------------------------------------------------------ #
    # Conversion                                                           #
    # ------------------------------------------------------------------ #

    def to_matrix(self) -> np.ndarray:
        """Return 4×4 homogeneous matrix."""
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3]  = self.t
        return T

    def to_rvec_tvec(self):
        """Return (rvec, tvec) compatible with OpenCV."""
        import cv2
        rvec, _ = cv2.Rodrigues(self.R)
        return rvec, self.t.reshape(3, 1)

    def to_quaternion(self) -> np.ndarray:
        """Return [w, x, y, z] quaternion."""
        q = Rotation.from_matrix(self.R).as_quat()  # [x, y, z, w]
        return np.array([q[3], q[0], q[1], q[2]])

    def to_rotvec(self) -> np.ndarray:
        """Return axis-angle rotation vector (3-vector)."""
        return Rotation.from_matrix(self.R).as_rotvec()

    # ------------------------------------------------------------------ #
    # Algebra                                                              #
    # ------------------------------------------------------------------ #

    def inverse(self) -> "SE3":
        R_inv = self.R.T
        t_inv = -R_inv @ self.t
        return SE3(R=R_inv, t=t_inv)

    def compose(self, other: "SE3") -> "SE3":
        """self ∘ other  (self applied first, then other — right-to-left)."""
        return SE3(R=self.R @ other.R,
                   t=self.R @ other.t + self.t)

    def __matmul__(self, other: "SE3") -> "SE3":
        return self.compose(other)

    # ------------------------------------------------------------------ #
    # Point / vector operations                                            #
    # ------------------------------------------------------------------ #

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """Transform (N, 3) point array: R·p + t."""
        return (self.R @ points.T).T + self.t

    def transform_vector(self, v: np.ndarray) -> np.ndarray:
        """Rotate a direction vector (no translation)."""
        return self.R @ v

    # ------------------------------------------------------------------ #
    # Metrics                                                              #
    # ------------------------------------------------------------------ #

    def angular_distance(self, other: "SE3") -> float:
        """Geodesic rotation distance in radians."""
        R_diff = self.R.T @ other.R
        trace  = np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)
        return float(np.arccos(trace))

    def translation_distance(self, other: "SE3") -> float:
        """Euclidean distance between translation vectors."""
        return float(np.linalg.norm(self.t - other.t))

    # ------------------------------------------------------------------ #
    # Misc                                                                 #
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        r = Rotation.from_matrix(self.R).as_euler("xyz", degrees=True)
        return (f"SE3(rpy_deg=[{r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f}], "
                f"t=[{self.t[0]:.4f}, {self.t[1]:.4f}, {self.t[2]:.4f}])")

    def is_valid(self, tol: float = 1e-6) -> bool:
        """Check that R is a proper rotation matrix."""
        det_ok  = abs(np.linalg.det(self.R) - 1.0) < tol
        orth_ok = np.allclose(self.R @ self.R.T, np.eye(3), atol=tol)
        return det_ok and orth_ok


# ------------------------------------------------------------------ #
# Utility functions                                                    #
# ------------------------------------------------------------------ #

def skew(v: np.ndarray) -> np.ndarray:
    """3-vector → 3×3 skew-symmetric matrix."""
    return np.array([
        [ 0,    -v[2],  v[1]],
        [ v[2],  0,    -v[0]],
        [-v[1],  v[0],  0   ]
    ])


def log_SO3(R: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) → so(3) (axis-angle as 3-vector)."""
    return Rotation.from_matrix(R).as_rotvec()


def exp_SO3(v: np.ndarray) -> np.ndarray:
    """Exponential map so(3) → SO(3)."""
    return Rotation.from_rotvec(v).as_matrix()


def interpolate_SE3(T1: SE3, T2: SE3, alpha: float) -> SE3:
    """Linear interpolation between two poses (alpha in [0,1])."""
    t = (1.0 - alpha) * T1.t + alpha * T2.t
    # SLERP for rotation
    r1 = Rotation.from_matrix(T1.R)
    r2 = Rotation.from_matrix(T2.R)
    # scipy Slerp
    from scipy.spatial.transform import Slerp
    key_times   = [0.0, 1.0]
    key_rots    = Rotation.concatenate([r1, r2])
    slerp       = Slerp(key_times, key_rots)
    R_interp    = slerp(alpha).as_matrix()
    return SE3(R=R_interp, t=t)
