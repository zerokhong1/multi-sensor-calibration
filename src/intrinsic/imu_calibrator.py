"""IMU intrinsic calibration via Allan Variance analysis."""

import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional


class IMUCalibrator:
    """
    IMU noise characterisation via Allan Variance / Allan Deviation.

    The sensor must be completely stationary during data collection.
    Recommended: 1–2 hours of static data at full IMU rate.

    Usage::

        cal = IMUCalibrator(sample_rate=200.0)
        cal.add_static_data(accel_Nx3, gyro_Nx3)
        results = cal.characterize()
        cal.generate_kalibr_imu_yaml(results, 'imu.yaml')
    """

    def __init__(self, sample_rate: float):
        """
        Args:
            sample_rate: IMU sample rate in Hz (e.g. 200).
        """
        self.sample_rate = sample_rate
        self._accel: List[np.ndarray] = []
        self._gyro:  List[np.ndarray] = []

    # ------------------------------------------------------------------ #
    # Data ingestion                                                       #
    # ------------------------------------------------------------------ #

    def add_static_data(self, accel: np.ndarray, gyro: np.ndarray):
        """
        Append a chunk of static IMU data.

        Args:
            accel: (N, 3) accelerometer readings  [m/s²]
            gyro : (N, 3) gyroscope readings      [rad/s]
        """
        self._accel.append(np.asarray(accel, dtype=np.float64))
        self._gyro.append(np.asarray(gyro,  dtype=np.float64))

    def load_csv(self, csv_path: str,
                 accel_cols=(1, 2, 3), gyro_cols=(4, 5, 6),
                 delimiter=",", skip_header: int = 1):
        """Load accel + gyro from a CSV file."""
        data = np.loadtxt(csv_path, delimiter=delimiter,
                          skiprows=skip_header)
        self.add_static_data(
            data[:, list(accel_cols)],
            data[:, list(gyro_cols)],
        )

    # ------------------------------------------------------------------ #
    # Allan Variance                                                       #
    # ------------------------------------------------------------------ #

    def compute_allan_variance(self,
                                data: np.ndarray,
                                max_clusters: int = 500
                                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Overlapping Allan Variance for a 1-D signal.

        Returns:
            tau  : (M,) cluster times [s]
            avar : (M,) Allan variance values
        """
        N  = len(data)
        dt = 1.0 / self.sample_rate

        max_m = N // 2
        m_vals = np.unique(
            np.round(np.logspace(0, np.log10(max_m), max_clusters)).astype(int)
        )
        m_vals = m_vals[m_vals >= 1]

        tau  = m_vals * dt
        avar = np.zeros(len(m_vals))

        for k, m in enumerate(m_vals):
            # Cumulative sum approach (efficient overlapping AVAR)
            n_max = N - 2 * m
            if n_max <= 0:
                avar[k] = np.nan
                continue
            # Phase data (cumulative sum scaled by dt)
            phase = np.cumsum(data) * dt
            # Overlapping differences
            diff = phase[2*m:] - 2*phase[m:N-m] + phase[:N-2*m]
            avar[k] = np.sum(diff**2) / (2 * m**2 * dt**2 * n_max)

        valid = ~np.isnan(avar)
        return tau[valid], avar[valid]

    # ------------------------------------------------------------------ #
    # Full characterisation                                                #
    # ------------------------------------------------------------------ #

    def characterize(self) -> Dict[str, Any]:
        """
        Run Allan Variance analysis for all 6 axes.

        Returns a dict keyed by e.g. 'accel_x', 'gyro_z', each containing:
          tau, allan_dev, white_noise, bias_instability, random_walk
        """
        if not self._accel:
            raise RuntimeError("No data added. Call add_static_data() first.")

        accel = np.vstack(self._accel)
        gyro  = np.vstack(self._gyro)

        results: Dict[str, Any] = {}

        for sensor_name, data in [("accel", accel), ("gyro", gyro)]:
            for ai, axis_name in enumerate(["x", "y", "z"]):
                key = f"{sensor_name}_{axis_name}"
                tau, avar = self.compute_allan_variance(data[:, ai])
                adev = np.sqrt(avar)

                results[key] = {
                    "tau"             : tau,
                    "allan_dev"       : adev,
                    "white_noise"     : self._extract_white_noise(tau, adev),
                    "bias_instability": float(adev.min()),
                    "random_walk"     : self._extract_random_walk(tau, adev),
                }

        # Aggregate (mean across axes)
        for prefix in ("accel", "gyro"):
            axes = [f"{prefix}_{a}" for a in ("x", "y", "z")]
            results[f"{prefix}_mean"] = {
                "white_noise"     : float(np.mean([results[a]["white_noise"]     for a in axes])),
                "bias_instability": float(np.mean([results[a]["bias_instability"] for a in axes])),
                "random_walk"     : float(np.mean([results[a]["random_walk"]     for a in axes])),
            }

        return results

    # ------------------------------------------------------------------ #
    # Parameter extraction                                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _extract_white_noise(tau: np.ndarray, adev: np.ndarray) -> float:
        """Read Allan deviation at τ = 1 s (white noise density N)."""
        idx = int(np.argmin(np.abs(tau - 1.0)))
        return float(adev[idx])

    @staticmethod
    def _extract_random_walk(tau: np.ndarray, adev: np.ndarray) -> float:
        """
        Estimate random-walk coefficient K from the +½ slope region.
        Reads Allan deviation at τ = 3 s as a proxy.
        """
        idx = int(np.argmin(np.abs(tau - 3.0)))
        return float(adev[idx] / np.sqrt(3.0))

    # ------------------------------------------------------------------ #
    # Export                                                               #
    # ------------------------------------------------------------------ #

    def generate_kalibr_imu_yaml(self, results: Dict[str, Any],
                                   output_path: str,
                                   imu_topic: str = "/imu/data"):
        """Write a Kalibr-compatible imu.yaml."""
        am = results["accel_mean"]
        gm = results["gyro_mean"]

        content = (
            f"#Accelerometer\n"
            f"accelerometer_noise_density: {am['white_noise']:.6e}  # [m/s²/√Hz]\n"
            f"accelerometer_random_walk:   {am['random_walk']:.6e}  # [m/s³/√Hz]\n"
            f"\n"
            f"#Gyroscope\n"
            f"gyroscope_noise_density: {gm['white_noise']:.6e}  # [rad/s/√Hz]\n"
            f"gyroscope_random_walk:   {gm['random_walk']:.6e}  # [rad/s²/√Hz]\n"
            f"\n"
            f"rostopic: {imu_topic}\n"
            f"update_rate: {self.sample_rate:.1f}\n"
        )
        Path(output_path).write_text(content)
        print(f"[IMUCalibrator] Saved Kalibr IMU YAML → {output_path}")

    def print_summary(self, results: Dict[str, Any]):
        """Print human-readable summary."""
        print("\n=== IMU Calibration Results ===")
        for prefix, unit_n, unit_rw in [
            ("accel", "m/s²/√Hz", "m/s³/√Hz"),
            ("gyro",  "rad/s/√Hz","rad/s²/√Hz"),
        ]:
            m = results[f"{prefix}_mean"]
            print(f"\n  {prefix.upper()}")
            print(f"    White-noise density : {m['white_noise']:.4e} {unit_n}")
            print(f"    Bias instability    : {m['bias_instability']:.4e}")
            print(f"    Random walk         : {m['random_walk']:.4e} {unit_rw}")
        print()
