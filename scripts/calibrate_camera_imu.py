#!/usr/bin/env python3
"""
CLI: Camera-IMU calibration (angular-velocity alignment, no Kalibr needed).

Expects a NumPy .npz file with keys:
  camera_poses       : (N, 4, 4) float64
  camera_timestamps  : (N,)      float64  [seconds]
  imu_accel          : (M, 3)    float64  [m/s²]
  imu_gyro           : (M, 3)    float64  [rad/s]
  imu_timestamps     : (M,)      float64  [seconds]

Usage::

    python scripts/calibrate_camera_imu.py \
        --data  /data/camera_imu_data.npz \
        --calib output/camera/calibration.yaml \
        --output output/camera_imu
"""

import argparse
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.extrinsic.camera_imu import CameraIMUCalibrator
from src.io.yaml_handler import CalibrationYAML
from scipy.spatial.transform import Rotation


def parse_args():
    p = argparse.ArgumentParser(description="Camera-IMU calibration")
    p.add_argument("--data",    required=True,
                   help=".npz file with camera_poses, camera_timestamps, imu_* arrays")
    p.add_argument("--calib",   required=True)
    p.add_argument("--output",  default="output/camera_imu")
    p.add_argument("--method",  default="custom",
                   choices=["custom", "kalibr"])
    # Kalibr-specific
    p.add_argument("--bag",     help="ROS bag (kalibr mode)")
    p.add_argument("--cam-yaml",help="Kalibr cam YAML")
    p.add_argument("--imu-yaml",help="Kalibr IMU YAML")
    p.add_argument("--target",  help="Kalibr target YAML")
    return p.parse_args()


def main():
    args = parse_args()
    out  = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Camera-IMU Calibration")
    print(f"{'='*60}")

    cal = CameraIMUCalibrator(method=args.method)

    if args.method == "custom":
        print(f"\n[1/3] Loading data from: {args.data}")
        data = np.load(args.data)
        cam_poses  = data["camera_poses"]       # (N,4,4)
        cam_ts     = data["camera_timestamps"]  # (N,)
        imu_accel  = data["imu_accel"]          # (M,3)
        imu_gyro   = data["imu_gyro"]           # (M,3)
        imu_ts     = data["imu_timestamps"]     # (M,)

        print(f"  Camera frames : {len(cam_ts)}")
        print(f"  IMU samples   : {len(imu_ts)}")
        print(f"  Duration      : {cam_ts[-1]-cam_ts[0]:.1f} s")

        print(f"\n[2/3] Running angular-velocity alignment…")
        result = cal.calibrate_custom(
            cam_poses, cam_ts, imu_accel, imu_gyro, imu_ts
        )

    else:
        print(f"\n[1/3] Running Kalibr…")
        result = cal.calibrate_with_kalibr(
            args.bag, args.cam_yaml, args.imu_yaml,
            args.target, str(out)
        )

    R_CI = result["R_CI"] if "R_CI" in result else result["T_CI"].R
    r = Rotation.from_matrix(R_CI).as_euler("xyz", degrees=True)
    print(f"\n  R_CI (IMU→Camera) Euler XYZ: [{r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f}]°")
    print(f"  Time offset: {result['time_offset']*1000:.2f} ms")

    print(f"\n[3/3] Exporting to {out}…")
    report = {
        "camera_imu": {
            "R_CI"       : R_CI.tolist(),
            "time_offset": float(result["time_offset"]),
            "method"     : result["method"],
        }
    }
    CalibrationYAML.save(report, str(out / "camera_imu_calibration.yaml"))

    print(f"\n{'='*60}")
    print("  Done!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
