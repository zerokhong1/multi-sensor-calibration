#!/usr/bin/env python3
"""
CLI: Camera-LiDAR extrinsic calibration (target-based).

Data format expected (one folder per observation)::

    data_dir/
      obs_0000/
        image.png          # calibration board visible
        cloud.npy          # (N,3) or (N,4) float32 LiDAR points
        metadata.json      # optional
      obs_0001/
        ...

Usage::

    python scripts/calibrate_camera_lidar.py \
        --data    /data/camera_lidar_obs \
        --calib   output/camera/calibration.yaml \
        --output  output/camera_lidar \
        --pattern-size 9 6 --square-size 0.025
"""

import argparse
import cv2
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.extrinsic.camera_lidar import CameraLiDARCalibrator
from src.core.feature_detector import PatternDetector
from src.io.yaml_handler import CalibrationYAML
from src.io.export import CalibrationExporter


def parse_args():
    p = argparse.ArgumentParser(description="Camera-LiDAR extrinsic calibration")
    p.add_argument("--data",          required=True,
                   help="Folder containing observation sub-directories")
    p.add_argument("--calib",         required=True,
                   help="Camera calibration YAML (from calibrate_camera.py)")
    p.add_argument("--output",        default="output/camera_lidar")
    p.add_argument("--pattern-type",  default="checkerboard")
    p.add_argument("--pattern-size",  nargs=2, type=int, default=[9, 6])
    p.add_argument("--square-size",   type=float, default=0.025)
    p.add_argument("--method",        default="plane_based",
                   choices=["plane_based", "point_to_point"])
    p.add_argument("--min-lidar-pts", type=int, default=10,
                   help="Minimum LiDAR points on board per observation")
    p.add_argument("--visualize",     action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out  = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Camera-LiDAR Extrinsic Calibration")
    print(f"{'='*60}")

    # Load camera intrinsics
    cam_data = CalibrationYAML.load(args.calib)
    cam      = cam_data["camera_intrinsic"]
    K  = np.array(cam["K"])
    D  = np.array(cam["D"])

    detector  = PatternDetector(
        args.pattern_type, tuple(args.pattern_size), args.square_size
    )
    calibrator = CameraLiDARCalibrator()

    print(f"\n[1/3] Loading observations from: {args.data}")
    data_dir = Path(args.data)
    obs_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    n_loaded = 0

    for obs_dir in obs_dirs:
        img_path   = obs_dir / "image.png"
        cloud_path = obs_dir / "cloud.npy"
        if not img_path.exists() or not cloud_path.exists():
            continue

        img   = cv2.imread(str(img_path))
        cloud = np.load(str(cloud_path))
        if cloud.ndim == 1:
            cloud = cloud.reshape(-1, 3)
        cloud = cloud[:, :3]  # keep XYZ only

        if len(cloud) < args.min_lidar_pts:
            print(f"  Skipping {obs_dir.name}: only {len(cloud)} LiDAR points")
            continue

        det = detector.detect(img)
        if det is None:
            print(f"  Skipping {obs_dir.name}: pattern not detected")
            continue

        # PnP: board pose in camera frame
        success, rvec, tvec = cv2.solvePnP(
            det.object_points,
            det.corners.reshape(-1, 1, 2).astype(np.float32),
            K, D,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            print(f"  Skipping {obs_dir.name}: solvePnP failed")
            continue

        calibrator.add_observation(rvec, tvec, cloud, K, D)
        n_loaded += 1
        print(f"  Loaded {obs_dir.name}: {len(cloud)} LiDAR pts")

    print(f"\n  Total valid observations: {n_loaded}")
    if n_loaded < calibrator.min_observations:
        print(f"[ERROR] Need ≥ {calibrator.min_observations} observations. Exiting.")
        sys.exit(1)

    # Calibrate
    print(f"\n[2/3] Running {args.method} calibration…")
    result = calibrator.calibrate(method=args.method)

    T_CL = result["T_CL"]
    print(f"\n       RMS error : {result['rms_error']*100:.2f} cm")
    print(f"       Max error : {result['max_error']*100:.2f} cm")
    print(f"\n       T_CL (LiDAR→Camera):")
    print(f"       {T_CL}")

    # Export
    print(f"\n[3/3] Exporting to {out}…")
    report = {"camera_lidar": {
        "R"        : result["R"].tolist(),
        "t"        : result["t"].tolist(),
        "rms_error": result["rms_error"],
        "method"   : result["method"],
    }}
    CalibrationYAML.save(report, str(out / "camera_lidar_calibration.yaml"))
    CalibrationExporter.to_full_calibration_report(
        {"camera_lidar": result}, str(out / "report.yaml")
    )

    if args.visualize:
        _visualize(calibrator, result, K, D, obs_dirs, out)

    print(f"\n{'='*60}")
    print("  Done!")
    print(f"{'='*60}\n")


def _visualize(calibrator, result, K, D, obs_dirs, out):
    vis_dir = out / "projection_vis"
    vis_dir.mkdir(exist_ok=True)
    T_CL = result["T_CL"]

    for obs_dir in obs_dirs:
        img_path   = obs_dir / "image.png"
        cloud_path = obs_dir / "cloud.npy"
        if not img_path.exists() or not cloud_path.exists():
            continue
        img   = cv2.imread(str(img_path))
        cloud = np.load(str(cloud_path))[:, :3]
        vis   = calibrator.project_lidar_to_image(cloud, T_CL, K, D, img)
        cv2.imwrite(str(vis_dir / (obs_dir.name + "_overlay.jpg")), vis)
    print(f"  Visualisations saved to {vis_dir}")


if __name__ == "__main__":
    main()
