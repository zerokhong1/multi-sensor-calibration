#!/usr/bin/env python3
"""
CLI: Validate an existing calibration result.

Usage::

    python scripts/validate_calibration.py \
        --calib output/camera/calibration.yaml \
        --images /data/test_images

    python scripts/validate_calibration.py \
        --report output/full_report.yaml
"""

import argparse
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.io.yaml_handler import CalibrationYAML
from src.validation.cross_sensor_checker import CrossSensorChecker


def parse_args():
    p = argparse.ArgumentParser(description="Calibration validation")
    p.add_argument("--calib",   help="Single calibration YAML")
    p.add_argument("--report",  help="Full pipeline report YAML")
    p.add_argument("--images",  help="Test images for reprojection check")
    p.add_argument("--pattern-type",  default="checkerboard")
    p.add_argument("--pattern-size",  nargs=2, type=int, default=[9, 6])
    p.add_argument("--square-size",   type=float, default=0.025)
    return p.parse_args()


def validate_camera(calib: dict, images_folder: str = None,
                     pattern_type="checkerboard",
                     pattern_size=(9,6), square_size=0.025):
    cam = calib.get("camera_intrinsic", calib)
    K = np.array(cam["K"])
    D = np.array(cam["D"])
    print(f"\n  Camera Intrinsics:")
    print(f"    fx={K[0,0]:.2f}  fy={K[1,1]:.2f}")
    print(f"    cx={K[0,2]:.2f}  cy={K[1,2]:.2f}")
    print(f"    D={np.array(D).round(6).tolist()}")
    print(f"    RMS (stored)={cam.get('rms_error', '?')}")

    # Sanity checks
    w, h = cam.get("image_size", [None, None])
    if w and h:
        cx_offset = abs(K[0,2] - w/2) / w
        cy_offset = abs(K[1,2] - h/2) / h
        aspect_diff = abs(K[0,0]/K[1,1] - 1.0)
        print(f"\n  Sanity checks:")
        print(f"    cx offset from centre: {cx_offset:.1%}  {'✓' if cx_offset < 0.1 else '⚠'}")
        print(f"    cy offset from centre: {cy_offset:.1%}  {'✓' if cy_offset < 0.1 else '⚠'}")
        print(f"    fx/fy ratio:          {K[0,0]/K[1,1]:.4f}  {'✓' if aspect_diff < 0.01 else '⚠'}")

    if images_folder:
        import cv2
        from src.intrinsic.camera_calibrator import CameraCalibrator
        from src.validation.reprojection_checker import ReprojectionChecker

        cal = CameraCalibrator(pattern_type, tuple(pattern_size), square_size,
                                min_images=5)
        n = cal.add_images_from_folder(images_folder)
        if n >= 5:
            r = cal.calibrate()
            quality = ReprojectionChecker.check_camera_intrinsic(
                K, D,
                [d.object_points for d in cal.detections],
                [d.corners.reshape(-1,1,2).astype(np.float32) for d in cal.detections],
                r["rvecs"], r["tvecs"],
            )
            print(f"\n  Re-validation on test images ({n}):")
            print(f"    RMS : {quality['rms']:.4f} px  [{quality['quality'].upper()}]")
            print(f"    Mean: {quality['mean']:.4f} px")
            print(f"    95th: {quality['percentile_95']:.4f} px")


def validate_report(report: dict):
    print("\n  Full Pipeline Report:")
    transforms = {}
    for sensor, data in report.get("results", {}).items():
        rms = data.get("rms_error", -1)
        ok  = rms >= 0 and rms < (0.01 if "lidar" in sensor else 1.0)
        status = "✓" if ok else "⚠"
        print(f"  {status} {sensor:30s} RMS={rms:.4f}")
        if "T_4x4" in data:
            transforms[sensor] = np.array(data["T_4x4"])

    if len(transforms) >= 2:
        print("\n  Cross-sensor chain check:")
        chain = CrossSensorChecker.check_chain_closure(transforms)
        print(CrossSensorChecker.summarize(chain))


def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print("  Calibration Validation")
    print(f"{'='*60}")

    if args.report:
        data = CalibrationYAML.load(args.report)
        validate_report(data)

    elif args.calib:
        data = CalibrationYAML.load(args.calib)
        validate_camera(data, args.images,
                         args.pattern_type,
                         tuple(args.pattern_size),
                         args.square_size)

    else:
        print("[ERROR] Provide --calib or --report.")
        sys.exit(1)

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
