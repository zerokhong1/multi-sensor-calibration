#!/usr/bin/env python3
"""
CLI: Stereo camera calibration.

Assumes per-camera intrinsics have already been computed with calibrate_camera.py.

Usage::

    python scripts/calibrate_stereo.py \
        --left  /data/left_images  --left-calib  output/left/calibration.yaml \
        --right /data/right_images --right-calib output/right/calibration.yaml \
        --output output/stereo
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.extrinsic.stereo_calibrator import StereoCalibrator
from src.io.yaml_handler import CalibrationYAML
from src.io.export import CalibrationExporter


def parse_args():
    p = argparse.ArgumentParser(description="Stereo camera calibration")
    p.add_argument("--left",          required=True)
    p.add_argument("--right",         required=True)
    p.add_argument("--left-calib",    required=True,
                   help="Left camera calibration.yaml")
    p.add_argument("--right-calib",   required=True,
                   help="Right camera calibration.yaml")
    p.add_argument("--output",        default="output/stereo")
    p.add_argument("--pattern-type",  default="checkerboard")
    p.add_argument("--pattern-size",  nargs=2, type=int, default=[9, 6])
    p.add_argument("--square-size",   type=float, default=0.025)
    p.add_argument("--alpha",         type=float, default=0.0,
                   help="Free-scaling for rectification (0=no black borders)")
    return p.parse_args()


def main():
    args = parse_args()
    out  = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Stereo Camera Calibration")
    print(f"{'='*60}")

    # Load intrinsics
    left_data  = CalibrationYAML.load(args.left_calib)
    right_data = CalibrationYAML.load(args.right_calib)
    cam_l = left_data["camera_intrinsic"]
    cam_r = right_data["camera_intrinsic"]
    K_l, D_l = np.array(cam_l["K"]), np.array(cam_l["D"])
    K_r, D_r = np.array(cam_r["K"]), np.array(cam_r["D"])
    image_size = tuple(cam_l["image_size"])

    # Collect pairs
    print(f"\n[1/3] Loading stereo pairs…")
    cal = StereoCalibrator(
        pattern_type = args.pattern_type,
        pattern_size = tuple(args.pattern_size),
        square_size  = args.square_size,
    )
    import cv2
    left_imgs  = sorted(Path(args.left).glob("*.png"))  + \
                 sorted(Path(args.left).glob("*.jpg"))
    right_imgs = sorted(Path(args.right).glob("*.png")) + \
                 sorted(Path(args.right).glob("*.jpg"))

    accepted = 0
    for lp, rp in zip(left_imgs, right_imgs):
        l = cv2.imread(str(lp))
        r = cv2.imread(str(rp))
        if l is None or r is None:
            continue
        if cal.add_stereo_pair(l, r, paths=(str(lp), str(rp))):
            accepted += 1
    print(f"       Accepted pairs: {accepted}")

    # Calibrate
    print(f"\n[2/3] Running stereo calibration…")
    result = cal.calibrate(K_l, D_l, K_r, D_r, image_size, alpha=args.alpha)

    print(f"\n       RMS error         : {result['rms_error']:.4f} px")
    print(f"       Epipolar error     : {result['epipolar_error']:.4f} px")
    print(f"       Baseline           : {result['baseline']*100:.2f} cm")
    T = result["T"]
    print(f"       T_LR translation   : [{T[0]:.4f}, {T[1]:.4f}, {T[2]:.4f}] m")

    # Export
    print(f"\n[3/3] Exporting to {out}…")
    CalibrationExporter.to_orbslam3_stereo(
        cam_l, cam_r, result, str(out / "stereo_orbslam3.yaml")
    )
    full_result = {
        "camera_left"   : cam_l,
        "camera_right"  : cam_r,
        "stereo"        : result,
    }
    CalibrationYAML.save({"stereo": result}, str(out / "stereo_calibration.yaml"))

    print(f"\n{'='*60}")
    print("  Done!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
