#!/usr/bin/env python3
"""
CLI: Camera intrinsic calibration from an image folder.

Usage::

    python scripts/calibrate_camera.py \
        --images /data/calib_images \
        --output /data/output \
        --pattern-size 9 6 \
        --square-size 0.025
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.intrinsic.camera_calibrator import CameraCalibrator
from src.validation.reprojection_checker import ReprojectionChecker
from src.io.export import CalibrationExporter
from src.io.yaml_handler import CalibrationYAML


def parse_args():
    p = argparse.ArgumentParser(description="Camera intrinsic calibration")
    p.add_argument("--images",        required=True,
                   help="Folder with calibration images")
    p.add_argument("--output",        default="output/camera",
                   help="Output directory")
    p.add_argument("--pattern-type",  default="checkerboard",
                   choices=["checkerboard","circles","asymmetric_circles"])
    p.add_argument("--pattern-size",  nargs=2, type=int, default=[9, 6],
                   metavar=("COLS", "ROWS"),
                   help="Number of inner corners (checkerboard) or dots")
    p.add_argument("--square-size",   type=float, default=0.025,
                   help="Square / circle spacing in metres")
    p.add_argument("--min-images",    type=int, default=15)
    p.add_argument("--min-quality",   type=float, default=0.3)
    p.add_argument("--fix-k3",       action="store_true")
    p.add_argument("--fix-aspect",   action="store_true")
    p.add_argument("--rational-model", action="store_true")
    p.add_argument("--filter-outliers", action="store_true",
                   help="Remove images with per-image error > 1.0 px and re-calibrate")
    p.add_argument("--visualize",    action="store_true",
                   help="Show per-image reprojection overlay")
    return p.parse_args()


def main():
    args = parse_args()
    out  = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Camera Intrinsic Calibration")
    print(f"{'='*60}")

    cal = CameraCalibrator(
        pattern_type  = args.pattern_type,
        pattern_size  = tuple(args.pattern_size),
        square_size   = args.square_size,
        min_images    = args.min_images,
        min_quality   = args.min_quality,
    )

    print(f"\n[1/4] Loading images from: {args.images}")
    n = cal.add_images_from_folder(args.images)
    print(f"       Accepted: {n} images")

    if n < args.min_images:
        print(f"[ERROR] Need at least {args.min_images} images (got {n}). Exiting.")
        sys.exit(1)

    # Coverage analysis
    cov = cal.analyze_coverage()
    print(f"\n[2/4] Coverage analysis")
    print(f"       Score: {cov['coverage_score']:.0%}")
    print(f"       {cov['recommendation']}")

    print("\n[3/4] Running calibration…")
    result = cal.calibrate(
        fix_aspect_ratio   = args.fix_aspect,
        rational_model     = args.rational_model,
        fix_k3             = args.fix_k3,
    )

    if args.filter_outliers:
        removed = cal.filter_outliers(max_per_image_error=1.0)
        if removed > 0:
            print(f"       Removed {removed} outlier images → re-calibrating…")
            result = cal.calibrate(
                fix_aspect_ratio   = args.fix_aspect,
                rational_model     = args.rational_model,
                fix_k3             = args.fix_k3,
            )

    K, D = result["K"], result["D"]
    print(f"\n       RMS error : {result['rms_error']:.4f} px")
    print(f"       Images    : {result['num_images']}")
    print(f"\n       K = [[{K[0,0]:.2f}, 0, {K[0,2]:.2f}],")
    print(f"            [0, {K[1,1]:.2f}, {K[1,2]:.2f}],")
    print(f"            [0, 0, 1]]")
    print(f"\n       D = {D.round(6).tolist()}")

    # Validation
    quality = ReprojectionChecker.check_camera_intrinsic(
        K, D,
        [d.object_points for d in cal.detections],
        [d.corners.reshape(-1, 1, 2).astype(np.float32) for d in cal.detections],
        result["rvecs"], result["tvecs"],
    )
    print(f"\n       Quality   : {quality['quality'].upper()}")
    print(f"       Mean err  : {quality['mean']:.4f} px")
    print(f"       95th pct  : {quality['percentile_95']:.4f} px")
    if quality["outlier_images"]:
        print(f"       Outlier images: {quality['outlier_images']}")

    # Export
    print(f"\n[4/4] Exporting results to: {out}")
    CalibrationExporter.to_orbslam3(result, str(out / "camera_orbslam3.yaml"))
    CalibrationExporter.to_kalibr_camchain(result, str(out / "camchain.yaml"))
    CalibrationExporter.to_ros2_camera_info(result, str(out / "camera_info.yaml"))
    CalibrationYAML.save({"camera_intrinsic": result},
                          str(out / "calibration.yaml"),
                          comment="Camera intrinsic calibration")

    # Optional visualisation
    if args.visualize:
        _visualize(cal, result, out)

    print(f"\n{'='*60}")
    print("  Done!")
    print(f"{'='*60}\n")


def _visualize(cal, result, out):
    vis_dir = out / "reprojection"
    vis_dir.mkdir(exist_ok=True)
    K, D = result["K"], result["D"]

    for i, det in enumerate(cal.detections):
        if det.image_path is None:
            continue
        img = cv2.imread(det.image_path)
        if img is None:
            continue
        proj, _ = cv2.projectPoints(
            det.object_points, result["rvecs"][i], result["tvecs"][i], K, D
        )
        for pt_gt, pt_proj in zip(det.corners, proj.reshape(-1, 2)):
            cv2.circle(img, tuple(pt_gt.astype(int)),   4, (0,   255, 0), -1)
            cv2.circle(img, tuple(pt_proj.astype(int)), 4, (0,   0, 255), -1)
            cv2.line(img,   tuple(pt_gt.astype(int)),
                             tuple(pt_proj.astype(int)),
                             (255, 0, 0), 1)
        fname = Path(det.image_path).stem + "_reproj.jpg"
        cv2.imwrite(str(vis_dir / fname), img)
    print(f"  Reprojection images saved to {vis_dir}")


if __name__ == "__main__":
    main()
