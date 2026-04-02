#!/usr/bin/env python3
"""
CLI: Hand-eye calibration (AX=XB).

Data format expected::

    data_dir/
      sample_0000/
        image.png          # calibration board visible
        robot_pose.npy     # (4,4) T_base_gripper
        metadata.json      # optional
      sample_0001/
        ...

Usage::

    python scripts/calibrate_hand_eye.py \
        --data   /data/hand_eye_obs \
        --calib  output/camera/calibration.yaml \
        --output output/hand_eye \
        --method park
"""

import argparse
import cv2
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.extrinsic.hand_eye import HandEyeCalibrator
from src.core.feature_detector import PatternDetector
from src.io.yaml_handler import CalibrationYAML


def parse_args():
    p = argparse.ArgumentParser(description="Hand-eye calibration (AX=XB)")
    p.add_argument("--data",         required=True)
    p.add_argument("--calib",        required=True,
                   help="Camera calibration YAML")
    p.add_argument("--output",       default="output/hand_eye")
    p.add_argument("--pattern-type", default="checkerboard")
    p.add_argument("--pattern-size", nargs=2, type=int, default=[9, 6])
    p.add_argument("--square-size",  type=float, default=0.025)
    p.add_argument("--method",       default="all",
                   choices=["tsai","park","horaud","andreff","daniilidis","all"])
    p.add_argument("--eye-in-hand",  action="store_true", default=True)
    p.add_argument("--eye-to-hand",  dest="eye_in_hand", action="store_false")
    return p.parse_args()


def main():
    args = parse_args()
    out  = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("  Hand-Eye Calibration (AX=XB)")
    mode = "eye-in-hand" if args.eye_in_hand else "eye-to-hand"
    print(f"  Mode: {mode}")
    print(f"{'='*60}")

    # Camera intrinsics
    cam_data = CalibrationYAML.load(args.calib)
    cam      = cam_data["camera_intrinsic"]
    K = np.array(cam["K"])
    D = np.array(cam["D"])

    detector   = PatternDetector(
        args.pattern_type, tuple(args.pattern_size), args.square_size
    )
    calibrator = HandEyeCalibrator()

    print(f"\n[1/3] Loading observations from: {args.data}")
    data_dir = Path(args.data)
    obs_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    n_loaded = 0

    for obs_dir in obs_dirs:
        img_path  = obs_dir / "image.png"
        pose_path = obs_dir / "robot_pose.npy"
        if not img_path.exists() or not pose_path.exists():
            continue

        img     = cv2.imread(str(img_path))
        T_robot = np.load(str(pose_path))  # (4,4)

        det = detector.detect(img)
        if det is None:
            print(f"  Skipping {obs_dir.name}: pattern not detected")
            continue

        ok, rvec, tvec = cv2.solvePnP(
            det.object_points,
            det.corners.reshape(-1,1,2).astype(np.float32),
            K, D, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            print(f"  Skipping {obs_dir.name}: solvePnP failed")
            continue

        # Assemble T_camera_target
        R_cam, _ = cv2.Rodrigues(rvec)
        T_cam_target = np.eye(4)
        T_cam_target[:3, :3] = R_cam
        T_cam_target[:3, 3]  = tvec.flatten()

        calibrator.add_measurement(T_robot, T_cam_target)
        n_loaded += 1
        print(f"  Loaded {obs_dir.name}")

    print(f"\n  Total valid observations: {n_loaded}")
    print(f"  Coverage suggestion: {calibrator.suggest_next_pose()}")

    if n_loaded < calibrator.min_measurements:
        print(f"[ERROR] Need ≥ {calibrator.min_measurements} observations.")
        sys.exit(1)

    # Calibrate
    print(f"\n[2/3] Running calibration…")
    if args.method == "all":
        results = calibrator.calibrate_all_methods(eye_in_hand=args.eye_in_hand)
        print(f"\n  Method comparison:")
        for name in HandEyeCalibrator.METHODS:
            r = results.get(name, {})
            if "error" in r:
                print(f"    {name:12s}: FAILED — {r['error']}")
            else:
                print(
                    f"    {name:12s}: "
                    f"rot={r['rotation_consistency_error_deg']:.3f}°  "
                    f"trans={r['translation_consistency_error_m']*1000:.1f}mm"
                )
        best_name   = results.get("best_method", "?")
        best_result = results.get("best_result", {})
        print(f"\n  Best: {best_name}")
        final_result = best_result
    else:
        final_result = calibrator.calibrate(
            method=args.method, eye_in_hand=args.eye_in_hand
        )

    X = final_result["X"]
    print(f"\n  X = {X}")
    print(f"  Rot consistency : {final_result['rotation_consistency_error_deg']:.4f}°")
    print(f"  Trans consistency: {final_result['translation_consistency_error_m']*1000:.2f} mm")

    # Export
    print(f"\n[3/3] Exporting to {out}…")
    report = {
        "hand_eye": {
            "R"                              : final_result["R"].tolist(),
            "t"                              : final_result["t"].tolist(),
            "method"                         : str(final_result.get("method")),
            "rotation_consistency_error_deg" : final_result["rotation_consistency_error_deg"],
            "translation_consistency_error_m": final_result["translation_consistency_error_m"],
        }
    }
    CalibrationYAML.save(report, str(out / "hand_eye_calibration.yaml"))

    print(f"\n{'='*60}")
    print("  Done!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
