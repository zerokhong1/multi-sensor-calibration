#!/usr/bin/env python3
"""
CLI: Full multi-sensor calibration pipeline.

Config YAML example::

    output_dir: /data/calib_output

    sensors:
      camera:
        image_folder:  /data/camera_images
        pattern_type:  checkerboard
        pattern_size:  [9, 6]
        square_size:   0.025

    extrinsics:
      camera_lidar:
        data_dir: /data/camera_lidar_obs
        method:   plane_based
      hand_eye:
        data_dir: /data/hand_eye_obs
        method:   all
        eye_in_hand: true

Usage::

    python scripts/run_full_pipeline.py --config config/pipeline.yaml
"""

import argparse
import yaml
import sys
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.intrinsic.camera_calibrator import CameraCalibrator
from src.extrinsic.stereo_calibrator import StereoCalibrator
from src.extrinsic.camera_lidar import CameraLiDARCalibrator
from src.extrinsic.hand_eye import HandEyeCalibrator
from src.validation.reprojection_checker import ReprojectionChecker
from src.validation.cross_sensor_checker import CrossSensorChecker
from src.io.export import CalibrationExporter
from src.io.yaml_handler import CalibrationYAML


SEPARATOR = "=" * 60


def parse_args():
    p = argparse.ArgumentParser(description="Full multi-sensor calibration pipeline")
    p.add_argument("--config", required=True, help="Pipeline config YAML")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def run_pipeline(config: dict, verbose: bool = False):
    print(SEPARATOR)
    print("  Multi-Sensor Calibration Pipeline")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEPARATOR)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {}
    step = 1

    # ------------------------------------------------------------------ #
    # Step: Camera intrinsic                                               #
    # ------------------------------------------------------------------ #
    cam_cfg = config.get("sensors", {}).get("camera")
    if cam_cfg:
        print(f"\n[{step}] Camera Intrinsic Calibration")
        step += 1

        cal = CameraCalibrator(
            pattern_type = cam_cfg.get("pattern_type", "checkerboard"),
            pattern_size = tuple(cam_cfg["pattern_size"]),
            square_size  = cam_cfg["square_size"],
            min_images   = cam_cfg.get("min_images", 15),
        )
        n = cal.add_images_from_folder(cam_cfg["image_folder"])
        print(f"   Accepted {n} images")

        cov = cal.analyze_coverage()
        print(f"   Coverage: {cov['coverage_score']:.0%} — {cov['recommendation']}")

        cam_result = cal.calibrate()
        results["camera_intrinsic"] = cam_result

        quality = ReprojectionChecker.check_camera_intrinsic(
            cam_result["K"], cam_result["D"],
            [d.object_points for d in cal.detections],
            [d.corners.reshape(-1,1,2).astype(np.float32) for d in cal.detections],
            cam_result["rvecs"], cam_result["tvecs"],
        )
        print(f"   RMS: {cam_result['rms_error']:.4f} px  [{quality['quality'].upper()}]")

        cam_out = output_dir / "camera"
        cam_out.mkdir(exist_ok=True)
        CalibrationExporter.to_orbslam3(cam_result, str(cam_out / "camera_orbslam3.yaml"))
        CalibrationExporter.to_ros2_camera_info(cam_result, str(cam_out / "camera_info.yaml"))
        CalibrationExporter.to_kalibr_camchain(cam_result, str(cam_out / "camchain.yaml"))
        CalibrationYAML.save({"camera_intrinsic": cam_result},
                              str(cam_out / "calibration.yaml"))

    # ------------------------------------------------------------------ #
    # Step: Camera-LiDAR extrinsic                                         #
    # ------------------------------------------------------------------ #
    cl_cfg = config.get("extrinsics", {}).get("camera_lidar")
    if cl_cfg and "camera_intrinsic" in results:
        print(f"\n[{step}] Camera-LiDAR Extrinsic Calibration")
        step += 1

        from src.core.feature_detector import PatternDetector
        import cv2

        cam      = results["camera_intrinsic"]
        K, D     = cam["K"], cam["D"]
        detector = PatternDetector(
            cam_cfg.get("pattern_type", "checkerboard"),
            tuple(cam_cfg["pattern_size"]), cam_cfg["square_size"]
        )
        cl_cal   = CameraLiDARCalibrator()

        data_dir = Path(cl_cfg["data_dir"])
        for obs_dir in sorted([d for d in data_dir.iterdir() if d.is_dir()]):
            img_p   = obs_dir / "image.png"
            cld_p   = obs_dir / "cloud.npy"
            if not img_p.exists() or not cld_p.exists():
                continue
            img   = cv2.imread(str(img_p))
            cloud = np.load(str(cld_p))[:, :3]
            det   = detector.detect(img)
            if det is None:
                continue
            ok, rvec, tvec = cv2.solvePnP(
                det.object_points,
                det.corners.reshape(-1,1,2).astype(np.float32),
                K, D, flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue
            cl_cal.add_observation(rvec, tvec, cloud)

        cl_result = cl_cal.calibrate(method=cl_cfg.get("method", "plane_based"))
        results["camera_lidar"] = cl_result
        print(f"   RMS: {cl_result['rms_error']*100:.2f} cm")

        cl_out = output_dir / "camera_lidar"
        cl_out.mkdir(exist_ok=True)
        CalibrationYAML.save(
            {"camera_lidar": {
                "R": cl_result["R"].tolist(),
                "t": cl_result["t"].tolist(),
                "rms_error": cl_result["rms_error"],
            }},
            str(cl_out / "calibration.yaml"),
        )

    # ------------------------------------------------------------------ #
    # Step: Hand-eye                                                        #
    # ------------------------------------------------------------------ #
    he_cfg = config.get("extrinsics", {}).get("hand_eye")
    if he_cfg and "camera_intrinsic" in results:
        print(f"\n[{step}] Hand-Eye Calibration (AX=XB)")
        step += 1

        import cv2
        cam      = results["camera_intrinsic"]
        K, D     = cam["K"], cam["D"]
        detector = PatternDetector(
            cam_cfg.get("pattern_type", "checkerboard"),
            tuple(cam_cfg["pattern_size"]), cam_cfg["square_size"]
        )
        he_cal = HandEyeCalibrator()

        data_dir = Path(he_cfg["data_dir"])
        for obs_dir in sorted([d for d in data_dir.iterdir() if d.is_dir()]):
            img_p   = obs_dir / "image.png"
            pose_p  = obs_dir / "robot_pose.npy"
            if not img_p.exists() or not pose_p.exists():
                continue
            img     = cv2.imread(str(img_p))
            T_robot = np.load(str(pose_p))
            det     = detector.detect(img)
            if det is None:
                continue
            ok, rvec, tvec = cv2.solvePnP(
                det.object_points,
                det.corners.reshape(-1,1,2).astype(np.float32),
                K, D, flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue
            R_cam, _ = cv2.Rodrigues(rvec)
            T_ct = np.eye(4)
            T_ct[:3,:3] = R_cam
            T_ct[:3, 3] = tvec.flatten()
            he_cal.add_measurement(T_robot, T_ct)

        eye_in_hand = he_cfg.get("eye_in_hand", True)
        method      = he_cfg.get("method", "all")
        if method == "all":
            he_results = he_cal.calibrate_all_methods(eye_in_hand=eye_in_hand)
            best = he_results.get("best_result", {})
        else:
            best = he_cal.calibrate(method=method, eye_in_hand=eye_in_hand)

        results["hand_eye"] = best
        print(f"   Method: {best.get('method', '?')}")
        print(f"   Rot consistency : {best.get('rotation_consistency_error_deg', 0):.3f}°")
        print(f"   Trans consistency: {best.get('translation_consistency_error_m', 0)*1000:.1f} mm")

        he_out = output_dir / "hand_eye"
        he_out.mkdir(exist_ok=True)
        CalibrationYAML.save(
            {"hand_eye": {
                "R": best["R"].tolist(),
                "t": best["t"].tolist(),
                "method": str(best.get("method")),
            }},
            str(he_out / "calibration.yaml"),
        )

    # ------------------------------------------------------------------ #
    # Step: Cross-sensor validation                                         #
    # ------------------------------------------------------------------ #
    print(f"\n[{step}] Cross-Sensor Validation")
    transforms = {}
    if "camera_lidar" in results and "camera_intrinsic" in results:
        T = np.eye(4)
        T[:3,:3] = results["camera_lidar"]["R"]
        T[:3, 3] = results["camera_lidar"]["t"]
        transforms["T_cam_lidar"] = T
    # (extend with more transforms as available)

    if transforms:
        chain_results = CrossSensorChecker.check_chain_closure(transforms)
        print(CrossSensorChecker.summarize(chain_results))

    # ------------------------------------------------------------------ #
    # Full report                                                           #
    # ------------------------------------------------------------------ #
    CalibrationExporter.to_full_calibration_report(
        results, str(output_dir / "full_report.yaml")
    )

    print(f"\n{SEPARATOR}")
    print("  Calibration Complete!")
    print(f"  Results saved → {output_dir}")
    print(SEPARATOR + "\n")

    return results


def main():
    args   = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    run_pipeline(config, verbose=args.verbose)


if __name__ == "__main__":
    main()
