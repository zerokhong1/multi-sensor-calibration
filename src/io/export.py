"""Export calibration results to downstream formats."""

import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any
from datetime import datetime


class CalibrationExporter:
    """
    Export calibration results to multiple downstream formats:
      - ORB-SLAM3 YAML
      - Kalibr camchain YAML
      - ROS2 CameraInfo YAML
      - Full pipeline report YAML
    """

    # ------------------------------------------------------------------ #
    # ORB-SLAM3                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def to_orbslam3(calib: Dict[str, Any], output_path: str,
                    fps: int = 30, rgb: int = 1):
        """Write camera calibration in ORB-SLAM3 YAML format."""
        K = calib["K"]
        D = calib["D"]
        w, h = calib["image_size"]

        d = D if len(D) >= 5 else np.pad(D, (0, 5 - len(D)))

        content = (
            "%YAML:1.0\n"
            "---\n\n"
            "Camera.type: \"PinHole\"\n"
            f"Camera.fx: {K[0,0]:.8f}\n"
            f"Camera.fy: {K[1,1]:.8f}\n"
            f"Camera.cx: {K[0,2]:.8f}\n"
            f"Camera.cy: {K[1,2]:.8f}\n\n"
            f"Camera.k1: {d[0]:.8f}\n"
            f"Camera.k2: {d[1]:.8f}\n"
            f"Camera.p1: {d[2]:.8f}\n"
            f"Camera.p2: {d[3]:.8f}\n"
            f"Camera.k3: {d[4]:.8f}\n\n"
            f"Camera.width:  {w}\n"
            f"Camera.height: {h}\n"
            f"Camera.fps:    {fps}\n"
            f"Camera.RGB:    {rgb}\n"
        )
        Path(output_path).write_text(content)
        print(f"[Export] ORB-SLAM3 YAML → {output_path}")

    # ------------------------------------------------------------------ #
    # ORB-SLAM3 stereo                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def to_orbslam3_stereo(calib_left: Dict, calib_right: Dict,
                            stereo_result: Dict, output_path: str,
                            fps: int = 30):
        """Write stereo calibration in ORB-SLAM3 format."""
        Kl = calib_left["K"]
        Dl = calib_left["D"]
        Kr = calib_right["K"]
        Dr = calib_right["D"]
        w, h = calib_left["image_size"]
        R  = stereo_result["R"]
        T  = stereo_result["T"]

        R1 = stereo_result["R1"]
        R2 = stereo_result["R2"]
        P1 = stereo_result["P1"]
        P2 = stereo_result["P2"]
        Q  = stereo_result["Q"]

        def mat2str(M):
            rows = "; ".join(
                ", ".join(f"{v:.8f}" for v in row)
                for row in M
            )
            return f"[{rows}]"

        content = (
            "%YAML:1.0\n---\n\n"
            f"Camera.fx: {Kl[0,0]:.8f}\n"
            f"Camera.fy: {Kl[1,1]:.8f}\n"
            f"Camera.cx: {Kl[0,2]:.8f}\n"
            f"Camera.cy: {Kl[1,2]:.8f}\n\n"
            f"Camera.k1: {Dl[0]:.8f}\n"
            f"Camera.k2: {Dl[1]:.8f}\n"
            f"Camera.p1: {Dl[2]:.8f}\n"
            f"Camera.p2: {Dl[3]:.8f}\n\n"
            f"Camera.width:  {w}\n"
            f"Camera.height: {h}\n"
            f"Camera.fps:    {fps}\n\n"
            f"Camera.bf: {abs(P2[0,3]):.8f}\n\n"
            f"LEFT.K:  !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: {Kl.flatten().tolist()}\n\n"
            f"RIGHT.K: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: {Kr.flatten().tolist()}\n\n"
            f"LEFT.D:  !!opencv-matrix\n   rows: 1\n   cols: 5\n   dt: d\n"
            f"   data: {list(Dl[:5].tolist())}\n\n"
            f"RIGHT.D: !!opencv-matrix\n   rows: 1\n   cols: 5\n   dt: d\n"
            f"   data: {list(Dr[:5].tolist())}\n\n"
            f"LEFT.R:  !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: {R1.flatten().tolist()}\n\n"
            f"RIGHT.R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: {R2.flatten().tolist()}\n\n"
            f"LEFT.P:  !!opencv-matrix\n   rows: 3\n   cols: 4\n   dt: d\n   data: {P1.flatten().tolist()}\n\n"
            f"RIGHT.P: !!opencv-matrix\n   rows: 3\n   cols: 4\n   dt: d\n   data: {P2.flatten().tolist()}\n\n"
            f"Q: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: d\n   data: {Q.flatten().tolist()}\n"
        )
        Path(output_path).write_text(content)
        print(f"[Export] ORB-SLAM3 stereo YAML → {output_path}")

    # ------------------------------------------------------------------ #
    # Kalibr camchain                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def to_kalibr_camchain(calib: Dict[str, Any], output_path: str,
                            topic: str = "/camera/image_raw"):
        """Export camera intrinsics in Kalibr camchain.yaml format."""
        K  = calib["K"]
        D  = calib["D"]
        w, h = calib["image_size"]

        data = {
            "cam0": {
                "camera_model"       : "pinhole",
                "distortion_model"   : "radtan",
                "intrinsics"         : [float(K[0,0]), float(K[1,1]),
                                         float(K[0,2]), float(K[1,2])],
                "distortion_coeffs"  : D[:4].tolist(),
                "resolution"         : [w, h],
                "rostopic"           : topic,
            }
        }
        with open(output_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        print(f"[Export] Kalibr camchain → {output_path}")

    # ------------------------------------------------------------------ #
    # ROS2 CameraInfo                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def to_ros2_camera_info(calib: Dict[str, Any], output_path: str,
                             camera_name: str = "camera"):
        """Export in ROS2 camera_calibration CameraInfo format."""
        K  = calib["K"]
        D  = calib["D"]
        w, h = calib["image_size"]

        data = {
            "image_width"     : int(w),
            "image_height"    : int(h),
            "camera_name"     : camera_name,
            "camera_matrix"   : {
                "rows": 3, "cols": 3,
                "data": K.flatten().tolist()
            },
            "distortion_model": "plumb_bob",
            "distortion_coefficients": {
                "rows": 1, "cols": int(len(D)),
                "data": D.tolist()
            },
            "rectification_matrix": {
                "rows": 3, "cols": 3,
                "data": np.eye(3).flatten().tolist()
            },
            "projection_matrix": {
                "rows": 3, "cols": 4,
                "data": np.hstack([K, np.zeros((3, 1))]).flatten().tolist()
            },
        }
        with open(output_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        print(f"[Export] ROS2 CameraInfo → {output_path}")

    # ------------------------------------------------------------------ #
    # Full pipeline report                                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def to_full_calibration_report(all_results: Dict[str, Any],
                                    output_path: str):
        """Export comprehensive calibration report."""
        report: Dict[str, Any] = {
            "calibration_date" : datetime.now().isoformat(timespec="seconds"),
            "pipeline_version" : "1.0.0",
            "results"          : {},
        }

        for sensor_pair, result in all_results.items():
            entry: Dict[str, Any] = {
                "success"  : result.get("success", True),
                "rms_error": float(result.get("rms_error", -1.0)),
                "method"   : str(result.get("method", "unknown")),
            }

            # Serialise transformation matrix
            for key in ("R", "T", "t"):
                if key in result and isinstance(result[key], np.ndarray):
                    if key == "R":
                        T4 = np.eye(4)
                        T4[:3, :3] = result["R"]
                        if "t" in result:
                            T4[:3, 3] = result["t"]
                        entry["T_4x4"] = T4.tolist()
                    break

            # Camera intrinsics
            if "K" in result:
                entry["K"] = result["K"].tolist()
            if "D" in result:
                entry["D"] = np.asarray(result["D"]).tolist()
            if "image_size" in result:
                entry["image_size"] = list(result["image_size"])

            report["results"][sensor_pair] = entry

        with open(output_path, "w") as f:
            yaml.dump(report, f, default_flow_style=False, sort_keys=False)
        print(f"[Export] Full report → {output_path}")

    # ------------------------------------------------------------------ #
    # VINS-Mono / VINS-Fusion                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def to_vins(calib_camera: Dict, T_CI: np.ndarray,
                imu_results: Dict, output_path: str):
        """Export VINS-Mono compatible config."""
        K  = calib_camera["K"]
        D  = calib_camera["D"]
        w, h = calib_camera["image_size"]

        data = {
            "model_type"   : "PINHOLE",
            "camera_name"  : "camera",
            "image_width"  : int(w),
            "image_height" : int(h),
            "distortion_parameters": {
                "k1": float(D[0]), "k2": float(D[1]),
                "p1": float(D[2]), "p2": float(D[3]),
            },
            "projection_parameters": {
                "fx": float(K[0,0]), "fy": float(K[1,1]),
                "cx": float(K[0,2]), "cy": float(K[1,2]),
            },
            "body_T_cam0": {
                "rows": 4, "cols": 4, "dt": "d",
                "data": T_CI.flatten().tolist()
            },
        }
        if imu_results:
            am = imu_results.get("accel_mean", {})
            gm = imu_results.get("gyro_mean", {})
            data["acc_n"]  = float(am.get("white_noise", 0.1))
            data["gyr_n"]  = float(gm.get("white_noise", 0.01))
            data["acc_w"]  = float(am.get("random_walk", 0.001))
            data["gyr_w"]  = float(gm.get("random_walk", 0.0001))

        with open(output_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        print(f"[Export] VINS config → {output_path}")
