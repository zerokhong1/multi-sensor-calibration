#!/usr/bin/env python3
"""
ROS2 node: live camera intrinsic calibration with real-time feedback.

Subscribes to an image topic, detects the calibration pattern in real time,
accumulates frames, and runs calibration on demand (service call or key press).

Usage::

    ros2 run multi_sensor_calibration live_calibration_node \
        --ros-args -p image_topic:=/camera/image_raw
"""

import cv2
import numpy as np
import sys
import threading
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger
from cv_bridge import CvBridge

# Allow running from project root without install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.intrinsic.camera_calibrator import CameraCalibrator


class LiveCalibrationNode(Node):

    def __init__(self):
        super().__init__("live_calibration_node")

        self.declare_parameter("image_topic",   "/camera/image_raw")
        self.declare_parameter("output_dir",    "/tmp/live_calib")
        self.declare_parameter("pattern_type",  "checkerboard")
        self.declare_parameter("pattern_cols",  9)
        self.declare_parameter("pattern_rows",  6)
        self.declare_parameter("square_size",   0.025)
        self.declare_parameter("min_images",    20)
        self.declare_parameter("show_window",   True)

        topic       = self.get_parameter("image_topic").value
        self.output = Path(self.get_parameter("output_dir").value)
        self.output.mkdir(parents=True, exist_ok=True)
        show        = self.get_parameter("show_window").value

        self.calibrator = CameraCalibrator(
            pattern_type  = self.get_parameter("pattern_type").value,
            pattern_size  = (self.get_parameter("pattern_cols").value,
                              self.get_parameter("pattern_rows").value),
            square_size   = self.get_parameter("square_size").value,
            min_images    = self.get_parameter("min_images").value,
        )
        self.bridge  = CvBridge()
        self._lock   = threading.Lock()
        self._result = None

        self.create_subscription(Image, topic, self._image_cb, 10)

        # Service: call to trigger calibration
        self.create_service(Trigger, "~/calibrate", self._calibrate_srv)

        self.get_logger().info(
            f"LiveCalibrationNode ready on {topic}. "
            f"Call ~/calibrate service or press 'c' in the preview window."
        )

        if show:
            threading.Thread(target=self._window_loop, daemon=True).start()

    # ------------------------------------------------------------------ #

    def _image_cb(self, msg: Image):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self._lock:
            accepted = self.calibrator.add_image(img.copy())
            n        = len(self.calibrator.detections)

        if accepted:
            self.get_logger().info(f"Pattern detected — {n} images collected")
        self._last_img = img

    def _calibrate_srv(self, request, response):
        try:
            with self._lock:
                result = self.calibrator.calibrate()
            self._result = result
            self._save_result(result)
            response.success = True
            response.message = (
                f"Calibration done: RMS={result['rms_error']:.4f} px, "
                f"n={result['num_images']} images"
            )
            self.get_logger().info(response.message)
        except Exception as exc:
            response.success = False
            response.message = str(exc)
            self.get_logger().error(str(exc))
        return response

    def _save_result(self, result):
        import yaml
        K = result["K"]
        D = result["D"]
        w, h = result["image_size"]
        data = {
            "camera_matrix": {"rows": 3, "cols": 3,
                               "data": K.flatten().tolist()},
            "distortion_coefficients": {"rows": 1, "cols": len(D),
                                         "data": D.tolist()},
            "image_width" : w,
            "image_height": h,
            "rms_error"   : float(result["rms_error"]),
        }
        out = self.output / "camera_calibration.yaml"
        with open(out, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
        self.get_logger().info(f"Saved calibration → {out}")

    def _window_loop(self):
        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
        while rclpy.ok():
            if hasattr(self, "_last_img"):
                img = self._last_img.copy()
                with self._lock:
                    n = len(self.calibrator.detections)
                cv2.putText(img, f"Images: {n}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                if self._result:
                    rms = self._result["rms_error"]
                    cv2.putText(img, f"RMS: {rms:.4f} px", (20, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 2)
                cv2.imshow("Calibration", img)

            key = cv2.waitKey(30) & 0xFF
            if key == ord("c"):
                # Trigger calibration from window
                req, resp = Trigger.Request(), Trigger.Response()
                self._calibrate_srv(req, resp)
            elif key == ord("q"):
                break
        cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = LiveCalibrationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
