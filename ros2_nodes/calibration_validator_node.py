#!/usr/bin/env python3
"""
ROS2 node: live calibration validation.

Subscribes to camera + LiDAR topics, projects LiDAR points onto the
image using a loaded T_CL, and publishes the overlay for visual inspection.

Usage::

    ros2 run multi_sensor_calibration calibration_validator_node \
        --ros-args -p calib_yaml:=/path/to/full_report.yaml
"""

import sys
import numpy as np
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, CameraInfo
from cv_bridge import CvBridge
import message_filters
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.core.transforms import SE3
from src.io.yaml_handler import CalibrationYAML


class CalibrationValidatorNode(Node):

    def __init__(self):
        super().__init__("calibration_validator")

        self.declare_parameter("calib_yaml",   "")
        self.declare_parameter("image_topic",  "/camera/image_raw")
        self.declare_parameter("lidar_topic",  "/lidar/points")
        self.declare_parameter("approx_slop",  0.05)
        self.declare_parameter("max_range",    20.0)

        calib_path = self.get_parameter("calib_yaml").value
        self.max_range = self.get_parameter("max_range").value

        # Load calibration
        self.K = self.D = self.T_CL = None
        if calib_path and Path(calib_path).exists():
            self._load_calib(calib_path)
        else:
            self.get_logger().warn("No calib_yaml provided; subscribing to CameraInfo.")
            self.create_subscription(CameraInfo, "/camera/camera_info",
                                     self._caminfo_cb, 1)

        self.bridge  = CvBridge()
        self._pub    = self.create_publisher(Image, "~/lidar_overlay", 10)

        img_sub = message_filters.Subscriber(
            self, Image, self.get_parameter("image_topic").value
        )
        lid_sub = message_filters.Subscriber(
            self, PointCloud2, self.get_parameter("lidar_topic").value
        )
        slop = self.get_parameter("approx_slop").value
        self._sync = message_filters.ApproximateTimeSynchronizer(
            [img_sub, lid_sub], queue_size=5, slop=slop
        )
        self._sync.registerCallback(self._callback)
        self.get_logger().info("CalibrationValidatorNode ready.")

    # ------------------------------------------------------------------ #

    def _load_calib(self, path: str):
        data = CalibrationYAML.load(path)
        if "camera_intrinsic" in data:
            cam = data["camera_intrinsic"]
            self.K = np.array(cam["K"])
            self.D = np.array(cam["D"])
        if "camera_lidar" in data:
            T = np.array(data["camera_lidar"].get("T_CL", np.eye(4)))
            self.T_CL = SE3.from_matrix(T if T.shape == (4,4)
                                         else np.eye(4))
        self.get_logger().info(f"Loaded calibration from {path}")

    def _caminfo_cb(self, msg: CameraInfo):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.D = np.array(msg.d)

    def _callback(self, img_msg: Image, pc_msg: PointCloud2):
        if self.K is None:
            return

        img   = self.bridge.imgmsg_to_cv2(img_msg, "bgr8")
        cloud = self._pc2_to_numpy(pc_msg)

        vis = img.copy()

        if self.T_CL is not None and cloud is not None and len(cloud) > 0:
            pts_cam = self.T_CL.transform_points(cloud[:, :3])
            valid   = pts_cam[:, 2] > 0.1
            pts_cam = pts_cam[valid]
            # Colour by depth
            depths  = pts_cam[:, 2]
            d_norm  = np.clip(depths / self.max_range, 0, 1)
            proj, _ = cv2.projectPoints(
                pts_cam, np.zeros(3), np.zeros(3), self.K, self.D
            )
            proj = proj.reshape(-1, 2).astype(int)
            h, w = img.shape[:2]
            for pt, dn in zip(proj, d_norm):
                if 0 <= pt[0] < w and 0 <= pt[1] < h:
                    color = self._depth_color(float(dn))
                    cv2.circle(vis, tuple(pt), 2, color, -1)

        out_msg = self.bridge.cv2_to_imgmsg(vis, "bgr8")
        out_msg.header = img_msg.header
        self._pub.publish(out_msg)

    @staticmethod
    def _depth_color(d: float):
        """Map normalised depth 0→1 to BGR rainbow."""
        h = int((1.0 - d) * 120)  # 120 = green, 0 = red
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(h / 360.0, 1.0, 1.0)
        return int(b*255), int(g*255), int(r*255)

    @staticmethod
    def _pc2_to_numpy(pc_msg: PointCloud2):
        try:
            from sensor_msgs_py import point_cloud2 as pc2
            pts = list(pc2.read_points(pc_msg, field_names=("x","y","z"),
                                        skip_nans=True))
            return np.array(pts, dtype=np.float32)
        except Exception:
            return None


def main(args=None):
    rclpy.init(args=args)
    node = CalibrationValidatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
