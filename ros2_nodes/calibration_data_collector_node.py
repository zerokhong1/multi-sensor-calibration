#!/usr/bin/env python3
"""
ROS2 node: collect synchronised calibration data from multiple sensors.

Modes:
  camera_only    – image only
  camera_lidar   – image + LiDAR (time-sync via ApproximateTimeSynchronizer)
  camera_imu     – image stream + IMU stream saved to bag
  full           – image + LiDAR + IMU

Usage::

    ros2 run multi_sensor_calibration calibration_data_collector_node \
        --ros-args -p output_dir:=/tmp/calib_data -p mode:=camera_lidar
"""

import cv2
import json
import numpy as np
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, Imu, CameraInfo
from cv_bridge import CvBridge
import message_filters


class CalibrationDataCollector(Node):

    def __init__(self):
        super().__init__("calibration_data_collector")

        # Parameters
        self.declare_parameter("output_dir", "/tmp/calibration_data")
        self.declare_parameter("mode", "camera_lidar")
        self.declare_parameter("num_samples", 20)
        self.declare_parameter("min_dt_between_samples", 1.0)  # seconds
        self.declare_parameter("image_topic",  "/camera/image_raw")
        self.declare_parameter("lidar_topic",  "/lidar/points")
        self.declare_parameter("imu_topic",    "/imu/data")
        self.declare_parameter("approx_slop",  0.05)  # seconds

        self.output_dir   = Path(self.get_parameter("output_dir").value)
        self.mode         = self.get_parameter("mode").value
        self.max_samples  = self.get_parameter("num_samples").value
        self.min_dt       = self.get_parameter("min_dt_between_samples").value

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bridge       = CvBridge()
        self.sample_count = 0
        self._last_save_time = 0.0

        self._setup_subscribers()

        self.get_logger().info(
            f"CalibrationDataCollector ready — mode={self.mode}, "
            f"output={self.output_dir}, target={self.max_samples} samples"
        )

    # ------------------------------------------------------------------ #

    def _setup_subscribers(self):
        img_topic   = self.get_parameter("image_topic").value
        lid_topic   = self.get_parameter("lidar_topic").value
        imu_topic   = self.get_parameter("imu_topic").value
        slop        = self.get_parameter("approx_slop").value

        if self.mode == "camera_only":
            self.create_subscription(Image, img_topic,
                                     self._image_callback, 10)

        elif self.mode == "camera_lidar":
            img_sub = message_filters.Subscriber(self, Image, img_topic)
            lid_sub = message_filters.Subscriber(self, PointCloud2, lid_topic)
            self._sync = message_filters.ApproximateTimeSynchronizer(
                [img_sub, lid_sub], queue_size=10, slop=slop
            )
            self._sync.registerCallback(self._camera_lidar_callback)

        elif self.mode == "camera_imu":
            self.create_subscription(Image, img_topic,
                                     self._image_callback, 10)
            self.create_subscription(Imu, imu_topic,
                                     self._imu_callback, 100)
            self._imu_buffer = []

        elif self.mode == "full":
            img_sub = message_filters.Subscriber(self, Image, img_topic)
            lid_sub = message_filters.Subscriber(self, PointCloud2, lid_topic)
            self._sync = message_filters.ApproximateTimeSynchronizer(
                [img_sub, lid_sub], queue_size=10, slop=slop
            )
            self._sync.registerCallback(self._camera_lidar_callback)
            self.create_subscription(Imu, imu_topic,
                                     self._imu_callback, 100)
            self._imu_buffer = []

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    # ------------------------------------------------------------------ #
    # Callbacks                                                            #
    # ------------------------------------------------------------------ #

    def _image_callback(self, img_msg: Image):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last_save_time < self.min_dt:
            return
        if self.sample_count >= self.max_samples:
            return

        cv_image = self.bridge.imgmsg_to_cv2(img_msg, "bgr8")
        self._save_sample(cv_image=cv_image, img_msg=img_msg)

    def _camera_lidar_callback(self, img_msg: Image, pc_msg: PointCloud2):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last_save_time < self.min_dt:
            return
        if self.sample_count >= self.max_samples:
            return

        cv_image = self.bridge.imgmsg_to_cv2(img_msg, "bgr8")
        cloud    = self._pc2_to_numpy(pc_msg)
        self._save_sample(cv_image=cv_image, cloud=cloud,
                          img_msg=img_msg, pc_msg=pc_msg)

    def _imu_callback(self, imu_msg: Imu):
        if hasattr(self, "_imu_buffer"):
            ts = (imu_msg.header.stamp.sec +
                  imu_msg.header.stamp.nanosec * 1e-9)
            self._imu_buffer.append({
                "ts"    : ts,
                "accel" : [imu_msg.linear_acceleration.x,
                            imu_msg.linear_acceleration.y,
                            imu_msg.linear_acceleration.z],
                "gyro"  : [imu_msg.angular_velocity.x,
                            imu_msg.angular_velocity.y,
                            imu_msg.angular_velocity.z],
            })

    # ------------------------------------------------------------------ #
    # Saving                                                               #
    # ------------------------------------------------------------------ #

    def _save_sample(self, cv_image=None, cloud=None,
                     img_msg=None, pc_msg=None):
        sample_dir = self.output_dir / f"sample_{self.sample_count:04d}"
        sample_dir.mkdir(exist_ok=True)

        if cv_image is not None:
            cv2.imwrite(str(sample_dir / "image.png"), cv_image)

        if cloud is not None:
            np.save(str(sample_dir / "cloud.npy"), cloud)

        meta: dict = {}
        if img_msg is not None:
            meta["timestamp_image"] = (img_msg.header.stamp.sec +
                                        img_msg.header.stamp.nanosec * 1e-9)
            meta["frame_id_image"]  = img_msg.header.frame_id
        if pc_msg is not None:
            meta["timestamp_lidar"] = (pc_msg.header.stamp.sec +
                                        pc_msg.header.stamp.nanosec * 1e-9)
            meta["frame_id_lidar"]  = pc_msg.header.frame_id

        (sample_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2)
        )

        self._last_save_time = self.get_clock().now().nanoseconds * 1e-9
        self.sample_count   += 1
        self.get_logger().info(
            f"Sample {self.sample_count}/{self.max_samples} saved → {sample_dir}"
        )

        if self.sample_count >= self.max_samples:
            self.get_logger().info("All samples collected! You can stop the node.")

    # ------------------------------------------------------------------ #
    # PointCloud2 → numpy                                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _pc2_to_numpy(pc_msg: PointCloud2) -> np.ndarray:
        """Extract XYZ from PointCloud2 into (N, 3) float32 array."""
        try:
            from sensor_msgs_py import point_cloud2 as pc2
            pts = list(pc2.read_points(pc_msg, field_names=("x","y","z"),
                                        skip_nans=True))
            return np.array(pts, dtype=np.float32)
        except ImportError:
            # Fallback: raw byte parsing (assumes XYZI or XYZ float32)
            import struct
            pts = []
            step = pc_msg.point_step
            for i in range(pc_msg.width * pc_msg.height):
                offset = i * step
                x, y, z = struct.unpack_from("fff", bytes(pc_msg.data), offset)
                if not any(np.isnan([x, y, z])):
                    pts.append([x, y, z])
            return np.array(pts, dtype=np.float32)


def main(args=None):
    rclpy.init(args=args)
    node = CalibrationDataCollector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
