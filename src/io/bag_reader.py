"""ROS2 bag reader (mcap / sqlite3) — requires rosbag2_py or rosbags."""

from pathlib import Path
from typing import Iterator, Tuple, Dict, Any, List, Optional
import numpy as np


class ROS2BagReader:
    """
    Iterate over messages in a ROS2 bag file.

    Supports:
      - rosbag2_py (ROS2 Humble+) — native Python bindings.
      - rosbags    (pip install rosbags) — no ROS install required.

    Usage::

        reader = ROS2BagReader('/path/to/bag')
        for topic, msg, t_ns in reader.read(['/camera/image_raw', '/imu/data']):
            ...
    """

    def __init__(self, bag_path: str):
        self.bag_path = Path(bag_path)
        self._backend = self._detect_backend()

    def _detect_backend(self) -> str:
        try:
            import rosbag2_py  # noqa
            return "rosbag2_py"
        except ImportError:
            pass
        try:
            from rosbags.rosbag2 import Reader  # noqa
            return "rosbags"
        except ImportError:
            pass
        raise ImportError(
            "No ROS2 bag backend found. "
            "Install rosbag2_py (ROS2) or 'pip install rosbags'."
        )

    # ------------------------------------------------------------------ #
    # High-level iterators                                                 #
    # ------------------------------------------------------------------ #

    def read(self, topics: Optional[List[str]] = None
             ) -> Iterator[Tuple[str, Any, int]]:
        """
        Yield (topic, message, timestamp_ns) for all selected topics.

        Args:
            topics: list of topic names to include (None = all topics).
        """
        if self._backend == "rosbag2_py":
            yield from self._read_rosbag2_py(topics)
        else:
            yield from self._read_rosbags(topics)

    def get_topics(self) -> Dict[str, str]:
        """Return {topic_name: message_type} dict."""
        if self._backend == "rosbag2_py":
            return self._topics_rosbag2_py()
        return self._topics_rosbags()

    # ------------------------------------------------------------------ #
    # rosbag2_py backend                                                   #
    # ------------------------------------------------------------------ #

    def _read_rosbag2_py(self, topics):
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        import rosidl_runtime_py.utilities as rutils

        storage_options = rosbag2_py.StorageOptions(
            uri=str(self.bag_path), storage_id="mcap"
        )
        converter_options = rosbag2_py.ConverterOptions("", "")
        reader = rosbag2_py.SequentialReader()
        reader.open(storage_options, converter_options)

        topic_types = reader.get_all_topics_and_types()
        type_map    = {t.name: t.type for t in topic_types}

        filter_ = rosbag2_py.StorageFilter()
        if topics:
            filter_.topics = topics
        reader.set_filter(filter_)

        while reader.has_next():
            topic, data, t_ns = reader.read_next()
            msg_type = rutils.get_message(type_map[topic])
            msg      = deserialize_message(data, msg_type)
            yield topic, msg, t_ns

    def _topics_rosbag2_py(self) -> Dict[str, str]:
        import rosbag2_py
        storage_options = rosbag2_py.StorageOptions(
            uri=str(self.bag_path), storage_id="mcap"
        )
        converter_options = rosbag2_py.ConverterOptions("", "")
        reader = rosbag2_py.SequentialReader()
        reader.open(storage_options, converter_options)
        return {t.name: t.type
                for t in reader.get_all_topics_and_types()}

    # ------------------------------------------------------------------ #
    # rosbags backend                                                      #
    # ------------------------------------------------------------------ #

    def _read_rosbags(self, topics):
        from rosbags.rosbag2 import Reader
        from rosbags.serde import deserialize_cdr

        with Reader(str(self.bag_path)) as reader:
            connections = (
                reader.connections
                if topics is None
                else [c for c in reader.connections
                      if c.topic in topics]
            )
            for conn, t_ns, rawdata in reader.messages(connections=connections):
                msg = deserialize_cdr(rawdata, conn.msgtype)
                yield conn.topic, msg, t_ns

    def _topics_rosbags(self) -> Dict[str, str]:
        from rosbags.rosbag2 import Reader
        with Reader(str(self.bag_path)) as reader:
            return {c.topic: c.msgtype for c in reader.connections}

    # ------------------------------------------------------------------ #
    # Convenience extractors                                               #
    # ------------------------------------------------------------------ #

    def extract_images(self, topic: str) -> Iterator[Tuple[np.ndarray, int]]:
        """Yield (bgr_image, timestamp_ns) from an Image topic."""
        import cv2
        try:
            from cv_bridge import CvBridge
            bridge = CvBridge()
        except ImportError:
            bridge = None

        for t, msg, ts in self.read([topic]):
            if bridge is not None:
                img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            else:
                # Manual decode for compressed images
                data = np.frombuffer(msg.data, dtype=np.uint8)
                img  = cv2.imdecode(data, cv2.IMREAD_COLOR)
            yield img, ts

    def extract_imu(self, topic: str
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract all IMU data from a topic.

        Returns (timestamps_s, accel_Nx3, gyro_Nx3).
        """
        stamps, accels, gyros = [], [], []
        for _, msg, ts in self.read([topic]):
            stamps.append(ts * 1e-9)
            accels.append([msg.linear_acceleration.x,
                           msg.linear_acceleration.y,
                           msg.linear_acceleration.z])
            gyros.append([msg.angular_velocity.x,
                          msg.angular_velocity.y,
                          msg.angular_velocity.z])
        return (np.array(stamps),
                np.array(accels),
                np.array(gyros))
