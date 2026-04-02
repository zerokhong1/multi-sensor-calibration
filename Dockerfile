FROM ros:humble-ros-base

# System dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-opencv \
    python3-numpy \
    python3-scipy \
    ros-humble-cv-bridge \
    ros-humble-sensor-msgs-py \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY setup.py /workspace/multi_sensor_calibration/
WORKDIR /workspace/multi_sensor_calibration
RUN pip3 install --no-cache-dir \
    "numpy>=1.22" \
    "scipy>=1.9" \
    "opencv-python-headless>=4.7" \
    "open3d>=0.17" \
    "pyyaml>=6.0" \
    "pytest>=7.0" \
    "rosbags"

# Copy project
COPY . /workspace/multi_sensor_calibration/

# Source ROS2
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc

CMD ["/bin/bash"]
