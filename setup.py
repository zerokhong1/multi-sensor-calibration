from setuptools import setup, find_packages

setup(
    name="multi_sensor_calibration",
    version="1.0.0",
    description="Multi-sensor calibration pipeline for SLAM and sensor fusion",
    author="Thái",
    python_requires=">=3.10",
    packages=find_packages(exclude=["tests*", "docs*"]),
    install_requires=[
        "numpy>=1.22",
        "scipy>=1.9",
        "opencv-python>=4.7",
        "open3d>=0.17",
        "pyyaml>=6.0",
    ],
    extras_require={
        "ros2": [
            "rclpy",
            "cv_bridge",
            "sensor_msgs_py",
        ],
        "dev": [
            "pytest>=7.0",
            "pytest-cov",
        ],
    },
    entry_points={
        "console_scripts": [
            "calib-camera       = scripts.calibrate_camera:main",
            "calib-stereo       = scripts.calibrate_stereo:main",
            "calib-camera-lidar = scripts.calibrate_camera_lidar:main",
            "calib-hand-eye     = scripts.calibrate_hand_eye:main",
            "calib-camera-imu   = scripts.calibrate_camera_imu:main",
            "calib-pipeline     = scripts.run_full_pipeline:main",
            "calib-validate     = scripts.validate_calibration:main",
        ]
    },
)
