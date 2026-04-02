cmake_minimum_required(VERSION 3.8)
project(multi_sensor_calibration)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)

# Install Python package
ament_python_install_package(${PROJECT_NAME})

# Install scripts
install(PROGRAMS
  scripts/calibrate_camera.py
  scripts/calibrate_stereo.py
  scripts/calibrate_camera_lidar.py
  scripts/calibrate_camera_imu.py
  scripts/calibrate_hand_eye.py
  scripts/run_full_pipeline.py
  scripts/validate_calibration.py
  DESTINATION lib/${PROJECT_NAME}
)

# Install ROS2 nodes
install(PROGRAMS
  ros2_nodes/calibration_data_collector_node.py
  ros2_nodes/live_calibration_node.py
  ros2_nodes/calibration_validator_node.py
  DESTINATION lib/${PROJECT_NAME}
)

# Install config files
install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_transforms    tests/test_transforms.py)
  ament_add_pytest_test(test_camera        tests/test_camera_calibrator.py)
  ament_add_pytest_test(test_hand_eye      tests/test_hand_eye.py)
  ament_add_pytest_test(test_integration   tests/test_integration.py)
endif()

ament_package()
