cmake_minimum_required(VERSION 3.8)
project(go2_driver)

# C++17 标准
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ============================================================================
# 查找依赖
# ============================================================================
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)

# unitree_go 提供 LowState、IMUState、MotorState 等消息定义
find_package(unitree_go QUIET)
if(NOT unitree_go_FOUND)
  message(FATAL_ERROR
    "\n"
    "==========================================================\n"
    "  ERROR: unitree_go package NOT found!\n"
    "  go2_driver requires unitree_go message definitions.\n"
    "  Please install unitree_go in your ROS2 workspace first.\n"
    "  See: https://github.com/unitreerobotics/unitree_ros2\n"
    "==========================================================\n"
  )
endif()

find_package(rosidl_default_generators REQUIRED)

# ============================================================================
# 消息生成
# ============================================================================
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/LegSensor.msg"
  DEPENDENCIES std_msgs unitree_go
)

# ============================================================================
# 驱动节点编译
# ============================================================================
add_executable(go2_driver_node src/go2_driver_node.cpp)

ament_target_dependencies(go2_driver_node
  rclcpp
  std_msgs
  unitree_go
)

# 让节点能使用本包生成的消息头文件
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")
target_link_libraries(go2_driver_node "${cpp_typesupport_target}")

# ============================================================================
# 安装
# ============================================================================
install(TARGETS go2_driver_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

# ============================================================================
# ament 包导出
# ============================================================================
ament_package()
