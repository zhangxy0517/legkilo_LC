cmake_minimum_required(VERSION 3.5)
project(legkilo)

set(CMAKE_BUILD_TYPE "Release") 

message(INFO "CMake build type:  ${CMAKE_BUILD_TYPE}")

add_definitions(-DROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/\")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(APPLE)
  # macOS: Apple Clang 不支持 -ggdb 和 -pthread
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fexceptions -g")
else()
  # Linux: GCC 保持原有选项
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -fexceptions -ggdb")
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${CMAKE_CXX_FLAGS} -Wall")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS}")

find_program(SCCACHE_PROGRAM sccache)
if(SCCACHE_PROGRAM)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}")
  message(STATUS "Using sccache: ${SCCACHE_PROGRAM}")
else()
  find_program(CCACHE_PROGRAM ccache)
  if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    message(STATUS "Using ccache: ${CCACHE_PROGRAM}")
  endif()
endif()

list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)

message(INFO "Current CPU architecture: ${CMAKE_SYSTEM_PROCESSOR}")
include(ProcessorCount)
ProcessorCount(CPU_N)
message(INFO "Processer number:  ${CPU_N}")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Glog REQUIRED)
find_package(small_gicp REQUIRED)
find_package(go2_driver QUIET)
if(go2_driver_FOUND)
  message(STATUS "go2_driver found, enabling kinematic support")
  add_definitions(-DHAS_GO2_DRIVER)
else()
  message(STATUS "go2_driver NOT found, kinematic support disabled (only_imu_use mode)")
endif()
# GTSAM 条件查找：用于回环检测后端优化
find_package(GTSAM QUIET)
if(GTSAM_FOUND)
  message(STATUS "GTSAM found, enabling loop closure support")
  add_definitions(-DHAS_GTSAM)
else()
  message(STATUS "GTSAM NOT found, loop closure support disabled")
endif()

# OpenMP 条件查找：用于点云处理并行化加速
# macOS: Apple Clang 不内置 OpenMP，需通过 Homebrew libomp 提供
if(APPLE)
  execute_process(COMMAND brew --prefix libomp
    OUTPUT_VARIABLE HOMEBREW_LIBOMP_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE BREW_LIBOMP_RESULT)
  if(BREW_LIBOMP_RESULT EQUAL 0 AND EXISTS "${HOMEBREW_LIBOMP_PREFIX}")
    set(OpenMP_ROOT "${HOMEBREW_LIBOMP_PREFIX}")
    # Apple Clang 需要显式指定 OpenMP 编译器和链接器标志
    set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${HOMEBREW_LIBOMP_PREFIX}/include")
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${HOMEBREW_LIBOMP_PREFIX}/include")
    set(OpenMP_C_LIB_NAMES "omp")
    set(OpenMP_CXX_LIB_NAMES "omp")
    set(OpenMP_omp_LIBRARY "${HOMEBREW_LIBOMP_PREFIX}/lib/libomp.dylib")
    message(STATUS "Homebrew libomp found at: ${HOMEBREW_LIBOMP_PREFIX}")
  else()
    message(STATUS "Homebrew libomp not found, OpenMP will be disabled")
  endif()
endif()
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  message(STATUS "OpenMP found, enabling parallel processing support")
else()
  message(STATUS "OpenMP NOT found, falling back to single-threaded mode")
endif()


set(dependencies
  rclcpp
  rclcpp_components
  geometry_msgs
  nav_msgs
  sensor_msgs
  std_msgs
  visualization_msgs
  pcl_ros
  pcl_conversions
  tf2
  tf2_ros
  tf2_geometry_msgs
)
if(go2_driver_FOUND)
  list(APPEND dependencies go2_driver)
endif()

set(SOURCES
    # Preprocessing modules
    src/preprocess/lidar_processing.cc
    src/preprocess/kinematics.cc

    # Lidar Preprocessing
    src/preprocess/lidar/hesai.cc
    src/preprocess/lidar/ouster.cc
    src/preprocess/lidar/robosense.cc
    src/preprocess/lidar/velodyne.cc
    src/preprocess/lidar/utlidar.cc
    src/preprocess/lidar/livox.cc
    
    # Core algorithms
    src/core/slam/KILO.cc
    src/core/slam/voxel_map.cc
    src/core/slam/eskf.cc
    
    # ROS interface
    src/interface/ros2/ros_interface.cc
    src/interface/ros2/options.cc

    # Loop closure modules
    src/core/loop_closure/keyframe_manager.cc
    src/core/loop_closure/intensity_scan_context.cc
    src/core/loop_closure/loop_gicp_verifier.cc
    src/core/loop_closure/pose_graph_optimizer.cc
    src/core/loop_closure/loop_closure_handler.cc
)

add_library(${PROJECT_NAME} ${SOURCES})
target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../small_gicp/include>
    $<INSTALL_INTERFACE:include>
    ${EIGEN3_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
    ${yaml-cpp_INCLUDE_DIRS}
    ${Glog_INCLUDE_DIRS}
)
if(GTSAM_FOUND)
  target_include_directories(${PROJECT_NAME} PUBLIC ${GTSAM_INCLUDE_DIR})
endif()
ament_target_dependencies(${PROJECT_NAME} ${dependencies})
target_link_libraries(${PROJECT_NAME}
    ${PCL_COMMON_LIBRARIES}
    ${PCL_IO_LIBRARIES}
    ${PCL_FILTERS_LIBRARIES}
    yaml-cpp
    glog
    gflags
    small_gicp::small_gicp
)
if(GTSAM_FOUND)
  target_link_libraries(${PROJECT_NAME} gtsam)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(${PROJECT_NAME} OpenMP::OpenMP_CXX)
endif()

add_executable(${PROJECT_NAME}_node
    src/apps/leg_kilo_node.cc
)
ament_target_dependencies(${PROJECT_NAME}_node ${dependencies})
target_link_libraries(${PROJECT_NAME}_node
    ${PROJECT_NAME}  
)

install(TARGETS ${PROJECT_NAME} ${PROJECT_NAME}_node
  ARCHIVE DESTINATION lib/${PROJECT_NAME}
  LIBRARY DESTINATION lib/${PROJECT_NAME}
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  config
  rviz
  robot_urdf
  DESTINATION share/${PROJECT_NAME}
)

# ============================================================================
# 单元测试
# ============================================================================
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  # 回环检测安全机制测试
  ament_add_gtest(test_loop_closure_safety test/test_loop_closure_safety.cc)
  target_include_directories(test_loop_closure_safety PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${EIGEN3_INCLUDE_DIRS}
    ${Glog_INCLUDE_DIRS}
  )
  target_link_libraries(test_loop_closure_safety
    glog
    gflags
  )
  if(GTSAM_FOUND)
    target_include_directories(test_loop_closure_safety PRIVATE ${GTSAM_INCLUDE_DIR})
    target_link_libraries(test_loop_closure_safety ${PROJECT_NAME})
  endif()
endif()

ament_package()
