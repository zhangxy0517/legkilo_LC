# Leg-KILO (Loop Closure)

基于 **ESKF + VoxelMap** 前端里程计和 **ISC + small_gicp + GTSAM** 回环检测后端的四足机器人 SLAM 系统。

本项目是论文 [Leg-KILO: Robust Kinematic-Inertial-Lidar Odometry for Dynamic Legged Robots](https://doi.org/10.1109/LRA.2024.3440730) 的修改优化版本，新增了回环检测与位姿图优化功能。

## 功能特性

- **前端里程计**：基于 ESKF（误差状态卡尔曼滤波）+ 增量式 VoxelMap 的激光-惯性里程计
- **回环检测**：基于 Intensity Scan Context (ISC) 的场景描述符 + small_gicp 几何验证
- **后端优化**：基于 GTSAM 的位姿图优化（可选）
- **多传感器支持**：Livox MID360、RoboSense、Velodyne、Ouster、Hesai、UTLidar
- **四足运动学融合**：支持 Unitree Go2 腿部运动学数据融合（可选）
- **跨平台**：支持 Ubuntu 22.04 和 macOS (Apple Silicon / Intel)

## 项目结构

```
legkilo_LC/
├── legkilo/                  # 核心 SLAM 包
│   ├── src/                  # 源码（前端、后端、ROS 接口）
│   ├── include/              # 头文件
│   ├── config/               # YAML 配置文件
│   ├── launch/               # ROS2 Launch 文件
│   ├── rviz/                 # RViz 配置
│   └── robot_urdf/           # 机器人 URDF 模型
├── livox_ros_driver2/        # Livox 雷达驱动包（含 CustomMsg→PointCloud2 转换节点）
├── include/small_gicp/       # small_gicp 头文件（内置）
├── src/small_gicp/           # small_gicp 源码（内置）
├── cmake/                    # small_gicp CMake 配置模板
├── scripts/                  # 辅助脚本
│   └── install_small_gicp.sh # small_gicp 编译安装脚本
└── build.sh                  # 顶层构建脚本
```

## 依赖安装

### 前置条件

- **ROS2 Humble**
- **C++17** 编译器（GCC 9+ / Apple Clang 13+）
- **CMake** ≥ 3.14

### Ubuntu 22.04

```bash
# ROS2 Humble（如未安装）
sudo apt install ros-humble-desktop

# 核心依赖
sudo apt install -y \
  ros-humble-pcl-ros \
  ros-humble-pcl-conversions \
  ros-humble-tf2 \
  ros-humble-tf2-ros \
  ros-humble-tf2-geometry-msgs \
  libeigen3-dev \
  libpcl-dev \
  libyaml-cpp-dev \
  libgoogle-glog-dev \
  libgflags-dev \
  libboost-filesystem-dev

# GTSAM（可选，用于回环检测后端优化）
sudo apt install -y libgtsam-dev
# 或从源码编译: https://github.com/borglab/gtsam

# OpenMP（Ubuntu GCC 默认支持，无需额外安装）

# Livox SDK2（可选，仅连接实际 Livox 雷达时需要）
# 参考: https://github.com/Livox-SDK/Livox-SDK2
```

### macOS (Homebrew + Robostack)

```bash
# 1. 安装 Homebrew（如未安装）
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 2. 安装 ROS2 Humble（通过 Robostack conda）
# 参考: https://robostack.github.io/GettingStarted.html
conda create -n ros_env python=3.11
conda activate ros_env
conda install -c conda-forge -c robostack-staging ros-humble-desktop
conda install -c conda-forge -c robostack-staging ros-humble-pcl-ros ros-humble-pcl-conversions

# 3. 安装核心依赖
brew install eigen pcl yaml-cpp glog gflags boost

# 4. OpenMP（可选，用于并行加速）
brew install libomp

# 5. GTSAM（可选，用于回环检测后端优化）
brew install gtsam
# 或从源码编译: https://github.com/borglab/gtsam

# 6. colcon 构建工具
pip3 install colcon-common-extensions
```

## 构建步骤

### 1. 编译安装 small_gicp

项目内置了 small_gicp 源码，需先编译安装为系统库：

```bash
# 基本安装（macOS 自动检测 libomp）
bash scripts/install_small_gicp.sh

# 可选参数
bash scripts/install_small_gicp.sh --clean          # 清理后重新构建
bash scripts/install_small_gicp.sh --no-openmp       # 强制禁用 OpenMP
bash scripts/install_small_gicp.sh --prefix=/path    # 自定义安装路径
```

### 2. 构建 ROS2 工作空间

```bash
# 确保已 source ROS2 环境
source /opt/ros/humble/setup.bash        # Ubuntu
# 或
conda activate ros_env                    # macOS Robostack

# 使用构建脚本（推荐）
bash build.sh

# 可选参数
bash build.sh --clean                     # 清理后重新构建
bash build.sh --debug                     # Debug 模式
bash build.sh --jobs 4                    # 指定并行线程数
bash build.sh --packages legkilo          # 仅构建指定包
```

或手动使用 colcon：

```bash
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

### 3. Source 工作空间

```bash
source install/setup.bash
```

## 运行

### Launch 文件说明

| Launch 文件 | 用途 | 配置文件 | 说明 |
|---|---|---|---|
| `go2_mid360.launch.py` | MID360 雷达 | `go2_mid360.yaml` | 包含 Livox CustomMsg→PointCloud2 转换节点 + SLAM 节点 + RViz，适用于 MID360 实时运行或 bag 回放 |
| `go2_real.launch.py` | 实机运行 | `go2_real.yaml` | SLAM 节点 + RViz，适用于已有 PointCloud2 话题的实机场景 |
| `go2_sim.launch.py` | 仿真/数据集回放 | `go2_real_robosense.yaml` | 支持 `use_sim_time` 参数，可选 RViz 显示，适用于 RoboSense/UTLidar 数据集回放 |

### 使用示例

```bash
# MID360 雷达（实时或 bag 回放）
ros2 launch legkilo go2_mid360.launch.py

# 自定义配置文件
ros2 launch legkilo go2_mid360.launch.py config_file:=/path/to/your_config.yaml

# 仿真模式（配合 rosbag2 回放）
ros2 launch legkilo go2_sim.launch.py use_sim_time:=true use_rviz:=true
```

### 回放 bag 数据

```bash
# 终端 1: 启动 SLAM
ros2 launch legkilo go2_mid360.launch.py

# 终端 2: 回放 bag
ros2 bag play /path/to/your_bag --clock
```

## 配置说明

YAML 配置文件位于 `legkilo/config/` 目录下，主要参数包括：

- **话题配置**：`lidar_topic`、`imu_topic`、`kinematic_topic`
- **雷达类型**：`lidar_type`（1=Velodyne, 2=Ouster, 3=Hesai, 4=RoboSense, 5=UTLidar, 6=Livox）
- **外参标定**：`extrinsic_T`（平移）、`extrinsic_R`（旋转矩阵）
- **回环检测**：`loop_closure_enable`、ISC 参数、GICP 验证参数
- **输出控制**：`save_traj_enable`、`save_ply_enable`

详细参数说明请参考 `legkilo/config/go2_mid360.yaml` 中的注释。

## 可选依赖说明

| 依赖 | 用途 | 未安装时的行为 |
|---|---|---|
| **GTSAM** | 回环检测位姿图优化 | 回环检测功能自动禁用 |
| **OpenMP** | 点云处理并行加速 | 回退到单线程模式 |
| **go2_driver** | Unitree Go2 腿部运动学融合 | 自动降级为纯 IMU 模式 (`only_imu_use`) |
| **Livox SDK2** | 连接 Livox 实体雷达 | 驱动节点跳过编译，转换节点仍可用 |

## 许可证

BSD License
