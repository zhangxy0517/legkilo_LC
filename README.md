
# Leg-KILO (Loop Closure)

基于 **ESKF + VoxelMap** 前端里程计和 **ISC + small_gicp + GTSAM** 回环检测后端的四足机器人 SLAM 系统，集成 **Patchwork++ 地形提取**功能。

本项目是论文 [Leg-KILO: Robust Kinematic-Inertial-Lidar Odometry for Dynamic Legged Robots](https://doi.org/10.1109/LRA.2024.3440730) 的修改优化版本，新增了回环检测与位姿图优化、可通行地形提取功能。

## 功能特性

- **前端里程计**：基于 ESKF（误差状态卡尔曼滤波）+ 增量式 VoxelMap 的激光-惯性里程计
- **回环检测**：基于 Intensity Scan Context (ISC) 的场景描述符 + small_gicp 几何验证 + 邻近轨迹回环
- **后端优化**：基于 GTSAM ISAM2 的增量位姿图优化，含三级恢复机制和快照回滚（可选）
- **地形提取**：基于 Patchwork++ 地面分割 + 高程图 + 可通行性分析，支持离线/在线模式
- **多传感器支持**：Livox MID360、RoboSense、Velodyne、Ouster、Hesai、UTLidar
- **四足运动学融合**：支持 Unitree Go2 腿部运动学数据融合（可选）

## 项目结构

```
legkilo-LC/                         # ROS2 工作空间根目录
├── legkilo/                        # 核心 SLAM 包
│   ├── src/                        # 源码
│   │   ├── apps/                   #   主节点入口
│   │   ├── common/                 #   公共工具（PLY保存、轨迹保存、安全降采样等）
│   │   ├── core/slam/              #   前端核心（ESKF、VoxelMap）
│   │   ├── core/loop_closure/      #   回环检测后端（ISC、GICP、ISAM2）
│   │   ├── interface/ros2/         #   ROS2 接口层
│   │   └── preprocess/             #   传感器预处理（多雷达适配、运动学）
│   ├── config/                     # YAML 配置文件
│   ├── launch/                     # ROS2 Launch 文件
│   ├── rviz/                       # RViz 配置
│   ├── robot_urdf/                 # 机器人 URDF 模型
│   ├── test/                       # 单元测试
│   └── result/                     # 运行结果输出（PLY、轨迹）
├── small_gicp/                     # small_gicp 点云配准库（内置，colcon 构建）
├── terrain_extractor-main/         # 地形提取模块
│   ├── traversable_terrain_extractor/  # 可通行地形提取库
│   └── third_party/patchwork-plusplus/ # Patchwork++ 地面分割算法
├── livox_ros_driver2/              # Livox 雷达驱动包（含 CustomMsg→PointCloud2 转换节点）
├── go2_driver/                     # Unitree Go2 腿部运动学驱动（可选）
├── unitree_ros2/                   # Unitree ROS2 SDK（可选，go2_driver 依赖）
└── unitree_legged_msgs/            # Unitree 消息定义（可选）
```

## 依赖安装

### 前置条件

- **Ubuntu 22.04**（已验证）
- **ROS2 Humble**
- **C++17** 编译器（GCC 9+）
- **CMake** ≥ 3.14

### 步骤 1：安装 ROS2 Humble

如已安装可跳过。参考 [ROS2 Humble 官方安装指南](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)。

```bash
# 快速安装（如已配置 ROS2 apt 源）
sudo apt install ros-humble-desktop
```

### 步骤 2：安装系统依赖

```bash
# ROS2 相关包
sudo apt install -y \
  ros-humble-pcl-ros \
  ros-humble-pcl-conversions \
  ros-humble-tf2 \
  ros-humble-tf2-ros \
  ros-humble-tf2-geometry-msgs \
  ros-humble-visualization-msgs

# C++ 核心库
sudo apt install -y \
  libeigen3-dev \
  libpcl-dev \
  libyaml-cpp-dev \
  libgoogle-glog-dev \
  libgflags-dev \
  libboost-filesystem-dev
```

### 步骤 3：安装 GTSAM（回环检测必需）

GTSAM 用于位姿图优化。**未安装时回环检测功能自动禁用**，系统仅运行前端里程计。

```bash
# 方式一：apt 安装（推荐，Ubuntu 22.04 可用）
sudo apt install -y libgtsam-dev

# 方式二：从源码编译（如 apt 版本过旧或不可用）
# git clone https://github.com/borglab/gtsam.git
# cd gtsam && mkdir build && cd build
# cmake .. -DCMAKE_BUILD_TYPE=Release -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_TESTS=OFF
# make -j$(nproc) && sudo make install
```

### 步骤 4：安装 colcon 构建工具

```bash
sudo apt install -y python3-colcon-common-extensions
```

### 步骤 5：安装编译加速工具（可选但推荐）

```bash
# ccache 可显著加速重复编译
sudo apt install -y ccache
```

## 构建步骤

### 1. 克隆项目

```bash
cd ~/SLAM  # 或你的工作目录
git clone <仓库地址> legkilo-LC
cd legkilo-LC
```

### 2. 构建整个工作空间

```bash
# Source ROS2 环境
source /opt/ros/humble/setup.bash

# 构建所有包（Release 模式）
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

# Source 工作空间
source install/setup.bash
```

**构建顺序说明**：colcon 会自动解析包依赖并按正确顺序构建：
1. `small_gicp` — 点云配准库（纯 CMake 包）
2. `livox_ros_driver2` — Livox 雷达驱动
3. `go2_driver`（可选）— 腿部运动学驱动
4. `legkilo` — 核心 SLAM 包（依赖上述所有包）

> **注意**：`terrain_extractor-main/` 中的源码由 `legkilo` 的 CMakeLists.txt 直接编译，不作为独立 ROS2 包构建。

### 3. 仅构建指定包（加速开发迭代）

```bash
# 仅构建 legkilo 核心包
colcon build --symlink-install --packages-select legkilo --cmake-args -DCMAKE_BUILD_TYPE=Release

# 构建 legkilo 及其所有依赖
colcon build --symlink-install --packages-up-to legkilo --cmake-args -DCMAKE_BUILD_TYPE=Release
```

### 4. 运行单元测试（可选）

```bash
colcon test --packages-select legkilo
colcon test-result --verbose
```

## 运行

### Launch 文件说明

| Launch 文件 | 用途 | 配置文件 | 说明 |
|---|---|---|---|
| `go2_mid360.launch.py` | MID360 雷达 | `go2_mid360.yaml` | Livox CustomMsg→PointCloud2 转换 + SLAM + RViz |
| `go2_real.launch.py` | 实机运行 | 可自定义 | SLAM + RViz，适用于已有 PointCloud2 话题的场景 |
| `go2_sim.launch.py` | 仿真/数据集回放 | 可自定义 | 支持 `use_sim_time`，可选 RViz |

### 使用示例

```bash
# 确保已 source 工作空间
source install/setup.bash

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

### 输出结果

程序退出时（Ctrl+C）自动保存：

| 输出 | 路径 | 格式 | 说明 |
|------|------|------|------|
| 全局点云 | `legkilo/result/PLY/<时间戳>/full_scene.ply` | PLY 二进制 | 含 XYZ、强度、法向量 |
| 轨迹 | `legkilo/result/traj/traj_<时间戳>.tum` | TUM 格式 | timestamp tx ty tz qx qy qz qw |
| 地形点云 | `legkilo/result/PLY/<时间戳>/terrain_*.ply` | PLY 二进制 | 可通行/不可通行/地面分类点云 |

> **提示**：程序退出时需要等待析构完成（PLY 保存、地形提取等），launch 文件已配置 `sigterm_timeout=60s`。请耐心等待 `[INFO] Saved complete scene PLY` 日志输出后再关闭终端。

## 配置说明

YAML 配置文件位于 `legkilo/config/` 目录下。以 `go2_mid360.yaml` 为主配置文件，包含完整注释。

### 核心参数分类

#### 话题与传感器

| 参数 | 说明 | 示例值 |
|------|------|--------|
| `lidar_topic` | 雷达点云话题 | `/livox/points` |
| `imu_topic` | IMU 话题 | `/livox/imu` |
| `kinematic_topic` | 腿部运动学话题 | `/leg_sensor` |
| `lidar_type` | 雷达类型 | 1=Velodyne, 2=Ouster, 3=Hesai, 4=RoboSense, 5=UTLidar, 6=Livox |
| `only_imu_use` | 是否仅使用 IMU | `true`（无腿部数据时） |

#### 外参标定

| 参数 | 说明 |
|------|------|
| `extrinsic_T` | IMU→雷达平移向量 [x, y, z] |
| `extrinsic_R` | IMU→雷达旋转矩阵（行优先 3×3） |
| `global_extrinsic_R` / `global_extrinsic_T` | 全局外参（仅保存时施加，用于 Z 轴对齐） |

#### 回环检测

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `loop_closure_enable` | `true` | 回环检测总开关 |
| `keyframe_dist_thresh` | 0.5 m | 关键帧距离阈值 |
| `keyframe_cloud_voxel_size` | 0.2 m | 关键帧点云降采样分辨率 |
| `isc_dist_thresh` | 0.15 | ISC 相似度阈值（越小越严格） |
| `loop_gicp_dense_enable` | `true` | GICP Sparse-to-Dense 模式 |
| `proximity_loop_enable` | `true` | 邻近轨迹回环开关 |
| `loop_max_correction_dist` | 10.0 m | 回环预检查阈值 |

#### 地形提取

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `terrain_extract_enable` | `true` | 地形提取总开关 |
| `terrain_extract_mode` | `"offline"` | 模式：`"online"` / `"offline"` / `"both"` |
| `ground_seg_method` | `"patchwork_pp"` | 地面分割方法 |
| `terrain_type` | `"outdoor"` | 场景预设：`"indoor"` / `"outdoor"` |

#### 输出控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `save_traj_enable` | `true` | 保存轨迹文件 |
| `save_ply_enable` | `true` | 保存全局点云 PLY |
| `ply_voxel_leaf_size` | 0.15 m | PLY 降采样分辨率 |
| `outlier_filter_enable` | `true` | 保存时异常帧过滤 |

详细参数说明请参考 `legkilo/config/go2_mid360.yaml` 中的注释。

## 可选依赖说明

| 依赖 | 用途 | 未安装时的行为 |
|---|---|---|
| **GTSAM** | 回环检测位姿图优化 | 回环检测功能自动禁用，仅运行前端里程计 |
| **OpenMP** | 点云处理并行加速 | 回退到单线程模式（Ubuntu GCC 默认支持） |
| **go2_driver** | Unitree Go2 腿部运动学融合 | 自动降级为纯 IMU 模式 (`only_imu_use`) |
| **Livox SDK2** | 连接 Livox 实体雷达 | 驱动节点跳过编译，CustomMsg 转换节点仍可用 |

## 常见问题

### Q: 构建时报 `small_gicp` 找不到？

确保先构建 `small_gicp` 包并 source 工作空间：

```bash
colcon build --packages-select small_gicp
source install/setup.bash
colcon build --packages-select legkilo
```

或使用 `--packages-up-to legkilo` 自动处理依赖顺序。

### Q: 构建时报 GTSAM 相关错误？

如果不需要回环检测功能，可忽略 GTSAM。CMake 会输出 `GTSAM NOT found, loop closure support disabled`，系统正常运行前端里程计。

如需回环检测，请确认 GTSAM 已正确安装：

```bash
# 检查 GTSAM 是否可被 CMake 找到
cmake --find-package -DNAME=GTSAM -DCOMPILER_ID=GNU -DLANGUAGE=CXX -DMODE=EXIST
```

### Q: 运行时 Livox 点云话题没有数据？

- 确认 `livox_ros_driver2` 的 CustomMsg→PointCloud2 转换节点正在运行
- 检查输入话题 `/livox/lidar`（CustomMsg）是否有数据
- 输出话题 `/livox/points`（PointCloud2）由转换节点发布

### Q: 程序退出时卡住很久？

这是正常行为。程序退出时需要完成：
1. 基于关键帧最终位姿重建全局点云并保存 PLY
2. 重写轨迹文件（使用优化后位姿）
3. 离线地形提取（如启用）

请等待日志输出保存完成信息。如需加速退出，可在配置中关闭 `terrain_extract_enable` 或 `save_ply_enable`。

### Q: 如何在新配置文件中快速开始？

复制 `go2_mid360.yaml` 并修改以下关键参数：

```bash
cp legkilo/config/go2_mid360.yaml legkilo/config/my_config.yaml
```

必须修改的参数：
- `root_dir`：项目根目录路径
- `lidar_topic` / `imu_topic`：传感器话题名
- `lidar_type`：雷达类型编号
- `extrinsic_T` / `extrinsic_R`：IMU→雷达外参

## 许可证

MIT License
