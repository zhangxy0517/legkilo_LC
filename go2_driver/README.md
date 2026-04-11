# go2_driver

ROS2 驱动包：将 Unitree GO2 机器狗底层 `unitree_go/msg/LowState` 消息转换为带标准 ROS2 时间戳的 `go2_driver/msg/LegSensor` 消息，供 `legkilo` SLAM 系统使用。

## 功能

- 订阅 GO2 底层 `LowState` 消息（CycloneDDS BEST_EFFORT）
- 提取 12 个关节角度/角速度/力矩、4 个足端接触力、IMU 数据
- 添加标准 `std_msgs/Header` 时间戳后重新发布
- 支持频率限制、数据中断检测、运行统计

## 前置依赖

| 依赖 | 说明 |
|------|------|
| ROS2 Humble | 目标 ROS2 版本 |
| CycloneDDS | Unitree GO2 默认使用的 DDS 实现 |
| `unitree_go` | 提供 `LowState`、`IMUState`、`MotorState` 等消息定义 |

安装 `unitree_go` 消息包：
```bash
cd ~/ros2_ws/src
git clone https://github.com/unitreerobotics/unitree_ros2.git
cd ~/ros2_ws
colcon build --packages-select unitree_go
```

## 编译

```bash
cd /home/zxy/SLAM/legkilo-LC
colcon build --packages-select go2_driver
source install/setup.bash
```

## 运行

### 使用 launch 文件（推荐）

```bash
ros2 launch go2_driver go2_driver.launch.py
```

自定义参数：
```bash
ros2 launch go2_driver go2_driver.launch.py \
    input_topic:=/lowstate \
    output_topic:=/leg_sensor \
    publish_rate_hz:=500.0
```

### 直接运行节点

```bash
ros2 run go2_driver go2_driver_node --ros-args \
    -p input_topic:=/lowstate \
    -p output_topic:=/leg_sensor \
    -p publish_rate_hz:=0.0
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `input_topic` | string | `/lowstate` | LowState 输入话题名 |
| `output_topic` | string | `/leg_sensor` | LegSensor 输出话题名 |
| `publish_rate_hz` | double | `0.0` | 发布频率限制（Hz），`0.0` 表示不限制（收到即转发） |

## QoS 策略

| 端 | Reliability | Durability | History |
|----|-------------|------------|---------|
| 订阅 LowState | BEST_EFFORT | VOLATILE | KEEP_LAST(10) |
| 发布 LegSensor | RELIABLE | VOLATILE | KEEP_LAST(100) |

## 与 legkilo 集成

`legkilo` 通过条件编译宏 `HAS_GO2_DRIVER` 自动检测 `go2_driver` 包：

```bash
# 先编译 go2_driver，再编译 legkilo
colcon build --packages-select go2_driver
colcon build --packages-select legkilo
```

编译成功后，`legkilo` 会自动启用腿部运动学融合功能。

## LegSensor 消息定义

```
std_msgs/Header header
float32[12] q           # 关节角度 [FL_hip, FL_thigh, FL_calf, FR..., RL..., RR...]
float32[12] dq          # 关节角速度
float32[12] tau         # 关节力矩
float32[4] foot_force   # 足端接触力 [FL, FR, RL, RR]
unitree_go/IMUState imu_state  # IMU 状态
```
