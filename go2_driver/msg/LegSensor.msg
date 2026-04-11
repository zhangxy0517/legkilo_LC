# go2_driver/msg/LegSensor.msg
# 从 unitree_go/msg/LowState 提取的腿部传感器数据，附带标准 ROS2 时间戳

# 标准 ROS2 时间戳
std_msgs/Header header

# 12个关节的位置 [FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf, RL_hip, RL_thigh, RL_calf, RR_hip, RR_thigh, RR_calf]
float32[12] q

# 12个关节的速度
float32[12] dq

# 12个关节的力矩
float32[12] tau

# 4个足端的接触力 [FL, FR, RL, RR]
float32[4] foot_force

# IMU 状态数据（直接透传自 LowState）
unitree_go/IMUState imu_state
