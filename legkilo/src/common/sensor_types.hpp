#ifndef LEG_KILO_SENSOR_TYPES_H
#define LEG_KILO_SENSOR_TYPES_H

#include <sensor_msgs/msg/imu.hpp>
#include <deque>

#include "pcl_types.h"

namespace legkilo {
namespace common {

struct LidarScan {
    double lidar_begin_time_;
    double lidar_end_time_;
    CloudPtr cloud_;
};

// leg order: FR FL RR RL
struct KinImuMeas {
    double time_stamp_;
    double foot_pos_[4][3];
    double foot_vel_[4][3];
    bool contact_[4];
    double acc_[3];
    double gyr_[3];
};

struct MeasGroup {
    LidarScan lidar_scan_;
    std::deque<sensor_msgs::msg::Imu::SharedPtr> imus_;
    std::deque<KinImuMeas> kin_imus_;
    bool gap_recovered = false;  // 数据中断恢复标志，由 syncPackage() 设置，通知 KILO::process() 触发地图补充
    int gap_drop_count = 0;      // 本次中断连续丢弃的帧数，由 syncPackage() 设置，供 KILO 记录中断历史
};

enum class LidarType { VEL = 1, OUSTER = 2, HESAI = 3, Robosense = 4, UTLidar = 5, Livox = 6 };

}  // namespace common
}  // namespace legkilo

#endif  // LEG_KILO_SENSOR_TYPES_H