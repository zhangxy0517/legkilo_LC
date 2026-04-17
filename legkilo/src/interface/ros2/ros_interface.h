#ifndef LEG_KILO_ROS2_INTERFACE_H
#define LEG_KILO_ROS2_INTERFACE_H

#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "common/eigen_types.hpp"
#include "common/ply_saver.hpp"
#include "common/terrain_ply_saver.hpp"
#include "common/terrain_online_processor.hpp"
#include "common/pcl_types.h"
#include "common/sensor_types.hpp"
#include "common/trajectory_saver.hpp"
#include "common/keyframe_outlier_filter.hpp"
#include "common/async_io_worker.hpp"
#include "interface/ros2/options.h"

#ifdef HAS_GTSAM
#include "core/loop_closure/loop_closure_handler.h"
#endif

// ROS 2 核心头文件
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

// TF2 相关
#include <tf2_ros/transform_broadcaster.h>
#include <tf2/LinearMath/Quaternion.h>

#ifdef HAS_GO2_DRIVER
#include "go2_driver/msg/leg_sensor.hpp"
#endif

namespace legkilo {
class Kinematics;
class LidarProcessing;
class KILO;
}  // namespace legkilo

namespace legkilo {

class RosInterface : public rclcpp::Node {
   public:
    // ROS 2 默认使用 SharedPtr 管理节点
    using SharedPtr = std::shared_ptr<RosInterface>;

    // 构造函数使用 NodeOptions
    RosInterface(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~RosInterface();

    void init(const std::string& config_file);
    void run();

   private:
    bool initParamAndReset(const std::string& config_file);
    void subscribeLidar();
    void subscribeKinematicImu();
    void subscribeImu();
    
    void lidarLoop();
    void imuLoop();
    void kinematicImuLoop();

    // ROS 2 回调函数使用 SharedPtr
    void lidarCallBack(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void imuCallBack(const sensor_msgs::msg::Imu::SharedPtr msg);
#ifdef HAS_GO2_DRIVER
    void kinematicImuCallBack(const go2_driver::msg::LegSensor::SharedPtr msg);
#endif

    bool syncPackage();
    void runReset();
    void publishOdomTFPath(double end_time);
    void publishPointcloudWorld(double end_time);
    void publishPointcloudBody(double end_time);
    void publishLoopMarkers();

    // ROS 2 订阅者
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_lidar_raw_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_raw_;
#ifdef HAS_GO2_DRIVER
    rclcpp::Subscription<go2_driver::msg::LegSensor>::SharedPtr sub_kinematic_raw_;
#endif

    // ROS 2 发布者
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_pointcloud_body_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_pointcloud_world_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_path_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_odom_world_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_joint_state_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pub_loop_markers_;

    nav_msgs::msg::Odometry odom_world_;
    nav_msgs::msg::Path path_world_;
    
    // TF2 广播器
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_br_;
    
    Eigen::Quaterniond q_eigen_;
    geometry_msgs::msg::PoseStamped pose_path_;

    // 子线程
    std::unique_ptr<std::thread> lidar_thread_;
    std::unique_ptr<std::thread> imu_thread_;
    std::unique_ptr<std::thread> kinematic_thread_;

    // 模块
    std::unique_ptr<LidarProcessing> lidar_processing_;
    std::unique_ptr<Kinematics> kinematics_;
    std::unique_ptr<KILO> kilo_;
    std::unique_ptr<TrajectorySaver> traj_saver_;
    std::unique_ptr<PlySaver> ply_saver_;
    std::unique_ptr<TerrainPlySaver> terrain_ply_saver_;
    std::unique_ptr<TerrainOnlineProcessor> terrain_online_processor_;  ///< 在线地形提取处理器
    std::string terrain_extract_mode_ = "offline";  ///< 地形提取模式: "online"/"offline"/"both"
    TerrainExtractConfig terrain_extract_config_;    ///< 地形提取配置（供在线模式使用）
    bool terrain_debug_mode_ = false;               ///< 地形提取调试模式

    // 在线地形提取 ROS2 发布者
    rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr pub_terrain_grid_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_terrain_ground_cloud_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_terrain_elevation_map_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_terrain_traversability_map_;

    std::unique_ptr<AsyncIOWorker> async_io_worker_;  // 异步 I/O 工作线程

#ifdef HAS_GTSAM
    std::unique_ptr<LoopClosureHandler> loop_closure_handler_;
    bool loop_closure_enable_ = true;
    // 异常帧过滤参数（供析构时统一检测使用）
    bool outlier_filter_enable_ = true;
    double outlier_dist_thresh_ = 2.5;
    // 前端回环推送预筛选：避免每帧都执行点云深拷贝和队列推送
    Eigen::Isometry3d last_loop_push_pose_ = Eigen::Isometry3d::Identity();
    bool has_loop_push_pose_ = false;
    double loop_push_dist_thresh_ = 0.5;   // 推送距离阈值（关键帧阈值的50%）
    double loop_push_angle_thresh_ = 0.25; // 推送角度阈值（关键帧阈值的50%）
    int loop_rebuild_keyframe_num_ = 5;    // 回环修正后用于地图重建的关键帧数量
#endif

    // 测量缓存（ROS 2 消息改为 SharedPtr）
    std::deque<common::LidarScan> lidar_cache_;
    std::deque<sensor_msgs::msg::Imu::SharedPtr> imu_cache_;
    std::deque<common::KinImuMeas> kin_imu_cache_;
    common::MeasGroup measure_;

    std::mutex mutex_;
    double last_timestamp_imu_;
    double last_timestamp_kin_imu_;
    double lidar_end_time_;
    
    // Dynamic time synchronization
    double lidar_time_offset_ = 0.0;
    bool time_offset_calculated_ = false;
    double first_lidar_time_ = 0.0;
    double first_kin_imu_time_ = 0.0;
    bool dynamic_time_adjust_enable_ = false;

    double init_time_ = 0.1;
    bool init_flag_ = true;

    CloudPtr cloud_raw_;
    CloudPtr cloud_down_body_;
    CloudPtr cloud_down_world_;

    size_t success_pts_size = 0;
    bool pub_joint_tf_enable_ = true;

    // 发布跳帧控制
    int pub_cloud_skip_frames_ = 1;   // 点云发布跳帧间隔（1=每帧发布）
    int pub_path_skip_frames_ = 1;    // 路径发布跳帧间隔（1=每帧发布）
    int frame_count_ = 0;             // 帧计数器

    // 数据中断检测
    int gap_consecutive_drop_count_ = 0;    // 连续丢弃帧计数
    bool gap_detected_ = false;             // 中断事件已标记
    int gap_drop_thresh_ = 2;               // 触发中断事件的连续丢弃帧数阈值（从配置文件加载）
    bool gap_recovery_rebuild_enable_ = true; // 中断恢复后是否启用地图补充（从配置文件加载）

    // 全局外参矩阵：仅在保存轨迹和点云时施加，用于 Z 轴对齐
    Eigen::Isometry3d global_extrinsic_ = Eigen::Isometry3d::Identity();
};

}  // namespace legkilo
#endif  // LEG_KILO_ROS2_INTERFACE_H