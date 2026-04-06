#ifndef LEG_KILO_CORE_SLAM_KILO_H_
#define LEG_KILO_CORE_SLAM_KILO_H_

#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <pcl/filters/voxel_grid.h>
// #include <sensor_msgs/Imu.h>
#include <sensor_msgs/msg/imu.h>

#include "common/eigen_types.hpp"
#include "common/pcl_types.h"
#include "common/sensor_types.hpp"

namespace legkilo {
struct LoopCorrection;  // 前向声明
struct Keyframe;        // 前向声明
class ESKF;
class StateInitial;
class VoxelMapManager;
}  // namespace legkilo

namespace legkilo {

// 数据中断恢复状态机
enum class RecoveryState { NORMAL, RECOVERING };

// 中断历史记录
struct GapRecord {
    double timestamp;      // 中断发生时刻（LiDAR 时间戳）
    int drop_count;        // 连续丢弃帧数
    bool recovered_ok;     // 恢复是否成功
};

class KILO {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit KILO(const std::string& config_file);
    ~KILO();

    bool process(common::MeasGroup measure, CloudPtr& cloud_down_body_out, CloudPtr& cloud_down_world_out,
                 size_t& success_pts_size_out);

    /// @brief 应用回环修正量到 ESKF 状态，并重建体素地图
    /// @param correction 回环位姿修正量
    /// @param cloud_down_body 当前帧降采样后的 lidar body 坐标系点云，用于地图重建（回退方案）
    /// @param recent_keyframes 最近 N 帧关键帧数据，用于多帧地图重建
    void applyLoopCorrection(const LoopCorrection& correction, const CloudPtr& cloud_down_body,
                             const std::vector<Keyframe>& recent_keyframes);

    /// @brief 使用当前状态将雷达坐标系点云变换到 world 坐标系
    /// @param cloud_lidar 输入的雷达局部点云
    /// @param cloud_world 输出的 world 坐标系点云
    void transformLidarCloudToWorld(const CloudPtr& cloud_lidar, CloudPtr& cloud_world) const;

    /// @brief 使用固定外参将雷达坐标系点云变换到 IMU/body 局部坐标系
    /// @param cloud_lidar 输入的雷达局部点云
    /// @param cloud_imu 输出的 IMU/body 局部点云
    void transformLidarCloudToImu(const CloudPtr& cloud_lidar, CloudPtr& cloud_imu) const;

    Vec3D getPos() const;
    Mat3D getRot() const;

   private:
    // Initialization and helpers
    void initializeFromYaml(const std::string& config_file);
    void cloudLidarToWorld(const CloudPtr& cloud_lidar, CloudPtr& cloud_world);
    inline void pointLidarToWorld(const PointType& point_lidar, PointType& point_world) const;

    // Per-sensor handlers
    bool predictUpdateImu(const sensor_msgs::msg::Imu::SharedPtr& imu);
    bool predictUpdateKinImu(const common::KinImuMeas& kin_imu);
    bool predictUpdatePoint(double current_time, size_t idx_i, size_t idx_j, const PointCloudType& cloud_down_body,
                            PointCloudType& cloud_down_world, size_t& success_pts_size_out);

   private:
    // 每帧匹配诊断统计
    struct MatchDiagnostics {
        size_t total_points = 0;          // 总点数
        size_t voxel_not_found = 0;       // 体素未找到（点所在位置无体素）
        size_t no_plane = 0;              // 体素存在但无有效平面（is_plane_=false，且递归到叶子仍无平面）
        size_t range_reject = 0;          // 有平面但距离平面中心超出范围
        size_t sigma_reject = 0;          // 有平面且在范围内但 sigma 检查失败
        size_t matched = 0;               // 匹配成功
        void reset() { total_points = voxel_not_found = no_plane = range_reject = sigma_reject = matched = 0; }
    };
    MatchDiagnostics match_diag_;  // 每帧累积的诊断统计

    // Modules
    std::unique_ptr<ESKF> eskf_;
    std::unique_ptr<StateInitial> state_initial_;
    std::unique_ptr<VoxelMapManager> map_manager_;

    // Config/state
    bool imu_mode_only_ = true;  // true: IMU only; false: Kin+IMU
    double gravity_ = 9.81;
    double acc_norm_ = 1.0;
    double last_state_predict_time_ = 0.0;
    double last_state_update_time_ = 0.0;
    bool init_flag_ = true;

    // Extrinsics and downsampling
    Mat3D ext_rot_ = Mat3D::Identity();
    Vec3D ext_t_ = Vec3D::Zero();
    pcl::VoxelGrid<PointType> voxel_grid_;

    // 运行时健康监控
    int low_match_count_ = 0;   // 连续低匹配帧计数
    int frame_count_ = 0;       // 总帧计数

    // 数据中断恢复
    bool gap_recovery_rebuild_enable_ = true;  // 中断恢复后是否启用地图增量补充（从配置文件加载）
    int recovery_monitor_countdown_ = 0;       // 恢复监控倒计时（0=不在监控中）

    // 恢复模式状态机
    RecoveryState recovery_state_ = RecoveryState::NORMAL;
    int recovery_retry_count_ = 0;             // 当前恢复重试次数
    int recovery_frames_used_ = 0;             // 恢复已消耗帧数（用于汇总日志）
    double current_gap_timestamp_ = 0.0;       // 当前中断发生时刻
    int current_gap_drop_count_ = 0;           // 当前中断丢弃帧数

    // 中断历史记录
    std::vector<GapRecord> gap_history_;        // 中断历史列表，整个运行周期内持续累积

    // 恢复配置参数
    double gap_recovery_success_ratio_ = 0.3;  // 恢复成功匹配率阈值（默认 30%）
    int gap_recovery_monitor_frames_ = 5;      // 恢复监控帧数（默认 5）
    int gap_recovery_max_retries_ = 1;         // 最大二次补充重试次数（默认 1）
};

}  // namespace legkilo

#endif  // LEG_KILO_CORE_SLAM_KILO_H_