#ifndef LEG_KILO_CORE_LOOP_CLOSURE_POSE_GRAPH_OPTIMIZER_H_
#define LEG_KILO_CORE_LOOP_CLOSURE_POSE_GRAPH_OPTIMIZER_H_

#include <map>
#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#ifdef HAS_GTSAM
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#endif

namespace legkilo {

/// @brief 位姿图优化噪声参数配置
struct PoseGraphConfig {
    double odom_trans_noise = 0.1;   ///< 里程计平移噪声 (m)
    double odom_rot_noise = 0.05;    ///< 里程计旋转噪声 (rad)
    double prior_trans_noise = 0.01; ///< 先验平移噪声 (m)
    double prior_rot_noise = 0.01;   ///< 先验旋转噪声 (rad)
};

/// @brief 位姿图优化器
/// 使用 GTSAM 的 ISAM2 增量优化器构建位姿图，支持里程计因子和回环因子
class PoseGraphOptimizer {
   public:
    explicit PoseGraphOptimizer(const PoseGraphConfig& config = PoseGraphConfig{});
    ~PoseGraphOptimizer() = default;

    /// @brief 为第一个关键帧添加先验因子
    /// @param id 关键帧 ID
    /// @param pose 初始位姿
    void addPriorFactor(size_t id, const Eigen::Isometry3d& pose);

    /// @brief 添加里程计因子（相邻关键帧之间）
    /// @param from_id 前一关键帧 ID
    /// @param to_id 当前关键帧 ID
    /// @param from_pose 前一关键帧位姿（用于计算相对位姿）
    /// @param to_pose 当前关键帧位姿（用于计算相对位姿）
    /// @param initial_value 可选的 ISAM2 初始值，若指定则使用它代替 to_pose 作为 ISAM2 初始值
    /// @param noise_scale 可选的噪声放松倍数，若指定则将里程计噪声 sigma 乘以该倍数（用于边界帧场景）
    void addOdomFactor(size_t from_id, size_t to_id,
                       const Eigen::Isometry3d& from_pose,
                       const Eigen::Isometry3d& to_pose,
                       std::optional<Eigen::Isometry3d> initial_value = std::nullopt,
                       std::optional<double> noise_scale = std::nullopt);

    /// @brief 确保指定 ID 的帧在 ISAM2 中有初始值（防御性保护）
    /// @param id 帧 ID
    /// @param pose 初始位姿
    /// @return true 如果插入了新的初始值，false 如果已存在
    bool ensureInitialValue(size_t id, const Eigen::Isometry3d& pose);

    /// @brief 添加回环因子
    /// @param from_id 回环帧1 ID
    /// @param to_id 回环帧2 ID
    /// @param T_from_to 两帧之间的相对变换
    /// @param information 信息矩阵 (6x6)
    void addLoopFactor(size_t from_id, size_t to_id,
                       const Eigen::Isometry3d& T_from_to,
                       const Eigen::Matrix<double, 6, 6>& information);

    /// @brief 执行 ISAM2 增量优化
    /// @return 所有关键帧的优化后位姿 (id -> pose)
    std::map<size_t, Eigen::Isometry3d> optimize();

    /// @brief 获取指定关键帧的当前估计位姿
    /// @param id 关键帧 ID
    /// @return 位姿
    Eigen::Isometry3d getEstimate(size_t id) const;

    /// @brief 是否有待优化的回环因子
    bool hasLoopFactors() const { return has_new_loop_factor_; }

    /// @brief 移除最近添加的回环因子
    ///
    /// 当安全阀触发时，需要从 ISAM2 贝叶斯树中移除被拒绝的回环因子，
    /// 避免错误因子在后续优化中持续施加约束。
    /// 使用 GTSAM ISAM2::update() 的 removeFactorIndices 参数实现。
    ///
    /// @return true 如果成功移除，false 如果没有可移除的因子
    bool removeLastLoopFactor();

    /// @brief 安全阀回滚：用给定位姿覆盖 ISAM2 内部的 current_estimates_
    ///
    /// 当安全阀触发时，KeyframeManager 中的位姿被回滚到优化前，
    /// 但 ISAM2 内部的 current_estimates_ 仍是优化后的值。
    /// 此方法将 current_estimates_ 中对应变量的值覆盖为旧位姿，
    /// 确保后续 addOdomFactor 计算的相对位姿与 ISAM2 内部估计一致。
    ///
    /// @param poses 需要覆盖的位姿映射 (id -> pose)
    void overrideEstimates(const std::map<size_t, Eigen::Isometry3d>& poses);

   private:
#ifdef HAS_GTSAM
    /// @brief Eigen Isometry3d 转 GTSAM Pose3
    static gtsam::Pose3 toGtsamPose(const Eigen::Isometry3d& pose);

    /// @brief GTSAM Pose3 转 Eigen Isometry3d
    static Eigen::Isometry3d fromGtsamPose(const gtsam::Pose3& pose);

    /// @brief 信息矩阵转 GTSAM 噪声模型
    static gtsam::SharedNoiseModel toNoiseModel(const Eigen::Matrix<double, 6, 6>& information);

    std::unique_ptr<gtsam::ISAM2> isam2_;
    gtsam::NonlinearFactorGraph graph_;
    gtsam::Values initial_values_;
    gtsam::Values current_estimates_;
#endif

    bool has_new_loop_factor_ = false;
    bool is_initialized_ = false;

    /// @brief ISAM2 中已注入的因子总数（全局累积计数器）
    /// 用于计算新添加因子在 ISAM2 内部的全局索引
    size_t total_factor_count_ = 0;

    /// @brief 最近一次添加的回环因子在 ISAM2 中的全局索引
    /// 值为 -1 表示没有待移除的回环因子
    int64_t last_loop_factor_index_ = -1;

    // 噪声模型参数（来自 PoseGraphConfig，运行时可配置）
    PoseGraphConfig config_;
};

}  // namespace legkilo

#endif  // LEG_KILO_CORE_LOOP_CLOSURE_POSE_GRAPH_OPTIMIZER_H_
