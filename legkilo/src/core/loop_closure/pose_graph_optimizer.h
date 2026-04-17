#ifndef LEG_KILO_CORE_LOOP_CLOSURE_POSE_GRAPH_OPTIMIZER_H_
#define LEG_KILO_CORE_LOOP_CLOSURE_POSE_GRAPH_OPTIMIZER_H_

#include <array>
#include <map>
#include <optional>
#include <tuple>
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

    /// @brief 信息矩阵异常时的回退噪声模型 sigma 值
    /// 顺序: [rot_x, rot_y, rot_z, trans_x, trans_y, trans_z]
    /// 当信息矩阵包含 NaN/Inf、不可逆或非正定时，使用此固定对角噪声模型
    std::array<double, 6> fallback_noise_sigmas = {0.05, 0.05, 0.05, 0.1, 0.1, 0.1};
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
    /// @param force_rebuild 是否在覆盖后强制重建 ISAM2 实例，以确保贝叶斯树内部的
    ///        线性化点与 current_estimates_ 一致。安全阀回滚场景应设为 true。
    void overrideEstimates(const std::map<size_t, Eigen::Isometry3d>& poses,
                           bool force_rebuild = false);

    /// @brief 是否处于降级模式（ISAM2 重建失败后仅添加因子不执行优化）
    bool isDegraded() const { return is_degraded_; }

    /// @brief 是否发生了"重新开始"回退（历史优化数据已丢失）
    /// 上层（LoopClosureHandler）应在检测到此标志后重置相关状态
    bool isReset() const { return is_reset_; }

    /// @brief 清除重置标志（上层处理完重置后调用）
    void clearReset() { is_reset_ = false; }

    /// @brief 快照恢复：将 ISAM2 恢复到最近一次回环优化前的精确状态
    ///
    /// 当安全阀触发时，使用优化前保存的快照重建 ISAM2 实例，
    /// 避免 rebuildISAM2() 从 current_estimates_ 反算里程计因子导致的累积误差。
    /// 快照恢复后的 ISAM2 状态与 optimize() 调用前完全一致。
    ///
    /// @return true 如果快照恢复成功，false 如果快照不可用或恢复失败
    bool rollbackToSnapshot();

    /// @brief 清除所有历史回环因子并重建 ISAM2
    ///
    /// 当检测到历史回环因子累积导致全局优化异常时调用。
    /// 清除 accepted_loop_factors_ 中的所有历史回环因子，
    /// 然后使用 rebuildISAM2() 仅基于里程计因子和先验因子重建 ISAM2。
    ///
    /// @return true 如果重建成功，false 如果重建失败
    bool clearLoopFactorsAndRebuild();

   private:
#ifdef HAS_GTSAM
    /// @brief Eigen Isometry3d 转 GTSAM Pose3
    static gtsam::Pose3 toGtsamPose(const Eigen::Isometry3d& pose);

    /// @brief GTSAM Pose3 转 Eigen Isometry3d
    static Eigen::Isometry3d fromGtsamPose(const gtsam::Pose3& pose);

    /// @brief 信息矩阵转 GTSAM 噪声模型
    /// @note 非 static：需要访问 config_.fallback_noise_sigmas 作为异常回退噪声
    gtsam::SharedNoiseModel toNoiseModel(const Eigen::Matrix<double, 6, 6>& information) const;

    /// @brief 重建 ISAM2 实例（使用 current_estimates_ 和已记录的里程计因子链）
    /// @return true 如果重建成功，false 如果重建失败
    bool rebuildISAM2();

    /// @brief 最小重建：仅使用最后 N 个连续帧构建短链因子图进行重建
    /// @param max_frames 最大帧数（默认 100）
    /// @return true 如果重建成功，false 如果重建失败
    bool minimalRebuildISAM2(size_t max_frames = 100);

    /// @brief 终极回退：创建全新空 ISAM2 实例，仅保留最后一帧作为先验
    /// @return true 如果重置成功，false 如果重置失败
    bool resetISAM2();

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

    /// @brief 已添加的里程计因子对记录，供 rebuildISAM2() 重建时使用
    /// 存储 (from_id, to_id) 对，按添加顺序排列
    std::vector<std::pair<size_t, size_t>> odom_factor_pairs_;

    /// @brief 已接受的回环因子持久化记录，供 rebuildISAM2() 重建时使用
    /// 存储 (from_id, to_id, relative_pose, information_matrix)，按添加顺序排列。
    /// 安全阀回滚时会从此列表中移除被拒绝的回环因子。
    struct LoopFactorRecord {
        size_t from_id;
        size_t to_id;
        Eigen::Isometry3d T_from_to;
        Eigen::Matrix<double, 6, 6> information;
    };
    std::vector<LoopFactorRecord> accepted_loop_factors_;

    /// @brief 先验因子的帧 ID（第一个关键帧），供 rebuildISAM2() 重建时使用
    size_t prior_id_ = 0;

    /// @brief 降级模式标志：ISAM2 重建失败后仅添加因子不执行优化
    bool is_degraded_ = false;

    /// @brief 重置标志：当执行"重新开始"回退时设置为 true，通知上层重置相关状态
    bool is_reset_ = false;

    /// @brief ISAM2 优化前状态快照，用于安全阀回滚时精确恢复
    /// 仅在存在回环因子的 optimize() 调用前保存，避免每帧拷贝开销
    struct ISAM2Snapshot {
#ifdef HAS_GTSAM
        gtsam::Values current_estimates;          ///< 优化前的估计值深拷贝
        gtsam::NonlinearFactorGraph graph;        ///< 待注入的增量因子图深拷贝
        gtsam::Values initial_values;             ///< 待注入的初始值深拷贝
#endif
        size_t total_factor_count = 0;            ///< 全局因子计数器
        int64_t last_loop_factor_index = -1;      ///< 最近回环因子索引
        size_t accepted_loop_factors_size = 0;    ///< 回环因子列表大小（回滚时截断）
        size_t odom_factor_pairs_size = 0;        ///< 里程计因子对列表大小（回滚时截断）
        bool valid = false;                       ///< 快照有效性标志
    };
    ISAM2Snapshot snapshot_;

    /// @brief optimize() 连续失败计数器，用于触发 ISAM2 重建
    int consecutive_optimize_failures_ = 0;
};

}  // namespace legkilo

#endif  // LEG_KILO_CORE_LOOP_CLOSURE_POSE_GRAPH_OPTIMIZER_H_