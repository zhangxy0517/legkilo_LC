#ifndef LEG_KILO_CORE_LOOP_CLOSURE_LOOP_GICP_VERIFIER_H_
#define LEG_KILO_CORE_LOOP_CLOSURE_LOOP_GICP_VERIFIER_H_

#include <optional>
#include <string>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "common/pcl_types.h"

namespace legkilo {

/// @brief GICP 几何验证配置
struct LoopGicpConfig {
    int min_inliers = 100;              ///< 最小内点数量（验证通过阈值）
    int min_registration_points = 100;  ///< 尝试配准的最低有效点数（与 min_inliers 解耦）
    double fitness_thresh = 0.3;        ///< fitness score 阈值
    double max_correspondence_dist = 2.0;  ///< 最大对应点距离
    int max_iterations = 50;            ///< 最大迭代次数
    int num_threads = 4;                ///< 线程数
    double downsampling_resolution = 0.5;  ///< GICP 预处理降采样分辨率 (m)，必须 > 0
    bool dense_enable = false;              ///< 是否启用 Sparse-to-Dense 模式（合并候选帧前后 N 帧点云为稠密 target）
    int dense_nearby_frames = 3;            ///< 候选帧前后各取的邻近帧数（范围 1~10，默认 3）
    double min_overlap_ratio = 0.5;         ///< 最小重叠率阈值（inliers / 降采样后 source 点数，范围 (0,1]）
};

/// @brief 几何验证结果
struct VerificationResult {
    Eigen::Isometry3d T_target_source = Eigen::Isometry3d::Identity();  ///< 相对变换矩阵
    Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Identity();  ///< 信息矩阵
    size_t num_inliers = 0;     ///< 内点数量
    double fitness_score = 0.0; ///< fitness score
    double overlap_ratio = 0.0; ///< 重叠率（inliers / 降采样后 source 点数）
    bool converged = false;     ///< 是否收敛
    bool success = false;       ///< 验证是否通过
    bool used_identity_guess = false;  ///< 是否仅第二次尝试（单位矩阵/仅平移猜测）通过
    size_t first_attempt_inliers = 0;  ///< 第一次尝试的 inliers 数量（用于后续审查）
    std::string fail_reason;    ///< 验证失败原因（仅在 success=false 时有效）
};

/// @brief 基于 small_gicp 的回环几何验证器
/// 对回环候选帧对进行精确的点云配准验证，过滤误检
class LoopGicpVerifier {
   public:
    explicit LoopGicpVerifier(const LoopGicpConfig& config);
    ~LoopGicpVerifier() = default;

    /// @brief 验证回环候选
    /// @param target_cloud 目标帧点云（历史关键帧，或 Dense 模式下已预降采样的多帧合并点云）
    /// @param source_cloud 源帧点云（当前关键帧，已以 keyframe_cloud_voxel_size 降采样）
    /// @param init_guess 初始位姿猜测（T_target_source）
    /// @param is_dense_target true 表示 target 为 Dense 多帧合并点云（调用侧已预降采样）；
    ///        无论此值为何，target 和 source 均跳过 GICP 内部体素降采样（因为输入点云已降采样），
    ///        仅执行 KD-Tree 构建和协方差估计
    /// @return 始终返回 VerificationResult，通过 success 字段判断是否通过，fail_reason 记录失败原因
    VerificationResult verify(const CloudPtr& target_cloud,
                              const CloudPtr& source_cloud,
                              const Eigen::Isometry3d& init_guess = Eigen::Isometry3d::Identity(),
                              bool is_dense_target = false) const;

   private:
    LoopGicpConfig config_;
};

}  // namespace legkilo

#endif  // LEG_KILO_CORE_LOOP_CLOSURE_LOOP_GICP_VERIFIER_H_
