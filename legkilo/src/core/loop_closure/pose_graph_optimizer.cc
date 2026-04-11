#include "core/loop_closure/pose_graph_optimizer.h"

#include <glog/logging.h>

namespace legkilo {

#ifdef HAS_GTSAM

PoseGraphOptimizer::PoseGraphOptimizer(const PoseGraphConfig& config) : config_(config) {
    gtsam::ISAM2Params params;
    params.relinearizeThreshold = 0.1;
    params.relinearizeSkip = 1;
    isam2_ = std::make_unique<gtsam::ISAM2>(params);
}

void PoseGraphOptimizer::addPriorFactor(size_t id, const Eigen::Isometry3d& pose) {
    gtsam::Pose3 gtsam_pose = toGtsamPose(pose);

    // 先验噪声模型
    auto noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << config_.prior_rot_noise, config_.prior_rot_noise, config_.prior_rot_noise,
                              config_.prior_trans_noise, config_.prior_trans_noise, config_.prior_trans_noise).finished());

    graph_.addPrior(gtsam::Symbol('x', id), gtsam_pose, noise);
    initial_values_.insert(gtsam::Symbol('x', id), gtsam_pose);
    is_initialized_ = true;

    LOG(INFO) << "[PoseGraphOptimizer] 添加先验因子 ID=" << id;
}

void PoseGraphOptimizer::addOdomFactor(size_t from_id, size_t to_id,
                                        const Eigen::Isometry3d& from_pose,
                                        const Eigen::Isometry3d& to_pose,
                                        std::optional<Eigen::Isometry3d> initial_value,
                                        std::optional<double> noise_scale) {
    // 【防御性检查】from_id 是否已存在于 ISAM2 中
    gtsam::Symbol from_sym('x', from_id);
    if (!initial_values_.exists(from_sym) && !current_estimates_.exists(from_sym)) {
        LOG(ERROR) << "[PoseGraphOptimizer] from_id=" << from_id
                   << " 在 ISAM2 中不存在！尝试补救插入初始值";
        initial_values_.insert(from_sym, toGtsamPose(from_pose));
    }

    // 计算相对变换
    Eigen::Isometry3d relative_pose = from_pose.inverse() * to_pose;
    gtsam::Pose3 gtsam_relative = toGtsamPose(relative_pose);

    // 里程计噪声模型（支持可选的放松倍数）
    double scale = noise_scale.value_or(1.0);
    auto noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << config_.odom_rot_noise * scale, config_.odom_rot_noise * scale, config_.odom_rot_noise * scale,
                              config_.odom_trans_noise * scale, config_.odom_trans_noise * scale, config_.odom_trans_noise * scale).finished());

    graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', from_id), gtsam::Symbol('x', to_id), gtsam_relative, noise));

    // 添加初始值（如果尚未存在）
    // 若调用方指定了 initial_value，则使用它代替 to_pose 作为 ISAM2 初始值
    // 这在暂缓因子 flush 场景下很重要：相对位姿在旧坐标系中计算，但初始值需要在新坐标系中
    gtsam::Symbol sym('x', to_id);
    if (!initial_values_.exists(sym) && !current_estimates_.exists(sym)) {
        const Eigen::Isometry3d& init_pose = initial_value.has_value() ? initial_value.value() : to_pose;
        initial_values_.insert(sym, toGtsamPose(init_pose));
    }
}

bool PoseGraphOptimizer::ensureInitialValue(size_t id, const Eigen::Isometry3d& pose) {
    gtsam::Symbol sym('x', id);
    if (!initial_values_.exists(sym) && !current_estimates_.exists(sym)) {
        initial_values_.insert(sym, toGtsamPose(pose));
        LOG(WARNING) << "[PoseGraphOptimizer] ensureInitialValue: 为缺失的 x" << id << " 插入初始值";
        return true;
    }
    return false;
}

void PoseGraphOptimizer::addLoopFactor(size_t from_id, size_t to_id,
                                        const Eigen::Isometry3d& T_from_to,
                                        const Eigen::Matrix<double, 6, 6>& information) {
    // 【排列一致性验证】information 来自 small_gicp 的 RegistrationResult::H，
    // 其 Jacobian J 的列排列为 [rot(3), trans(3)]（见 gicp_factor.hpp），
    // 因此 H = J^T * M * J 也是 [rot, trans] 排列。
    // GTSAM Pose3 的切空间约定同样为 [rot(3), trans(3)]，两者一致，无需交换行列块。
    //
    // 前置检查：信息矩阵有效性校验
    if (!information.allFinite()) {
        LOG(WARNING) << "[PoseGraphOptimizer] 信息矩阵包含 NaN/Inf，使用默认对角噪声模型";
    }

    gtsam::Pose3 gtsam_relative = toGtsamPose(T_from_to);
    auto noise = toNoiseModel(information);

    // 记录该回环因子在 graph_ 中的局部索引（添加前的 size 即为新因子的索引）
    // 全局索引 = total_factor_count_ + 局部索引
    size_t local_index = graph_.size();
    last_loop_factor_index_ = static_cast<int64_t>(total_factor_count_ + local_index);

    graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', from_id), gtsam::Symbol('x', to_id), gtsam_relative, noise));

    has_new_loop_factor_ = true;

    LOG(INFO) << "[PoseGraphOptimizer] 添加回环因子: " << from_id << " <-> " << to_id
              << " (全局因子索引=" << last_loop_factor_index_ << ")";
}

std::map<size_t, Eigen::Isometry3d> PoseGraphOptimizer::optimize() {
    std::map<size_t, Eigen::Isometry3d> optimized_poses;

    if (!is_initialized_) {
        LOG(WARNING) << "[PoseGraphOptimizer] 优化器未初始化";
        return optimized_poses;
    }

    try {
        // ISAM2 增量更新：将新因子和初始值注入贝叶斯树
        isam2_->update(graph_, initial_values_);
        // 第二次空 update 触发额外的重线性化迭代（GTSAM 官方推荐做法）。
        // 回环因子可能引入大修正，导致第一次 update 后部分变量的线性化点过时，
        // 额外一次 update 使结果更接近批量优化。
        isam2_->update();

        // 获取当前估计
        current_estimates_ = isam2_->calculateEstimate();

        // 更新全局因子计数器：累加本次注入的因子数量
        total_factor_count_ += graph_.size();

        // 清空待处理的图和初始值。
        // ISAM2 内部已存储所有因子，外部容器仅用于暂存增量部分，
        // 清空后避免下次 optimize() 时重复添加。
        graph_.resize(0);
        initial_values_.clear();

        // 提取所有位姿
        for (const auto& key_value : current_estimates_) {
            gtsam::Symbol sym(key_value.key);
            if (sym.chr() == 'x') {
                size_t id = sym.index();
                gtsam::Pose3 pose = current_estimates_.at<gtsam::Pose3>(key_value.key);
                optimized_poses[id] = fromGtsamPose(pose);
            }
        }

        has_new_loop_factor_ = false;
        LOG(INFO) << "[PoseGraphOptimizer] 优化完成，更新了 " << optimized_poses.size() << " 个位姿";

    } catch (const std::exception& e) {
        LOG(ERROR) << "[PoseGraphOptimizer] 优化失败: " << e.what();
        // 【关键修复】优化失败时必须清理 graph_ 和 initial_values_，
        // 避免残留数据导致下次 optimize() 时 ISAM2::update() 尝试重复插入已存在的 key。
        // 场景：isam2_->update() 成功注入了部分 key 到 ISAM2 内部，
        //       但后续的 calculateEstimate() 或第二次 update() 失败，
        //       此时 graph_ 和 initial_values_ 未被清理，下次 optimize() 会重复注入。
        total_factor_count_ += graph_.size();
        graph_.resize(0);
        initial_values_.clear();
        // 尝试重新获取 current_estimates_ 以保持与 ISAM2 内部状态一致
        try {
            current_estimates_ = isam2_->calculateEstimate();
        } catch (...) {
            LOG(ERROR) << "[PoseGraphOptimizer] 优化失败后重新获取估计也失败，ISAM2 状态可能不一致";
        }
    }

    return optimized_poses;
}

Eigen::Isometry3d PoseGraphOptimizer::getEstimate(size_t id) const {
    try {
        gtsam::Symbol sym('x', id);
        if (current_estimates_.exists(sym)) {
            return fromGtsamPose(current_estimates_.at<gtsam::Pose3>(sym));
        }
    } catch (const std::exception& e) {
        LOG(WARNING) << "[PoseGraphOptimizer] 获取估计失败 ID=" << id << ": " << e.what();
    }
    return Eigen::Isometry3d::Identity();
}

bool PoseGraphOptimizer::removeLastLoopFactor() {
    if (last_loop_factor_index_ < 0) {
        LOG(WARNING) << "[PoseGraphOptimizer] 没有可移除的回环因子";
        return false;
    }

    try {
        // 使用 ISAM2::update() 的 removeFactorIndices 参数移除被拒绝的回环因子
        gtsam::FactorIndices factor_indices_to_remove;
        factor_indices_to_remove.push_back(static_cast<size_t>(last_loop_factor_index_));

        // 执行空的增量更新，仅移除指定因子
        isam2_->update(gtsam::NonlinearFactorGraph(), gtsam::Values(), factor_indices_to_remove);
        // 额外一次空 update 确保贝叶斯树完全更新
        isam2_->update();

        // 重新获取估计值，使 current_estimates_ 与 ISAM2 内部状态一致
        current_estimates_ = isam2_->calculateEstimate();

        LOG(INFO) << "\033[33m[PoseGraphOptimizer] 已从 ISAM2 移除回环因子 (全局索引="
                  << last_loop_factor_index_ << ")\033[0m";

        last_loop_factor_index_ = -1;
        return true;

    } catch (const std::exception& e) {
        LOG(ERROR) << "[PoseGraphOptimizer] 移除回环因子失败: " << e.what();
        last_loop_factor_index_ = -1;
        return false;
    }
}

void PoseGraphOptimizer::overrideEstimates(const std::map<size_t, Eigen::Isometry3d>& poses) {
    if (!is_initialized_ || poses.empty()) return;

    size_t updated = 0;
    for (const auto& [id, pose] : poses) {
        gtsam::Symbol sym('x', id);
        if (current_estimates_.exists(sym)) {
            current_estimates_.update(sym, toGtsamPose(pose));
            ++updated;
        }
    }

    LOG(INFO) << "[PoseGraphOptimizer] overrideEstimates: 覆盖了 " << updated
              << "/" << poses.size() << " 个变量的估计值";
}

gtsam::Pose3 PoseGraphOptimizer::toGtsamPose(const Eigen::Isometry3d& pose) {
    return gtsam::Pose3(gtsam::Rot3(pose.rotation()), gtsam::Point3(pose.translation()));
}

Eigen::Isometry3d PoseGraphOptimizer::fromGtsamPose(const gtsam::Pose3& pose) {
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    result.linear() = pose.rotation().matrix();
    result.translation() = pose.translation();
    return result;
}

gtsam::SharedNoiseModel PoseGraphOptimizer::toNoiseModel(const Eigen::Matrix<double, 6, 6>& information) {
    // 默认对角噪声模型（作为各种异常情况的回退方案）
    auto default_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.05, 0.05, 0.05, 0.1, 0.1, 0.1).finished());

    // 检查信息矩阵是否包含 NaN/Inf
    if (!information.allFinite()) {
        LOG(WARNING) << "[PoseGraphOptimizer] 信息矩阵包含 NaN/Inf，使用默认对角噪声模型";
        return default_noise;
    }

    // 检查信息矩阵行列式是否接近零（不可逆）
    double det = information.determinant();
    if (!std::isfinite(det) || std::abs(det) < 1e-12) {
        LOG(WARNING) << "[PoseGraphOptimizer] 信息矩阵行列式过小或不可逆 (det=" << det
                     << ")，使用默认对角噪声模型";
        return default_noise;
    }

    // 从信息矩阵计算协方差矩阵
    Eigen::Matrix<double, 6, 6> cov = information.inverse();

    // 检查协方差矩阵是否包含 NaN/Inf
    if (!cov.allFinite()) {
        LOG(WARNING) << "[PoseGraphOptimizer] 协方差矩阵包含 NaN/Inf，使用默认对角噪声模型";
        return default_noise;
    }

    // 确保协方差矩阵是正定的
    // 注意：使用 1e-10 而非严格零作为阈值，避免浮点精度导致理论正定矩阵被误判。
    // 例如 information.inverse() 可能产生极小负特征值（如 -1e-15）。
    constexpr double kMinEigenvalue = 1e-10;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(cov);
    double min_eigenvalue = solver.eigenvalues().minCoeff();

    if (min_eigenvalue <= -kMinEigenvalue) {
        // 特征值显著为负，信息矩阵本身有问题，回退到默认噪声模型
        LOG(WARNING) << "[PoseGraphOptimizer] 协方差矩阵非正定 (min_eigenvalue="
                     << min_eigenvalue << ")，使用默认对角噪声模型";
        return default_noise;
    }

    if (min_eigenvalue < kMinEigenvalue) {
        // 特征值接近零但未显著为负（浮点精度问题），添加小对角扰动使其正定
        double regularization = kMinEigenvalue - min_eigenvalue;
        cov += regularization * Eigen::Matrix<double, 6, 6>::Identity();
        LOG(INFO) << "[PoseGraphOptimizer] 协方差矩阵接近奇异，添加正则化扰动 "
                  << regularization;
    }

    return gtsam::noiseModel::Gaussian::Covariance(cov);
}

#else  // !HAS_GTSAM

// 无 GTSAM 时的空实现
PoseGraphOptimizer::PoseGraphOptimizer(const PoseGraphConfig& /*config*/) {
    LOG(WARNING) << "[PoseGraphOptimizer] GTSAM 未安装，位姿图优化不可用";
}

void PoseGraphOptimizer::addPriorFactor(size_t /*id*/, const Eigen::Isometry3d& /*pose*/) {}

void PoseGraphOptimizer::addOdomFactor(size_t /*from_id*/, size_t /*to_id*/,
                                        const Eigen::Isometry3d& /*from_pose*/,
                                        const Eigen::Isometry3d& /*to_pose*/,
                                        std::optional<Eigen::Isometry3d> /*initial_value*/,
                                        std::optional<double> /*noise_scale*/) {}

bool PoseGraphOptimizer::ensureInitialValue(size_t /*id*/, const Eigen::Isometry3d& /*pose*/) { return false; }

void PoseGraphOptimizer::addLoopFactor(size_t /*from_id*/, size_t /*to_id*/,
                                        const Eigen::Isometry3d& /*T_from_to*/,
                                        const Eigen::Matrix<double, 6, 6>& /*information*/) {}

std::map<size_t, Eigen::Isometry3d> PoseGraphOptimizer::optimize() {
    return {};
}

Eigen::Isometry3d PoseGraphOptimizer::getEstimate(size_t /*id*/) const {
    return Eigen::Isometry3d::Identity();
}

void PoseGraphOptimizer::overrideEstimates(const std::map<size_t, Eigen::Isometry3d>& /*poses*/) {}

bool PoseGraphOptimizer::removeLastLoopFactor() { return false; }

#endif  // HAS_GTSAM

}  // namespace legkilo
