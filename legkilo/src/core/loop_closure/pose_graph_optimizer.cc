#include "core/loop_closure/pose_graph_optimizer.h"

#include <unordered_set>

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
    prior_id_ = id;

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

    // 记录里程计因子对，供 rebuildISAM2() 重建时使用
    odom_factor_pairs_.emplace_back(from_id, to_id);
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

    // 记录回环因子到持久化列表，供 rebuildISAM2() 重建时使用
    accepted_loop_factors_.push_back({from_id, to_id, T_from_to, information});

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

    // 【降级模式】ISAM2 重建失败后仅添加因子不执行优化，避免无限重试
    if (is_degraded_) {
        LOG(WARNING) << "[PoseGraphOptimizer] 优化器处于降级模式，跳过优化（仅保留因子）";
        total_factor_count_ += graph_.size();
        graph_.resize(0);
        initial_values_.clear();
        return optimized_poses;
    }

    try {
        // 【防御性检查】检测并移除 initial_values_ 中未被任何因子约束的欠约束变量
        // 这是防止 IndeterminantLinearSystemException 的最后一道防线：
        // 如果某个变量仅有初始值但没有任何因子引用它，且它也不在 ISAM2 已有的估计中，
        // 则该变量在贝叶斯树中将是欠约束的，会导致线性系统不可解。
        {
            // 收集 graph_ 中所有因子引用的变量 key
            gtsam::KeySet referenced_keys;
            for (size_t i = 0; i < graph_.size(); ++i) {
                if (graph_[i]) {
                    for (gtsam::Key key : graph_[i]->keys()) {
                        referenced_keys.insert(key);
                    }
                }
            }

            // 找出 initial_values_ 中未被引用且不在 ISAM2 已有估计中的变量
            gtsam::KeyVector keys_to_remove;
            for (const auto& key_value : initial_values_) {
                gtsam::Key key = key_value.key;
                bool in_graph = referenced_keys.count(key) > 0;
                bool in_isam2 = current_estimates_.exists(key);
                if (!in_graph && !in_isam2) {
                    keys_to_remove.push_back(key);
                }
            }

            // 移除欠约束变量
            for (gtsam::Key key : keys_to_remove) {
                gtsam::Symbol sym(key);
                LOG(WARNING) << "[PoseGraphOptimizer] 防御性检查: 移除欠约束变量 x"
                             << sym.index() << "（无因子引用且不在 ISAM2 中）";
                initial_values_.erase(key);
            }
        }

        // 【快照保存】仅在存在回环因子时保存快照，用于安全阀回滚时精确恢复
        // 在 isam2_->update() 之前保存，确保快照中的状态是优化前的精确值
        if (has_new_loop_factor_) {
            snapshot_.current_estimates = current_estimates_;
            snapshot_.graph = graph_;
            snapshot_.initial_values = initial_values_;
            snapshot_.total_factor_count = total_factor_count_;
            snapshot_.last_loop_factor_index = last_loop_factor_index_;
            snapshot_.accepted_loop_factors_size = accepted_loop_factors_.size();
            snapshot_.odom_factor_pairs_size = odom_factor_pairs_.size();
            snapshot_.valid = true;
            LOG(INFO) << "[PoseGraphOptimizer] 已保存 ISAM2 快照: "
                      << "估计值数=" << current_estimates_.size()
                      << " 增量因子数=" << graph_.size()
                      << " 增量初始值数=" << initial_values_.size()
                      << " 全局因子计数=" << total_factor_count_
                      << " 回环因子数=" << accepted_loop_factors_.size()
                      << " 里程计因子对数=" << odom_factor_pairs_.size();
        }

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
        consecutive_optimize_failures_ = 0;  // 优化成功，重置连续失败计数器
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

        // 【恢复机制】连续失败计数，超过阈值时触发 ISAM2 重建
        ++consecutive_optimize_failures_;
        constexpr int kMaxConsecutiveFailures = 3;
        if (consecutive_optimize_failures_ >= kMaxConsecutiveFailures) {
            LOG(WARNING) << "[PoseGraphOptimizer] optimize() 连续失败 "
                         << consecutive_optimize_failures_ << " 次，尝试重建 ISAM2...";
            if (rebuildISAM2()) {
                consecutive_optimize_failures_ = 0;
                LOG(INFO) << "[PoseGraphOptimizer] ISAM2 重建成功，优化器已恢复";
            } else {
                LOG(ERROR) << "[PoseGraphOptimizer] ISAM2 重建失败，优化器进入降级模式";
                is_degraded_ = true;
            }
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

bool PoseGraphOptimizer::rollbackToSnapshot() {
    if (!snapshot_.valid) {
        LOG(ERROR) << "[PoseGraphOptimizer] 快照恢复失败: 快照不可用（未保存或已消费）";
        return false;
    }

    try {
        // 1. 创建新的 ISAM2 实例（使用与当前相同的参数）
        gtsam::ISAM2Params params;
        params.relinearizeThreshold = 0.1;
        params.relinearizeSkip = 1;
        auto new_isam2 = std::make_unique<gtsam::ISAM2>(params);

        // 2. 从快照的 current_estimates 中提取所有有效位姿
        std::map<size_t, gtsam::Pose3> poses;
        for (const auto& key_value : snapshot_.current_estimates) {
            gtsam::Symbol sym(key_value.key);
            if (sym.chr() == 'x') {
                poses[sym.index()] = snapshot_.current_estimates.at<gtsam::Pose3>(key_value.key);
            }
        }

        if (poses.empty()) {
            LOG(ERROR) << "[PoseGraphOptimizer] 快照恢复失败: 快照 current_estimates 为空";
            snapshot_.valid = false;
            return false;
        }

        // 3. 构建完整因子图
        gtsam::NonlinearFactorGraph rebuild_graph;
        gtsam::Values rebuild_values;

        // 3.1 添加先验因子
        auto prior_it = poses.find(prior_id_);
        if (prior_it == poses.end()) {
            prior_it = poses.begin();
            LOG(WARNING) << "[PoseGraphOptimizer] 快照恢复: prior_id_=" << prior_id_
                         << " 不在快照中，回退使用最小 ID=" << prior_it->first;
        }

        auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << config_.prior_rot_noise, config_.prior_rot_noise, config_.prior_rot_noise,
                                  config_.prior_trans_noise, config_.prior_trans_noise, config_.prior_trans_noise).finished());
        rebuild_graph.addPrior(gtsam::Symbol('x', prior_it->first), prior_it->second, prior_noise);

        // 3.2 插入所有位姿的初始值
        for (const auto& [id, pose] : poses) {
            rebuild_values.insert(gtsam::Symbol('x', id), pose);
        }

        // 3.3 从快照 current_estimates 反算里程计因子（截断到快照时的大小）
        // 【关键改进】使用快照中优化前的精确值反算，而非被优化修改过的 current_estimates_
        auto odom_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << config_.odom_rot_noise, config_.odom_rot_noise, config_.odom_rot_noise,
                                  config_.odom_trans_noise, config_.odom_trans_noise, config_.odom_trans_noise).finished());

        size_t odom_count = 0;
        size_t odom_limit = snapshot_.odom_factor_pairs_size;
        for (size_t i = 0; i < odom_limit && i < odom_factor_pairs_.size(); ++i) {
            auto from_id = odom_factor_pairs_[i].first;
            auto to_id = odom_factor_pairs_[i].second;
            auto from_it = poses.find(from_id);
            auto to_it = poses.find(to_id);
            if (from_it != poses.end() && to_it != poses.end()) {
                gtsam::Pose3 relative = from_it->second.between(to_it->second);
                rebuild_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', from_id), gtsam::Symbol('x', to_id), relative, odom_noise));
                ++odom_count;
            }
        }

        // 3.4 重建已接受的回环因子（截断到快照时的大小，排除被拒绝的回环因子）
        size_t loop_count = 0;
        size_t loop_limit = snapshot_.accepted_loop_factors_size;
        for (size_t i = 0; i < loop_limit && i < accepted_loop_factors_.size(); ++i) {
            const auto& lf = accepted_loop_factors_[i];
            auto lf_from_it = poses.find(lf.from_id);
            auto lf_to_it = poses.find(lf.to_id);
            if (lf_from_it != poses.end() && lf_to_it != poses.end()) {
                gtsam::Pose3 lf_relative = toGtsamPose(lf.T_from_to);
                auto lf_noise = toNoiseModel(lf.information);
                rebuild_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', lf.from_id), gtsam::Symbol('x', lf.to_id), lf_relative, lf_noise));
                ++loop_count;
            }
        }

        // 4. 注入快照中的增量因子图和初始值（不含被拒绝的回环因子）
        // 快照的 graph_ 中包含了 optimize() 调用时待注入的增量因子（里程计因子等），
        // 但其中最后一个因子是被拒绝的回环因子，需要排除
        // 注意：快照的 graph_ 中可能包含多个因子（里程计 + 回环），
        // 回环因子是最后添加的，所以排除最后一个即可
        if (snapshot_.graph.size() > 0) {
            // 【防御性断言】验证最后一个因子确实是 BetweenFactor<Pose3>（回环因子）
            auto last_factor = snapshot_.graph.back();
            if (last_factor && !dynamic_cast<gtsam::BetweenFactor<gtsam::Pose3>*>(last_factor.get())) {
                LOG(WARNING) << "[PoseGraphOptimizer] rollbackToSnapshot: 快照增量因子图的最后一个因子"
                             << "不是 BetweenFactor<Pose3>，排除逻辑的假设可能不成立";
            }

            // 将快照增量因子图中除最后一个回环因子外的因子加入重建图
            // 最后一个因子是被拒绝的回环因子（由 addLoopFactor 添加）
            size_t incremental_count = snapshot_.graph.size() - 1;  // 排除回环因子
            for (size_t i = 0; i < incremental_count; ++i) {
                if (snapshot_.graph[i]) {
                    rebuild_graph.add(snapshot_.graph[i]);
                }
            }

            // 将快照增量初始值加入重建初始值（避免重复插入已存在的 key）
            for (const auto& key_value : snapshot_.initial_values) {
                if (!rebuild_values.exists(key_value.key)) {
                    rebuild_values.insert(key_value.key, snapshot_.initial_values.at(key_value.key));
                }
            }
        }

        // 5. 执行 update 完成重建
        new_isam2->update(rebuild_graph, rebuild_values);
        new_isam2->update();  // 额外一次确保收敛

        // 6. 替换旧的 ISAM2 实例
        isam2_ = std::move(new_isam2);

        // 7. 恢复 current_estimates_ 为快照值
        current_estimates_ = isam2_->calculateEstimate();

        // 8. 恢复计数器
        total_factor_count_ = rebuild_graph.size();
        last_loop_factor_index_ = snapshot_.last_loop_factor_index;

        // 9. 截断 accepted_loop_factors_ 和 odom_factor_pairs_ 到快照时的大小
        if (accepted_loop_factors_.size() > snapshot_.accepted_loop_factors_size) {
            accepted_loop_factors_.resize(snapshot_.accepted_loop_factors_size);
        }
        if (odom_factor_pairs_.size() > snapshot_.odom_factor_pairs_size) {
            odom_factor_pairs_.resize(snapshot_.odom_factor_pairs_size);
        }

        // 10. 清空增量缓冲区
        graph_.resize(0);
        initial_values_.clear();

        // 11. 标记快照已消费
        snapshot_.valid = false;

        // 12. 重置回环因子标志
        has_new_loop_factor_ = false;
        last_loop_factor_index_ = -1;

        LOG(WARNING) << "[PoseGraphOptimizer] 快照恢复成功: "
                     << "变量数=" << poses.size()
                     << " 里程计因子数=" << odom_count
                     << " 回环因子数=" << loop_count
                     << " 总因子数=" << rebuild_graph.size()
                     << " (已精确恢复到优化前状态)";
        return true;

    } catch (const std::exception& e) {
        LOG(ERROR) << "[PoseGraphOptimizer] 快照恢复异常: " << e.what()
                   << "，回退到 rebuildISAM2() 兜底方案";
        snapshot_.valid = false;

        // 兜底：回退到现有的 rebuildISAM2() 方案
        if (rebuildISAM2()) {
            LOG(WARNING) << "[PoseGraphOptimizer] 快照恢复失败后 rebuildISAM2() 兜底成功";
            return true;
        } else {
            LOG(ERROR) << "[PoseGraphOptimizer] 快照恢复和 rebuildISAM2() 均失败";
            return false;
        }
    }
}

bool PoseGraphOptimizer::clearLoopFactorsAndRebuild() {
    size_t cleared_count = accepted_loop_factors_.size();
    if (cleared_count == 0) {
        LOG(WARNING) << "[PoseGraphOptimizer] 无历史回环因子需要清除";
        return true;  // 没有回环因子，无需重建
    }

    LOG(WARNING) << "[PoseGraphOptimizer] 清除 " << cleared_count
                 << " 个历史回环因子，准备重建 ISAM2（仅保留里程计因子和先验因子）...";

    // 清除所有历史回环因子
    accepted_loop_factors_.clear();

    // 使快照失效（快照中可能包含旧的回环因子信息）
    snapshot_.valid = false;

    // 使用 rebuildISAM2() 重建（此时 accepted_loop_factors_ 为空，
    // rebuildISAM2() 的 4.5 步骤会跳过回环因子的重建）
    bool success = rebuildISAM2();

    if (success) {
        LOG(WARNING) << "[PoseGraphOptimizer] 历史回环因子清除并重建 ISAM2 成功: "
                     << "已清除 " << cleared_count << " 个回环因子";
    } else {
        LOG(ERROR) << "[PoseGraphOptimizer] 历史回环因子清除后重建 ISAM2 失败";
    }

    return success;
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

        // 从持久化列表中移除被拒绝的回环因子（最后一个即为刚添加的）
        if (!accepted_loop_factors_.empty()) {
            accepted_loop_factors_.pop_back();
        }

        LOG(INFO) << "\033[33m[PoseGraphOptimizer] 已从 ISAM2 移除回环因子 (全局索引="
                  << last_loop_factor_index_ << ")\033[0m";

        last_loop_factor_index_ = -1;
        return true;

    } catch (const std::exception& e) {
        LOG(ERROR) << "[PoseGraphOptimizer] 移除回环因子失败: " << e.what();
        last_loop_factor_index_ = -1;

        // 【恢复机制】尝试重建 ISAM2 实例，被拒绝的回环因子不会被纳入重建
        LOG(WARNING) << "[PoseGraphOptimizer] 移除因子失败，尝试通过重建 ISAM2 恢复...";
        if (rebuildISAM2()) {
            LOG(WARNING) << "[PoseGraphOptimizer] ISAM2 重建成功，回环因子已通过重建被移除";
            return true;
        } else {
            LOG(ERROR) << "[PoseGraphOptimizer] ISAM2 重建失败，优化器进入降级模式";
            is_degraded_ = true;
            return false;
        }
    }
}

void PoseGraphOptimizer::overrideEstimates(const std::map<size_t, Eigen::Isometry3d>& poses,
                                            bool force_rebuild) {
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

    // 【线性化点一致性修复】安全阀回滚后，ISAM2 贝叶斯树内部的线性化点
    // 仍基于优化后的（被拒绝的）位姿，与刚覆盖的 current_estimates_ 不一致。
    // 后续优化时 ISAM2 可能基于旧的线性化点产生不一致的结果。
    // 通过 rebuildISAM2() 彻底重建因子图，确保线性化点与 current_estimates_ 一致。
    if (force_rebuild) {
        LOG(WARNING) << "[PoseGraphOptimizer] overrideEstimates: force_rebuild=true，"
                     << "触发 ISAM2 重建以同步线性化点";
        if (rebuildISAM2()) {
            LOG(INFO) << "[PoseGraphOptimizer] overrideEstimates: ISAM2 重建成功，线性化点已同步";
        } else {
            LOG(ERROR) << "[PoseGraphOptimizer] overrideEstimates: ISAM2 重建失败，"
                       << "线性化点可能与 current_estimates_ 不一致";
        }
    }
}

bool PoseGraphOptimizer::rebuildISAM2() {
    LOG(WARNING) << "[PoseGraphOptimizer] 开始重建 ISAM2 实例...";

    try {
        // 1. 创建新的 ISAM2 实例（使用相同参数）
        gtsam::ISAM2Params params;
        params.relinearizeThreshold = 0.1;
        params.relinearizeSkip = 1;
        auto new_isam2 = std::make_unique<gtsam::ISAM2>(params);

        // 2. 从 current_estimates_ 中提取所有有效位姿
        std::map<size_t, gtsam::Pose3> poses;
        for (const auto& key_value : current_estimates_) {
            gtsam::Symbol sym(key_value.key);
            if (sym.chr() == 'x') {
                poses[sym.index()] = current_estimates_.at<gtsam::Pose3>(key_value.key);
            }
        }

        if (poses.empty()) {
            LOG(ERROR) << "[PoseGraphOptimizer] ISAM2 重建失败: current_estimates_ 为空";
            return false;
        }

        // 2.5 基于 odom_factor_pairs_ 构建连通性集合，过滤孤立变量
        // 根因：current_estimates_ 中可能存在被 markKeyframeInvalid() 标记的无效帧，
        // 它们在 odom_factor_pairs_ 中没有对应的里程计因子连接，
        // 导致重建时这些变量只有初始值但没有因子约束，引发 IndeterminantLinearSystemException。
        std::unordered_set<size_t> connected_ids;
        for (const auto& [from_id, to_id] : odom_factor_pairs_) {
            connected_ids.insert(from_id);
            connected_ids.insert(to_id);
        }

        // 从 poses 中移除不在连通集合中的孤立变量
        size_t isolated_count = 0;
        for (auto it = poses.begin(); it != poses.end(); ) {
            if (connected_ids.find(it->first) == connected_ids.end()) {
                LOG(WARNING) << "[PoseGraphOptimizer] ISAM2 重建: 排除孤立变量 x" << it->first
                             << "（不在里程计因子链中）";
                it = poses.erase(it);
                ++isolated_count;
            } else {
                ++it;
            }
        }

        if (isolated_count > 0) {
            LOG(WARNING) << "[PoseGraphOptimizer] ISAM2 重建: 共排除 " << isolated_count
                         << " 个孤立变量（无里程计因子约束）";
        }

        // 过滤后再次检查是否为空
        if (poses.empty()) {
            LOG(ERROR) << "[PoseGraphOptimizer] ISAM2 重建失败: 过滤孤立变量后无剩余位姿";
            return false;
        }

        // 3. 构建重建用的因子图和初始值
        gtsam::NonlinearFactorGraph rebuild_graph;
        gtsam::Values rebuild_values;

        // 添加先验因子（使用 prior_id_ 对应的位姿）
        auto prior_it = poses.find(prior_id_);
        if (prior_it == poses.end()) {
            // prior_id_ 不在连通集合中，回退使用连通集合中最小 ID 的帧作为先验
            prior_it = poses.begin();
            LOG(WARNING) << "[PoseGraphOptimizer] ISAM2 重建: prior_id_=" << prior_id_
                         << " 不在连通集合中，回退使用连通集合中最小 ID=" << prior_it->first << " 作为先验";
        }

        auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << config_.prior_rot_noise, config_.prior_rot_noise, config_.prior_rot_noise,
                                  config_.prior_trans_noise, config_.prior_trans_noise, config_.prior_trans_noise).finished());
        rebuild_graph.addPrior(gtsam::Symbol('x', prior_it->first), prior_it->second, prior_noise);

        // 插入所有位姿的初始值（仅连通集合中的变量）
        for (const auto& [id, pose] : poses) {
            rebuild_values.insert(gtsam::Symbol('x', id), pose);
        }

        // 4. 遍历已记录的里程计因子对，添加里程计因子
        auto odom_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << config_.odom_rot_noise, config_.odom_rot_noise, config_.odom_rot_noise,
                                  config_.odom_trans_noise, config_.odom_trans_noise, config_.odom_trans_noise).finished());

        size_t odom_count = 0;
        for (const auto& [from_id, to_id] : odom_factor_pairs_) {
            auto from_it = poses.find(from_id);
            auto to_it = poses.find(to_id);
            if (from_it != poses.end() && to_it != poses.end()) {
                gtsam::Pose3 relative = from_it->second.between(to_it->second);
                rebuild_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', from_id), gtsam::Symbol('x', to_id), relative, odom_noise));
                ++odom_count;
            }
        }

        // 4.5 重建已接受的回环因子（保留历史回环约束，避免位姿回退到未修正状态）
        size_t loop_count = 0;
        for (const auto& lf : accepted_loop_factors_) {
            auto lf_from_it = poses.find(lf.from_id);
            auto lf_to_it = poses.find(lf.to_id);
            if (lf_from_it != poses.end() && lf_to_it != poses.end()) {
                gtsam::Pose3 lf_relative = toGtsamPose(lf.T_from_to);
                auto lf_noise = toNoiseModel(lf.information);
                rebuild_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', lf.from_id), gtsam::Symbol('x', lf.to_id), lf_relative, lf_noise));
                ++loop_count;
            }
        }

        // 5. 执行一次 update 完成重建
        new_isam2->update(rebuild_graph, rebuild_values);
        new_isam2->update();  // 额外一次确保收敛

        // 6. 替换旧的 ISAM2 实例
        isam2_ = std::move(new_isam2);
        current_estimates_ = isam2_->calculateEstimate();

        // 重置相关状态
        graph_.resize(0);
        initial_values_.clear();
        total_factor_count_ = rebuild_graph.size();
        last_loop_factor_index_ = -1;
        has_new_loop_factor_ = false;

        LOG(WARNING) << "[PoseGraphOptimizer] ISAM2 重建成功: "
                     << "变量数=" << poses.size()
                     << " 里程计因子数=" << odom_count
                     << " 回环因子数=" << loop_count
                     << " 总因子数=" << total_factor_count_
                     << " 排除孤立变量数=" << isolated_count;
        return true;

    } catch (const std::exception& e) {
        LOG(ERROR) << "[PoseGraphOptimizer] ISAM2 完整重建失败: " << e.what();

        // 【第一级回退：最小重建】仅使用最后 N 个连续帧构建短链因子图
        LOG(WARNING) << "[PoseGraphOptimizer] 尝试第一级回退: 最小重建（最后 100 帧）...";
        if (minimalRebuildISAM2(100)) {
            LOG(WARNING) << "[PoseGraphOptimizer] 最小重建成功，优化器已部分恢复";
            return true;
        }

        // 【第二级回退：重新开始】创建全新空 ISAM2，仅保留最后一帧
        LOG(ERROR) << "[PoseGraphOptimizer] 最小重建也失败，尝试第二级回退: 重新开始...";
        if (resetISAM2()) {
            LOG(ERROR) << "[PoseGraphOptimizer] 已执行\"重新开始\"回退，历史优化数据已丢失";
            return true;
        }

        LOG(ERROR) << "[PoseGraphOptimizer] 所有重建策略均失败";
        return false;
    }
}

bool PoseGraphOptimizer::minimalRebuildISAM2(size_t max_frames) {
    LOG(WARNING) << "[PoseGraphOptimizer] 开始最小重建 ISAM2（最后 " << max_frames << " 帧）...";

    try {
        if (odom_factor_pairs_.empty() || current_estimates_.empty()) {
            LOG(ERROR) << "[PoseGraphOptimizer] 最小重建失败: 里程计因子对或估计值为空";
            return false;
        }

        // 1. 从 odom_factor_pairs_ 末尾取最后 max_frames 对，收集涉及的帧 ID
        size_t start_idx = odom_factor_pairs_.size() > max_frames
                               ? odom_factor_pairs_.size() - max_frames
                               : 0;

        std::unordered_set<size_t> recent_ids;
        for (size_t i = start_idx; i < odom_factor_pairs_.size(); ++i) {
            recent_ids.insert(odom_factor_pairs_[i].first);
            recent_ids.insert(odom_factor_pairs_[i].second);
        }

        // 2. 从 current_estimates_ 中提取这些帧的位姿
        std::map<size_t, gtsam::Pose3> poses;
        for (const auto& key_value : current_estimates_) {
            gtsam::Symbol sym(key_value.key);
            if (sym.chr() == 'x' && recent_ids.count(sym.index()) > 0) {
                poses[sym.index()] = current_estimates_.at<gtsam::Pose3>(key_value.key);
            }
        }

        if (poses.empty()) {
            LOG(ERROR) << "[PoseGraphOptimizer] 最小重建失败: 无法从 current_estimates_ 中提取最近帧位姿";
            return false;
        }

        // 3. 创建新的 ISAM2 实例
        gtsam::ISAM2Params params;
        params.relinearizeThreshold = 0.1;
        params.relinearizeSkip = 1;
        auto new_isam2 = std::make_unique<gtsam::ISAM2>(params);

        // 4. 构建因子图
        gtsam::NonlinearFactorGraph rebuild_graph;
        gtsam::Values rebuild_values;

        // 使用最小 ID 帧作为先验
        auto prior_it = poses.begin();
        auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << config_.prior_rot_noise, config_.prior_rot_noise, config_.prior_rot_noise,
                                  config_.prior_trans_noise, config_.prior_trans_noise, config_.prior_trans_noise).finished());
        rebuild_graph.addPrior(gtsam::Symbol('x', prior_it->first), prior_it->second, prior_noise);

        // 插入所有位姿初始值
        for (const auto& [id, pose] : poses) {
            rebuild_values.insert(gtsam::Symbol('x', id), pose);
        }

        // 添加里程计因子（仅最近的部分）
        auto odom_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << config_.odom_rot_noise, config_.odom_rot_noise, config_.odom_rot_noise,
                                  config_.odom_trans_noise, config_.odom_trans_noise, config_.odom_trans_noise).finished());

        size_t odom_count = 0;
        for (size_t i = start_idx; i < odom_factor_pairs_.size(); ++i) {
            auto from_id = odom_factor_pairs_[i].first;
            auto to_id = odom_factor_pairs_[i].second;
            auto from_it = poses.find(from_id);
            auto to_it = poses.find(to_id);
            if (from_it != poses.end() && to_it != poses.end()) {
                gtsam::Pose3 relative = from_it->second.between(to_it->second);
                rebuild_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', from_id), gtsam::Symbol('x', to_id), relative, odom_noise));
                ++odom_count;
            }
        }

        // 重建已接受的回环因子（仅涉及最近帧范围内的回环）
        size_t loop_count = 0;
        for (const auto& lf : accepted_loop_factors_) {
            auto lf_from_it = poses.find(lf.from_id);
            auto lf_to_it = poses.find(lf.to_id);
            if (lf_from_it != poses.end() && lf_to_it != poses.end()) {
                gtsam::Pose3 lf_relative = toGtsamPose(lf.T_from_to);
                auto lf_noise = toNoiseModel(lf.information);
                rebuild_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', lf.from_id), gtsam::Symbol('x', lf.to_id), lf_relative, lf_noise));
                ++loop_count;
            }
        }

        // 5. 执行 update
        new_isam2->update(rebuild_graph, rebuild_values);
        new_isam2->update();

        // 6. 替换旧实例
        isam2_ = std::move(new_isam2);
        current_estimates_ = isam2_->calculateEstimate();

        // 截断 odom_factor_pairs_，仅保留最近使用的部分
        odom_factor_pairs_.erase(odom_factor_pairs_.begin(),
                                  odom_factor_pairs_.begin() + static_cast<long>(start_idx));

        // 截断 accepted_loop_factors_，仅保留两端帧 ID 都在最近帧范围内的回环因子
        {
            size_t old_size = accepted_loop_factors_.size();
            accepted_loop_factors_.erase(
                std::remove_if(accepted_loop_factors_.begin(), accepted_loop_factors_.end(),
                               [&recent_ids](const LoopFactorRecord& lf) {
                                   return recent_ids.count(lf.from_id) == 0 ||
                                          recent_ids.count(lf.to_id) == 0;
                               }),
                accepted_loop_factors_.end());
            if (accepted_loop_factors_.size() < old_size) {
                LOG(INFO) << "[PoseGraphOptimizer] 最小重建: 截断 accepted_loop_factors_ "
                          << old_size << " -> " << accepted_loop_factors_.size();
            }
        }

        // 重置相关状态
        graph_.resize(0);
        initial_values_.clear();
        total_factor_count_ = rebuild_graph.size();
        last_loop_factor_index_ = -1;
        has_new_loop_factor_ = false;

        LOG(WARNING) << "[PoseGraphOptimizer] 最小重建成功: "
                     << "变量数=" << poses.size()
                     << " 里程计因子数=" << odom_count
                     << " 回环因子数=" << loop_count
                     << " 总因子数=" << total_factor_count_;
        return true;

    } catch (const std::exception& e) {
        LOG(ERROR) << "[PoseGraphOptimizer] 最小重建失败: " << e.what();
        return false;
    }
}

bool PoseGraphOptimizer::resetISAM2() {
    LOG(ERROR) << "[PoseGraphOptimizer] 开始\"重新开始\"回退: 创建全新 ISAM2 实例...";

    try {
        // 1. 从 current_estimates_ 中找到最大 ID 的帧作为先验
        size_t last_id = 0;
        gtsam::Pose3 last_pose;
        bool found = false;

        for (const auto& key_value : current_estimates_) {
            gtsam::Symbol sym(key_value.key);
            if (sym.chr() == 'x') {
                size_t id = sym.index();
                if (!found || id > last_id) {
                    last_id = id;
                    last_pose = current_estimates_.at<gtsam::Pose3>(key_value.key);
                    found = true;
                }
            }
        }

        if (!found) {
            LOG(ERROR) << "[PoseGraphOptimizer] 重新开始失败: current_estimates_ 中无有效帧";
            return false;
        }

        // 2. 创建全新的 ISAM2 实例
        gtsam::ISAM2Params params;
        params.relinearizeThreshold = 0.1;
        params.relinearizeSkip = 1;
        auto new_isam2 = std::make_unique<gtsam::ISAM2>(params);

        // 3. 仅添加最后一帧作为先验
        gtsam::NonlinearFactorGraph rebuild_graph;
        gtsam::Values rebuild_values;

        auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
            (gtsam::Vector(6) << config_.prior_rot_noise, config_.prior_rot_noise, config_.prior_rot_noise,
                                  config_.prior_trans_noise, config_.prior_trans_noise, config_.prior_trans_noise).finished());
        rebuild_graph.addPrior(gtsam::Symbol('x', last_id), last_pose, prior_noise);
        rebuild_values.insert(gtsam::Symbol('x', last_id), last_pose);

        new_isam2->update(rebuild_graph, rebuild_values);

        // 4. 替换旧实例，清空所有历史状态
        isam2_ = std::move(new_isam2);
        current_estimates_ = isam2_->calculateEstimate();

        graph_.resize(0);
        initial_values_.clear();
        odom_factor_pairs_.clear();
        accepted_loop_factors_.clear();  // 重新开始时清空所有历史回环因子记录
        total_factor_count_ = rebuild_graph.size();
        last_loop_factor_index_ = -1;
        has_new_loop_factor_ = false;
        prior_id_ = last_id;

        // 设置重置标志，通知上层重置相关状态
        is_reset_ = true;

        LOG(ERROR) << "[PoseGraphOptimizer] \"重新开始\"回退完成: "
                   << "仅保留最后一帧 x" << last_id << " 作为先验，历史优化数据已丢失";
        return true;

    } catch (const std::exception& e) {
        LOG(ERROR) << "[PoseGraphOptimizer] \"重新开始\"回退也失败: " << e.what();
        return false;
    }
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

gtsam::SharedNoiseModel PoseGraphOptimizer::toNoiseModel(const Eigen::Matrix<double, 6, 6>& information) const {
    // 默认对角噪声模型（作为各种异常情况的回退方案），使用可配置的 sigma 值
    const auto& s = config_.fallback_noise_sigmas;
    auto default_noise = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << s[0], s[1], s[2], s[3], s[4], s[5]).finished());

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

void PoseGraphOptimizer::overrideEstimates(const std::map<size_t, Eigen::Isometry3d>& /*poses*/,
                                            bool /*force_rebuild*/) {}

bool PoseGraphOptimizer::removeLastLoopFactor() { return false; }

bool PoseGraphOptimizer::rollbackToSnapshot() { return false; }

bool PoseGraphOptimizer::clearLoopFactorsAndRebuild() { return false; }

#endif  // HAS_GTSAM

}  // namespace legkilo
