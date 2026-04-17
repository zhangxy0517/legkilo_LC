#include "core/loop_closure/loop_closure_handler.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <glog/logging.h>

#include <pcl/common/transforms.h>

#include "common/timer_utils.hpp"

namespace legkilo {

LoopClosureHandler::LoopClosureHandler(const LoopClosureConfig& config) : config_(config) {
    keyframe_manager_ = std::make_unique<KeyframeManager>(config_.keyframe_config);
    isc_ = std::make_unique<IntensityScanContext>(config_.isc_config);
    gicp_verifier_ = std::make_unique<LoopGicpVerifier>(config_.gicp_config);
    pose_graph_ = std::make_unique<PoseGraphOptimizer>(config_.pose_graph_config);

    // 一致性检查：ISC max_descriptors 应 >= max_keyframes，
    // 否则 ISC 可能检索到已被 KeyframeManager 滑动窗口移除的帧 ID，浪费检索
    if (config_.isc_config.max_descriptors < config_.keyframe_config.max_keyframes) {
        LOG(WARNING) << "\033[33m[LoopClosureHandler] ISC max_descriptors ("
                     << config_.isc_config.max_descriptors
                     << ") < max_keyframes ("
                     << config_.keyframe_config.max_keyframes
                     << ")，建议将 isc_max_descriptors 设为 >= max_keyframes"
                     << " 以避免 ISC 检索到已被移除的关键帧\033[0m";
    }

    LOG(INFO) << "[LoopClosureHandler] 回环检测模块初始化完成";
}

LoopClosureHandler::~LoopClosureHandler() {
    stop();
}

void LoopClosureHandler::start() {
    if (running_.load()) {
        LOG(WARNING) << "[LoopClosureHandler] 后台线程已在运行";
        return;
    }
    running_.store(true);
    loop_thread_ = std::make_unique<std::thread>(&LoopClosureHandler::loopDetectionThread, this);
    LOG(INFO) << "[LoopClosureHandler] 后台回环检测线程已启动";
}

void LoopClosureHandler::stop() {
    running_.store(false);
    if (loop_thread_ && loop_thread_->joinable()) {
        loop_thread_->join();
    }
    LOG(INFO) << "[LoopClosureHandler] 后台回环检测线程已停止";
}

void LoopClosureHandler::pushKeyframe(double timestamp,
                                       const Eigen::Isometry3d& pose,
                                       const CloudPtr& cloud_world,
                                       const CloudPtr& cloud_local,
                                       const CloudPtr& cloud_raw_local) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    KeyframeInput input;
    input.timestamp = timestamp;
    input.pose = pose;
    input.cloud_world = cloud_world;
    input.cloud_local = cloud_local;
    input.cloud_raw_local = cloud_raw_local;
    // 【竞态修复 - needs_delta_correction 快照机制】（需求 4.1、4.2）
    // 在前端线程 pushKeyframe() 时记录 correction_pending_ 的快照值，
    // 供回环线程 processKeyframe() 中判断是否需要 delta 补偿。
    // 设计意图：
    //   pushKeyframe() 和 consumeCorrection() 都在前端线程中调用，执行顺序确定：
    //   - 若帧在 consumeCorrection() 之前被推送 → correction_pending_ 为 true → 需要 delta 补偿
    //   - 若帧在 consumeCorrection() 之后被推送 → correction_pending_ 为 false → 不需要补偿
    // 使用快照值替代回环线程中实时查询 correction_pending_.load()，
    // 消除了前端线程消费修正量与回环线程处理帧之间的竞态窗口。
    input.needs_delta_correction = correction_pending_.load();
    input_queue_.push_back(input);
}

std::vector<LoopEdge> LoopClosureHandler::getLoopEdges() const {
    std::lock_guard<std::mutex> lock(edges_mutex_);
    return loop_edges_;
}

std::vector<LoopEdgeWithPose> LoopClosureHandler::getLoopEdgesWithPose() const {
    // 【线程安全】避免嵌套锁：先在 edges_mutex_ 保护下拷贝边列表，
    // 释放后再调用 getKeyframe()（内部获取 shared_mutex 读锁）。
    // 这消除了 edges_mutex_ → shared_mutex 的嵌套持锁模式，
    // 防止未来代码变更引入 AB-BA 死锁风险。
    std::vector<LoopEdge> edges_copy;
    {
        std::lock_guard<std::mutex> lock(edges_mutex_);
        edges_copy = loop_edges_;
    }
    // 此处已释放 edges_mutex_，安全调用 getKeyframe()
    std::vector<LoopEdgeWithPose> result;
    result.reserve(edges_copy.size());
    for (const auto& edge : edges_copy) {
        auto from_kf = keyframe_manager_->getKeyframe(edge.from_id);
        auto to_kf = keyframe_manager_->getKeyframe(edge.to_id);
        if (from_kf.has_value() && to_kf.has_value()) {
            LoopEdgeWithPose ewp;
            ewp.from_id = edge.from_id;
            ewp.to_id = edge.to_id;
            ewp.from_pos = from_kf->pose.translation();
            ewp.to_pos = to_kf->pose.translation();
            result.push_back(ewp);
        }
    }
    return result;
}

void LoopClosureHandler::loopDetectionThread() {
    while (running_.load()) {
        // 【修复】原代码在 lock_guard 作用域内执行 sleep_for(10ms)，导致持锁休眠
        //  阻塞 pushKeyframe() 的写入。修复方案：先在锁内检查队列状态，
        //  释放锁后再决定是否休眠，避免持锁等待。
        KeyframeInput input;
        bool queue_empty = false;
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (input_queue_.empty()) {
                queue_empty = true;
            } else {
                // 队列积压控制：若超过最大队列长度，丢弃最旧的关键帧仅保留最新的
                if (config_.max_queue_size > 0 && input_queue_.size() > config_.max_queue_size) {
                    size_t drop_count = input_queue_.size() - 1;
                    LOG(WARNING) << "[LoopClosureHandler] 队列积压 " << input_queue_.size()
                                 << " 帧，丢弃最旧的 " << drop_count << " 帧";
                    while (input_queue_.size() > 1) {
                        input_queue_.pop_front();
                    }
                }
                input = input_queue_.front();
                input_queue_.pop_front();
            }
        }
        // 锁已释放，安全地休眠等待新数据
        if (queue_empty) {
            if (!running_.load()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        // 【竞态修复】在处理关键帧前，检查是否有暂缓的里程计因子需要刷新
        // 条件：has_pending_delta_ 为 true（有待处理的 delta）
        //       且 correction_pending_ 已被前端消费（为 false，说明前端 ESKF 状态已修正）
        // 清除时序：先刷新暂缓因子（如有），再清除 has_pending_delta_，
        //          确保所有暂缓因子都已使用正确的位姿刷新
        // 【修复】去除对 deferred_odom_factors_ 非空的依赖，
        //        即使无暂缓因子也要清除 has_pending_delta_，避免后续帧被错误暂缓
        if (has_pending_delta_ && !correction_pending_.load()) {
            if (!deferred_odom_factors_.empty()) {
                size_t deferred_count = deferred_odom_factors_.size();
                flushDeferredOdomFactors();
                LOG(INFO) << "[LoopClosureHandler] has_pending_delta_ 已清除"
                          << "（flush 后清除，暂缓因子数=" << deferred_count << "→已刷新）"
                          << " last_optimized_kf_id=" << last_optimized_kf_id_
                          << " has_boundary_info=" << (has_boundary_info_ ? "true" : "false");
            } else {
                LOG(INFO) << "[LoopClosureHandler] has_pending_delta_ 已清除"
                          << "（无暂缓因子，直接清除）"
                          << " last_optimized_kf_id=" << last_optimized_kf_id_
                          << " has_boundary_info=" << (has_boundary_info_ ? "true" : "false");
            }
            has_pending_delta_ = false;
            pending_delta_ = Eigen::Isometry3d::Identity();
            // 【关键变更】不再在 flush 中清除边界帧信息（boundary_query_old_pose_、boundary_query_id_ 等），
            // 延迟到 processKeyframe() 中边界帧成功处理后再清除。
            // 这样 flush 后的第一帧如果 prev_kf->id <= last_optimized_kf_id_，
            // 仍能被正确识别为边界帧，并使用修正前旧位姿计算里程计因子。
        }

        // 处理关键帧（顶层异常捕获，确保单帧失败不会导致线程终止）
        try {
            processKeyframe(input);
        } catch (const std::exception& e) {
            LOG(ERROR) << "[LoopClosureHandler] processKeyframe 异常: " << e.what();
        } catch (...) {
            LOG(ERROR) << "[LoopClosureHandler] processKeyframe 未知异常";
        }

        // 处理完成后主动让出 CPU，避免与前端线程竞争资源
        if (config_.loop_thread_sleep_ms > 0 && running_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(config_.loop_thread_sleep_ms));
        }
    }
    LOG(INFO) << "[LoopClosureHandler] 回环检测线程已退出主循环";
}

void LoopClosureHandler::clearBoundaryInfo() {
    has_boundary_info_ = false;
    last_optimized_kf_id_ = 0;
    boundary_delta_ = Eigen::Isometry3d::Identity();
    boundary_query_old_pose_ = Eigen::Isometry3d::Identity();
    boundary_query_id_ = 0;
    boundary_frame_counter_ = 0;
    boundary_old_poses_.clear();
}

bool LoopClosureHandler::checkBoundaryCompensationFailure(
    size_t from_id, size_t to_id, double rel_trans,
    const Eigen::Isometry3d& to_pose, const std::string& path_name) {
    double boundary_fail_thresh = config_.keyframe_config.keyframe_dist_thresh
                                * config_.boundary_fail_multiplier;
    if (rel_trans > boundary_fail_thresh) {
        LOG(ERROR) << "[LoopClosureHandler] 边界帧补偿失败（" << path_name << "）: "
                   << from_id << " -> " << to_id
                   << " 相对平移=" << std::fixed << std::setprecision(4) << rel_trans << " m"
                   << " > boundary_fail_thresh=" << boundary_fail_thresh << " m"
                   << "，标记帧 " << to_id << " 为无效帧并跳过里程计因子";
        // 【修复】不再调用 ensureInitialValue()，避免将无因子约束的变量注入 ISAM2
        // 导致 IndeterminantLinearSystemException。无效帧不应在 ISAM2 中有任何存在。
        keyframe_manager_->markKeyframeInvalid(to_id);
        return true;  // 补偿失败
    }
    return false;  // 补偿正常
}

bool LoopClosureHandler::rollbackOptimization(
    const std::map<size_t, Eigen::Isometry3d>& old_poses,
    const std::string& reason) {
    // 1. 尝试快照恢复（精确恢复到优化前状态，零累积误差）
    bool snapshot_ok = pose_graph_->rollbackToSnapshot();

    if (!snapshot_ok) {
        // 2. 快照不可用，回退到旧方案：移除回环因子 + 覆盖估计 + 重建 ISAM2
        LOG(WARNING) << "[LoopClosureHandler] 快照恢复不可用，回退到旧方案: "
                     << "removeLastLoopFactor + overrideEstimates";
        if (!pose_graph_->removeLastLoopFactor()) {
            LOG(ERROR) << "[LoopClosureHandler] removeLastLoopFactor 失败，ISAM2 已尝试通过重建恢复"
                       << (pose_graph_->isDegraded() ? "（优化器已降级）" : "（重建成功）");
        }
        if (pose_graph_->isReset()) {
            LOG(WARNING) << "[LoopClosureHandler] 优化器已执行\"重新开始\"回退，重置回环计数器";
            loop_count_.store(0);
            pose_graph_->clearReset();
        }
        pose_graph_->overrideEstimates(old_poses, true);
    } else {
        LOG(WARNING) << "[LoopClosureHandler] 快照恢复成功，已精确恢复到优化前状态";
    }

    // 3. 回滚 KeyframeManager 位姿
    for (const auto& [id, old_pose] : old_poses) {
        keyframe_manager_->updateKeyframePose(id, old_pose);
    }

    // 4. 标记安全阀已触发
    safety_valve_triggered_ = true;

    LOG(WARNING) << "[LoopClosureHandler] 安全阀回滚完成: " << reason
                 << " | 恢复方式=" << (snapshot_ok ? "快照恢复" : "旧方案兜底");

    // 【终端提示】安全阀触发 - 黄色警告（始终输出）
    {
        std::ostringstream oss;
        oss << "\033[33m"
            << "[LoopClosure] ⚠ 安全阀触发，回环已拒绝并回滚"
            << "\033[0m"
            << "\n  原因: " << reason
            << "\n  恢复方式: " << (snapshot_ok ? "快照恢复" : "旧方案兜底")
            << std::endl;
        std::cout << oss.str() << std::flush;
    }

    return true;
}

void LoopClosureHandler::processKeyframe(KeyframeInput input) {
    // 0. 【边界帧标志生命周期管理】
    // 边界帧定义：其 prev_kf 的位姿来自 ISAM2 优化（prev_kf->id <= last_optimized_kf_id_），
    //            而自身的 input.pose 来自 ESKF delta 修正
    // 【重要】实际的边界帧位姿对齐延迟到 tryAddKeyframe() 成功后执行（步骤1.5），
    //        确保对齐效果不会被非关键帧消耗

    // 安全超时检查：防止 has_boundary_info_ 永久残留
    if (has_boundary_info_) {
        boundary_frame_counter_++;
        if (boundary_frame_counter_ > 20) {
            LOG(WARNING) << "[LoopClosureHandler] 边界帧标志安全超时: "
                         << "已经过 " << boundary_frame_counter_ << " 帧仍未清除，"
                         << "last_optimized_kf_id_=" << last_optimized_kf_id_
                         << " last_keyframe_id_="
                         << (last_keyframe_id_.has_value() ? std::to_string(last_keyframe_id_.value()) : "null")
                         << "，强制清除";
            clearBoundaryInfo();
        }
    }

    // "边界帧已过"检测：last_keyframe_id_ 已超过 last_optimized_kf_id_，
    // 说明边界帧已被处理或跳过，清除残留标志
    if (has_boundary_info_ && last_optimized_kf_id_ > 0 &&
        last_keyframe_id_.has_value() &&
        last_keyframe_id_.value() > last_optimized_kf_id_) {
        LOG(INFO) << "[LoopClosureHandler] 边界帧标志过期清除: "
                  << "last_keyframe_id_=" << last_keyframe_id_.value()
                  << " > last_optimized_kf_id_=" << last_optimized_kf_id_
                  << "，边界帧已过";
        clearBoundaryInfo();
    }

    // 0.5 判断当前帧是否处于边界帧场景
    // 边界帧场景：has_boundary_info_=true 且 prev_kf->id <= last_optimized_kf_id_
    bool is_boundary_frame = has_boundary_info_ && last_optimized_kf_id_ > 0 &&
                             last_keyframe_id_.has_value() &&
                             last_keyframe_id_.value() <= last_optimized_kf_id_;

    // 在边界帧场景下，预计算修正前旧位姿，用于里程计因子的 from_pose
    bool boundary_alignment_ready = false;  // 边界帧对齐是否准备就绪
    bool boundary_is_exact_formula = false;  // 是否使用精确公式（prev_kf == query_id）
    std::optional<Keyframe> boundary_prev_kf;  // 边界帧场景下的 prev_kf
    Eigen::Isometry3d prev_pose_before_correction = Eigen::Isometry3d::Identity();  // 修正前旧位姿（边界帧里程计因子 from_pose）

    if (is_boundary_frame) {
        // 【防御性断言】确保边界帧识别条件的一致性（需求 1.1、1.7）
        // 边界帧识别条件：has_boundary_info_=true 且 prev_kf->id <= last_optimized_kf_id_
        LOG_IF(FATAL, !has_boundary_info_)
            << "[LoopClosureHandler] 断言失败: is_boundary_frame=true 但 has_boundary_info_=false";
        LOG_IF(FATAL, !last_keyframe_id_.has_value() ||
                      last_keyframe_id_.value() > last_optimized_kf_id_)
            << "[LoopClosureHandler] 断言失败: is_boundary_frame=true 但 prev_kf->id="
            << (last_keyframe_id_.has_value() ? std::to_string(last_keyframe_id_.value()) : "null")
            << " > last_optimized_kf_id_=" << last_optimized_kf_id_;

        boundary_prev_kf = keyframe_manager_->getKeyframe(last_keyframe_id_.value());
        if (boundary_prev_kf.has_value()) {
            // 【核心修复】根据 needs_delta_correction 区分两种坐标系场景：
            //   - needs_delta_correction=true：to_pose 来自未修正的 ESKF（旧坐标系）
            //     → from_pose 使用修正前旧位姿（boundary_query_old_pose_），两者都在旧坐标系中
            //   - needs_delta_correction=false：to_pose 来自修正后的 ESKF（新坐标系）
            //     → from_pose 使用 prev_kf->pose（ISAM2 优化后位姿），两者都在新坐标系中
            if (!input.needs_delta_correction) {
                // 【场景A】帧来自修正后的 ESKF → from_pose 使用 ISAM2 优化后位姿
                // prev_kf->pose 已被 ISAM2 全局优化更新，与 ESKF 修正后的 to_pose 在同一坐标系中
                prev_pose_before_correction = boundary_prev_kf->pose;
                boundary_is_exact_formula = true;  // 场景A无需区分精确/近似
            } else if (boundary_prev_kf->id == boundary_query_id_) {
                // 【场景B】帧来自未修正的 ESKF + prev_kf 就是 query_id 帧
                // 直接使用记录的旧位姿，精确匹配
                prev_pose_before_correction = boundary_query_old_pose_;
                boundary_is_exact_formula = true;
            } else {
                // 【场景C】帧来自未修正的 ESKF + 连续回环或异常情况
                // prev_kf 不是 query_id 帧，优先从 boundary_old_poses_ 精确查找旧位姿
                auto old_pose_it = boundary_old_poses_.find(boundary_prev_kf->id);
                if (old_pose_it != boundary_old_poses_.end()) {
                    // 【精确公式】直接使用记录的旧位姿，无需依赖 delta 均匀性假设
                    prev_pose_before_correction = old_pose_it->second;
                    boundary_is_exact_formula = true;
                    LOG(INFO) << "[LoopClosureHandler] 边界帧对齐: prev_kf->id="
                              << boundary_prev_kf->id << " != boundary_query_id_="
                              << boundary_query_id_
                              << "，从 boundary_old_poses_ 精确查找到旧位姿";
                } else {
                    // 【近似公式回退】prev_kf 不在优化覆盖范围内，回退到 delta 近似
                    LOG(WARNING) << "[LoopClosureHandler] 边界帧对齐: prev_kf->id="
                                 << boundary_prev_kf->id << " != boundary_query_id_="
                                 << boundary_query_id_
                                 << " 且不在 boundary_old_poses_ 中"
                                 << "，回退到近似公式（delta 均匀性假设）";
                    prev_pose_before_correction = boundary_delta_.inverse() * boundary_prev_kf->pose;
                    boundary_is_exact_formula = false;
                }
            }

            // 【坐标系一致性断言】
            // 检查 from_pose 与 to_pose 的相对平移是否合理
            // 超过 keyframe_dist_thresh * 3 表示可能存在坐标系不一致
            {
                double boundary_rel_trans = (prev_pose_before_correction.inverse() * input.pose).translation().norm();
                double boundary_warn_thresh = config_.keyframe_config.keyframe_dist_thresh * 3.0;
                LOG_IF(WARNING, boundary_rel_trans > boundary_warn_thresh)
                    << "[LoopClosureHandler] 边界帧坐标系一致性警告: "
                    << "from_pose 与 to_pose 的相对平移=" << std::fixed << std::setprecision(4)
                    << boundary_rel_trans << " m > 阈值 " << boundary_warn_thresh << " m"
                    << "，可能存在坐标系不一致（精确公式=" << (boundary_is_exact_formula ? "true" : "false") << "）";
            }
            boundary_alignment_ready = true;
        } else {
            // prev_kf 查询失败（可能已被滑动窗口移除），清除边界帧标志防止永久残留
            LOG(WARNING) << "[LoopClosureHandler] 边界帧对齐失败: prev_kf ID="
                         << last_keyframe_id_.value() << " 查询失败（可能已被滑动窗口移除），"
                         << "强制清除边界帧标志";
            clearBoundaryInfo();
            is_boundary_frame = false;
        }
    }

    // 0.6 更新多帧累积缓冲区（每帧都更新，不论是否被选为关键帧）
    {
        FrameBuffer fb;
        fb.cloud_local = input.cloud_local;
        fb.pose = input.pose;
        frame_buffer_.push_back(fb);
        // 缓冲区大小限制
        while (static_cast<int>(frame_buffer_.size()) > config_.isc_accumulate_frames) {
            frame_buffer_.pop_front();
        }
    }

    // 1. 尝试添加关键帧
    std::string kf_reject_reason;
    // 【设计意图 - 位姿来源】（需求 2.1）
    // 边界帧和普通帧均使用 input.pose（ESKF 原始位姿）存入 KeyframeManager，
    // 而非 corrected_pose（对齐后的位姿）。这确保后续帧的里程计因子 from_pose
    // 从 KeyframeManager 查询到的是 ESKF 坐标系中的位姿，与 to_pose 坐标系一致。
    // 边界帧的里程计因子对齐仅在 from_pose 计算时使用修正前旧位姿，不修改存储位姿。
    auto kf_id_opt = keyframe_manager_->tryAddKeyframe(input.timestamp, input.pose,
                                                        input.cloud_world, input.cloud_local,
                                                        &kf_reject_reason, nullptr,
                                                        input.cloud_raw_local);
    if (!kf_id_opt.has_value()) {
        // 【终端提示】关键帧准入未通过
        if (config_.verbose) {
            std::ostringstream oss;
            if (is_boundary_frame) {
                // 边界帧场景下准入失败 - 黄色警告（需求4.1）
                oss << "\033[33m"
                    << "[LoopClosure] ⚠ 边界帧对齐延迟: 关键帧准入未通过, "
                    << kf_reject_reason
                    << ", boundary_frame_counter=" << boundary_frame_counter_
                    << "\033[0m" << std::endl;
            } else {
                // 普通场景 - 灰色（verbose 模式下输出，频率较高故使用灰色）
                oss << "\033[90m"
                    << "[LoopClosure] ✘ 条件未通过 [阶段1-关键帧准入]: "
                    << kf_reject_reason
                    << "\033[0m" << std::endl;
            }
            std::cout << oss.str() << std::flush;
        }
        // 【关键修复】边界帧标志保留，不清除！下一帧仍能触发边界帧对齐
        return;  // 运动量不足，不是关键帧
    }

    size_t kf_id = kf_id_opt.value();

    // 1.5 【边界帧检测标记】关键帧准入成功后标记边界帧
    // 不再修正绝对位姿（input.pose 保持 ESKF 原始位姿），
    // 仅在里程计因子计算时使用修正前旧位姿作为 from_pose（见步骤2）
    if (is_boundary_frame && boundary_alignment_ready) {
        // 【诊断日志】边界帧检测信息（不再修正位姿，仅输出诊断信息）
        // corrected_pose 和 boundary_formula_type 仅用于诊断日志，在此处按需计算
        Eigen::Isometry3d corrected_pose;
        std::string boundary_formula_type;
        if (!input.needs_delta_correction) {
            corrected_pose = input.pose;
            boundary_formula_type = "修正后坐标系（ISAM2优化后位姿）";
        } else {
            Eigen::Isometry3d relative_odom = prev_pose_before_correction.inverse() * input.pose;
            corrected_pose = boundary_prev_kf->pose * relative_odom;
            boundary_formula_type = boundary_is_exact_formula
                                  ? "修正前坐标系（query_id 精确匹配）"
                                  : "修正前坐标系（delta 近似）";
        }
        double pose_diff_trans = (corrected_pose.translation() - input.pose.translation()).norm();
        Eigen::Matrix3d rot_diff = corrected_pose.rotation() * input.pose.rotation().transpose();
        double pose_diff_angle = std::acos(std::min(1.0, std::max(-1.0,
            (rot_diff.trace() - 1.0) / 2.0)));

        LOG(INFO) << "[LoopClosureHandler] 边界帧检测: "
                  << "kf_id=" << kf_id
                  << " prev_kf=" << last_keyframe_id_.value()
                  << " last_optimized_kf_id=" << last_optimized_kf_id_;
        LOG(INFO) << "  ESKF原始位姿: (" << std::fixed << std::setprecision(3)
                  << input.pose.translation().x() << ", "
                  << input.pose.translation().y() << ", "
                  << input.pose.translation().z() << ")";
        LOG(INFO) << "  prev_kf修正前旧位姿: (" << std::fixed << std::setprecision(3)
                  << prev_pose_before_correction.translation().x() << ", "
                  << prev_pose_before_correction.translation().y() << ", "
                  << prev_pose_before_correction.translation().z() << ")";
        LOG(INFO) << "  prev_kf位姿(ISAM2): (" << std::fixed << std::setprecision(3)
                  << boundary_prev_kf->pose.translation().x() << ", "
                  << boundary_prev_kf->pose.translation().y() << ", "
                  << boundary_prev_kf->pose.translation().z() << ")";
        LOG(INFO) << "  坐标系差异: 平移=" << std::fixed << std::setprecision(4)
                  << pose_diff_trans << " m, 旋转=" << pose_diff_angle << " rad"
                  << " 公式=" << boundary_formula_type;

        // 【终端提示】边界帧检测成功 - 绿色
        {
            std::ostringstream oss;
            oss << "\033[32m"
                << "[LoopClosure] ✔ 边界帧检测: "
                << "kf_id=" << kf_id
                << " prev_kf=" << last_keyframe_id_.value()
                << " 坐标系差异: 平移=" << std::fixed << std::setprecision(4)
                << pose_diff_trans << " m, 旋转=" << pose_diff_angle << " rad"
                << " 公式=" << boundary_formula_type
                << "\033[0m" << std::endl;
            std::cout << oss.str() << std::flush;
        }

        // 【边界帧信息清除】边界帧成功处理后清除所有边界帧信息，
        // 确保后续帧不再被误判为边界帧
        clearBoundaryInfo();

        // 【防御性断言】确认所有边界帧相关字段均已被重置（需求 1.5）
        LOG_IF(FATAL, has_boundary_info_)
            << "[LoopClosureHandler] 断言失败: 边界帧清除后 has_boundary_info_ 仍为 true";
        LOG_IF(FATAL, last_optimized_kf_id_ != 0)
            << "[LoopClosureHandler] 断言失败: 边界帧清除后 last_optimized_kf_id_="
            << last_optimized_kf_id_ << " 未重置为 0";
        LOG_IF(FATAL, boundary_query_id_ != 0)
            << "[LoopClosureHandler] 断言失败: 边界帧清除后 boundary_query_id_="
            << boundary_query_id_ << " 未重置为 0";
        LOG_IF(FATAL, boundary_frame_counter_ != 0)
            << "[LoopClosureHandler] 断言失败: 边界帧清除后 boundary_frame_counter_="
            << boundary_frame_counter_ << " 未重置为 0";
    }

    // 2.0 【竞态修复】若有待处理的 delta，根据帧入队时的快照标记决定是否执行 delta 补偿
    //     时序说明：executeLoopVerification() 中 applyDeltaCorrection() 只能补偿当时已存在的关键帧，
    //     而此处的关键帧是在 applyDeltaCorrection() 之后才被 tryAddKeyframe() 添加的，
    //     因此需要在此处补偿，确保该关键帧的位姿与已修正的坐标系一致。
    //
    //     【关键判断】使用帧级别标记 input.needs_delta_correction 替代实时查询 correction_pending_.load()：
    //       - needs_delta_correction == true:
    //         帧在 consumeCorrection() 之前入队 → input.pose 来自未修正的 ESKF → 需要 delta 补偿
    //       - needs_delta_correction == false:
    //         帧在 consumeCorrection() 之后入队 → input.pose 来自已修正的 ESKF → 不需要 delta 补偿
    //         （否则会导致双重修正：delta × (delta × original_pose)）
    //       里程计因子暂缓仍由 has_pending_delta_ 单独控制（见下方步骤2），
    //       因为无论是否需要 delta 补偿，暂缓因子都需要等 flush 时使用最新位姿。
    if (has_pending_delta_ && input.needs_delta_correction) {
        // 【防御性断言】delta 补偿只应在暂缓期内执行（需求 2.3）
        LOG_IF(FATAL, !has_pending_delta_)
            << "[LoopClosureHandler] 断言失败: needs_delta_correction=true 但 has_pending_delta_=false";
        // 仅当 delta 非单位变换时执行补偿
        if (pending_delta_.translation().norm() > 1e-6 ||
            !pending_delta_.rotation().isApprox(Eigen::Matrix3d::Identity(), 1e-6)) {
            keyframe_manager_->applyDeltaCorrection(kf_id - 1, pending_delta_);
            LOG(INFO) << "[LoopClosureHandler] 对新关键帧 ID=" << kf_id
                      << " 执行即时 delta 补偿（needs_delta_correction=true, "
                      << "delta_pos=" << std::fixed << std::setprecision(4)
                      << pending_delta_.translation().norm() << " m）";
        }
    } else if (has_pending_delta_ && !input.needs_delta_correction) {
        // 【设计意图】（需求 2.2）帧位姿来自已修正的 ESKF（consumeCorrection() 已被调用），
        // 跳过 delta 补偿以避免双重修正：delta × (delta × original_pose)
        if (config_.verbose) {
            LOG(INFO) << "[LoopClosureHandler] 跳过关键帧 ID=" << kf_id
                      << " 的 delta 补偿（needs_delta_correction=false, "
                      << "帧位姿已来自修正后的 ESKF）";
        }
    }

    // 2. 添加位姿图因子
    if (!last_keyframe_id_.has_value()) {
        // 第一个关键帧：添加先验因子
        pose_graph_->addPriorFactor(kf_id, input.pose);
        last_keyframe_id_ = kf_id;  // 先验因子成功添加后更新
    } else {
        // 后续关键帧：添加里程计因子
        // 【竞态修复】若有未消费的回环修正量，暂缓添加里程计因子到位姿图，
        // 避免 prev_kf->pose（已被 ISAM2 优化更新）与 input.pose（来自前端未修正的 ESKF）
        // 坐标系不一致导致相对位姿计算错误。
        auto prev_kf = keyframe_manager_->getKeyframe(last_keyframe_id_.value());
        if (prev_kf.has_value()) {
          // 【重启帧机制】安全阀触发回滚后，若存在丢帧（队列积压），
          // 为当前帧添加先验因子作为新起点，避免与远古帧建立不合理的跨帧约束
          bool restart_frame_handled = false;  // 标志位替代 goto
          if (safety_valve_triggered_) {
              if (kf_id > last_keyframe_id_.value() + 1) {
                  // 存在丢帧：将当前帧视为"重启帧"，添加先验因子
                  pose_graph_->addPriorFactor(kf_id, input.pose);
                  last_keyframe_id_ = kf_id;
                  consecutive_skip_count_ = 0;
                  safety_valve_triggered_ = false;
                  LOG(WARNING) << "[LoopClosureHandler] 【重启帧】安全阀回滚后检测到丢帧，"
                               << "为帧 " << kf_id << " 添加先验因子作为新起点"
                               << "（上一有效帧=" << prev_kf->id
                               << "，跳过了 " << (kf_id - prev_kf->id - 1) << " 帧）";
                  // 跳过后续里程计因子逻辑，直接进入 ISC 描述符生成
                  restart_frame_handled = true;
              } else {
                  // 帧连续（无丢帧）：按正常流程处理
                  safety_valve_triggered_ = false;
              }
          }

          if (!restart_frame_handled)
          do {  // 结构化控制流：使用 do-while(false) + break 替代 goto skip_odom_factor
            // 【跨帧检测】当 prev_kf->id 与 kf_id 之间存在被跳过的帧时输出提示
            // 这通常发生在之前的帧因补偿失败或极端异常被跳过后，
            // last_keyframe_id_ 未更新，后续帧自动与上一个有效帧建立跨帧约束
            if (prev_kf->id + 1 < kf_id) {
                size_t skipped_frames = kf_id - prev_kf->id - 1;
                LOG(INFO) << "[LoopClosureHandler] 跨帧里程计因子: "
                          << prev_kf->id << " -> " << kf_id
                          << "（跳过了 " << skipped_frames << " 个中间帧）"
                          << " 累积增量通过跨帧因子保留";
            }

            // 确定 from_pose 和 to_pose 的来源标签（用于诊断日志）
            std::string from_source;
            std::string to_source;

            // 确定 from_pose 和 to_pose 的来源标签值
            if (is_boundary_frame) {
                if (!input.needs_delta_correction) {
                    from_source = "ISAM2优化后位姿";
                    to_source = "ESKF修正后位姿";
                } else {
                    from_source = boundary_is_exact_formula
                                ? "修正前旧位姿(精确)" : "修正前旧位姿(近似)";
                    to_source = "ESKF原始位姿";
                }
            } else {
                from_source = "KeyframeManager";
                to_source = "ESKF修正";
            }

            if (has_pending_delta_) {
                // 暂缓：将因子参数存入暂缓队列
                // 使用 has_pending_delta_（仅回环线程读写）替代 correction_pending_（跨线程 atomic），
                // 确保在前端已消费修正量但回环线程尚未清除 delta 期间，里程计因子仍被正确暂缓。
                // 【边界帧修复】若执行了边界帧对齐，to_pose 使用对齐后的 input.pose（即 corrected_pose），
                //              确保暂缓因子中记录的位姿坐标系一致
                DeferredOdomFactor deferred;
                deferred.from_id = prev_kf->id;
                deferred.to_id = kf_id;
                // 【边界帧修复】使用 prev_pose_before_correction 作为 from_pose：
                //   needs_delta_correction=false 时 → prev_kf->pose（ISAM2优化后位姿，新坐标系）
                //   needs_delta_correction=true 时  → boundary_query_old_pose_（修正前旧位姿，旧坐标系）
                //   确保 from_pose 和 to_pose 在同一坐标系中
                deferred.from_pose = is_boundary_frame
                                   ? prev_pose_before_correction : prev_kf->pose;
                deferred.to_pose = input.pose;
                deferred.needs_delta_correction = input.needs_delta_correction;

                // 【相对平移异常检测与噪声自适应】
                {
                    double deferred_rel_trans = (deferred.from_pose.inverse() * deferred.to_pose).translation().norm();
                    double warn_thresh = config_.keyframe_config.keyframe_dist_thresh * 3.0;
double error_thresh = config_.keyframe_config.keyframe_dist_thresh * config_.odom_error_multiplier;

                    if (is_boundary_frame) {
                        // 【优雅降级】边界帧补偿失败检测
                        if (checkBoundaryCompensationFailure(
                                deferred.from_id, deferred.to_id,
                                deferred_rel_trans, input.pose, "暂缓路径")) {
                            break;  // 补偿失败，跳过里程计因子
                        }
                        // 补偿成功但相对平移偏大：使用放松噪声模型保持位姿图连续性
                        if (deferred_rel_trans > warn_thresh) {
                            deferred.noise_scale = std::max(1.0, deferred_rel_trans / warn_thresh);
                            LOG(WARNING) << "[LoopClosureHandler] 边界帧暂缓因子使用放松噪声模型: "
                                         << deferred.from_id << " -> " << deferred.to_id
                                         << " 相对平移=" << std::fixed << std::setprecision(4) << deferred_rel_trans << " m"
                                         << " noise_scale=" << std::setprecision(2) << deferred.noise_scale
                                         << " (ESKF均匀修正与ISAM2非均匀优化的差异)";
                            LOG_IF(WARNING, deferred.noise_scale > 10.0)
                                << "[LoopClosureHandler] 边界帧噪声放松倍数超过10倍，约束力极弱";
                        }
                    } else {
                        // 非边界帧：极端异常时跳过，但确保 to_id 有初始值
                        if (deferred_rel_trans > error_thresh) {
                            LOG(ERROR) << "[LoopClosureHandler] 暂缓因子相对平移严重异常: "
                                       << deferred.from_id << " -> " << deferred.to_id
                                       << " 相对平移=" << std::fixed << std::setprecision(4) << deferred_rel_trans << " m"
                                       << " (阈值=" << error_thresh << " m)"
                                       << " needs_delta_correction=" << (input.needs_delta_correction ? "true" : "false")
                                       << "，标记帧 " << kf_id << " 为无效帧并跳过里程计因子（非边界帧）";
                            // 【修复】不再调用 ensureInitialValue()，避免注入无因子约束的欠约束变量到 ISAM2
                            keyframe_manager_->markKeyframeInvalid(kf_id);
                            break;  // 跳过里程计因子
                        }
                        LOG_IF(WARNING, deferred_rel_trans > warn_thresh)
                            << "[LoopClosureHandler] 暂缓因子相对平移偏大: "
                            << deferred.from_id << " -> " << deferred.to_id
                            << " 相对平移=" << std::fixed << std::setprecision(4) << deferred_rel_trans << " m"
                            << " (阈值=" << warn_thresh << " m)"
                            << " needs_delta_correction=" << (input.needs_delta_correction ? "true" : "false");
                    }
                }

                deferred_odom_factors_.push_back(deferred);
                // 【不变量】last_keyframe_id_ 仅在因子成功入队后更新，不应指向无效帧。
                // 当 checkBoundaryCompensationFailure() 或非边界帧严重异常触发 break 时，
                // 此赋值被跳过，last_keyframe_id_ 保持指向上一个有效帧，
                // 后续帧自动建立跨帧里程计因子以保持轨迹连续性。
                last_keyframe_id_ = kf_id;  // 暂缓因子成功入队后更新
                // 【增强日志】暂缓因子入队时记录位姿平移分量和竞态标志（需求 1.4、3.2）
                LOG(INFO) << "[LoopClosureHandler] 暂缓里程计因子: "
                          << prev_kf->id << " -> " << kf_id
                          << "（累计暂缓 " << deferred_odom_factors_.size() << " 个）"
                          << " from_pose来源=" << from_source
                          << " to_pose来源=" << to_source
                          << " needs_delta_correction=" << (input.needs_delta_correction ? "true" : "false")
                          << " from_pos=(" << std::fixed << std::setprecision(3)
                          << deferred.from_pose.translation().x() << ", "
                          << deferred.from_pose.translation().y() << ", "
                          << deferred.from_pose.translation().z() << ")"
                          << " to_pos=(" << std::fixed << std::setprecision(3)
                          << deferred.to_pose.translation().x() << ", "
                          << deferred.to_pose.translation().y() << ", "
                          << deferred.to_pose.translation().z() << ")"
                          << " noise_scale=" << std::setprecision(2) << deferred.noise_scale;
            } else {
                // 正常添加里程计因子
                // 【位姿一致性说明】
                //   边界帧场景（needs_delta_correction=false）：from_pose=ISAM2优化后位姿，to_pose=ESKF修正后位姿，
                //     两者都在新坐标系中，relative 正确。
                //   边界帧场景（needs_delta_correction=true）：from_pose=修正前旧位姿，to_pose=ESKF原始位姿，
                //     两者都在旧坐标系中，relative 正确。
                //   普通场景：prev_kf->pose 和 input.pose 都在同一坐标系中，relative 正确。
                Eigen::Isometry3d from_pose_for_odom = is_boundary_frame
                                                     ? prev_pose_before_correction : prev_kf->pose;

                // 【相对平移异常检测与噪声自适应】
                std::optional<double> odom_noise_scale = std::nullopt;
                std::optional<Eigen::Isometry3d> odom_initial_value = std::nullopt;
                {
                    double odom_rel_trans = (from_pose_for_odom.inverse() * input.pose).translation().norm();
                    double warn_thresh = config_.keyframe_config.keyframe_dist_thresh * 3.0;
double error_thresh = config_.keyframe_config.keyframe_dist_thresh * config_.odom_error_multiplier;

                    if (is_boundary_frame) {
                        // 【优雅降级】边界帧补偿失败检测
                        if (checkBoundaryCompensationFailure(
                                prev_kf->id, kf_id,
                                odom_rel_trans, input.pose, "直接路径")) {
                            break;  // 补偿失败，跳过里程计因子
                        }
                        // 补偿成功但相对平移偏大：使用放松噪声模型
                        if (odom_rel_trans > warn_thresh) {
                            double scale = std::max(1.0, odom_rel_trans / warn_thresh);
                            odom_noise_scale = scale;
                            // 【ISAM2 初始值一致性修正】使用 from_isam2_pose * relative 推算初始值
                            Eigen::Isometry3d relative = from_pose_for_odom.inverse() * input.pose;
                            Eigen::Isometry3d isam2_from = prev_kf->pose;  // ISAM2 中的 from 位姿
                            odom_initial_value = isam2_from * relative;
                            LOG(WARNING) << "[LoopClosureHandler] 边界帧里程计因子使用放松噪声模型: "
                                         << prev_kf->id << " -> " << kf_id
                                         << " 相对平移=" << std::fixed << std::setprecision(4) << odom_rel_trans << " m"
                                         << " noise_scale=" << std::setprecision(2) << scale
                                         << " (ESKF均匀修正与ISAM2非均匀优化的差异)";
                            LOG_IF(WARNING, scale > 10.0)
                                << "[LoopClosureHandler] 边界帧噪声放松倍数超过10倍，约束力极弱";
                        }
                    } else {
                        // 非边界帧：极端异常时标记无效并跳过（不注入 ISAM2 初始值，避免欠约束变量）
                        if (odom_rel_trans > error_thresh) {
                            // 【雪崩防护】检查是否需要强制接纳：
                            //   条件1: 连续跳过计数器达到 max_consecutive_skip（快速响应）
                            //   条件2: 跨帧跳过帧数达到 max_skip_frames（硬上限兜底）
                            size_t skipped_frames_count = kf_id - prev_kf->id - 1;
                            bool force_by_consecutive = (consecutive_skip_count_ + 1) >= config_.max_consecutive_skip;
                            bool force_by_skip_frames = static_cast<int>(skipped_frames_count) >= config_.max_skip_frames;

                            if (force_by_consecutive || force_by_skip_frames) {
                                // 强制接纳：使用放松噪声模型，打破雪崩循环
                                double scale = std::max(1.0, odom_rel_trans / warn_thresh);
                                odom_noise_scale = scale;
                                consecutive_skip_count_ = 0;  // 强制接纳后重置计数器
                                LOG(WARNING) << "[LoopClosureHandler] 【雪崩防护】强制接纳非边界帧里程计因子: "
                                             << prev_kf->id << " -> " << kf_id
                                             << " 相对平移=" << std::fixed << std::setprecision(4) << odom_rel_trans << " m"
                                             << " (阈值=" << error_thresh << " m)"
                                             << " 原因=" << (force_by_consecutive
                                                    ? "连续跳过" + std::to_string(consecutive_skip_count_ + 1) + "帧达到阈值" + std::to_string(config_.max_consecutive_skip)
                                                    : "跨帧跳过" + std::to_string(skipped_frames_count) + "帧达到硬上限" + std::to_string(config_.max_skip_frames))
                                             << " noise_scale=" << std::setprecision(2) << scale
                                             << " from_pose来源=" << from_source;
                                // 不 break，继续执行 addOdomFactor
                            } else {
                                // 正常拒绝：递增连续跳过计数器，标记无效帧
                                consecutive_skip_count_++;
                                LOG(ERROR) << "[LoopClosureHandler] 里程计因子相对平移严重异常: "
                                           << prev_kf->id << " -> " << kf_id
                                           << " 相对平移=" << std::fixed << std::setprecision(4) << odom_rel_trans << " m"
                                           << " (阈值=" << error_thresh << " m)"
                                           << " from_pose来源=" << from_source
                                           << "，标记帧 " << kf_id << " 为无效帧并跳过里程计因子（非边界帧）"
                                           << " 连续跳过=" << consecutive_skip_count_ << "/" << config_.max_consecutive_skip;
                                keyframe_manager_->markKeyframeInvalid(kf_id);
                                break;  // 跳过里程计因子
                            }
                        }
                        LOG_IF(WARNING, odom_rel_trans > warn_thresh && odom_rel_trans <= error_thresh)
                            << "[LoopClosureHandler] 里程计因子相对平移偏大: "
                            << prev_kf->id << " -> " << kf_id
                            << " 相对平移=" << std::fixed << std::setprecision(4) << odom_rel_trans << " m"
                            << " (阈值=" << warn_thresh << " m)"
                            << " from_pose来源=" << from_source;
                    }
                }

                pose_graph_->addOdomFactor(prev_kf->id, kf_id, from_pose_for_odom, input.pose,
                                           odom_initial_value, odom_noise_scale);
                // 【不变量】last_keyframe_id_ 仅在因子成功添加后更新，不应指向无效帧。
                // 当 checkBoundaryCompensationFailure() 或非边界帧严重异常触发 break 时，
                // 此赋值被跳过，last_keyframe_id_ 保持指向上一个有效帧。
                last_keyframe_id_ = kf_id;  // 里程计因子成功添加后更新
                consecutive_skip_count_ = 0;  // 里程计因子成功添加，重置连续跳过计数器

                // 【诊断日志】里程计因子来源（需求4.3）
                if (config_.verbose) {
                    Eigen::Isometry3d relative = from_pose_for_odom.inverse() * input.pose;
                    double rel_trans = relative.translation().norm();
                    Eigen::Matrix3d rel_rot = relative.rotation();
                    double rel_angle = std::acos(std::min(1.0, std::max(-1.0,
                        (rel_rot.trace() - 1.0) / 2.0)));
                    LOG(INFO) << "[LoopClosureHandler] 里程计因子: "
                              << prev_kf->id << " -> " << kf_id
                              << " from_pose来源=" << from_source
                              << " to_pose来源=" << to_source
                              << " 相对平移=" << std::fixed << std::setprecision(4) << rel_trans << " m"
                              << " 相对旋转=" << std::setprecision(4) << rel_angle << " rad";
                }
            }
          } while(false);  // 结构化控制流：break 跳转到此处，跳过里程计因子的添加
        }
    }
    // 【重启帧机制】重启帧通过 restart_frame_handled 标志位跳过里程计因子逻辑
    // 【需求4修复】last_keyframe_id_ 不再在此处无条件更新。
    // 已移至里程计因子（或先验因子）成功添加后立即更新，
    // 确保当因子被跳过时 last_keyframe_id_ 保持指向上一个有效帧，
    // 后续帧自动与有效帧建立约束，累积增量通过跨帧因子得以保留。

    // 2.5 【异常帧早期返回】若当前关键帧已被标记为无效（边界帧补偿失败），
    //     跳过后续的 ISC 描述符生成、回环候选检索、几何验证等全部流程，
    //     避免异常帧的错误位姿和点云污染回环检测结果（需求 3.1、3.2）
    {
        auto current_kf = keyframe_manager_->getKeyframe(kf_id);
        if (current_kf.has_value() && current_kf->is_invalid) {
            LOG(INFO) << "[LoopClosureHandler] 跳过无效关键帧 ID=" << kf_id
                      << " 的 ISC 描述符生成和回环检测（边界帧补偿失败）";
            if (config_.verbose) {
                std::ostringstream oss;
                oss << "\033[33m"
                    << "[LoopClosure] ⚠ 跳过无效帧 ID=" << kf_id
                    << " 的 ISC/回环流程（边界帧补偿失败）"
                    << "\033[0m" << std::endl;
                std::cout << oss.str() << std::flush;
            }
            return;
        }
    }

    // 3. 生成 ISC 描述符并添加到数据库（使用局部坐标系点云，保证旋转不变性）
    // 多帧累积：将缓冲区中的帧变换到当前关键帧的 body 坐标系下，形成稠密点云
    CloudPtr cloud_for_isc;
    if (config_.isc_accumulate_frames <= 1 || frame_buffer_.size() <= 1) {
        // 单帧模式：直接使用当前帧点云
        cloud_for_isc = input.cloud_local;
    } else {
        cloud_for_isc = std::make_shared<PointCloudType>();
        const Eigen::Isometry3d T_current_inv = input.pose.inverse();
        const double max_accum_dist = config_.isc_config.max_range / 2.0;
        int skipped_frames = 0;

        for (const auto& fb : frame_buffer_) {
            // 计算相对位姿 T_rel = T_current_kf^{-1} * T_frame_i
            Eigen::Isometry3d T_rel = T_current_inv * fb.pose;
            double trans_dist = T_rel.translation().norm();

            // 跳过位姿变化过大的帧，避免引入远处噪声点
            if (trans_dist > max_accum_dist) {
                skipped_frames++;
                continue;
            }

            if (!fb.cloud_local || fb.cloud_local->points.empty()) {
                continue;
            }

            // 将帧点云变换到当前关键帧的 body 坐标系下
            Eigen::Matrix4f T_rel_f = T_rel.matrix().cast<float>();
            for (const auto& pt : fb.cloud_local->points) {
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
                    continue;
                }
                Eigen::Vector4f p(pt.x, pt.y, pt.z, 1.0f);
                Eigen::Vector4f p_transformed = T_rel_f * p;
                PointType new_pt;
                new_pt.x = p_transformed(0);
                new_pt.y = p_transformed(1);
                new_pt.z = p_transformed(2);
                new_pt.intensity = pt.intensity;
                cloud_for_isc->points.push_back(new_pt);
            }
        }

        cloud_for_isc->width = cloud_for_isc->points.size();
        cloud_for_isc->height = 1;
        cloud_for_isc->is_dense = false;

        // 对累积点云进行体素降采样，控制点数和计算开销
        if (config_.keyframe_config.keyframe_cloud_voxel_size > 0.0 &&
            cloud_for_isc->points.size() > 0) {
            CloudPtr filtered = std::make_shared<PointCloudType>();
            accumulate_voxel_grid_.setLeafSize(
                config_.keyframe_config.keyframe_cloud_voxel_size,
                config_.keyframe_config.keyframe_cloud_voxel_size,
                config_.keyframe_config.keyframe_cloud_voxel_size);
            accumulate_voxel_grid_.setInputCloud(cloud_for_isc);
            accumulate_voxel_grid_.filter(*filtered);
            cloud_for_isc = filtered;
        }

        if (config_.verbose) {
            LOG(INFO) << "[LoopClosureHandler] 多帧累积: 使用 "
                      << frame_buffer_.size() << " 帧（跳过 " << skipped_frames
                      << " 帧），累积点数=" << cloud_for_isc->points.size();
        }

        // 累积后点云为空时回退到单帧
        if (cloud_for_isc->points.empty()) {
            cloud_for_isc = input.cloud_local;
        }
    }

    ISCDescriptor desc;
    Timer::measure("LC: ISC Generate", [&]() {
        desc = isc_->generateDescriptor(cloud_for_isc);
    });
    
    // 3.5 冷却期检查：若在冷却期内，仍添加描述符保持数据库完整性，但跳过候选检索
    if (cooldown_counter_ > 0) {
        cooldown_counter_--;
        isc_->addDescriptor(kf_id, desc);
        if (config_.verbose) {
            std::ostringstream oss;
            oss << "\033[90m"
                << "[LoopClosure] ✘ 冷却期中，跳过候选检索"
                << "（剩余 " << cooldown_counter_ << " 帧）"
                << "\033[0m" << std::endl;
            std::cout << oss.str() << std::flush;
        }
        return;
    }

    // 4. 检索回环候选
    std::optional<LoopCandidate> loop_candidate;
    std::string isc_reject_reason;
    Timer::measure("LC: ISC Search", [&]() {
        loop_candidate = isc_->detectLoopClosure(kf_id, desc, &isc_reject_reason);
    });
    
    // 将描述符添加到数据库（在检索之后添加，避免自匹配）
    isc_->addDescriptor(kf_id, desc);

    // 5. 如果有回环候选，进行几何验证
    if (loop_candidate.has_value()) {
        const auto& candidate = loop_candidate.value();

        // 5.1 去重检查：若该匹配帧已被成功匹配过，则跳过
        if (matched_frame_ids_.count(candidate.match_id) > 0) {
            LOG(INFO) << "[LoopClosureHandler] 去重拒绝: 匹配帧 " << candidate.match_id
                      << " 已被使用，跳过当前帧 " << kf_id << " 的回环候选";
            if (config_.verbose) {
                std::ostringstream oss;
                oss << "\033[36m"
                    << "[LoopClosure] ✘ 条件未通过 [阶段2.1-匹配帧去重]: "
                    << "帧对 " << candidate.match_id << " <-> " << kf_id
                    << " | 原因: 匹配帧已被使用"
                    << "\033[0m" << std::endl;
                std::cout << oss.str() << std::flush;
            }
            return;
        }

        // 5.2 无效帧检查：若匹配帧已被标记为无效（边界帧补偿失败），则拒绝该候选
        {
            auto match_kf_check = keyframe_manager_->getKeyframe(candidate.match_id);
            if (match_kf_check.has_value() && match_kf_check->is_invalid) {
                LOG(INFO) << "[LoopClosureHandler] 无效帧拒绝: 匹配帧 " << candidate.match_id
                          << " 已被标记为无效（is_invalid），跳过当前帧 " << kf_id << " 的回环候选";
                if (config_.verbose) {
                    std::ostringstream oss;
                    oss << "\033[36m"
                        << "[LoopClosure] ✘ 条件未通过 [阶段2.2-匹配帧无效]: "
                        << "帧对 " << candidate.match_id << " <-> " << kf_id
                        << " | 原因: 匹配帧已被标记为无效（边界帧补偿失败）"
                        << "\033[0m" << std::endl;
                    std::cout << oss.str() << std::flush;
                }
                return;
            }
        }

        // 【终端提示】ISC 回环候选检出 - 黄色（verbose 模式下输出）
        if (config_.verbose) {
            double diag_spatial_dist = -1.0;
            auto diag_match = keyframe_manager_->getKeyframe(candidate.match_id);
            auto diag_query = keyframe_manager_->getKeyframe(kf_id);
            if (diag_match.has_value() && diag_query.has_value()) {
                diag_spatial_dist = (diag_match->pose.translation() - diag_query->pose.translation()).norm();
            }
            std::ostringstream oss;
            oss << "\033[33m" << "[LoopClosure] [ISC] ▶ 回环候选检出: "
                << "当前帧=" << kf_id << " 匹配帧=" << candidate.match_id
                << " ISC得分=" << std::fixed << std::setprecision(4) << candidate.score;
            if (diag_spatial_dist >= 0.0) {
                oss << " 空间距离=" << std::setprecision(2) << diag_spatial_dist << "m";
            }
            oss << "\033[0m" << std::endl;
            std::cout << oss.str() << std::flush;
        }

        auto match_kf = keyframe_manager_->getKeyframe(candidate.match_id);
        auto query_kf = keyframe_manager_->getKeyframe(kf_id);

        // 空间距离预筛选：计算候选帧与当前帧的欧氏距离
        // 【坐标系一致性说明】（需求 1.3）
        //   正常流程下，match_kf 和 query_kf 的位姿都在同一坐标系中：
        //   - match_kf 作为历史帧，其位姿在 executeLoopVerification() 中通过
        //     updateKeyframePose() 更新到最新的 ISAM2 优化坐标系
        //   - query_kf 的位姿要么来自修正后的 ESKF（needs_delta_correction=false），
        //     要么在步骤2.0中通过 applyDeltaCorrection() 补偿到新坐标系
        //   当 match_kf 被滑动窗口移除出 KeyframeManager 时，回退到 ISAM2 的
        //   getEstimate() 获取位姿，确保距离检查不被跳过。
        {
            Eigen::Vector3d match_pos, query_pos;
            bool has_match_pos = false, has_query_pos = false;

            if (match_kf.has_value()) {
                match_pos = match_kf->pose.translation();
                has_match_pos = true;
            } else {
                // match_kf 被滑动窗口移除，回退到 ISAM2 估计位姿
                Eigen::Isometry3d isam2_pose = pose_graph_->getEstimate(candidate.match_id);
                if (!isam2_pose.translation().isZero(1e-10)) {
                    match_pos = isam2_pose.translation();
                    has_match_pos = true;
                    LOG(INFO) << "[LoopClosureHandler] 空间距离预筛选: match_kf "
                              << candidate.match_id << " 不在 KeyframeManager 中，"
                              << "回退使用 ISAM2 估计位姿";
                }
            }

            if (query_kf.has_value()) {
                query_pos = query_kf->pose.translation();
                has_query_pos = true;
            }

            if (has_match_pos && has_query_pos) {
                double spatial_dist = (match_pos - query_pos).norm();
                if (spatial_dist > config_.candidate_max_dist) {
                    LOG(INFO) << "[LoopClosureHandler] 空间距离预筛选拒绝: "
                              << candidate.match_id << " <-> " << kf_id
                              << "，距离=" << std::fixed << std::setprecision(2) << spatial_dist
                              << "m > 阈值" << config_.candidate_max_dist << "m";
                    if (config_.verbose) {
                        std::ostringstream oss;
                        oss << "\033[36m"
                            << "[LoopClosure] [ISC] ✘ 条件未通过 [阶段2.5-空间距离预筛选]: "
                            << "帧对 " << candidate.match_id << " <-> " << kf_id
                            << " | 距离=" << std::fixed << std::setprecision(2) << spatial_dist
                            << "m > 阈值" << config_.candidate_max_dist << "m"
                            << "\033[0m" << std::endl;
                        std::cout << oss.str() << std::flush;
                    }
                    return;  // 跳过 GICP 验证
                }
            }
        }

        if (match_kf.has_value() && query_kf.has_value() &&
            match_kf->cloud_local && query_kf->cloud_local) {
            // 使用 ISC best_shift 构造绕 Z 轴的旋转初始猜测
            Eigen::Isometry3d init_guess = Eigen::Isometry3d::Identity();
            if (config_.isc_config.sector_num > 0) {
                double yaw_angle = static_cast<double>(candidate.best_shift) * 2.0 * M_PI
                                   / static_cast<double>(config_.isc_config.sector_num);
                if (std::isfinite(yaw_angle)) {
                    Eigen::AngleAxisd yaw_rot(yaw_angle, Eigen::Vector3d::UnitZ());
                    init_guess.linear() = yaw_rot.toRotationMatrix();
                }
            }

            // 利用里程计位姿计算相对平移作为 GICP 初始猜测的平移分量
            {
                Eigen::Isometry3d T_relative = match_kf->pose.inverse() * query_kf->pose;
                Eigen::Vector3d relative_trans = T_relative.translation();
                if (relative_trans.allFinite()) {
                    init_guess.translation() = relative_trans;
                } else {
                    LOG(WARNING) << "[LoopClosureHandler] 相对平移包含 NaN/Inf，仅使用 yaw 旋转";
                }
            }

            // NaN/Inf 安全检查
            if (!init_guess.matrix().allFinite()) {
                LOG(WARNING) << "[LoopClosureHandler] 初始猜测包含 NaN/Inf，回退到单位矩阵";
                init_guess = Eigen::Isometry3d::Identity();
            }

            // 调用统一的 GICP 验证 + 位姿图优化流水线
            executeLoopVerification(candidate.match_id, kf_id, init_guess,
                                    LoopSource::ISC, candidate.score);
        } else {
            std::string data_reason = !match_kf.has_value() ? "缺少匹配关键帧（可能已被滑动窗口移除）" :
                                     !query_kf.has_value() ? "缺少当前关键帧" :
                                     !match_kf->cloud_local ? "匹配关键帧局部点云为空" :
                                     "当前关键帧局部点云为空";
            LOG(WARNING) << "[LoopClosureHandler] 跳过回环候选: "
                         << candidate.match_id << " <-> " << kf_id
                         << "，原因=" << data_reason;
            if (config_.verbose) {
                std::ostringstream oss;
                oss << "\033[31m"
                    << "[LoopClosure] [ISC] ✘ 条件未通过 [阶段3-数据完整性]: "
                    << "帧对 " << candidate.match_id << " <-> " << kf_id
                    << " | 原因: " << data_reason
                    << "\033[0m" << std::endl;
                std::cout << oss.str() << std::flush;
            }
        }
    } else {
        // ISC 未找到候选
        if (config_.verbose) {
            std::ostringstream oss;
            oss << "\033[90m"
                << "[LoopClosure] [ISC] ✘ 条件未通过 [阶段2-ISC候选检索]: "
                << "关键帧=" << kf_id
                << " | 原因: " << isc_reject_reason
                << "\033[0m" << std::endl;
            std::cout << oss.str() << std::flush;
        }

        // 4.5 【邻近轨迹回环检测】ISC 未找到候选时触发
        if (config_.proximity_loop_enable) {
            // 计算搜索半径：优先使用独立配置，否则回退到 max_correction_dist
            double search_radius = config_.proximity_search_radius > 0.0
                                       ? config_.proximity_search_radius
                                       : config_.max_correction_dist;

            auto query_kf = keyframe_manager_->getKeyframe(kf_id);
            if (query_kf.has_value()) {
                Eigen::Vector3d query_pos = query_kf->pose.translation();

                auto nearest = keyframe_manager_->findNearestKeyframe(
                    query_pos, search_radius, matched_frame_ids_,
                    kf_id, config_.isc_config.skip_recent);

                if (nearest.has_value()) {
                    size_t prox_match_id = nearest->id;
                    double prox_dist = nearest->distance;

                    // 【终端提示】邻近回环候选检出 - 洋红色（verbose 模式下输出）
                    if (config_.verbose) {
                        std::ostringstream oss;
                        oss << "\033[95m"
                            << "[LoopClosure] [Proximity] ▶ 邻近回环候选检出: "
                            << "当前帧=" << kf_id << " 匹配帧=" << prox_match_id
                            << " 空间距离=" << std::fixed << std::setprecision(2) << prox_dist << "m"
                            << " 搜索半径=" << search_radius << "m"
                            << "\033[0m" << std::endl;
                        std::cout << oss.str() << std::flush;
                    }

                    auto match_kf = keyframe_manager_->getKeyframe(prox_match_id);
                    if (match_kf.has_value() && query_kf.has_value() &&
                        match_kf->cloud_local && query_kf->cloud_local) {
                        // 邻近回环初始猜测：直接使用里程计相对位姿（无 ISC yaw shift）
                        Eigen::Isometry3d init_guess = match_kf->pose.inverse() * query_kf->pose;

                        // NaN/Inf 安全检查
                        if (!init_guess.matrix().allFinite()) {
                            LOG(WARNING) << "[LoopClosureHandler] [Proximity] 初始猜测包含 NaN/Inf，回退到单位矩阵";
                            init_guess = Eigen::Isometry3d::Identity();
                        }

                        // 调用统一的 GICP 验证 + 位姿图优化流水线
                        executeLoopVerification(prox_match_id, kf_id, init_guess,
                                                LoopSource::Proximity, -1.0);
                    } else {
                        LOG(WARNING) << "[LoopClosureHandler] [Proximity] 跳过邻近候选: "
                                     << prox_match_id << " <-> " << kf_id
                                     << "，原因=数据不完整";
                    }
                } else {
                    // 邻近搜索未找到候选
                    if (config_.verbose) {
                        std::ostringstream oss;
                        oss << "\033[90m"
                            << "[LoopClosure] [Proximity] ✘ 邻近搜索未找到候选: "
                            << "关键帧=" << kf_id
                            << " 搜索半径=" << std::fixed << std::setprecision(1) << search_radius << "m"
                            << "\033[0m" << std::endl;
                        std::cout << oss.str() << std::flush;
                    }
                }
            }
        }
    }
}

bool LoopClosureHandler::executeLoopVerification(size_t match_id, size_t query_id,
                                                   const Eigen::Isometry3d& init_guess,
                                                   LoopSource source, double isc_score) {
    const std::string source_tag = (source == LoopSource::ISC) ? "[ISC]" : "[Proximity]";

    // 根据回环来源选择不同的安全阀阈值
    // ISC 回环：使用 max_correction_dist（较严格，适用于轨迹重访场景）
    // Proximity 回环：使用 proximity_max_correction_dist（较宽松，适用于长程漂移修正）
    const double effective_max_correction_dist =
        (source == LoopSource::Proximity && config_.proximity_max_correction_dist > 0.0)
            ? config_.proximity_max_correction_dist
            : config_.max_correction_dist;

    auto match_kf = keyframe_manager_->getKeyframe(match_id);
    auto query_kf = keyframe_manager_->getKeyframe(query_id);

    if (!match_kf.has_value() || !query_kf.has_value() ||
        !match_kf->cloud_local || !query_kf->cloud_local) {
        LOG(WARNING) << "[LoopClosureHandler] " << source_tag << " 数据不完整，跳过验证: "
                     << match_id << " <-> " << query_id;
        return false;
    }

    // 【诊断日志】GICP 验证开始前输出初始猜测信息
    {
        Eigen::Vector3d ig_trans = init_guess.translation();
        double ig_yaw = std::atan2(init_guess.linear()(1, 0), init_guess.linear()(0, 0));
        LOG(INFO) << "[LoopClosureHandler] " << source_tag << " GICP 初始猜测: "
                  << "帧对 " << match_id << " <-> " << query_id
                  << ", 平移=(" << std::fixed << std::setprecision(3)
                  << ig_trans.x() << ", " << ig_trans.y() << ", " << ig_trans.z() << ")"
                  << ", yaw=" << std::setprecision(2) << (ig_yaw * 180.0 / M_PI) << "deg";
    }

    VerificationResult vr;
    Timer::measure("LC: GICP Verify", [&]() {
        // 确定 target 点云：dense 模式下合并候选帧前后 N 帧点云
        CloudPtr target_cloud = match_kf->cloud_local;

        if (config_.gicp_config.dense_enable) {
            const int nearby_n = config_.gicp_config.dense_nearby_frames;
            auto nearby_kfs = keyframe_manager_->getNearbyKeyframes(match_id, nearby_n);

            if (nearby_kfs.size() > 1) {
                // 候选帧位姿的逆，用于将邻近帧点云变换到候选帧局部坐标系
                Eigen::Isometry3d T_match_inv = match_kf->pose.inverse();

                auto dense_cloud = std::make_shared<PointCloudType>();
                // 先加入候选帧自身的点云
                *dense_cloud += *(match_kf->cloud_local);

                int merged_count = 0;
                for (const auto& nb_kf : nearby_kfs) {
                    if (nb_kf.id == match_id) continue;  // 跳过 center 帧自身（已加入）

                    // 跳过空点云
                    if (!nb_kf.cloud_local || nb_kf.cloud_local->empty()) continue;

                    // 跳过位姿包含 NaN/Inf 的帧
                    if (!nb_kf.pose.matrix().allFinite()) {
                        LOG(WARNING) << "[LoopClosureHandler] Dense 模式: 邻近帧 ID=" << nb_kf.id
                                     << " 位姿包含 NaN/Inf，跳过";
                        continue;
                    }

                    // 使用 PCL 批量变换替代逐点 Eigen 变换
                    Eigen::Isometry3d T_rel = T_match_inv * nb_kf.pose;
                    PointCloudType transformed;
                    pcl::transformPointCloud(*nb_kf.cloud_local, transformed, T_rel.matrix().cast<float>());
                    *dense_cloud += transformed;
                    merged_count++;
                }

                if (merged_count > 0) {
                    dense_cloud->width = dense_cloud->points.size();
                    dense_cloud->height = 1;
                    dense_cloud->is_dense = false;

                    // Dense 预降采样：减少送入 GICP 的冗余点
                    size_t original_size = dense_cloud->points.size();
                    float ds_res = static_cast<float>(config_.gicp_config.downsampling_resolution);
                    pcl::VoxelGrid<PointType> pre_ds;
                    pre_ds.setLeafSize(ds_res, ds_res, ds_res);
                    pre_ds.setInputCloud(dense_cloud);
                    auto ds_cloud = std::make_shared<PointCloudType>();
                    pre_ds.filter(*ds_cloud);

                    if (static_cast<int>(ds_cloud->points.size()) >= config_.gicp_config.min_registration_points) {
                        target_cloud = ds_cloud;
                        LOG(INFO) << "[LoopClosureHandler] Dense 模式: 合并 " << (merged_count + 1)
                                  << " 帧点云 (候选帧+" << merged_count << " 邻近帧)"
                                  << ", 原始点数=" << original_size
                                  << ", 预降采样后=" << ds_cloud->points.size();
                    } else {
                        target_cloud = dense_cloud;
                        LOG(WARNING) << "[LoopClosureHandler] Dense 预降采样后点数过少 ("
                                     << ds_cloud->points.size() << " < " << config_.gicp_config.min_registration_points
                                     << ")，使用原始合并点云 (" << original_size << " 点)";
                    }
                }
            }
        }

        vr = gicp_verifier_->verify(
            target_cloud, query_kf->cloud_local, init_guess, config_.gicp_config.dense_enable);
    });

    // GICP 验证完成后检查退出标志
    if (!running_.load()) {
        LOG(INFO) << "[LoopClosureHandler] 检测到退出信号，跳过优化步骤";
        return false;
    }

    if (vr.success) {
        // debug 模式：GICP 验证通过后跳过位姿图优化
        if (config_.debug) {
            LOG(INFO) << "[LoopClosureHandler] " << source_tag << " [DEBUG] GICP 验证通过，跳过后续优化"
                      << "\n  回环帧对: " << match_id << " <-> " << query_id
                      << "\n  GICP fitness: " << vr.fitness_score
                      << "\n  GICP inliers: " << vr.num_inliers
                      << "\n  GICP overlap: " << std::fixed << std::setprecision(4) << vr.overlap_ratio;
            if (isc_score >= 0.0) {
                LOG(INFO) << "  ISC 得分: " << std::fixed << std::setprecision(4) << isc_score;
            }
            {
                std::ostringstream oss;
                oss << "\033[35m"  // 紫色
                    << "[LoopClosure] " << source_tag << " ⚠ [DEBUG] GICP 验证通过但已跳过优化"
                    << "\033[0m"
                    << "\n  回环帧对: " << match_id << " <-> " << query_id;
                if (isc_score >= 0.0) {
                    oss << "\n  ISC 得分: " << std::fixed << std::setprecision(4) << isc_score;
                }
                oss << "\n  GICP fitness: " << std::setprecision(4) << vr.fitness_score
                    << "\n  GICP inliers: " << vr.num_inliers
                    << "\n  GICP overlap: " << std::setprecision(4) << vr.overlap_ratio
                    << std::endl;
                std::cout << oss.str() << std::flush;
            }
            // debug 模式下仍记录回环边和已匹配帧
            {
                std::lock_guard<std::mutex> lock(edges_mutex_);
                LoopEdge edge;
                edge.from_id = match_id;
                edge.to_id = query_id;
                loop_edges_.push_back(edge);
            }
            matched_frame_ids_.insert(match_id);
            return true;  // debug 模式下视为成功
        }

        // 5.5 【GICP 一致性校验】检查 T_target_source 的平移范数与帧间空间距离是否一致
        //    防止 GICP 收敛到错误的局部最优（如 T ≈ 单位矩阵但帧间距离很大）
        const double T_trans_norm = vr.T_target_source.translation().norm();
        const double spatial_distance = (match_kf->pose.translation() - query_kf->pose.translation()).norm();
        if (spatial_distance > config_.min_dist_for_consistency_check) {
            const double consistency_ratio = T_trans_norm / spatial_distance;
            if (consistency_ratio < config_.consistency_ratio_thresh) {
                LOG(WARNING) << "\033[33m[LoopClosureHandler] " << source_tag
                             << " GICP 一致性校验失败: T_trans_norm=" << std::fixed << std::setprecision(4)
                             << T_trans_norm << " m, spatial_distance=" << spatial_distance << " m"
                             << ", 一致性比率=" << consistency_ratio
                             << " < 阈值 " << config_.consistency_ratio_thresh
                             << " | 帧对 " << match_id << " <-> " << query_id
                             << (vr.used_identity_guess ? " [仅第二次通过]" : "")
                             << "，GICP 可能收敛到错误局部最优，拒绝该配准结果\033[0m";
                return false;
            }
        }

        // 5.6 【仅第二次通过警告】当第一次尝试 inliers 显著高于第二次时，提示局部最优风险
        if (vr.used_identity_guess && vr.first_attempt_inliers > vr.num_inliers * 1.2) {
            LOG(WARNING) << "[LoopClosureHandler] " << source_tag
                         << " 局部最优风险: 仅第二次通过但第一次 inliers(" << vr.first_attempt_inliers
                         << ") > 第二次 inliers(" << vr.num_inliers << ") × 1.2"
                         << " | 帧对 " << match_id << " <-> " << query_id;
        }

        // 5.7 【旋转一致性检查】检查 GICP 配准结果 yaw 与初始猜测 yaw 是否一致
        //    防止 GICP 收敛到错误的局部最优（如初始猜测 yaw=98° 但配准结果 yaw=4°）
        //    跳过条件：初始猜测旋转接近单位矩阵（yaw < 5°）或仅第二次通过（丢弃了旋转信息）
        const double ig_yaw_rad = std::atan2(init_guess.linear()(1, 0), init_guess.linear()(0, 0));
        const double ig_yaw_deg = std::abs(ig_yaw_rad * 180.0 / M_PI);
        const double result_yaw_rad = std::atan2(vr.T_target_source.linear()(1, 0), vr.T_target_source.linear()(0, 0));
        const double result_yaw_deg = result_yaw_rad * 180.0 / M_PI;
        // delta_yaw: 初始猜测 yaw 与配准结果 yaw 的差值（考虑角度环绕）
        double delta_yaw_deg = std::abs(ig_yaw_rad - result_yaw_rad) * 180.0 / M_PI;
        if (delta_yaw_deg > 180.0) delta_yaw_deg = 360.0 - delta_yaw_deg;

        if (!vr.used_identity_guess && ig_yaw_deg >= 5.0) {
            // 初始猜测有旋转信息且非仅第二次通过，执行旋转一致性检查
            if (delta_yaw_deg > config_.max_yaw_deviation) {
                LOG(WARNING) << "\033[33m[LoopClosureHandler] " << source_tag
                             << " 旋转一致性检查失败: delta_yaw=" << std::fixed << std::setprecision(2)
                             << delta_yaw_deg << "° > 阈值 " << config_.max_yaw_deviation << "°"
                             << " | 初始猜测 yaw=" << (ig_yaw_rad * 180.0 / M_PI) << "°"
                             << ", 配准结果 yaw=" << result_yaw_deg << "°"
                             << " | 帧对 " << match_id << " <-> " << query_id
                             << "，GICP 可能收敛到错误局部最优，拒绝该配准结果\033[0m";
                return false;
            }
        }

        // 6. 【预检查】在添加回环因子前，预估修正量是否会超过预检查阈值
        //    利用 GICP 的 T_target_source 和当前关键帧位姿，预估优化后的修正量。
        //    如果预估修正量超过阈值，直接拒绝，不添加因子到 ISAM2 中，
        //    避免明显不合理的回环因子进入贝叶斯树影响后续优化。
        {
            // 预估修正量：根据 GTSAM BetweenFactor 语义 T_relative = T_from^{-1} * T_to，
            // 有 T_target_source = T_match^{-1} * T_query，因此 T_query_expected = T_match * T_target_source
            Eigen::Isometry3d expected_query_pose = match_kf->pose * vr.T_target_source;
            double estimated_correction = (expected_query_pose.translation() - query_kf->pose.translation()).norm();

            // 【仅第二次通过】施加更严格的预检查阈值
            double precheck_base = effective_max_correction_dist;
            if (vr.used_identity_guess) {
                precheck_base *= 0.5;
                LOG(INFO) << "[LoopClosureHandler] " << source_tag
                          << " 仅第二次通过，预检查阈值收紧: "
                          << effective_max_correction_dist << " m -> " << precheck_base << " m";
            }
            const double precheck_thresh = precheck_base * 1.2;

            if (estimated_correction > precheck_thresh) {
                // 使用 1.2 倍阈值作为预检查门限，留一定余量避免误拒绝。
                // 预检查方向已修正为正确的 T_match * T_target_source，预估值更准确。
                // 后端仍保留 NaN/Inf 安全阀和快照恢复机制作为最后防线。
                LOG(WARNING) << "\033[33m[LoopClosureHandler] " << source_tag
                             << " 预检查拒绝: 预估修正量=" << std::fixed << std::setprecision(4)
                             << estimated_correction << " m > 预检查阈值 "
                             << precheck_thresh << " m"
                             << "（基础阈值=" << precheck_base << " m"
                             << (vr.used_identity_guess ? ", 已收紧" : "") << "）"
                             << " | T_trans_norm=" << T_trans_norm << " m"
                             << " | spatial_distance=" << spatial_distance << " m"
                             << "，跳过该回环因子以保护 ISAM2 状态\033[0m";
                return false;
            }
        }

        // 7. 添加回环因子
        pose_graph_->addLoopFactor(match_id, query_id,
                                    vr.T_target_source, vr.information);

        // 7. 执行优化
        std::map<size_t, Eigen::Isometry3d> optimized_poses;
        Timer::measure("LC: Graph Optimize", [&]() {
            optimized_poses = pose_graph_->optimize();
        });

        // 【重置检查】如果优化器执行了"重新开始"回退，需要重置回环相关状态
        if (pose_graph_->isReset()) {
            LOG(WARNING) << "[LoopClosureHandler] 优化器已执行\"重新开始\"回退，"
                         << "历史优化数据已丢失，重置回环计数器";
            loop_count_.store(0);
            pose_graph_->clearReset();
        }

        // 【降级检查】如果优化器进入降级模式，记录警告
        if (pose_graph_->isDegraded()) {
            LOG(WARNING) << "[LoopClosureHandler] 优化器已进入降级模式，后续回环优化将被跳过";
        }

        // 8. 回写优化后的位姿，并计算最新关键帧的修正量
        std::map<size_t, Eigen::Isometry3d> old_poses;
        for (const auto& [id, new_pose] : optimized_poses) {
            auto old_kf = keyframe_manager_->getKeyframe(id);
            if (old_kf.has_value()) {
                old_poses[id] = old_kf->pose;
            }
        }

        double max_correction = 0.0;
        size_t max_correction_frame_id = 0;  // 记录最大修正量对应的帧 ID
        double match_correction = 0.0;       // match_id 帧的位姿修正量
        double query_correction = 0.0;       // query_id 帧的位姿修正量
        bool has_match_correction = false;
        Eigen::Isometry3d latest_old_pose = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d latest_new_pose = Eigen::Isometry3d::Identity();
        bool has_latest = false;
        for (const auto& [id, new_pose] : optimized_poses) {
            auto it = old_poses.find(id);
            if (it != old_poses.end()) {
                double correction = (it->second.translation() - new_pose.translation()).norm();
                if (correction > max_correction) {
                    max_correction = correction;
                    max_correction_frame_id = id;
                }
                // 提取回环帧对的局部修正量
                if (id == match_id) {
                    match_correction = correction;
                    has_match_correction = true;
                }
                if (id == query_id) {
                    query_correction = correction;
                    latest_old_pose = it->second;
                    latest_new_pose = new_pose;
                    has_latest = true;
                }
            }
            keyframe_manager_->updateKeyframePose(id, new_pose);
        }

        // 计算回环帧对局部修正量（local_correction）
        // 如果 match_id 不在 optimized_poses 中（已被滑动窗口移除），回退到仅使用 query_correction
        double local_correction = has_match_correction
            ? std::max(match_correction, query_correction)
            : query_correction;

        // 9. 将最新关键帧的修正量存储，供前端消费
        if (has_latest && max_correction > 1e-4) {
            Eigen::Isometry3d delta = latest_new_pose * latest_old_pose.inverse();
            LoopCorrection corr;

            // 【正交化】通过四元数归一化确保 delta_rot 为严格正交矩阵（需求 1.1）
            Eigen::Matrix3d raw_rot = delta.rotation();
            corr.delta_rot = Eigen::Quaterniond(raw_rot).normalized().toRotationMatrix();

            // 【诊断】正交化前后 Frobenius 范数差异检查（需求 1.3）
            double frob_diff = (corr.delta_rot - raw_rot).norm();
            if (frob_diff > 1e-6) {
                double det_val = corr.delta_rot.determinant();
                LOG(WARNING) << "[LoopClosureHandler] " << source_tag
                             << " delta_rot 非正交性检测: Frobenius差异=" << frob_diff
                             << " 行列式=" << det_val;
            }

            // 【行列式安全阀】正交化后行列式仍异常则拒绝修正量（需求 1.2）
            double det_after = corr.delta_rot.determinant();
            if (det_after < 1.0 - 1e-6 || det_after > 1.0 + 1e-6) {
                LOG(WARNING) << "[LoopClosureHandler] " << source_tag
                             << " 正交化后 delta_rot 行列式异常: det=" << det_after
                             << "，拒绝修正量并回滚";
                rollbackOptimization(old_poses, source_tag + " delta_rot 行列式异常");
                return false;
            }

            corr.delta_pos = delta.translation();
            corr.max_correction = max_correction;

            // 【NaN/Inf 安全阀】优化后唯一的硬性检查，防止数值异常传播
            if (!corr.delta_rot.allFinite() || !corr.delta_pos.allFinite()) {
                LOG(WARNING) << "[LoopClosureHandler] " << source_tag << " 位姿修正量包含 NaN/Inf，拒绝应用并回滚位姿";
                rollbackOptimization(old_poses, source_tag + " 位姿修正量包含 NaN/Inf");
                return false;
            }

            // 【安全阀通过】NaN/Inf 检查通过，直接接受优化结果
            corr.valid = true;
            {
                std::lock_guard<std::mutex> lock(correction_mutex_);
                if (pending_correction_.valid) {
                    LOG(WARNING) << "[LoopClosureHandler] 上一次位姿修正量尚未被消费即被覆盖"
                                 << "（旧修正=" << pending_correction_.delta_pos.norm()
                                 << " m, 新修正=" << corr.delta_pos.norm() << " m）";
                }
                pending_correction_ = corr;
            }

            // 【连续回环处理】（需求 3.4）若上一次 delta 尚未清除（暂缓因子未刷新），先刷新暂缓因子
            if (has_pending_delta_ && !deferred_odom_factors_.empty()) {
                LOG(WARNING) << "\033[33m[LoopClosureHandler] " << source_tag
                             << " 检测到连续回环: 上一次 delta 尚未清除"
                             << "（暂缓因子数=" << deferred_odom_factors_.size()
                             << "），先刷新上一次暂缓的里程计因子\033[0m";
                flushDeferredOdomFactors();
                // 【防御性断言】flush 后暂缓因子队列应为空
                LOG_IF(FATAL, !deferred_odom_factors_.empty())
                    << "[LoopClosureHandler] 断言失败: flushDeferredOdomFactors() 后队列仍有 "
                    << deferred_odom_factors_.size() << " 个因子未清除";
            } else if (has_pending_delta_) {
                LOG(WARNING) << "\033[33m[LoopClosureHandler] " << source_tag
                             << " 检测到连续回环: 上一次 delta 尚未清除"
                             << "（无暂缓因子），直接重置\033[0m";
            }
            has_pending_delta_ = false;  // 重置，准备接收新 delta

            // 【竞态修复】设置修正未消费标志位，阻止后续 processKeyframe 中的 addOdomFactor
            correction_pending_.store(true);

            // 【竞态修复】将 delta 存储到回环线程专用变量，与 correction_pending_ 解耦
            // 确保即使前端 consumeCorrection() 清除了 correction_pending_，
            // 回环线程仍能对"夹缝帧"执行 delta 补偿
            pending_delta_ = delta;
            has_pending_delta_ = true;

            // 【竞态修复】对未被优化覆盖的新关键帧执行 delta 补偿
            // optimized_poses 中的最大 ID 即为优化覆盖的范围上界
            size_t max_optimized_id = 0;
            if (!optimized_poses.empty()) {
                max_optimized_id = optimized_poses.rbegin()->first;
            }
            size_t compensated = keyframe_manager_->applyDeltaCorrection(max_optimized_id, delta);
            if (compensated > 0) {
                LOG(WARNING) << "\033[33m[LoopClosureHandler] " << source_tag
                             << " Delta 补偿: 补偿了 " << compensated << " 个新关键帧"
                             << "（ID > " << max_optimized_id << "）"
                             << "，delta_pos=" << std::fixed << std::setprecision(4)
                             << corr.delta_pos.norm() << " m\033[0m";
            }

            // 【边界帧检测】记录 ISAM2 优化覆盖的最大关键帧 ID 和 delta 变换
            // 用于 processKeyframe() 中检测边界帧并重新对齐位姿
            // boundary_delta_ 独立于 pending_delta_，不受 has_pending_delta_ 清除影响
            last_optimized_kf_id_ = max_optimized_id;
            boundary_delta_ = delta;
            boundary_query_old_pose_ = latest_old_pose;
            boundary_query_id_ = query_id;
            boundary_frame_counter_ = 0;
            boundary_old_poses_ = old_poses;  // 保存所有被优化帧的旧位姿，供场景C精确查找
            has_boundary_info_ = true;

            LOG(INFO) << "[LoopClosureHandler] " << source_tag << " 位姿修正量已生成: "
                      << "平移修正=" << corr.delta_pos.norm() << " m, "
                      << "最大修正=" << max_correction << " m"
                      << ", 局部修正=" << local_correction << " m";
        }

        // 记录回环边
        {
            std::lock_guard<std::mutex> lock(edges_mutex_);
            LoopEdge edge;
            edge.from_id = match_id;
            edge.to_id = query_id;
            loop_edges_.push_back(edge);
        }

        // 定期清理无效回环边
        pruneStaleLoopEdges();

        loop_count_.fetch_add(1);

        LOG(INFO) << "[LoopClosureHandler] " << source_tag << " ===== 回环闭合成功 ====="
                  << "\n  回环帧对: " << match_id << " <-> " << query_id;
        if (isc_score >= 0.0) {
            LOG(INFO) << "  ISC 得分: " << std::fixed << std::setprecision(4) << isc_score;
        }
        LOG(INFO) << "  GICP fitness: " << vr.fitness_score
                  << "\n  GICP inliers: " << vr.num_inliers
                  << "\n  GICP overlap: " << std::fixed << std::setprecision(4) << vr.overlap_ratio
                  << "\n  GICP T_trans_norm: " << std::setprecision(4) << T_trans_norm << " m"
                  << (vr.used_identity_guess ? " [仅第二次通过]" : "")
                  << "\n  GICP delta_yaw: " << std::setprecision(2) << delta_yaw_deg << "° (初始=" << (ig_yaw_rad * 180.0 / M_PI) << "°, 配准=" << result_yaw_deg << "°)"
                  << "\n  局部修正量(local): " << std::setprecision(4) << local_correction << " m"
                  << " (match=" << match_correction << " m, query=" << query_correction << " m)"
                  << "\n  最大修正量(global): " << max_correction << " m (帧" << max_correction_frame_id << ")"
                  << "\n  预检查阈值: " << effective_max_correction_dist << " m"
                  << "\n  累计回环次数: " << loop_count_.load();

        // 记录已匹配帧 ID
        matched_frame_ids_.insert(match_id);

        // 设置冷却计数器
        if (config_.cooldown_frames > 0) {
            cooldown_counter_ = config_.cooldown_frames;
        }

        // 【终端提示】回环验证成功 - 绿色（始终输出）
        {
            std::ostringstream oss;
            oss << "\033[32m"
                << "[LoopClosure] " << source_tag << " ✔ 回环闭合成功！"
                << "\033[0m"
                << "\n  回环帧对: " << match_id << " <-> " << query_id;
            if (isc_score >= 0.0) {
                oss << "\n  ISC 得分: " << std::fixed << std::setprecision(4) << isc_score;
            }
            oss << "\n  GICP fitness: " << std::setprecision(4) << vr.fitness_score
                << "\n  GICP inliers: " << vr.num_inliers
                << "\n  GICP overlap: " << std::setprecision(4) << vr.overlap_ratio
                << "\n  GICP T_trans_norm: " << std::setprecision(4) << T_trans_norm << " m"
                << (vr.used_identity_guess ? " [仅第二次通过]" : "")
                << "\n  GICP delta_yaw: " << std::setprecision(2) << delta_yaw_deg << "° (初始=" << (ig_yaw_rad * 180.0 / M_PI) << "°, 配准=" << result_yaw_deg << "°)"
                << "\n  局部修正量(local): " << std::setprecision(4) << local_correction << " m"
                << " (match=" << match_correction << " m, query=" << query_correction << " m)"
                << "\n  最大修正量(global): " << max_correction << " m (帧" << max_correction_frame_id << ")"
                << "\n  预检查阈值: " << effective_max_correction_dist << " m"
                << "\n  累计回环次数: " << loop_count_.load()
                << std::endl;
            std::cout << oss.str() << std::flush;
        }
    } else {
        // 【终端提示】GICP 验证失败 - 红色（verbose 模式下输出）
        if (config_.verbose) {
            Eigen::Vector3d ig_trans = init_guess.translation();
            double ig_yaw = std::atan2(init_guess.linear()(1, 0), init_guess.linear()(0, 0));
            std::ostringstream oss;
            oss << "\033[31m"
                << "[LoopClosure] " << source_tag << " ✘ 条件未通过 [阶段4-GICP几何验证]: "
                << "帧对 " << match_id << " <-> " << query_id
                << " | 原因: " << vr.fail_reason;
            if (vr.num_inliers > 0 || vr.fitness_score > 0) {
                oss << " | 内点数=" << vr.num_inliers
                    << " (需>=" << config_.gicp_config.min_inliers << ")"
                    << " fitness=" << std::fixed << std::setprecision(4) << vr.fitness_score
                    << " (需<" << config_.gicp_config.fitness_thresh << ")"
                    << " overlap=" << std::setprecision(4) << vr.overlap_ratio
                    << " (需>=" << config_.gicp_config.min_overlap_ratio << ")";
            }
            oss << " | 初始猜测: 平移=(" << std::fixed << std::setprecision(3)
                << ig_trans.x() << ", " << ig_trans.y() << ", " << ig_trans.z() << ")"
                << " yaw=" << std::setprecision(2) << (ig_yaw * 180.0 / M_PI) << "deg";
            oss << "\033[0m" << std::endl;
            std::cout << oss.str() << std::flush;
        }
        return false;  // GICP 验证失败
    }
    return true;  // 回环验证成功并已应用优化
}

void LoopClosureHandler::pruneStaleLoopEdges() {
    // 清理引用已被滑动窗口移除的关键帧的回环边，
    // 避免 loop_edges_ 无限增长和 getLoopEdgesWithPose() 遍历无效边的开销。
    //
    // 【线程安全】避免嵌套锁：先在 edges_mutex_ 保护下拷贝边列表并清空原列表，
    // 释放后再调用 getKeyframe() 判断有效性，最后将有效边写回。
    std::vector<LoopEdge> edges_copy;
    {
        std::lock_guard<std::mutex> lock(edges_mutex_);
        edges_copy = std::move(loop_edges_);
        loop_edges_.clear();
    }
    // 此处已释放 edges_mutex_，安全调用 getKeyframe()
    std::vector<LoopEdge> valid_edges;
    valid_edges.reserve(edges_copy.size());
    for (const auto& edge : edges_copy) {
        auto from_kf = keyframe_manager_->getKeyframe(edge.from_id);
        auto to_kf = keyframe_manager_->getKeyframe(edge.to_id);
        if (from_kf.has_value() && to_kf.has_value()) {
            valid_edges.push_back(edge);
        }
    }
    size_t removed = edges_copy.size() - valid_edges.size();
    {
        std::lock_guard<std::mutex> lock(edges_mutex_);
        // 将有效边写回，同时保留在此期间可能被其他线程添加的新边
        loop_edges_.insert(loop_edges_.end(), valid_edges.begin(), valid_edges.end());
    }
    if (removed > 0) {
        LOG(INFO) << "[LoopClosureHandler] 清理无效回环边: "
                  << removed << " 条（剩余 "
                  << valid_edges.size() << " 条）";
    }

    // 同步清理已匹配帧集合：移除已被滑动窗口移除的关键帧 ID
    size_t matched_removed = 0;
    for (auto it = matched_frame_ids_.begin(); it != matched_frame_ids_.end(); ) {
        auto kf = keyframe_manager_->getKeyframe(*it);
        if (!kf.has_value()) {
            it = matched_frame_ids_.erase(it);
            matched_removed++;
        } else {
            ++it;
        }
    }
    if (matched_removed > 0) {
        LOG(INFO) << "[LoopClosureHandler] 清理已匹配帧集合: "
                  << matched_removed << " 个（剩余 "
                  << matched_frame_ids_.size() << " 个）";
    }
}

LoopCorrection LoopClosureHandler::consumeCorrection() {
    std::lock_guard<std::mutex> lock(correction_mutex_);
    LoopCorrection corr = pending_correction_;
    // 消费后重置
    pending_correction_ = LoopCorrection();
    // 【竞态修复】清除修正未消费标志位，允许后续里程计因子正常添加
    if (corr.valid) {
        correction_pending_.store(false);
    }
    return corr;
}

void LoopClosureHandler::retransformCloudWorld(KeyframeInput& input,
                                                const Eigen::Isometry3d& new_pose) {
    if (!input.cloud_local || input.cloud_local->points.empty()) {
        return;
    }

    CloudPtr new_cloud_world = std::make_shared<PointCloudType>();
    new_cloud_world->points.resize(input.cloud_local->points.size());

    Eigen::Matrix3d rot = new_pose.rotation();
    Eigen::Vector3d trans = new_pose.translation();

    for (size_t i = 0; i < input.cloud_local->points.size(); ++i) {
        const auto& pt_in = input.cloud_local->points[i];
        auto& pt_out = new_cloud_world->points[i];

        if (!std::isfinite(pt_in.x) || !std::isfinite(pt_in.y) || !std::isfinite(pt_in.z)) {
            pt_out = pt_in;  // 保留无效点原样
            continue;
        }

        Eigen::Vector3d p(pt_in.x, pt_in.y, pt_in.z);
        Eigen::Vector3d p_out = rot * p + trans;
        pt_out.x = static_cast<float>(p_out.x());
        pt_out.y = static_cast<float>(p_out.y());
        pt_out.z = static_cast<float>(p_out.z());
        pt_out.intensity = pt_in.intensity;
        pt_out.curvature = pt_in.curvature;

        // 变换法向量
        Eigen::Vector3d n(pt_in.normal_x, pt_in.normal_y, pt_in.normal_z);
        Eigen::Vector3d n_out = rot * n;
        pt_out.normal_x = static_cast<float>(n_out.x());
        pt_out.normal_y = static_cast<float>(n_out.y());
        pt_out.normal_z = static_cast<float>(n_out.z());
    }
    new_cloud_world->width = new_cloud_world->points.size();
    new_cloud_world->height = 1;
    new_cloud_world->is_dense = false;
    input.cloud_world = new_cloud_world;
}

void LoopClosureHandler::flushDeferredOdomFactors() {
    if (deferred_odom_factors_.empty()) {
        return;
    }

    size_t count = deferred_odom_factors_.size();
    size_t first_id = deferred_odom_factors_.front().from_id;
    size_t last_id = deferred_odom_factors_.back().to_id;

    for (auto& deferred : deferred_odom_factors_) {
        // 【V3 修复】根据 needs_delta_correction 标志决定 ISAM2 初始值的坐标系修正策略：
        //   - needs_delta_correction=true：from_pose 和 to_pose 都在旧坐标系中，
        //     相对位姿正确，但 ISAM2 初始值需要修正到新坐标系（pending_delta_ * to_pose）
        //   - needs_delta_correction=false：from_pose 和 to_pose 都在新坐标系中，
        //     相对位姿正确，ISAM2 初始值直接使用 to_pose
        Eigen::Isometry3d from_pose = deferred.from_pose;
        Eigen::Isometry3d to_pose = deferred.to_pose;

        // 计算 ISAM2 初始值
        std::optional<Eigen::Isometry3d> initial_value = std::nullopt;
        if (deferred.needs_delta_correction) {
            // 旧坐标系中的位姿需要修正到新坐标系作为 ISAM2 初始值
            initial_value = pending_delta_ * to_pose;
        }
        // needs_delta_correction=false 时，to_pose 已在新坐标系中，无需额外修正

        // 【诊断日志】输出暂缓因子的位姿来源和相对变换信息
        Eigen::Isometry3d relative = from_pose.inverse() * to_pose;
        double rel_trans = relative.translation().norm();

        // 【异常 dist 检查】相对平移超过正常阈值的 3 倍时输出警告
        double dist_warn_thresh = config_.keyframe_config.keyframe_dist_thresh * 3.0;
        if (rel_trans > dist_warn_thresh) {
            LOG(WARNING) << "[LoopClosureHandler] 暂缓因子相对平移异常偏大: "
                         << deferred.from_id << " -> " << deferred.to_id
                         << " 相对平移=" << std::fixed << std::setprecision(4) << rel_trans << " m"
                         << " (阈值=" << dist_warn_thresh << " m)"
                         << " needs_delta_correction=" << (deferred.needs_delta_correction ? "true" : "false")
                         << "，可能存在坐标系不一致";
        }

        // 【优雅降级】边界帧因子 flush 时的补偿失败检测
        // 当 noise_scale > 1.0 时说明是边界帧因子，需要检查 boundary_fail_thresh
        if (deferred.noise_scale > 1.0) {
            if (checkBoundaryCompensationFailure(
                    deferred.from_id, deferred.to_id,
                    rel_trans, to_pose, "flush 路径")) {
                continue;  // 补偿失败，跳过该因子
            }
        } else {
            // 【非边界帧严重异常跳过】与直接路径行为保持一致：
            // 当非边界帧暂缓因子的相对平移超过 error_thresh（keyframe_dist_thresh × 5.0）时，
            // 标记该帧为无效并跳过该因子，确保 flush 路径与直接路径的异常处理行为一致
double error_thresh = config_.keyframe_config.keyframe_dist_thresh * config_.odom_error_multiplier;
            if (rel_trans > error_thresh) {
                LOG(ERROR) << "[LoopClosureHandler] flush 路径暂缓因子相对平移严重异常: "
                           << deferred.from_id << " -> " << deferred.to_id
                           << " 相对平移=" << std::fixed << std::setprecision(4) << rel_trans << " m"
                           << " (阈值=" << error_thresh << " m)"
                           << " needs_delta_correction=" << (deferred.needs_delta_correction ? "true" : "false")
                           << "，标记帧 " << deferred.to_id << " 为无效帧并跳过里程计因子";
                // 【修复】不再调用 ensureInitialValue()，避免注入无因子约束的欠约束变量到 ISAM2
                keyframe_manager_->markKeyframeInvalid(deferred.to_id);
                continue;  // 严重异常，跳过该因子
            }
        }

        if (config_.verbose) {
            LOG(INFO) << "[LoopClosureHandler] 刷新暂缓因子: "
                      << deferred.from_id << " -> " << deferred.to_id
                      << " from_pose来源=暂缓时保存"
                      << " to_pose来源=暂缓时保存"
                      << " needs_delta_correction=" << (deferred.needs_delta_correction ? "true" : "false")
                      << " initial_value=" << (initial_value.has_value() ? "delta修正后" : "to_pose原值")
                      << " noise_scale=" << std::fixed << std::setprecision(2) << deferred.noise_scale
                      << " 相对平移=" << std::fixed << std::setprecision(4) << rel_trans << " m";
        }

        // 【V4 修复】传递 noise_scale 到 addOdomFactor
        std::optional<double> flush_noise_scale = (deferred.noise_scale > 1.0)
                                                ? std::optional<double>(deferred.noise_scale)
                                                : std::nullopt;
        if (deferred.noise_scale > 1.0) {
            LOG(INFO) << "[LoopClosureHandler] 暂缓因子使用放松噪声模型: "
                      << deferred.from_id << " -> " << deferred.to_id
                      << " noise_scale=" << std::fixed << std::setprecision(2) << deferred.noise_scale;
            LOG_IF(WARNING, deferred.noise_scale > 10.0)
                << "[LoopClosureHandler] 暂缓因子噪声放松倍数超过10倍，约束力极弱: "
                << deferred.from_id << " -> " << deferred.to_id;
        }

        pose_graph_->addOdomFactor(deferred.from_id, deferred.to_id, from_pose, to_pose,
                                   initial_value, flush_noise_scale);
    }

    LOG(INFO) << "[LoopClosureHandler] 补充添加 " << count << " 个暂缓里程计因子"
              << "（ID 范围: " << first_id << " -> " << last_id << "）";

    deferred_odom_factors_.clear();
}

std::vector<Keyframe> LoopClosureHandler::getRecentKeyframes(size_t n) const {
    return keyframe_manager_->getRecentKeyframes(n);
}

std::vector<Keyframe> LoopClosureHandler::getAllKeyframes() const {
    if (!keyframe_manager_) {
        return {};
    }
    return keyframe_manager_->getAllKeyframes();
}

std::vector<Eigen::Vector3d> LoopClosureHandler::getAllKeyframePositions() const {
    return keyframe_manager_->getAllKeyframePositions();
}

std::vector<std::pair<size_t, Eigen::Vector3d>> LoopClosureHandler::getAllKeyframeIdPositions() const {
    return keyframe_manager_->getAllKeyframeIdPositions();
}

}  // namespace legkilo