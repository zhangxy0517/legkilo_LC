#include "core/loop_closure/loop_closure_handler.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <glog/logging.h>

#include "common/timer_utils.hpp"

namespace legkilo {

LoopClosureHandler::LoopClosureHandler(const LoopClosureConfig& config) : config_(config) {
    keyframe_manager_ = std::make_unique<KeyframeManager>(config_.keyframe_config);
    isc_ = std::make_unique<IntensityScanContext>(config_.isc_config);
    gicp_verifier_ = std::make_unique<LoopGicpVerifier>(config_.gicp_config);
    pose_graph_ = std::make_unique<PoseGraphOptimizer>();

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
                                       const CloudPtr& cloud_local) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    KeyframeInput input;
    input.timestamp = timestamp;
    input.pose = pose;
    input.cloud_world = cloud_world;
    input.cloud_local = cloud_local;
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

void LoopClosureHandler::processKeyframe(const KeyframeInput& input) {
    // 0. 更新多帧累积缓冲区（每帧都更新，不论是否被选为关键帧）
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
    auto kf_id_opt = keyframe_manager_->tryAddKeyframe(input.timestamp, input.pose,
                                                        input.cloud_world, input.cloud_local,
                                                        &kf_reject_reason);
    if (!kf_id_opt.has_value()) {
        // 【终端提示】关键帧准入未通过 - 灰色（verbose 模式下输出，频率较高故使用灰色）
        // 注意：此日志输出频率很高（每帧都会触发），仅在调试时启用 verbose
        if (config_.verbose) {
            std::ostringstream oss;
            oss << "\033[90m"
                << "[LoopClosure] ✘ 条件未通过 [阶段1-关键帧准入]: "
                << kf_reject_reason
                << "\033[0m" << std::endl;
            std::cout << oss.str() << std::flush;
        }
        return;  // 运动量不足，不是关键帧
    }

    size_t kf_id = kf_id_opt.value();

    // 2. 添加位姿图因子
    if (last_keyframe_id_ < 0) {
        // 第一个关键帧：添加先验因子
        pose_graph_->addPriorFactor(kf_id, input.pose);
    } else {
        // 后续关键帧：添加里程计因子
        // 【位姿一致性说明】
        //   prev_kf->pose：从 keyframe_manager_ 实时查询，若之前发生过回环优化，
        //     已被 updateKeyframePose() 更新为 ISAM2 全局优化后的位姿。
        //   input.pose：来自前端推送，已经过 consumeCorrection() 的 delta 左乘修正。
        //   两者都处于修正后的坐标系中，relative = prev_kf->pose^{-1} * input.pose 正确。
        //   注：prev_kf 的修正来自 ISAM2 全局优化，input.pose 的修正仅基于最新关键帧的
        //   delta，两者可能存在微小差异，但里程计噪声模型足以吸收。
        auto prev_kf = keyframe_manager_->getKeyframe(static_cast<size_t>(last_keyframe_id_));
        if (prev_kf.has_value()) {
            pose_graph_->addOdomFactor(prev_kf->id, kf_id, prev_kf->pose, input.pose);
        }
    }
    last_keyframe_id_ = static_cast<int>(kf_id);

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
        if (match_kf.has_value() && query_kf.has_value()) {
            double spatial_dist = (match_kf->pose.translation() - query_kf->pose.translation()).norm();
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

        // 4.5 【邻近轨迹回环检测】仅当 ISC 未找到候选时触发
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
                    config_.isc_config.skip_recent);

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

                    // 空间距离预筛选（使用 Proximity 独立阈值，≤0 时回退使用搜索半径）
                    const double prox_candidate_max_dist =
                        config_.proximity_candidate_max_dist > 0.0
                            ? config_.proximity_candidate_max_dist
                            : search_radius;
                    if (prox_dist > prox_candidate_max_dist) {
                        LOG(INFO) << "[LoopClosureHandler] [Proximity] 空间距离预筛选拒绝: "
                                  << prox_match_id << " <-> " << kf_id
                                  << "，距离=" << std::fixed << std::setprecision(2) << prox_dist
                                  << "m > 阈值" << prox_candidate_max_dist << "m";
                    } else {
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

void LoopClosureHandler::executeLoopVerification(size_t match_id, size_t query_id,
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
        return;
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
        vr = gicp_verifier_->verify(
            match_kf->cloud_local, query_kf->cloud_local, init_guess);
    });

    // GICP 验证完成后检查退出标志
    if (!running_.load()) {
        LOG(INFO) << "[LoopClosureHandler] 检测到退出信号，跳过优化步骤";
        return;
    }

    if (vr.success) {
        // debug 模式：GICP 验证通过后跳过位姿图优化
        if (config_.debug) {
            LOG(INFO) << "[LoopClosureHandler] " << source_tag << " [DEBUG] GICP 验证通过，跳过后续优化"
                      << "\n  回环帧对: " << match_id << " <-> " << query_id
                      << "\n  GICP fitness: " << vr.fitness_score
                      << "\n  GICP inliers: " << vr.num_inliers;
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
            return;
        }

        // 6. 【预检查】在添加回环因子前，预估修正量是否会超过安全阀阈值
        //    利用 GICP 的 T_target_source 和当前关键帧位姿，预估优化后的修正量。
        //    如果预估修正量超过阈值，直接拒绝，不添加因子到 ISAM2 中，
        //    避免被拒绝的回环因子永久存在于贝叶斯树中持续影响后续优化。
        {
            // 预估修正量：根据 GTSAM BetweenFactor 语义 T_relative = T_from^{-1} * T_to，
            // 有 T_target_source = T_match^{-1} * T_query，因此 T_query_expected = T_match * T_target_source
            Eigen::Isometry3d expected_query_pose = match_kf->pose * vr.T_target_source;
            double estimated_correction = (expected_query_pose.translation() - query_kf->pose.translation()).norm();
            if (estimated_correction > effective_max_correction_dist * 1.2) {
                // 使用 1.2 倍阈值作为预检查门限（比安全阀略宽松，留一定余量避免误拒绝）。
                // 预检查方向已修正为正确的 T_match * T_target_source，预估值更准确，
                // 同时后端已实现因子移除机制，即使预检查漏过，安全阀也能彻底回滚。
                LOG(WARNING) << "\033[33m[LoopClosureHandler] " << source_tag
                             << " 预检查拒绝: 预估修正量=" << std::fixed << std::setprecision(4)
                             << estimated_correction << " m > 预检查阈值 "
                             << (effective_max_correction_dist * 1.2) << " m"
                             << "（安全阀阈值=" << effective_max_correction_dist << " m）"
                             << "，跳过该回环因子以保护 ISAM2 状态\033[0m";
                return;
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

        // 8. 回写优化后的位姿，并计算最新关键帧的修正量
        std::map<size_t, Eigen::Isometry3d> old_poses;
        for (const auto& [id, new_pose] : optimized_poses) {
            auto old_kf = keyframe_manager_->getKeyframe(id);
            if (old_kf.has_value()) {
                old_poses[id] = old_kf->pose;
            }
        }

        double max_correction = 0.0;
        Eigen::Isometry3d latest_old_pose = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d latest_new_pose = Eigen::Isometry3d::Identity();
        bool has_latest = false;
        for (const auto& [id, new_pose] : optimized_poses) {
            auto it = old_poses.find(id);
            if (it != old_poses.end()) {
                double correction = (it->second.translation() - new_pose.translation()).norm();
                max_correction = std::max(max_correction, correction);
                if (id == query_id) {
                    latest_old_pose = it->second;
                    latest_new_pose = new_pose;
                    has_latest = true;
                }
            }
            keyframe_manager_->updateKeyframePose(id, new_pose);
        }

        // 9. 将最新关键帧的修正量存储，供前端消费
        if (has_latest && max_correction > 1e-4) {
            Eigen::Isometry3d delta = latest_new_pose * latest_old_pose.inverse();
            LoopCorrection corr;
            corr.delta_rot = delta.rotation();
            corr.delta_pos = delta.translation();
            corr.max_correction = max_correction;
            if (!corr.delta_rot.allFinite() || !corr.delta_pos.allFinite()) {
                LOG(WARNING) << "[LoopClosureHandler] " << source_tag << " 位姿修正量包含 NaN/Inf，拒绝应用并回滚位姿";
                // 回滚 KeyframeManager 位姿（上面循环已用 optimized_poses 更新了）
                for (const auto& [id, old_pose] : old_poses) {
                    keyframe_manager_->updateKeyframePose(id, old_pose);
                }
                // 【ISAM2 因子移除】从贝叶斯树中移除被拒绝的回环因子，避免残留影响
                pose_graph_->removeLastLoopFactor();
                // 同步回滚 ISAM2 内部估计
                pose_graph_->overrideEstimates(old_poses);
                return;
            } else if (corr.delta_pos.norm() > effective_max_correction_dist) {
                LOG(WARNING) << "[LoopClosureHandler] " << source_tag << " 安全阀触发 [delta_pos]: "
                             << "delta_pos.norm()=" << std::fixed << std::setprecision(4)
                             << corr.delta_pos.norm() << " m > 阈值 "
                             << effective_max_correction_dist << " m，拒绝应用并回滚位姿";
                // 回滚 KeyframeManager 位姿
                for (const auto& [id, old_pose] : old_poses) {
                    keyframe_manager_->updateKeyframePose(id, old_pose);
                }
                // 【ISAM2 因子移除】从贝叶斯树中移除被拒绝的回环因子，避免残留影响
                pose_graph_->removeLastLoopFactor();
                // 【ISAM2 状态一致性修复】同步回滚 ISAM2 内部的 current_estimates_，
                // 确保后续里程计因子的相对位姿计算与 ISAM2 内部估计一致
                pose_graph_->overrideEstimates(old_poses);
                return;
            } else if (max_correction > effective_max_correction_dist) {
                LOG(WARNING) << "[LoopClosureHandler] " << source_tag << " 安全阀触发 [max_correction]: "
                             << "max_correction=" << std::fixed << std::setprecision(4)
                             << max_correction << " m > 阈值 "
                             << effective_max_correction_dist << " m"
                             << "（delta_pos.norm()=" << corr.delta_pos.norm()
                             << " m 未超阈值），拒绝应用并回滚位姿";
                // 回滚 KeyframeManager 位姿
                for (const auto& [id, old_pose] : old_poses) {
                    keyframe_manager_->updateKeyframePose(id, old_pose);
                }
                // 【ISAM2 因子移除】从贝叶斯树中移除被拒绝的回环因子，避免残留影响
                pose_graph_->removeLastLoopFactor();
                // 【ISAM2 状态一致性修复】同步回滚 ISAM2 内部的 current_estimates_
                pose_graph_->overrideEstimates(old_poses);
                return;
            } else {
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
                LOG(INFO) << "[LoopClosureHandler] " << source_tag << " 位姿修正量已生成: "
                          << "平移修正=" << corr.delta_pos.norm() << " m, "
                          << "最大修正=" << max_correction << " m";
            }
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
                  << "\n  最大位姿修正量: " << std::setprecision(4) << max_correction << " m"
                  << "\n  安全阀阈值: " << effective_max_correction_dist << " m"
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
                << "\n  最大位姿修正量: " << std::setprecision(4) << max_correction << " m"
                << "\n  安全阀阈值: " << effective_max_correction_dist << " m"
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
                    << " (需<" << config_.gicp_config.fitness_thresh << ")";
            }
            oss << " | 初始猜测: 平移=(" << std::fixed << std::setprecision(3)
                << ig_trans.x() << ", " << ig_trans.y() << ", " << ig_trans.z() << ")"
                << " yaw=" << std::setprecision(2) << (ig_yaw * 180.0 / M_PI) << "deg";
            oss << "\033[0m" << std::endl;
            std::cout << oss.str() << std::flush;
        }
    }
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
    return corr;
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