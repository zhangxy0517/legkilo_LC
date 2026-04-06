#include "core/loop_closure/loop_gicp_verifier.h"

#include <vector>

#include <glog/logging.h>

#include <small_gicp/registration/registration_helper.hpp>

namespace legkilo {

LoopGicpVerifier::LoopGicpVerifier(const LoopGicpConfig& config) : config_(config) {}

VerificationResult LoopGicpVerifier::verify(const CloudPtr& target_cloud,
                                            const CloudPtr& source_cloud,
                                            const Eigen::Isometry3d& init_guess) const {
    VerificationResult fail_result;  // success=false by default

    if (!target_cloud || !source_cloud ||
        target_cloud->points.empty() || source_cloud->points.empty()) {
        LOG(WARNING) << "[LoopGicpVerifier] 输入点云为空，跳过验证";
        fail_result.fail_reason = "输入点云为空";
        return fail_result;
    }

    // 检查初始猜测变换矩阵是否包含 NaN/Inf，若是则使用单位矩阵
    Eigen::Isometry3d safe_init_guess = init_guess;
    if (!init_guess.matrix().allFinite()) {
        LOG(WARNING) << "[LoopGicpVerifier] 初始猜测包含 NaN/Inf，使用单位矩阵替代";
        safe_init_guess = Eigen::Isometry3d::Identity();
    }

    // 将 PCL 点云转换为 Eigen 点向量（small_gicp 接口要求）
    std::vector<Eigen::Vector3d> target_points;
    target_points.reserve(target_cloud->points.size());
    for (const auto& pt : target_cloud->points) {
        if (std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z)) {
            target_points.emplace_back(pt.x, pt.y, pt.z);
        }
    }

    std::vector<Eigen::Vector3d> source_points;
    source_points.reserve(source_cloud->points.size());
    for (const auto& pt : source_cloud->points) {
        if (std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z)) {
            source_points.emplace_back(pt.x, pt.y, pt.z);
        }
    }

    // 使用 config_.min_inliers 作为有效点数阈值（而非硬编码 50）
    const size_t min_points = static_cast<size_t>(std::max(config_.min_inliers, 10));
    if (target_points.size() < min_points || source_points.size() < min_points) {
        LOG(WARNING) << "[LoopGicpVerifier] 有效点数过少 target=" << target_points.size()
                     << " source=" << source_points.size()
                     << " (需要>=" << min_points << ")";
        fail_result.fail_reason = "有效点数过少 (target=" + std::to_string(target_points.size())
                                  + ", source=" + std::to_string(source_points.size()) + ")";
        return fail_result;
    }

    try {
        // 使用 small_gicp 进行预处理和配准
        int num_neighbors = 10;
        double ds_resolution = config_.downsampling_resolution;
        // 安全保护：降采样分辨率必须 > 0，否则 voxelgrid_sampling 会导致溢出
        if (ds_resolution <= 0.0) {
            LOG(WARNING) << "[LoopGicpVerifier] 降采样分辨率无效 (" << ds_resolution
                         << ")，使用默认值 0.5m";
            ds_resolution = 0.5;
        }
        auto [target_processed, target_tree] = small_gicp::preprocess_points(
            target_points, ds_resolution, num_neighbors, config_.num_threads);
        auto [source_processed, source_tree] = small_gicp::preprocess_points(
            source_points, ds_resolution, num_neighbors, config_.num_threads);

        // 检查预处理后点云是否为空
        if (!target_processed || target_processed->size() == 0 ||
            !source_processed || source_processed->size() == 0) {
            LOG(WARNING) << "[LoopGicpVerifier] 预处理后点云为空，跳过配准";
            fail_result.fail_reason = "预处理后点云为空";
            return fail_result;
        }

        // 配置 GICP 配准参数
        small_gicp::RegistrationSetting setting;
        setting.type = small_gicp::RegistrationSetting::GICP;
        setting.max_correspondence_distance = config_.max_correspondence_dist;
        setting.max_iterations = config_.max_iterations;
        setting.num_threads = config_.num_threads;

        // 执行配准（支持多次尝试：首次使用提供的初始猜测，失败后使用单位矩阵重试）
        auto run_alignment = [&](const Eigen::Isometry3d& guess, const std::string& attempt_label)
            -> std::pair<small_gicp::RegistrationResult, double> {
            small_gicp::RegistrationResult res = small_gicp::align(
                *target_processed, *source_processed, *target_tree, guess, setting);
            double fs = (res.num_inliers > 0) ? (res.error / res.num_inliers) : 1e6;
            LOG(INFO) << "[LoopGicpVerifier] " << attempt_label << ": converged=" << res.converged
                      << " inliers=" << res.num_inliers
                      << " fitness=" << fs
                      << " iterations=" << res.iterations;
            return {res, fs};
        };

        // 第一次尝试：使用提供的初始猜测
        auto [result1, fitness1] = run_alignment(safe_init_guess, "配准尝试1(初始猜测)");

        // 检查第一次是否通过
        bool pass1 = result1.converged &&
                     static_cast<int>(result1.num_inliers) >= config_.min_inliers &&
                     fitness1 < config_.fitness_thresh;

        // 如果第一次未通过且初始猜测不是单位矩阵，尝试第二次
        small_gicp::RegistrationResult best_result = result1;
        double best_fitness = fitness1;
        bool best_pass = pass1;

        // 无论第一次是否通过，都尝试第二次配准（只要初始猜测不是单位矩阵），以便比较选择最优结果
        {
            // 检查初始猜测是否接近单位矩阵，避免重复计算
            bool is_identity = (safe_init_guess.matrix() - Eigen::Matrix4d::Identity()).norm() < 1e-6;
            if (!is_identity) {
                auto [result2, fitness2] = run_alignment(Eigen::Isometry3d::Identity(), "配准尝试2(单位矩阵)");
                bool pass2 = result2.converged &&
                             static_cast<int>(result2.num_inliers) >= config_.min_inliers &&
                             fitness2 < config_.fitness_thresh;

                if (pass1 && pass2) {
                    // 两次均通过阈值检查：优先选择 inliers 更多的结果
                    // 当第二次 inliers 低于第一次的 50% 时，即使 fitness 更低也不采用
                    if (result2.num_inliers < result1.num_inliers * 0.5) {
                        LOG(WARNING) << "[LoopGicpVerifier] 第二次尝试 inliers 骤降（"
                                     << result2.num_inliers << " vs " << result1.num_inliers
                                     << "），疑似局部最优，保留第一次结果";
                        // 保持 best_result = result1（默认值）
                    } else if (static_cast<int>(result2.num_inliers) > static_cast<int>(result1.num_inliers)) {
                        best_result = result2;
                        best_fitness = fitness2;
                        LOG(INFO) << "[LoopGicpVerifier] 两次均通过，第二次 inliers 更多（"
                                  << result2.num_inliers << " > " << result1.num_inliers
                                  << "），采用第二次结果";
                    } else {
                        LOG(INFO) << "[LoopGicpVerifier] 两次均通过，第一次 inliers 更多或相同（"
                                  << result1.num_inliers << " >= " << result2.num_inliers
                                  << "），保留第一次结果";
                    }
                } else if (pass2 && !pass1) {
                    // 仅第二次通过：检查 inliers 骤降保护
                    if (result1.num_inliers > 0 && result2.num_inliers < result1.num_inliers * 0.5) {
                        LOG(WARNING) << "[LoopGicpVerifier] 第二次尝试通过阈值但 inliers 骤降（"
                                     << result2.num_inliers << " vs 第一次 " << result1.num_inliers
                                     << "），疑似局部最优，拒绝采用";
                        // best_pass 保持 false，不采用第二次结果
                    } else {
                        best_result = result2;
                        best_fitness = fitness2;
                        best_pass = true;
                        LOG(INFO) << "[LoopGicpVerifier] 仅第二次通过，采用单位矩阵初始猜测的结果";
                    }
                }
                // pass1 && !pass2: 保持第一次结果（默认值）
                // !pass1 && !pass2: 保持 best_pass = false
            }
        }

        // 使用最优结果进行判断
        if (best_pass) {

            VerificationResult vr;
            vr.T_target_source = best_result.T_target_source;
            vr.information = best_result.H;  // 使用 Hessian 矩阵作为信息矩阵
            vr.num_inliers = best_result.num_inliers;
            vr.fitness_score = best_fitness;
            vr.converged = true;
            vr.success = true;

            LOG(INFO) << "[LoopGicpVerifier] 几何验证通过！inliers=" << best_result.num_inliers
                      << " fitness=" << best_fitness;
            return vr;
        }

        // 构造失败结果，携带详细原因
        fail_result.num_inliers = best_result.num_inliers;
        fail_result.fitness_score = best_fitness;
        fail_result.converged = best_result.converged;

        if (!best_result.converged) {
            fail_result.fail_reason = "配准未收敛";
        } else if (static_cast<int>(best_result.num_inliers) < config_.min_inliers) {
            fail_result.fail_reason = "内点数不足 (inliers=" + std::to_string(best_result.num_inliers)
                                      + ", 需要>=" + std::to_string(config_.min_inliers) + ")";
        } else {
            fail_result.fail_reason = "fitness score 过高 (fitness=" + std::to_string(best_fitness)
                                      + ", 需要<" + std::to_string(config_.fitness_thresh) + ")";
        }

        LOG(INFO) << "[LoopGicpVerifier] 几何验证失败: " << fail_result.fail_reason;
        return fail_result;

    } catch (const std::exception& e) {
        LOG(ERROR) << "[LoopGicpVerifier] GICP 配准异常: " << e.what();
        fail_result.fail_reason = std::string("GICP 配准异常: ") + e.what();
        return fail_result;
    } catch (...) {
        LOG(ERROR) << "[LoopGicpVerifier] GICP 配准未知异常";
        fail_result.fail_reason = "GICP 配准未知异常";
        return fail_result;
    }
}

}  // namespace legkilo
