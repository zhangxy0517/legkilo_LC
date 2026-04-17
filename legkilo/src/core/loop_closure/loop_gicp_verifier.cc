#include "core/loop_closure/loop_gicp_verifier.h"

#include <iomanip>
#include <vector>

#include <glog/logging.h>

#include <small_gicp/ann/kdtree.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/registration/registration_helper.hpp>
#include <small_gicp/util/normal_estimation.hpp>
#include <small_gicp/util/normal_estimation_omp.hpp>

namespace legkilo {

LoopGicpVerifier::LoopGicpVerifier(const LoopGicpConfig& config) : config_(config) {}

VerificationResult LoopGicpVerifier::verify(const CloudPtr& target_cloud,
                                            const CloudPtr& source_cloud,
                                            const Eigen::Isometry3d& init_guess,
                                            bool is_dense_target) const {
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

    // 使用独立的 min_registration_points 作为尝试配准的最低有效点数阈值，
    // 与 min_inliers（验证通过阈值）解耦。降采样后点云点数可能不足 min_inliers，
    // 但只要超过 min_registration_points 仍应尝试配准。
    const size_t min_points = static_cast<size_t>(std::max(config_.min_registration_points, 10));
    if (target_points.size() < min_points || source_points.size() < min_points) {
        LOG(WARNING) << "[LoopGicpVerifier] 有效点数过少 target=" << target_points.size()
                     << " source=" << source_points.size()
                     << " (需要>=" << min_points << ")";
        fail_result.fail_reason = "有效点数过少 (target=" + std::to_string(target_points.size())
                                  + ", source=" + std::to_string(source_points.size()) + ")";
        return fail_result;
    }

    try {
        // 使用 small_gicp 分步 API 进行预处理（跳过体素降采样）
        // 原因：输入点云已在上游完成降采样
        //   - source 点云（单帧关键帧）：入库时已以 keyframe_cloud_voxel_size 降采样
        //   - target 点云（单帧关键帧或 Dense 预降采样后）：同样已降采样
        // 因此仅需执行 KD-Tree 构建 + 法线/协方差估计
        int num_neighbors = 10;

        // 构造 small_gicp::PointCloud 并执行 KD-Tree + 协方差估计（跳过 voxelgrid_sampling）
        auto target_processed = std::make_shared<small_gicp::PointCloud>(target_points);
        auto target_tree = std::make_shared<small_gicp::KdTree<small_gicp::PointCloud>>(target_processed);
        if (config_.num_threads > 1) {
            small_gicp::estimate_normals_covariances_omp(*target_processed, *target_tree, num_neighbors, config_.num_threads);
        } else {
            small_gicp::estimate_normals_covariances(*target_processed, *target_tree, num_neighbors);
        }

        auto source_processed = std::make_shared<small_gicp::PointCloud>(source_points);
        auto source_tree = std::make_shared<small_gicp::KdTree<small_gicp::PointCloud>>(source_processed);
        if (config_.num_threads > 1) {
            small_gicp::estimate_normals_covariances_omp(*source_processed, *source_tree, num_neighbors, config_.num_threads);
        } else {
            small_gicp::estimate_normals_covariances(*source_processed, *source_tree, num_neighbors);
        }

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

        // 降采样后 source 点云点数，用于计算重叠率
        const size_t source_processed_size = source_processed->size();

        // 第一次尝试：使用提供的初始猜测
        auto [result1, fitness1] = run_alignment(safe_init_guess, "配准尝试1(初始猜测)");

        // 检查第一次是否通过（含重叠率校验）
        // 注意：不将 converged 作为硬性必要条件，当 fitness/inliers/overlap 均达标时
        // 即使 converged=false（跑满迭代次数但增量未降至极严格阈值）也视为"实质收敛"通过
        double overlap1 = (source_processed_size > 0) ? static_cast<double>(result1.num_inliers) / source_processed_size : 0.0;
        bool pass1 = static_cast<int>(result1.num_inliers) >= config_.min_inliers &&
                     fitness1 < config_.fitness_thresh &&
                     overlap1 >= config_.min_overlap_ratio;

        // 如果第一次未通过且初始猜测不是单位矩阵，尝试第二次
        small_gicp::RegistrationResult best_result = result1;
        double best_fitness = fitness1;
        bool best_pass = pass1;

        // 第二次配准条件化执行：第一次通过时跳过第二次，节省 ~180ms
        {
            bool is_identity = (safe_init_guess.matrix() - Eigen::Matrix4d::Identity()).norm() < 1e-6;
            if (!is_identity) {
                if (pass1) {
                    // 第一次已高质量通过，跳过第二次配准
                    LOG(INFO) << "[LoopGicpVerifier] [单次通过] 第一次配准已通过（inliers="
                              << result1.num_inliers << " fitness=" << fitness1
                              << " overlap=" << overlap1 << "），跳过第二次尝试";
                } else {
                    // 第一次未通过，执行第二次配准作为回退
                    Eigen::Isometry3d translation_only_guess = Eigen::Isometry3d::Identity();
                    translation_only_guess.translation() = safe_init_guess.translation();
                    auto [result2, fitness2] = run_alignment(translation_only_guess, "配准尝试2(仅平移猜测)");
                    double overlap2 = (source_processed_size > 0) ? static_cast<double>(result2.num_inliers) / source_processed_size : 0.0;
                    bool pass2 = static_cast<int>(result2.num_inliers) >= config_.min_inliers &&
                                 fitness2 < config_.fitness_thresh &&
                                 overlap2 >= config_.min_overlap_ratio;

                    if (pass2) {
                        // 仅第二次通过：检查 inliers 骤降保护
                        if (result1.num_inliers > 0 && result2.num_inliers < result1.num_inliers * 0.5) {
                            LOG(WARNING) << "[LoopGicpVerifier] 第二次尝试通过阈值但 inliers 骤降（"
                                         << result2.num_inliers << " vs 第一次 " << result1.num_inliers
                                         << "），疑似局部最优，拒绝采用";
                            // best_pass 保持 false
                        } else {
                            best_result = result2;
                            best_fitness = fitness2;
                            best_pass = true;
                            LOG(INFO) << "[LoopGicpVerifier] 仅第二次通过，采用仅平移猜测的结果";
                        }
                    }
                    // !pass2: best_pass 保持 false
                }
            }
        }

        // 判断是否仅第二次通过（用于后续更严格审查）
        bool only_second_pass = best_pass && !pass1 && (best_result.num_inliers != result1.num_inliers);

        // 判断是否单次通过（第一次即通过，跳过了第二次配准）
        bool single_pass = pass1 && best_pass && !only_second_pass;

        // 计算最终选中结果的重叠率
        double best_overlap = (source_processed_size > 0) ? static_cast<double>(best_result.num_inliers) / source_processed_size : 0.0;

        // 使用最优结果进行判断
        if (best_pass) {

            VerificationResult vr;
            vr.T_target_source = best_result.T_target_source;
            vr.information = best_result.H;  // 使用 Hessian 矩阵作为信息矩阵
            vr.num_inliers = best_result.num_inliers;
            vr.fitness_score = best_fitness;
            vr.overlap_ratio = best_overlap;
            vr.converged = best_result.converged;  // 保留 small_gicp 原始收敛判定值
            vr.success = true;
            vr.used_identity_guess = only_second_pass;
            vr.first_attempt_inliers = result1.num_inliers;

            // 计算 T_target_source 的平移范数和 yaw 角用于日志
            const Eigen::Vector3d t_trans = best_result.T_target_source.translation();
            const double t_trans_norm = t_trans.norm();
            const Eigen::Matrix3d rot = best_result.T_target_source.rotation();
            const double yaw_deg = std::atan2(rot(1, 0), rot(0, 0)) * 180.0 / M_PI;

            LOG(INFO) << "[LoopGicpVerifier] 几何验证通过！inliers=" << best_result.num_inliers
                      << " fitness=" << best_fitness
                      << " overlap=" << std::fixed << std::setprecision(4) << best_overlap
                      << " T_trans_norm=" << t_trans_norm << "m"
                      << " T_yaw=" << yaw_deg << "deg"
                      << (only_second_pass ? " [仅第二次通过]" : "")
                      << (single_pass ? " [单次通过]" : "")
                      << (!best_result.converged ? " [实质收敛]" : "");
            return vr;
        }

        // 构造失败结果，携带详细原因
        fail_result.num_inliers = best_result.num_inliers;
        fail_result.fitness_score = best_fitness;
        fail_result.overlap_ratio = best_overlap;
        fail_result.converged = best_result.converged;

        // 优先报告 fitness/inliers/overlap 中具体不满足的指标，
        // "配准未收敛"作为补充信息追加（因为 converged=false 但指标达标时已在上方判定为通过）
        if (static_cast<int>(best_result.num_inliers) < config_.min_inliers) {
            fail_result.fail_reason = "内点数不足 (inliers=" + std::to_string(best_result.num_inliers)
                                      + ", 需要>=" + std::to_string(config_.min_inliers) + ")";
        } else if (best_fitness >= config_.fitness_thresh) {
            fail_result.fail_reason = "fitness score 过高 (fitness=" + std::to_string(best_fitness)
                                      + ", 需要<" + std::to_string(config_.fitness_thresh) + ")";
        } else if (best_overlap < config_.min_overlap_ratio) {
            fail_result.fail_reason = "重叠率不足 (overlap_ratio=" + std::to_string(best_overlap)
                                      + ", 需要>=" + std::to_string(config_.min_overlap_ratio) + ")";
        } else {
            fail_result.fail_reason = "配准未收敛";
        }
        // 若配准未收敛且有其他具体失败原因，追加补充信息
        if (!best_result.converged && fail_result.fail_reason.find("配准未收敛") == std::string::npos) {
            fail_result.fail_reason += " (且配准未收敛)";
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
