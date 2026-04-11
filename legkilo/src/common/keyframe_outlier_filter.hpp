/**
 * @file keyframe_outlier_filter.hpp
 * @brief 异常关键帧位姿检测工具
 *
 * 在保存轨迹和点云前，检测因回环优化导致位姿异常偏移的关键帧（"飞点"），
 * 返回异常帧 ID 集合，供 TrajectorySaver 和 PlySaver 在保存时跳过。
 *
 * 检测算法：双侧距离检测
 *   对于排序后的关键帧序列中的每帧 i（跳过首尾帧），
 *   若 dist(i-1, i) > thresh AND dist(i, i+1) > thresh AND dist(i-1, i+1) <= thresh，
 *   则帧 i 被标记为异常帧。
 */
#ifndef LEG_KILO_KEYFRAME_OUTLIER_FILTER_HPP
#define LEG_KILO_KEYFRAME_OUTLIER_FILTER_HPP

#include <algorithm>
#include <sstream>
#include <unordered_set>
#include <vector>

#include <glog/logging.h>
#include <Eigen/Core>

#include "core/loop_closure/keyframe_manager.h"

namespace legkilo {

/**
 * @brief 检测关键帧序列中位姿异常偏移的帧
 *
 * 纯函数，不修改输入的关键帧序列。
 * 使用原始序列中的相邻帧进行检测（而非已过滤的序列），以正确处理连续异常帧。
 *
 * @param keyframes 关键帧序列（将在内部按 ID 排序的副本上操作）
 * @param outlier_dist_thresh 异常检测距离阈值 (m)，建议为 keyframe_dist_thresh * 5.0
 * @return 异常帧 ID 集合（Keyframe::id）
 */
inline std::unordered_set<size_t> detectOutlierKeyframes(
    const std::vector<Keyframe>& keyframes,
    double outlier_dist_thresh)
{
    std::unordered_set<size_t> outlier_ids;

    // 边界情况：关键帧数量 ≤ 2 时无法进行双侧检测
    if (keyframes.size() <= 2) {
        return outlier_ids;
    }

    // 按 ID 排序（使用索引副本，避免修改输入）
    std::vector<size_t> sorted_indices(keyframes.size());
    std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
    std::sort(sorted_indices.begin(), sorted_indices.end(),
              [&keyframes](size_t a, size_t b) {
                  return keyframes[a].id < keyframes[b].id;
              });

    // 预计算排序后每帧的平移位置
    const size_t n = sorted_indices.size();
    std::vector<Eigen::Vector3d> positions(n);
    for (size_t i = 0; i < n; ++i) {
        positions[i] = keyframes[sorted_indices[i]].pose.translation();
    }

    // 辅助函数：计算两帧间平移距离
    auto dist = [&positions](size_t a, size_t b) -> double {
        return (positions[a] - positions[b]).norm();
    };

    // 双侧检测：遍历中间帧（跳过首尾帧）
    // 始终使用原始序列中的相邻帧进行检测，不基于已过滤序列
    for (size_t i = 1; i + 1 < n; ++i) {
        const double d_prev = dist(i - 1, i);      // 帧 i-1 → 帧 i
        const double d_next = dist(i, i + 1);       // 帧 i → 帧 i+1
        const double d_skip = dist(i - 1, i + 1);   // 帧 i-1 → 帧 i+1

        // 双侧距离均超阈值，且跳过帧 i 后前后帧距离正常
        if (d_prev > outlier_dist_thresh &&
            d_next > outlier_dist_thresh &&
            d_skip <= outlier_dist_thresh)
        {
            const size_t kf_id = keyframes[sorted_indices[i]].id;
            outlier_ids.insert(kf_id);

            LOG(WARNING) << "[KeyframeOutlierFilter] 检测到异常帧 ID=" << kf_id
                         << " dist_prev=" << std::fixed << std::setprecision(3) << d_prev << "m"
                         << " dist_next=" << d_next << "m"
                         << " dist_skip=" << d_skip << "m"
                         << " (阈值=" << outlier_dist_thresh << "m)";
        }
    }

    // 输出汇总日志
    if (!outlier_ids.empty()) {
        // 按 ID 排序输出
        std::vector<size_t> sorted_outliers(outlier_ids.begin(), outlier_ids.end());
        std::sort(sorted_outliers.begin(), sorted_outliers.end());

        std::ostringstream oss;
        for (size_t i = 0; i < sorted_outliers.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << sorted_outliers[i];
        }

        LOG(WARNING) << "\033[33m[KeyframeOutlierFilter] 异常帧检测完成: "
                     << "总帧数=" << keyframes.size()
                     << " 异常帧数=" << outlier_ids.size()
                     << " 异常帧ID=[" << oss.str() << "]\033[0m";
    } else {
        LOG(INFO) << "[KeyframeOutlierFilter] 异常帧检测完成: "
                  << "总帧数=" << keyframes.size()
                  << " 未检测到异常帧 (阈值=" << std::fixed << std::setprecision(2)
                  << outlier_dist_thresh << "m)";
    }

    return outlier_ids;
}

}  // namespace legkilo

#endif  // LEG_KILO_KEYFRAME_OUTLIER_FILTER_HPP
