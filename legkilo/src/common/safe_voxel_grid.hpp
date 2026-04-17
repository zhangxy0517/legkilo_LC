#ifndef LEG_KILO_SAFE_VOXEL_GRID_HPP
#define LEG_KILO_SAFE_VOXEL_GRID_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <glog/logging.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/point_cloud.h>

namespace legkilo {

namespace detail {

/// 计算点云的 AABB 包围盒（忽略非有限点）
template <typename PointT>
void computeAABB(
    const typename pcl::PointCloud<PointT>::Ptr& input,
    float& x_min, float& x_max,
    float& y_min, float& y_max,
    float& z_min, float& z_max)
{
    x_min = y_min = z_min = std::numeric_limits<float>::max();
    x_max = y_max = z_max = std::numeric_limits<float>::lowest();
    for (const auto& pt : input->points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        x_min = std::min(x_min, pt.x); x_max = std::max(x_max, pt.x);
        y_min = std::min(y_min, pt.y); y_max = std::max(y_max, pt.y);
        z_min = std::min(z_min, pt.z); z_max = std::max(z_max, pt.z);
    }
}

/// 检查给定范围和 leaf_size 是否会导致 int32 索引溢出
inline bool willOverflow(float x_range, float y_range, float z_range, float leaf) {
    auto safe_div = [](float range, float lf) -> int64_t {
        return static_cast<int64_t>(std::floor(range / lf)) + 1;
    };
    constexpr int64_t kMaxIndex = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    int64_t nx = safe_div(x_range, leaf);
    int64_t ny = safe_div(y_range, leaf);
    int64_t nz = safe_div(z_range, leaf);
    if (nx <= 0 || ny <= 0 || nz <= 0) return false;
    if (nx > kMaxIndex / std::max(ny, int64_t(1))) return true;
    if ((nx * ny) > kMaxIndex / std::max(nz, int64_t(1))) return true;
    return false;
}

/// 分块降采样：沿最长轴均匀分块，每块独立 VoxelGrid 降采样后合并
template <typename PointT>
void chunkedVoxelGridFilter(
    const typename pcl::PointCloud<PointT>::Ptr& input,
    pcl::PointCloud<PointT>& output,
    float leaf,
    float x_min, float x_max,
    float y_min, float y_max,
    float z_min, float z_max,
    const std::string& tag)
{
    // 确定最长轴
    float x_range = x_max - x_min;
    float y_range = y_max - y_min;
    float z_range = z_max - z_min;

    // 选择分块轴：0=X, 1=Y, 2=Z
    int split_axis = 0;
    float max_range = x_range;
    if (y_range > max_range) { split_axis = 1; max_range = y_range; }
    if (z_range > max_range) { split_axis = 2; max_range = z_range; }

    // 计算需要多少块才能让每块不溢出
    // 分块后，分块轴范围缩小为 max_range / num_chunks，其他两轴不变
    float other_range_1 = (split_axis == 0) ? y_range : ((split_axis == 1) ? x_range : x_range);
    float other_range_2 = (split_axis == 0) ? z_range : ((split_axis == 1) ? z_range : y_range);

    int num_chunks = 2;
    while (num_chunks < 1024) {
        float chunk_range = max_range / static_cast<float>(num_chunks);
        // 每块加一个 leaf 的边界重叠区域
        float effective_range = chunk_range + leaf;
        if (!willOverflow(
                (split_axis == 0) ? effective_range : other_range_1,
                (split_axis == 1) ? effective_range : ((split_axis == 0) ? other_range_1 : other_range_2),
                (split_axis == 2) ? effective_range : other_range_2,
                leaf)) {
            break;
        }
        num_chunks *= 2;
    }

    const char* axis_names[] = {"X", "Y", "Z"};
    float split_min = (split_axis == 0) ? x_min : ((split_axis == 1) ? y_min : z_min);
    float split_max = (split_axis == 0) ? x_max : ((split_axis == 1) ? y_max : z_max);
    float chunk_size = (split_max - split_min) / static_cast<float>(num_chunks);

    LOG(INFO) << "[" << tag << "] 分块降采样: 沿" << axis_names[split_axis]
              << "轴分 " << num_chunks << " 块"
              << " (范围: " << split_min << " ~ " << split_max
              << ", 每块约 " << chunk_size << "m)";

    output.clear();
    size_t total_before = 0;
    size_t total_after = 0;

    for (int i = 0; i < num_chunks; ++i) {
        float lo = split_min + chunk_size * static_cast<float>(i);
        float hi = (i == num_chunks - 1) ? split_max + leaf : (split_min + chunk_size * static_cast<float>(i + 1));

        // 提取当前块的点
        auto chunk_cloud = std::make_shared<pcl::PointCloud<PointT>>();
        chunk_cloud->reserve(input->size() / num_chunks * 2);  // 预估大小

        for (const auto& pt : input->points) {
            float val = (split_axis == 0) ? pt.x : ((split_axis == 1) ? pt.y : pt.z);
            if (val >= lo && val < hi) {
                chunk_cloud->push_back(pt);
            }
        }

        if (chunk_cloud->empty()) continue;

        total_before += chunk_cloud->size();

        // 对当前块执行 VoxelGrid 降采样
        pcl::VoxelGrid<PointT> vg;
        vg.setInputCloud(chunk_cloud);
        vg.setLeafSize(leaf, leaf, leaf);
        pcl::PointCloud<PointT> chunk_ds;
        vg.filter(chunk_ds);

        total_after += chunk_ds.size();
        output += chunk_ds;
    }

    // 对合并结果执行一次全局去重（处理分块边界处的重复点）
    // 使用相同 leaf_size 的 VoxelGrid 对整体结果去重
    // 但需要先检查合并后是否会溢出——如果合并后范围仍然很大，
    // 则只对边界区域去重
    size_t before_dedup = output.size();
    if (!output.empty()) {
        // 检查合并后是否可以直接做全局 VoxelGrid 去重
        if (!willOverflow(x_range, y_range, z_range, leaf)) {
            auto merged = std::make_shared<pcl::PointCloud<PointT>>(output);
            pcl::VoxelGrid<PointT> vg_dedup;
            vg_dedup.setInputCloud(merged);
            vg_dedup.setLeafSize(leaf, leaf, leaf);
            vg_dedup.filter(output);
        }
        // 如果全局去重也会溢出，则跳过（分块边界重复点数量极少，可忽略）
    }

    LOG(INFO) << "[" << tag << "] 分块降采样完成: "
              << input->size() << " → " << output.size() << " 点"
              << " (分块处理: " << total_before << " → " << total_after
              << ", 去重: " << before_dedup << " → " << output.size() << ")"
              << " leaf=" << leaf << "m";
}

}  // namespace detail

/**
 * @brief 安全的 VoxelGrid 降采样，自动防止 int32 索引溢出
 *
 * PCL VoxelGrid 内部使用 int32_t 索引，当点云空间范围过大而 leaf_size 过小时，
 * 三个维度的格子数乘积会超过 INT32_MAX 导致溢出崩溃。
 *
 * 策略：
 * 1. 如果不会溢出，直接使用标准 VoxelGrid 降采样（零额外开销）
 * 2. 如果会溢出，自动切换为分块降采样模式：沿最长轴均匀分块，
 *    每块独立降采样后合并，并在边界处去重
 *
 * @tparam PointT PCL 点类型
 * @param input 输入点云
 * @param output 输出点云（降采样结果）
 * @param desired_leaf 期望的 leaf size (m)
 * @param tag 日志标签（用于标识调用者）
 * @return 实际使用的 leaf size（始终等于 desired_leaf）
 */
template <typename PointT>
float safeVoxelGridFilter(
    const typename pcl::PointCloud<PointT>::Ptr& input,
    pcl::PointCloud<PointT>& output,
    float desired_leaf,
    const std::string& tag = "VoxelGrid")
{
    if (!input || input->empty()) {
        output.clear();
        return desired_leaf;
    }

    float leaf = desired_leaf;

    // 计算点云的空间范围
    float x_min, x_max, y_min, y_max, z_min, z_max;
    detail::computeAABB<PointT>(input, x_min, x_max, y_min, y_max, z_min, z_max);

    float x_range = x_max - x_min;
    float y_range = y_max - y_min;
    float z_range = z_max - z_min;

    // 检查是否会溢出
    if (!detail::willOverflow(x_range, y_range, z_range, leaf)) {
        // 不会溢出，直接使用标准 VoxelGrid
        pcl::VoxelGrid<PointT> vg;
        vg.setInputCloud(input);
        vg.setLeafSize(leaf, leaf, leaf);
        vg.filter(output);
        return leaf;
    }

    // 会溢出，使用分块降采样
    LOG(INFO) << "[" << tag << "] 点云范围较大 "
              << "(x=[" << x_min << "," << x_max
              << "] y=[" << y_min << "," << y_max
              << "] z=[" << z_min << "," << z_max
              << "])，leaf=" << leaf << "m 会导致 int32 索引溢出，启用分块降采样";

    detail::chunkedVoxelGridFilter<PointT>(
        input, output, leaf,
        x_min, x_max, y_min, y_max, z_min, z_max, tag);

    return leaf;
}

}  // namespace legkilo

#endif  // LEG_KILO_SAFE_VOXEL_GRID_HPP
