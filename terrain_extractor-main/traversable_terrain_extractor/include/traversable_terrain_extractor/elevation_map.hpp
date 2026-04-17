#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <limits>
#include <chrono>

namespace traversable_terrain {

/// 高程图参数
struct ElevationMapParams {
  float map_size = 20.0f;          // 地图边长（m），以机器人为中心
  float resolution = 0.1f;         // 网格分辨率（m）
  float ema_alpha = 0.3f;          // EMA 平滑系数（0~1，越大越信任新观测）
  float confidence_decay = 0.95f;  // 置信度衰减因子（每次更新时未观测单元乘以此值）
  float min_height = -5.0f;        // 有效高度范围下限（m）
  float max_height = 10.0f;        // 有效高度范围上限（m）

  // 后处理参数
  int fill_hole_iterations = 3;    // 空洞填充迭代轮数
  int fill_hole_min_neighbors = 3; // 空洞填充最少有效邻居数（8邻域中）
  int median_filter_kernel = 3;    // 中值滤波核大小（奇数）
  float fill_max_height_diff = 0.3f; // 填充单元格与邻域高程差阈值（m），超过则标记不可信
};

/// 高程图单元格
struct ElevationMapCell {
  float mean_height = 0.0f;        // 高程均值（EMA 平滑）
  float variance = 0.0f;           // 高程方差
  float min_height = std::numeric_limits<float>::max();
  float max_height = std::numeric_limits<float>::lowest();
  uint32_t num_points = 0;         // 累计观测点数
  float confidence = 0.0f;         // 置信度（0~1）
  double last_update_time = 0.0;   // 最后更新时间戳

  // 用于增量方差计算（Welford 算法）
  float m2 = 0.0f;                 // sum of squared differences from mean

  /// 是否有有效观测
  bool isValid() const { return num_points > 0 && confidence > 0.01f; }

  /// 高度范围
  float heightRange() const {
    return (num_points > 0) ? (max_height - min_height) : 0.0f;
  }

  /// 重置单元格
  void reset() { *this = ElevationMapCell{}; }
};

/**
 * @brief 增量式 2.5D 高程图
 *
 * 以机器人为中心的固定大小 2D 网格，每个单元记录高程统计信息。
 * 支持：
 * - 增量更新（EMA 平滑融合新观测）
 * - 滑动窗口（跟随机器人位置移动）
 * - 置信度衰减（未观测区域逐渐失效）
 * - 纯 CPU 实现，适合嵌入式平台
 */
class ElevationMap {
public:
  explicit ElevationMap(const ElevationMapParams& params = ElevationMapParams{});

  /// 设置参数（会重新初始化网格）
  void setParams(const ElevationMapParams& params);

  /// 获取参数
  const ElevationMapParams& getParams() const { return params_; }

  /**
   * @brief 用点云增量更新高程图
   * @param cloud 点云（世界坐标系）
   * @param robot_pose 机器人当前位姿（世界坐标系）
   * @param timestamp 当前时间戳
   */
  void updateWithCloud(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                       const Eigen::Vector3f& robot_position,
                       double timestamp = 0.0);

  /// 清空所有单元格
  void clear();

  /// 完全重置（清空并重新初始化）
  void reset();

  /// 获取网格尺寸（单边单元格数）
  int getGridSize() const { return grid_size_; }

  /// 获取分辨率
  float getResolution() const { return params_.resolution; }

  /// 获取地图中心（世界坐标）
  Eigen::Vector2f getCenter() const { return center_; }

  /**
   * @brief 世界坐标转网格索引
   * @return 是否在网格范围内
   */
  bool worldToGrid(float wx, float wy, int& gx, int& gy) const;

  /**
   * @brief 网格索引转世界坐标（单元格中心）
   */
  Eigen::Vector2f gridToWorld(int gx, int gy) const;

  /// 获取单元格（只读）
  const ElevationMapCell& getCell(int gx, int gy) const;

  /// 获取单元格（可写）
  ElevationMapCell& getCellMutable(int gx, int gy);

  /// 检查索引是否有效
  bool isValidIndex(int gx, int gy) const;

  /// 获取所有单元格数据（只读）
  const std::vector<ElevationMapCell>& getCells() const { return cells_; }

  /// 获取有效单元格数量
  size_t getValidCellCount() const;

  /// 获取 8 邻域索引
  std::vector<std::pair<int, int>> getNeighbors(int gx, int gy) const;

  /**
   * @brief 形态学空洞填充
   *
   * 多轮迭代，对 UNKNOWN（无观测）单元格检查 8 邻域，
   * 有效邻居数 ≥ min_neighbors 时用邻域均值填充。
   * 填充后检查：如果填充高程与邻域均值差超过阈值，标记为不可信（confidence=0）。
   *
   * @param iterations 迭代轮数（默认使用 params_.fill_hole_iterations）
   * @param min_neighbors 最少有效邻居数（默认使用 params_.fill_hole_min_neighbors）
   * @return 填充的单元格数量
   */
  size_t fillHoles(int iterations = -1, int min_neighbors = -1);

  /**
   * @brief 中值滤波平滑
   *
   * 对所有有效单元格，取 kernel_size × kernel_size 邻域的中值替换 mean_height，
   * 消除植被残留造成的局部高程突变。
   *
   * @param kernel_size 滤波核大小（奇数，默认使用 params_.median_filter_kernel）
   */
  void medianFilter(int kernel_size = -1);

private:
  /// 初始化网格
  void initGrid();

  /// 滑动窗口：当机器人移动时平移网格
  void slideWindow(const Eigen::Vector2f& new_center);

  /// 对所有未更新的单元格执行置信度衰减
  void decayConfidence(double current_time);

  ElevationMapParams params_;
  int grid_size_;                    // 单边单元格数
  Eigen::Vector2f center_;           // 当前地图中心（世界坐标）
  std::vector<ElevationMapCell> cells_;  // 行优先存储
  double last_decay_time_ = 0.0;

  static const ElevationMapCell empty_cell_;
};

}  // namespace traversable_terrain
