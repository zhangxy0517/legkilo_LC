#pragma once

#include "traversable_terrain_extractor/elevation_map.hpp"
#include <vector>
#include <string>
#include <cstdint>

namespace traversable_terrain {

/// 可通行性标签
enum class TraversabilityLabel : uint8_t {
  UNKNOWN = 0,
  TRAVERSABLE = 1,
  NON_TRAVERSABLE = 2,
  CONDITIONALLY_TRAVERSABLE = 3  // 如楼梯区域
};

/// 可通行性分析参数
struct TraversabilityParams {
  float max_slope_deg = 30.0f;       // 最大可通行坡度（度）
  float max_roughness = 0.05f;       // 最大可通行粗糙度（m）
  float max_step_height = 0.15f;     // 最大可通行台阶高度（m）
  int min_points_per_cell = 3;       // 最少观测点数（不足则标记为 UNKNOWN）

  // 有条件可通行（楼梯）参数
  float stair_min_step = 0.08f;      // 楼梯最小台阶高度（m）
  float stair_max_step = 0.25f;      // 楼梯最大台阶高度（m）
  float stair_max_slope_deg = 50.0f; // 楼梯最大坡度（度）
  bool enable_conditional = true;    // 是否启用有条件可通行标记

  // 场景类型预设："indoor" / "outdoor"，默认 "outdoor"
  // outdoor 模式自动放宽阈值以适应非铺装路面
  std::string terrain_type = "outdoor";

  // 用户是否显式指定了阈值（-1 表示未指定，使用场景预设值）
  float user_max_slope_deg = -1.0f;
  float user_max_roughness = -1.0f;
  float user_max_step_height = -1.0f;
};

/// 单元格可通行性分析结果
struct TraversabilityCell {
  float slope = 0.0f;               // 坡度（度）
  float roughness = 0.0f;           // 粗糙度（邻域高程标准差）
  float step_height = 0.0f;         // 与邻域的最大高度差
  TraversabilityLabel label = TraversabilityLabel::UNKNOWN;
};

/// 可通行性分析结果（整个网格）
struct TraversabilityResult {
  std::vector<TraversabilityCell> cells;
  int grid_size = 0;
  float resolution = 0.0f;
  Eigen::Vector2f center = Eigen::Vector2f::Zero();

  // 各阈值拒绝统计
  size_t rejected_by_slope = 0;        ///< 被坡度阈值拒绝的单元格数
  size_t rejected_by_roughness = 0;    ///< 被粗糙度阈值拒绝的单元格数
  size_t rejected_by_step_height = 0;  ///< 被台阶高度阈值拒绝的单元格数
  size_t count_traversable = 0;        ///< 可通行单元格数
  size_t count_conditional = 0;        ///< 有条件可通行单元格数
  size_t count_unknown = 0;            ///< 未知单元格数
};

/**
 * @brief 基于高程图的可通行性分析器
 *
 * 遍历高程图每个有效单元，基于 3×3 邻域计算坡度、粗糙度、台阶高度，
 * 根据可配置阈值将每个单元标记为可通行/不可通行/有条件可通行/未知。
 */
class TraversabilityAnalyzer {
public:
  explicit TraversabilityAnalyzer(const TraversabilityParams& params = TraversabilityParams{});

  /// 设置参数
  void setParams(const TraversabilityParams& params);

  /// 获取参数
  const TraversabilityParams& getParams() const { return params_; }

  /**
   * @brief 分析高程图的可通行性
   * @param map 输入高程图
   * @return 可通行性分析结果
   */
  TraversabilityResult analyze(const ElevationMap& map) const;

private:
  /// 基于 3×3 邻域计算坡度（度）
  float computeSlope(const ElevationMap& map, int gx, int gy) const;

  /// 基于邻域计算粗糙度（高程标准差）
  float computeRoughness(const ElevationMap& map, int gx, int gy) const;

  /// 计算与邻域的最大高度差
  float computeStepHeight(const ElevationMap& map, int gx, int gy) const;

  TraversabilityParams params_;
};

}  // namespace traversable_terrain
