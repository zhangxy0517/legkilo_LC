#pragma once

#include "traversable_terrain_extractor/types.hpp"
#include "traversable_terrain_extractor/elevation_grid.hpp"
#include "traversable_terrain_extractor/traversability_analyzer.hpp"
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <Eigen/Dense>

namespace traversable_terrain {

struct OccupancyGridProjectorParams {
  float resolution = 0.2f;     // Grid resolution in meters
  float range = 100.0f;        // Half-width of the grid
  bool robot_centric = false;  // If true, center on robot position
  std::string frame_id = "map";
};

class OccupancyGridProjector {
public:
  explicit OccupancyGridProjector(
    const OccupancyGridProjectorParams& params = OccupancyGridProjectorParams{});

  void setParams(const OccupancyGridProjectorParams& params);

  // ===== 旧接口（保留兼容）=====
  // 从 ElevationGrid（旧版）投影到 OccupancyGrid
  nav_msgs::msg::OccupancyGrid
  project(const ElevationGrid& elevation_grid,
          const Eigen::Vector3f& robot_position = Eigen::Vector3f::Zero()) const;

  // 旧版地形分类到占用值的映射
  static int8_t terrainToOccupancy(TerrainClass tc);

  // ===== 新接口 =====
  /**
   * @brief 从 TraversabilityResult 投影到 nav2 兼容的 OccupancyGrid
   *
   * 映射规则：
   * - TRAVERSABLE → 0 (free)
   * - NON_TRAVERSABLE → 100 (occupied)
   * - CONDITIONALLY_TRAVERSABLE → 50 (中等代价)
   * - UNKNOWN → -1 (未知)
   *
   * @param result 可通行性分析结果
   * @return nav2 兼容的 OccupancyGrid 消息
   */
  nav_msgs::msg::OccupancyGrid
  projectFromTraversability(const TraversabilityResult& result) const;

  /// 可通行性标签到占用值的映射
  static int8_t traversabilityToOccupancy(TraversabilityLabel label);

private:
  OccupancyGridProjectorParams params_;
};

}  // namespace traversable_terrain
