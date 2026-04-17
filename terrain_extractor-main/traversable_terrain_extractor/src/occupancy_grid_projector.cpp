#include "traversable_terrain_extractor/occupancy_grid_projector.hpp"

#include <cmath>
#include <algorithm>

namespace traversable_terrain {

OccupancyGridProjector::OccupancyGridProjector(
  const OccupancyGridProjectorParams& params)
  : params_(params) {}

void OccupancyGridProjector::setParams(const OccupancyGridProjectorParams& params) {
  params_ = params;
}

// ===== 旧接口实现（保留兼容）=====
nav_msgs::msg::OccupancyGrid
OccupancyGridProjector::project(
  const ElevationGrid& elevation_grid,
  const Eigen::Vector3f& robot_position) const {

  nav_msgs::msg::OccupancyGrid grid_msg;
  grid_msg.header.frame_id = params_.frame_id;

  const float half_range = params_.range;
  const float res = params_.resolution;
  const int grid_size = static_cast<int>(2.0f * half_range / res);

  grid_msg.info.resolution = res;
  grid_msg.info.width = grid_size;
  grid_msg.info.height = grid_size;

  float origin_x, origin_y;
  if (params_.robot_centric) {
    origin_x = robot_position.x() - half_range;
    origin_y = robot_position.y() - half_range;
  } else {
    origin_x = -half_range;
    origin_y = -half_range;
  }

  grid_msg.info.origin.position.x = origin_x;
  grid_msg.info.origin.position.y = origin_y;
  grid_msg.info.origin.position.z = 0.0;
  grid_msg.info.origin.orientation.w = 1.0;

  grid_msg.data.assign(grid_size * grid_size, -1);

  for (const auto& [cell_idx, cell] : elevation_grid.cells()) {
    Eigen::Vector2f world_pos = elevation_grid.cellToWorld(cell_idx);

    int gx = static_cast<int>((world_pos.x() - origin_x) / res);
    int gy = static_cast<int>((world_pos.y() - origin_y) / res);

    if (gx < 0 || gx >= grid_size || gy < 0 || gy >= grid_size) {
      continue;
    }

    int grid_idx = gy * grid_size + gx;
    int8_t value = terrainToOccupancy(cell.classification);

    if (grid_msg.data[grid_idx] == -1) {
      grid_msg.data[grid_idx] = value;
    } else {
      grid_msg.data[grid_idx] = std::max(grid_msg.data[grid_idx], value);
    }
  }

  return grid_msg;
}

int8_t OccupancyGridProjector::terrainToOccupancy(TerrainClass tc) {
  switch (tc) {
    case TerrainClass::GROUND:           return 0;
    case TerrainClass::RAMP:             return 25;
    case TerrainClass::STAIRS:           return 50;
    case TerrainClass::NON_TRAVERSABLE:  return 100;
    case TerrainClass::UNKNOWN:
    default:                             return -1;
  }
}

// ===== 新接口实现 =====
nav_msgs::msg::OccupancyGrid
OccupancyGridProjector::projectFromTraversability(
  const TraversabilityResult& result) const {

  nav_msgs::msg::OccupancyGrid grid_msg;
  grid_msg.header.frame_id = params_.frame_id;

  // 直接使用 TraversabilityResult 的网格参数
  const int src_size = result.grid_size;
  const float src_res = result.resolution;

  // OccupancyGrid 的分辨率和尺寸
  // 如果 OccupancyGrid 分辨率与高程图一致，直接 1:1 映射
  // 否则需要重采样
  const float out_res = params_.resolution;

  if (std::abs(out_res - src_res) < 1e-4f) {
    // 分辨率一致：直接映射
    grid_msg.info.resolution = src_res;
    grid_msg.info.width = src_size;
    grid_msg.info.height = src_size;

    // 原点：地图中心偏移半个地图尺寸
    float half_size = src_size * src_res * 0.5f;
    grid_msg.info.origin.position.x = result.center.x() - half_size;
    grid_msg.info.origin.position.y = result.center.y() - half_size;
    grid_msg.info.origin.position.z = 0.0;
    grid_msg.info.origin.orientation.w = 1.0;

    grid_msg.data.resize(src_size * src_size, -1);

    for (int gy = 0; gy < src_size; ++gy) {
      for (int gx = 0; gx < src_size; ++gx) {
        const auto& tcell = result.cells[gy * src_size + gx];
        grid_msg.data[gy * src_size + gx] = traversabilityToOccupancy(tcell.label);
      }
    }
  } else {
    // 分辨率不一致：重采样
    float map_extent = src_size * src_res;
    int out_size = static_cast<int>(std::ceil(map_extent / out_res));

    grid_msg.info.resolution = out_res;
    grid_msg.info.width = out_size;
    grid_msg.info.height = out_size;

    float half_size = map_extent * 0.5f;
    float origin_x = result.center.x() - half_size;
    float origin_y = result.center.y() - half_size;
    grid_msg.info.origin.position.x = origin_x;
    grid_msg.info.origin.position.y = origin_y;
    grid_msg.info.origin.position.z = 0.0;
    grid_msg.info.origin.orientation.w = 1.0;

    grid_msg.data.resize(out_size * out_size, -1);

    int half_src = src_size / 2;
    for (int oy = 0; oy < out_size; ++oy) {
      for (int ox = 0; ox < out_size; ++ox) {
        // 输出网格单元中心的世界坐标
        float wx = origin_x + (ox + 0.5f) * out_res;
        float wy = origin_y + (oy + 0.5f) * out_res;

        // 映射到源网格索引
        float local_x = wx - result.center.x();
        float local_y = wy - result.center.y();
        int sx = static_cast<int>(std::floor(local_x / src_res)) + half_src;
        int sy = static_cast<int>(std::floor(local_y / src_res)) + half_src;

        if (sx >= 0 && sx < src_size && sy >= 0 && sy < src_size) {
          const auto& tcell = result.cells[sy * src_size + sx];
          grid_msg.data[oy * out_size + ox] = traversabilityToOccupancy(tcell.label);
        }
      }
    }
  }

  return grid_msg;
}

int8_t OccupancyGridProjector::traversabilityToOccupancy(TraversabilityLabel label) {
  switch (label) {
    case TraversabilityLabel::TRAVERSABLE:                return 0;    // free
    case TraversabilityLabel::CONDITIONALLY_TRAVERSABLE:  return 50;   // 中等代价
    case TraversabilityLabel::NON_TRAVERSABLE:            return 100;  // occupied
    case TraversabilityLabel::UNKNOWN:
    default:                                              return -1;   // 未知
  }
}

}  // namespace traversable_terrain
