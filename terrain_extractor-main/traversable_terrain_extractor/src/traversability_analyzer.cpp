#include "traversable_terrain_extractor/traversability_analyzer.hpp"

#include <cmath>
#include <algorithm>
#include <numeric>
#include <iostream>

namespace traversable_terrain {

TraversabilityAnalyzer::TraversabilityAnalyzer(const TraversabilityParams& params)
  : params_(params) {}

void TraversabilityAnalyzer::setParams(const TraversabilityParams& params) {
  params_ = params;
}

TraversabilityResult TraversabilityAnalyzer::analyze(const ElevationMap& map) const {
  TraversabilityResult result;
  result.grid_size = map.getGridSize();
  result.resolution = map.getResolution();
  result.center = map.getCenter();
  result.cells.resize(result.grid_size * result.grid_size);

  // 根据场景类型自动覆盖阈值（仅当用户未显式指定时）
  TraversabilityParams effective_params = params_;
  if (effective_params.terrain_type == "outdoor") {
    if (effective_params.user_max_roughness < 0.0f)
      effective_params.max_roughness = 0.15f;
    if (effective_params.user_max_step_height < 0.0f)
      effective_params.max_step_height = 0.25f;
    if (effective_params.user_max_slope_deg < 0.0f)
      effective_params.max_slope_deg = 35.0f;
  }
  // indoor 模式保持构造时的默认值，无需额外覆盖

  // 输出实际使用的阈值参数（便于调试）
  std::cout << "[TraversabilityAnalyzer] 场景类型: " << effective_params.terrain_type
            << " | 实际阈值: max_slope=" << effective_params.max_slope_deg
            << "° max_roughness=" << effective_params.max_roughness
            << " max_step_height=" << effective_params.max_step_height
            << " (user_override: slope=" << (effective_params.user_max_slope_deg >= 0 ? "yes" : "no")
            << " roughness=" << (effective_params.user_max_roughness >= 0 ? "yes" : "no")
            << " step=" << (effective_params.user_max_step_height >= 0 ? "yes" : "no")
            << ")" << std::endl;

  const float max_slope_rad = effective_params.max_slope_deg * M_PI / 180.0f;
  const float stair_max_slope_rad = effective_params.stair_max_slope_deg * M_PI / 180.0f;

  for (int gy = 0; gy < result.grid_size; ++gy) {
    for (int gx = 0; gx < result.grid_size; ++gx) {
      auto& tcell = result.cells[gy * result.grid_size + gx];
      const auto& ecell = map.getCell(gx, gy);

      // 无效单元格 → UNKNOWN
      if (!ecell.isValid() || ecell.num_points < static_cast<uint32_t>(params_.min_points_per_cell)) {
        tcell.label = TraversabilityLabel::UNKNOWN;
        continue;
      }

      // 计算地形特征
      tcell.slope = computeSlope(map, gx, gy);
      tcell.roughness = computeRoughness(map, gx, gy);
      tcell.step_height = computeStepHeight(map, gx, gy);

      float slope_rad = tcell.slope * M_PI / 180.0f;

      // 分类逻辑（使用 effective_params）
      if (tcell.step_height > effective_params.max_step_height) {
        // 台阶高度超限
        if (effective_params.enable_conditional &&
            tcell.step_height >= effective_params.stair_min_step &&
            tcell.step_height <= effective_params.stair_max_step &&
            slope_rad <= stair_max_slope_rad) {
          // 楼梯区域：有条件可通行
          tcell.label = TraversabilityLabel::CONDITIONALLY_TRAVERSABLE;
          result.count_conditional++;
        } else {
          tcell.label = TraversabilityLabel::NON_TRAVERSABLE;
          result.rejected_by_step_height++;
        }
      } else if (slope_rad > max_slope_rad) {
        // 坡度超限
        tcell.label = TraversabilityLabel::NON_TRAVERSABLE;
        result.rejected_by_slope++;
      } else if (tcell.roughness > effective_params.max_roughness) {
        // 粗糙度超限
        tcell.label = TraversabilityLabel::NON_TRAVERSABLE;
        result.rejected_by_roughness++;
      } else {
        // 所有指标在阈值内 → 可通行
        tcell.label = TraversabilityLabel::TRAVERSABLE;
        result.count_traversable++;
      }
    }
  }

  // 统计 UNKNOWN 单元格数
  for (const auto& cell : result.cells) {
    if (cell.label == TraversabilityLabel::UNKNOWN) {
      result.count_unknown++;
    }
  }

  return result;
}

float TraversabilityAnalyzer::computeSlope(const ElevationMap& map, int gx, int gy) const {
  // 基于 3×3 邻域的 Sobel 梯度计算坡度
  const auto& center = map.getCell(gx, gy);
  if (!center.isValid()) return 0.0f;

  // 获取 3×3 邻域高程值，使用镜像填充处理 UNKNOWN 单元格
  // 镜像填充：取对称位置的有效值，减少梯度失真
  float h[3][3];

  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      int nx = gx + dx;
      int ny = gy + dy;
      bool filled = false;
      if (map.isValidIndex(nx, ny)) {
        const auto& cell = map.getCell(nx, ny);
        if (cell.isValid()) {
          h[dy + 1][dx + 1] = cell.mean_height;
          filled = true;
        }
      }
      if (!filled) {
        // 镜像填充：尝试取对称位置 (gx - dx, gy - dy) 的有效值
        int mx = gx - dx;
        int my = gy - dy;
        if (map.isValidIndex(mx, my)) {
          const auto& mirror_cell = map.getCell(mx, my);
          if (mirror_cell.isValid()) {
            h[dy + 1][dx + 1] = mirror_cell.mean_height;
            filled = true;
          }
        }
        // 镜像位置也无效时，回退到中心高程
        if (!filled) {
          h[dy + 1][dx + 1] = center.mean_height;
        }
      }
    }
  }

  // Sobel 梯度
  float res = map.getResolution();
  float dzdx = (h[0][2] + 2.0f * h[1][2] + h[2][2] - h[0][0] - 2.0f * h[1][0] - h[2][0]) / (8.0f * res);
  float dzdy = (h[2][0] + 2.0f * h[2][1] + h[2][2] - h[0][0] - 2.0f * h[0][1] - h[0][2]) / (8.0f * res);

  float gradient_magnitude = std::sqrt(dzdx * dzdx + dzdy * dzdy);
  float slope_rad = std::atan(gradient_magnitude);
  return slope_rad * 180.0f / M_PI;
}

float TraversabilityAnalyzer::computeRoughness(const ElevationMap& map, int gx, int gy) const {
  // 邻域高程标准差
  const auto& center = map.getCell(gx, gy);
  if (!center.isValid()) return 0.0f;

  std::vector<float> heights;
  heights.reserve(9);

  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      int nx = gx + dx;
      int ny = gy + dy;
      if (map.isValidIndex(nx, ny)) {
        const auto& cell = map.getCell(nx, ny);
        if (cell.isValid()) {
          heights.push_back(cell.mean_height);
        }
      }
    }
  }

  if (heights.size() < 3) {
    // 有效邻居不足时，使用单元格自身的方差平方根作为粗糙度估计
    // 避免返回 0 导致孤立单元格被错误标记为可通行
    const auto& self = map.getCell(gx, gy);
    if (self.isValid() && self.variance > 0.0f) {
      return std::sqrt(self.variance);
    }
    return 0.0f;
  }

  float mean = std::accumulate(heights.begin(), heights.end(), 0.0f) / heights.size();
  float variance = 0.0f;
  for (float h : heights) {
    float diff = h - mean;
    variance += diff * diff;
  }
  variance /= heights.size();

  return std::sqrt(variance);
}

float TraversabilityAnalyzer::computeStepHeight(const ElevationMap& map, int gx, int gy) const {
  // 与 4 邻域（上下左右）的最大高度差
  const auto& center = map.getCell(gx, gy);
  if (!center.isValid()) return 0.0f;

  float max_diff = 0.0f;
  const int dx[] = {0, 0, -1, 1};
  const int dy[] = {-1, 1, 0, 0};

  for (int i = 0; i < 4; ++i) {
    int nx = gx + dx[i];
    int ny = gy + dy[i];
    if (map.isValidIndex(nx, ny)) {
      const auto& neighbor = map.getCell(nx, ny);
      if (neighbor.isValid()) {
        float diff = std::abs(center.mean_height - neighbor.mean_height);
        max_diff = std::max(max_diff, diff);
      }
    }
  }

  return max_diff;
}

}  // namespace traversable_terrain
