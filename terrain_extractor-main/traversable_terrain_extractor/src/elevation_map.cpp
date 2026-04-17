#include "traversable_terrain_extractor/elevation_map.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>

namespace traversable_terrain {

const ElevationMapCell ElevationMap::empty_cell_ = ElevationMapCell{};

ElevationMap::ElevationMap(const ElevationMapParams& params)
  : params_(params) {
  initGrid();
}

void ElevationMap::setParams(const ElevationMapParams& params) {
  params_ = params;
  initGrid();
}

void ElevationMap::initGrid() {
  grid_size_ = static_cast<int>(std::ceil(params_.map_size / params_.resolution));
  // 确保为奇数，使机器人位于中心
  if (grid_size_ % 2 == 0) grid_size_++;
  cells_.resize(grid_size_ * grid_size_);
  clear();
}

void ElevationMap::clear() {
  for (auto& cell : cells_) {
    cell.reset();
  }
}

void ElevationMap::reset() {
  center_ = Eigen::Vector2f::Zero();
  last_decay_time_ = 0.0;
  clear();
}

bool ElevationMap::worldToGrid(float wx, float wy, int& gx, int& gy) const {
  float half_size = params_.map_size * 0.5f;
  float local_x = wx - center_.x();
  float local_y = wy - center_.y();

  if (std::abs(local_x) > half_size || std::abs(local_y) > half_size) {
    return false;
  }

  int half_grid = grid_size_ / 2;
  gx = static_cast<int>(std::floor(local_x / params_.resolution)) + half_grid;
  gy = static_cast<int>(std::floor(local_y / params_.resolution)) + half_grid;

  return isValidIndex(gx, gy);
}

Eigen::Vector2f ElevationMap::gridToWorld(int gx, int gy) const {
  int half_grid = grid_size_ / 2;
  float wx = (static_cast<float>(gx - half_grid) + 0.5f) * params_.resolution + center_.x();
  float wy = (static_cast<float>(gy - half_grid) + 0.5f) * params_.resolution + center_.y();
  return Eigen::Vector2f(wx, wy);
}

const ElevationMapCell& ElevationMap::getCell(int gx, int gy) const {
  if (!isValidIndex(gx, gy)) return empty_cell_;
  return cells_[gy * grid_size_ + gx];
}

ElevationMapCell& ElevationMap::getCellMutable(int gx, int gy) {
  return cells_[gy * grid_size_ + gx];
}

bool ElevationMap::isValidIndex(int gx, int gy) const {
  return gx >= 0 && gx < grid_size_ && gy >= 0 && gy < grid_size_;
}

void ElevationMap::updateWithCloud(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                    const Eigen::Vector3f& robot_position,
                                    double timestamp) {
  if (!cloud || cloud->empty()) return;

  Eigen::Vector2f new_center(robot_position.x(), robot_position.y());

  // 首次更新时设置中心
  if (last_decay_time_ == 0.0) {
    center_ = new_center;
  }

  // 滑动窗口：当机器人移动超过半个网格分辨率时平移
  float move_dist = (new_center - center_).norm();
  if (move_dist > params_.resolution * 0.5f) {
    slideWindow(new_center);
  }

  // 置信度衰减
  if (timestamp > 0.0) {
    decayConfidence(timestamp);
  }

  // 标记本次更新的时间
  double update_time = (timestamp > 0.0) ? timestamp :
      std::chrono::duration<double>(
          std::chrono::steady_clock::now().time_since_epoch()).count();

  // 将点云投影到网格并增量更新
  for (const auto& pt : *cloud) {
    // 过滤无效高度
    if (pt.z < params_.min_height || pt.z > params_.max_height) continue;
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;

    int gx, gy;
    if (!worldToGrid(pt.x, pt.y, gx, gy)) continue;

    auto& cell = getCellMutable(gx, gy);

    if (cell.num_points == 0) {
      // 首次观测：直接赋值
      cell.mean_height = pt.z;
      cell.variance = 0.0f;
      cell.min_height = pt.z;
      cell.max_height = pt.z;
      cell.num_points = 1;
      cell.confidence = 1.0f;
      cell.m2 = 0.0f;
    } else {
      // 增量更新：EMA 平滑高程均值
      float alpha = params_.ema_alpha;
      float old_mean = cell.mean_height;
      cell.mean_height = alpha * pt.z + (1.0f - alpha) * old_mean;

      // Welford 在线方差更新
      float delta = pt.z - old_mean;
      float delta2 = pt.z - cell.mean_height;
      cell.m2 += delta * delta2;
      cell.num_points++;
      cell.variance = cell.m2 / static_cast<float>(cell.num_points);
      cell.variance = std::max(0.0f, cell.variance);

      // 更新极值
      cell.min_height = std::min(cell.min_height, pt.z);
      cell.max_height = std::max(cell.max_height, pt.z);

      // 恢复置信度
      cell.confidence = std::min(1.0f, cell.confidence + alpha);
    }

    cell.last_update_time = update_time;
  }
}

void ElevationMap::slideWindow(const Eigen::Vector2f& new_center) {
  // 计算平移量（以网格单元为单位）
  int dx = static_cast<int>(std::round((new_center.x() - center_.x()) / params_.resolution));
  int dy = static_cast<int>(std::round((new_center.y() - center_.y()) / params_.resolution));

  if (dx == 0 && dy == 0) {
    center_ = new_center;
    return;
  }

  // 如果平移量过大（超过网格一半），直接清空重建
  if (std::abs(dx) > grid_size_ / 2 || std::abs(dy) > grid_size_ / 2) {
    clear();
    center_ = new_center;
    return;
  }

  // 创建新的网格，将旧数据平移拷贝
  std::vector<ElevationMapCell> new_cells(grid_size_ * grid_size_);

  for (int gy = 0; gy < grid_size_; ++gy) {
    for (int gx = 0; gx < grid_size_; ++gx) {
      int old_gx = gx + dx;
      int old_gy = gy + dy;
      if (old_gx >= 0 && old_gx < grid_size_ && old_gy >= 0 && old_gy < grid_size_) {
        new_cells[gy * grid_size_ + gx] = cells_[old_gy * grid_size_ + old_gx];
      }
      // 超出范围的单元格保持默认（空）
    }
  }

  cells_ = std::move(new_cells);
  center_ = new_center;
}

void ElevationMap::decayConfidence(double current_time) {
  if (current_time <= last_decay_time_) return;

  for (auto& cell : cells_) {
    if (cell.num_points > 0 && cell.last_update_time < current_time) {
      cell.confidence *= params_.confidence_decay;
      // 置信度过低时标记为无效
      if (cell.confidence < 0.01f) {
        cell.reset();
      }
    }
  }

  last_decay_time_ = current_time;
}

size_t ElevationMap::getValidCellCount() const {
  size_t count = 0;
  for (const auto& cell : cells_) {
    if (cell.isValid()) count++;
  }
  return count;
}

std::vector<std::pair<int, int>> ElevationMap::getNeighbors(int gx, int gy) const {
  std::vector<std::pair<int, int>> neighbors;
  neighbors.reserve(8);
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      if (dx == 0 && dy == 0) continue;
      int nx = gx + dx;
      int ny = gy + dy;
      if (isValidIndex(nx, ny)) {
        neighbors.emplace_back(nx, ny);
      }
    }
  }
  return neighbors;
}

size_t ElevationMap::fillHoles(int iterations, int min_neighbors) {
  // 使用参数默认值
  if (iterations < 0) iterations = params_.fill_hole_iterations;
  if (min_neighbors < 0) min_neighbors = params_.fill_hole_min_neighbors;

  size_t total_filled = 0;

  for (int iter = 0; iter < iterations; ++iter) {
    size_t filled_this_round = 0;

    // 收集本轮需要填充的单元格（避免在遍历中修改影响结果）
    struct FillCandidate {
      int gx, gy;
      float mean_height;
      float mean_variance;
    };
    std::vector<FillCandidate> candidates;

    for (int gy = 0; gy < grid_size_; ++gy) {
      for (int gx = 0; gx < grid_size_; ++gx) {
        const auto& cell = getCell(gx, gy);
        if (cell.isValid()) continue;  // 已有有效观测，跳过

        // 检查 8 邻域
        auto neighbors = getNeighbors(gx, gy);
        int valid_count = 0;
        float sum_height = 0.0f;
        float sum_variance = 0.0f;

        for (const auto& [nx, ny] : neighbors) {
          const auto& ncell = getCell(nx, ny);
          if (ncell.isValid()) {
            sum_height += ncell.mean_height;
            sum_variance += ncell.variance;
            ++valid_count;
          }
        }

        if (valid_count >= min_neighbors) {
          FillCandidate fc;
          fc.gx = gx;
          fc.gy = gy;
          fc.mean_height = sum_height / static_cast<float>(valid_count);
          fc.mean_variance = sum_variance / static_cast<float>(valid_count);
          candidates.push_back(fc);
        }
      }
    }

    // 应用填充
    for (const auto& fc : candidates) {
      auto& cell = getCellMutable(fc.gx, fc.gy);
      cell.mean_height = fc.mean_height;
      cell.variance = fc.mean_variance;
      cell.min_height = fc.mean_height;
      cell.max_height = fc.mean_height;
      cell.num_points = 1;       // 标记为已填充（最少观测）
      cell.confidence = 0.5f;    // 填充单元格置信度较低
      cell.m2 = 0.0f;

      // 检查填充高程与邻域的一致性
      auto neighbors = getNeighbors(fc.gx, fc.gy);
      float max_diff = 0.0f;
      for (const auto& [nx, ny] : neighbors) {
        const auto& ncell = getCell(nx, ny);
        if (ncell.isValid()) {
          float diff = std::abs(fc.mean_height - ncell.mean_height);
          max_diff = std::max(max_diff, diff);
        }
      }

      // 如果填充高程与邻域差异过大，标记为低置信度（仍保持有效，由可通行性分析标记为 NON_TRAVERSABLE）
      if (max_diff > params_.fill_max_height_diff) {
        cell.confidence = 0.3f;  // 保留有效性但降低置信度，而非直接丢弃
      }

      ++filled_this_round;
    }

    total_filled += filled_this_round;

    // 如果本轮没有填充任何单元格，提前终止
    if (filled_this_round == 0) break;
  }

  // 输出 UNKNOWN 区域占比统计
  {
    size_t total_cells = static_cast<size_t>(grid_size_) * grid_size_;
    size_t valid_cells = getValidCellCount();
    size_t unknown_cells = total_cells - valid_cells;
    double unknown_ratio = total_cells > 0 ? 100.0 * unknown_cells / total_cells : 0.0;
    std::cout << "[ElevationMap] 空洞填充后统计: 总单元格=" << total_cells
              << " 有效=" << valid_cells
              << " UNKNOWN=" << unknown_cells
              << " (" << std::fixed << std::setprecision(1) << unknown_ratio << "%)"
              << std::endl;
  }

  return total_filled;
}

void ElevationMap::medianFilter(int kernel_size) {
  if (kernel_size < 0) kernel_size = params_.median_filter_kernel;
  if (kernel_size < 3) return;  // 核太小无意义
  if (kernel_size % 2 == 0) kernel_size++;  // 确保为奇数

  int half_k = kernel_size / 2;

  // 创建高程值的副本，避免在遍历中修改影响结果
  std::vector<float> new_heights(grid_size_ * grid_size_, 0.0f);
  std::vector<bool> updated(grid_size_ * grid_size_, false);

  std::vector<float> height_values;
  height_values.reserve(kernel_size * kernel_size);

  for (int gy = 0; gy < grid_size_; ++gy) {
    for (int gx = 0; gx < grid_size_; ++gx) {
      const auto& cell = getCell(gx, gy);
      if (!cell.isValid()) continue;

      // 收集 kernel_size × kernel_size 邻域的有效高程值
      height_values.clear();
      for (int dy = -half_k; dy <= half_k; ++dy) {
        for (int dx = -half_k; dx <= half_k; ++dx) {
          int nx = gx + dx;
          int ny = gy + dy;
          if (isValidIndex(nx, ny)) {
            const auto& ncell = getCell(nx, ny);
            if (ncell.isValid()) {
              height_values.push_back(ncell.mean_height);
            }
          }
        }
      }

      // 至少需要 3 个有效值才进行中值滤波
      if (height_values.size() >= 3) {
        size_t mid = height_values.size() / 2;
        std::nth_element(height_values.begin(),
                         height_values.begin() + mid,
                         height_values.end());
        new_heights[gy * grid_size_ + gx] = height_values[mid];
        updated[gy * grid_size_ + gx] = true;
      }
    }
  }

  // 应用中值滤波结果
  for (int gy = 0; gy < grid_size_; ++gy) {
    for (int gx = 0; gx < grid_size_; ++gx) {
      int idx = gy * grid_size_ + gx;
      if (updated[idx]) {
        cells_[idx].mean_height = new_heights[idx];
      }
    }
  }
}

}  // namespace traversable_terrain
