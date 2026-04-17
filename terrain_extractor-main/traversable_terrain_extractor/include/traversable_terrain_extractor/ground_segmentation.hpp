#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/ModelCoefficients.h>

#include <memory>

// Patchwork++ 头文件
#include "patchwork/patchworkpp.h"

namespace traversable_terrain {

enum class GroundSegMethod {
  RANSAC,
  PATCHWORK,       // 旧版简化 Patchwork（保留作为备选）
  PATCHWORK_PP     // Patchwork++（推荐）
};

struct GroundSegmentationParams {
  GroundSegMethod method = GroundSegMethod::PATCHWORK_PP;

  // RANSAC 参数
  float ransac_distance_threshold = 0.15f;
  int ransac_max_iterations = 200;
  float ransac_normal_z_min = 0.85f;  // cos(~32°)

  // 旧版 Patchwork 参数（保留兼容）
  int pw_num_rings = 4;
  int pw_num_sectors = 16;
  float pw_max_range = 50.0f;
  float pw_min_range = 0.5f;
  float pw_uprightness_thresh = 0.7f;
  float pw_elevation_thresh = 0.5f;
  float pw_flatness_thresh = 0.02f;
  int pw_min_points_per_patch = 5;

  // ===== Patchwork++ 参数 =====
  bool pp_verbose = false;
  bool pp_enable_RNR = true;       // 反射噪声去除
  bool pp_enable_RVPF = true;      // 区域垂直平面拟合
  bool pp_enable_TGR = true;       // 时间地面恢复

  int pp_num_iter = 3;             // PCA 迭代次数
  int pp_num_lpr = 20;             // 最低点代表数量
  int pp_num_min_pts = 10;         // 每个 patch 最少点数
  int pp_num_zones = 4;            // CZM 区域数
  int pp_num_rings_of_interest = 4;

  double pp_RNR_ver_angle_thr = -15.0;
  double pp_RNR_intensity_thr = 0.2;

  double pp_sensor_height = 0.3;   // Go2 四足机器人传感器高度（约 0.3m）
  double pp_th_seeds = 0.125;
  double pp_th_dist = 0.125;
  double pp_th_seeds_v = 0.25;
  double pp_th_dist_v = 0.1;
  double pp_max_range = 80.0;
  double pp_min_range = 0.5;       // MID360 最小范围
  double pp_uprightness_thr = 0.707;
  double pp_adaptive_seed_selection_margin = -1.2;

  std::vector<int> pp_num_sectors_each_zone = {16, 32, 54, 32};
  std::vector<int> pp_num_rings_each_zone = {2, 4, 4, 4};

  int pp_max_flatness_storage = 1000;
  int pp_max_elevation_storage = 1000;
};

struct GroundSegmentationResult {
  pcl::PointCloud<pcl::PointXYZI>::Ptr ground;
  pcl::PointCloud<pcl::PointXYZI>::Ptr non_ground;
  pcl::ModelCoefficients::Ptr ground_plane;  // 仅 RANSAC 模式使用
};

class GroundSegmentation {
public:
  explicit GroundSegmentation(const GroundSegmentationParams& params = GroundSegmentationParams{});

  void setParams(const GroundSegmentationParams& params);

  GroundSegmentationResult
  segment(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input) const;

private:
  GroundSegmentationResult
  segmentRANSAC(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input) const;

  GroundSegmentationResult
  segmentPatchwork(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input) const;

  GroundSegmentationResult
  segmentPatchworkPP(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input) const;

  /// 初始化/重新初始化 Patchwork++ 实例
  void initPatchworkPP() const;

  GroundSegmentationParams params_;

  /// Patchwork++ 实例（mutable 因为 estimateGround 非 const）
  mutable std::shared_ptr<patchwork::PatchWorkpp> patchworkpp_;
};

}  // namespace traversable_terrain
