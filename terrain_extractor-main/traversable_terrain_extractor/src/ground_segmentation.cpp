#include "traversable_terrain_extractor/ground_segmentation.hpp"

#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <Eigen/Dense>
#include <iostream>

namespace traversable_terrain {

GroundSegmentation::GroundSegmentation(const GroundSegmentationParams& params)
  : params_(params) {
  // 如果使用 Patchwork++ 方法，初始化实例
  if (params_.method == GroundSegMethod::PATCHWORK_PP) {
    initPatchworkPP();
  }
}

void GroundSegmentation::setParams(const GroundSegmentationParams& params) {
  params_ = params;
  // 参数变更后重新初始化 Patchwork++
  if (params_.method == GroundSegMethod::PATCHWORK_PP) {
    initPatchworkPP();
  }
}

void GroundSegmentation::initPatchworkPP() const {
  patchwork::Params pp_params;
  pp_params.verbose     = params_.pp_verbose;
  pp_params.enable_RNR  = params_.pp_enable_RNR;
  pp_params.enable_RVPF = params_.pp_enable_RVPF;
  pp_params.enable_TGR  = params_.pp_enable_TGR;

  pp_params.num_iter    = params_.pp_num_iter;
  pp_params.num_lpr     = params_.pp_num_lpr;
  pp_params.num_min_pts = params_.pp_num_min_pts;
  pp_params.num_zones   = params_.pp_num_zones;
  pp_params.num_rings_of_interest = params_.pp_num_rings_of_interest;

  pp_params.RNR_ver_angle_thr = params_.pp_RNR_ver_angle_thr;
  pp_params.RNR_intensity_thr = params_.pp_RNR_intensity_thr;

  pp_params.sensor_height = params_.pp_sensor_height;
  pp_params.th_seeds      = params_.pp_th_seeds;
  pp_params.th_dist       = params_.pp_th_dist;
  pp_params.th_seeds_v    = params_.pp_th_seeds_v;
  pp_params.th_dist_v     = params_.pp_th_dist_v;
  pp_params.max_range     = params_.pp_max_range;
  pp_params.min_range     = params_.pp_min_range;
  pp_params.uprightness_thr = params_.pp_uprightness_thr;
  pp_params.adaptive_seed_selection_margin = params_.pp_adaptive_seed_selection_margin;

  pp_params.num_sectors_each_zone = params_.pp_num_sectors_each_zone;
  pp_params.num_rings_each_zone   = params_.pp_num_rings_each_zone;

  pp_params.max_flatness_storage  = params_.pp_max_flatness_storage;
  pp_params.max_elevation_storage = params_.pp_max_elevation_storage;

  // 初始化 elevation_thr 和 flatness_thr（自适应更新，初始为 0）
  pp_params.elevation_thr.assign(pp_params.num_rings_of_interest, 0.0);
  pp_params.flatness_thr.assign(pp_params.num_rings_of_interest, 0.0);

  patchworkpp_ = std::make_shared<patchwork::PatchWorkpp>(pp_params);
}

GroundSegmentationResult
GroundSegmentation::segment(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input) const {
  if (!input || input->empty()) {
    GroundSegmentationResult result;
    result.ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
    result.non_ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
    result.ground_plane = std::make_shared<pcl::ModelCoefficients>();
    return result;
  }

  switch (params_.method) {
    case GroundSegMethod::RANSAC:
      return segmentRANSAC(input);
    case GroundSegMethod::PATCHWORK:
      return segmentPatchwork(input);
    case GroundSegMethod::PATCHWORK_PP:
    default:
      return segmentPatchworkPP(input);
  }
}

GroundSegmentationResult
GroundSegmentation::segmentRANSAC(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input) const {
  GroundSegmentationResult result;
  result.ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
  result.non_ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
  result.ground_plane = std::make_shared<pcl::ModelCoefficients>();

  pcl::SACSegmentation<pcl::PointXYZI> seg;
  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setDistanceThreshold(params_.ransac_distance_threshold);
  seg.setMaxIterations(params_.ransac_max_iterations);
  seg.setAxis(Eigen::Vector3f::UnitZ());
  seg.setEpsAngle(std::acos(params_.ransac_normal_z_min));

  pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
  seg.setInputCloud(input);
  seg.segment(*inliers, *result.ground_plane);

  if (inliers->indices.empty()) {
    *result.non_ground = *input;
    return result;
  }

  // 提取地面点
  pcl::ExtractIndices<pcl::PointXYZI> extract;
  extract.setInputCloud(input);
  extract.setIndices(inliers);
  extract.setNegative(false);
  extract.filter(*result.ground);

  // 提取非地面点
  extract.setNegative(true);
  extract.filter(*result.non_ground);

  return result;
}

GroundSegmentationResult
GroundSegmentation::segmentPatchwork(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input) const {
  GroundSegmentationResult result;
  result.ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
  result.non_ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
  result.ground_plane = std::make_shared<pcl::ModelCoefficients>();

  const int num_rings = params_.pw_num_rings;
  const int num_sectors = params_.pw_num_sectors;
  const float max_range = params_.pw_max_range;
  const float min_range = params_.pw_min_range;
  const int total_patches = num_rings * num_sectors;

  // 计算等面积环边界
  std::vector<float> ring_bounds(num_rings + 1);
  ring_bounds[0] = min_range;
  float area_per_ring = (max_range * max_range - min_range * min_range) / num_rings;
  for (int r = 1; r <= num_rings; ++r) {
    ring_bounds[r] = std::sqrt(ring_bounds[r - 1] * ring_bounds[r - 1] + area_per_ring);
  }

  // 将点分配到 patch 中
  struct Patch {
    std::vector<int> indices;
  };
  std::vector<Patch> patches(total_patches);

  for (size_t i = 0; i < input->size(); ++i) {
    const auto& pt = (*input)[i];
    float dist = std::sqrt(pt.x * pt.x + pt.y * pt.y);
    if (dist < min_range || dist >= max_range) {
      result.non_ground->push_back(pt);
      continue;
    }

    int ring = -1;
    for (int r = 0; r < num_rings; ++r) {
      if (dist >= ring_bounds[r] && dist < ring_bounds[r + 1]) {
        ring = r;
        break;
      }
    }
    if (ring < 0) {
      result.non_ground->push_back(pt);
      continue;
    }

    float angle = std::atan2(pt.y, pt.x);
    if (angle < 0) angle += 2.0f * M_PI;
    int sector = static_cast<int>(angle / (2.0f * M_PI) * num_sectors);
    sector = std::min(sector, num_sectors - 1);

    patches[ring * num_sectors + sector].indices.push_back(static_cast<int>(i));
  }

  // 处理每个 patch：拟合平面并检查法向量
  for (int p = 0; p < total_patches; ++p) {
    const auto& patch = patches[p];
    if (static_cast<int>(patch.indices.size()) < params_.pw_min_points_per_patch) {
      for (int idx : patch.indices) {
        result.non_ground->push_back((*input)[idx]);
      }
      continue;
    }

    Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
    for (int idx : patch.indices) {
      const auto& pt = (*input)[idx];
      centroid += Eigen::Vector3f(pt.x, pt.y, pt.z);
    }
    centroid /= static_cast<float>(patch.indices.size());

    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
    for (int idx : patch.indices) {
      const auto& pt = (*input)[idx];
      Eigen::Vector3f diff(pt.x - centroid.x(), pt.y - centroid.y(), pt.z - centroid.z());
      covariance += diff * diff.transpose();
    }
    covariance /= static_cast<float>(patch.indices.size());

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
    Eigen::Vector3f normal = solver.eigenvectors().col(0);
    float smallest_eigenvalue = solver.eigenvalues()(0);

    if (normal.z() < 0) normal = -normal;

    float uprightness = normal.z();
    float middle_eigenvalue = solver.eigenvalues()(1);
    float flatness = (middle_eigenvalue > 1e-6f)
                       ? smallest_eigenvalue / middle_eigenvalue
                       : 0.0f;

    bool is_ground_patch = (uprightness >= params_.pw_uprightness_thresh) &&
                           (flatness < params_.pw_flatness_thresh);

    if (is_ground_patch) {
      float plane_d = -normal.dot(centroid);
      for (int idx : patch.indices) {
        const auto& pt = (*input)[idx];
        float dist_to_plane = std::abs(
          normal.x() * pt.x + normal.y() * pt.y + normal.z() * pt.z + plane_d);
        if (dist_to_plane < params_.pw_elevation_thresh) {
          result.ground->push_back((*input)[idx]);
        } else {
          result.non_ground->push_back((*input)[idx]);
        }
      }
    } else {
      for (int idx : patch.indices) {
        result.non_ground->push_back((*input)[idx]);
      }
    }
  }

  result.ground->width = result.ground->size();
  result.ground->height = 1;
  result.ground->is_dense = true;
  result.non_ground->width = result.non_ground->size();
  result.non_ground->height = 1;
  result.non_ground->is_dense = true;

  return result;
}

GroundSegmentationResult
GroundSegmentation::segmentPatchworkPP(const pcl::PointCloud<pcl::PointXYZI>::Ptr& input) const {
  GroundSegmentationResult result;
  result.ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
  result.non_ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
  result.ground_plane = std::make_shared<pcl::ModelCoefficients>();

  // 确保 Patchwork++ 实例已初始化
  if (!patchworkpp_) {
    initPatchworkPP();
  }

  // 将 PCL 点云转换为 Eigen::MatrixXf（N×4: x, y, z, intensity）
  // Patchwork++ 的 RNR 需要 intensity 信息（第4列）
  const size_t num_points = input->size();
  Eigen::MatrixXf cloud_eigen(num_points, 4);

  for (size_t i = 0; i < num_points; ++i) {
    const auto& pt = (*input)[i];
    cloud_eigen(i, 0) = pt.x;
    cloud_eigen(i, 1) = pt.y;
    cloud_eigen(i, 2) = pt.z;
    cloud_eigen(i, 3) = pt.intensity;
  }

  // 调用 Patchwork++ 进行地面分割
  patchworkpp_->estimateGround(cloud_eigen);

  // 通过索引获取结果（保留原始点的所有属性）
  Eigen::VectorXi ground_indices = patchworkpp_->getGroundIndices();
  Eigen::VectorXi nonground_indices = patchworkpp_->getNongroundIndices();

  // 使用索引从原始点云中提取点（保留 intensity 等属性）
  result.ground->reserve(ground_indices.size());
  for (int i = 0; i < ground_indices.size(); ++i) {
    int idx = ground_indices(i);
    if (idx >= 0 && idx < static_cast<int>(num_points)) {
      result.ground->push_back((*input)[idx]);
    }
  }

  result.non_ground->reserve(nonground_indices.size());
  for (int i = 0; i < nonground_indices.size(); ++i) {
    int idx = nonground_indices(i);
    if (idx >= 0 && idx < static_cast<int>(num_points)) {
      result.non_ground->push_back((*input)[idx]);
    }
  }

  // 设置点云元数据
  result.ground->width = result.ground->size();
  result.ground->height = 1;
  result.ground->is_dense = true;
  result.non_ground->width = result.non_ground->size();
  result.non_ground->height = 1;
  result.non_ground->is_dense = true;

  return result;
}

}  // namespace traversable_terrain
