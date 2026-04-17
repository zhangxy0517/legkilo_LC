#include "traversable_terrain_extractor/frame_accumulator.hpp"

#include <pcl/common/transforms.h>
#include <iostream>

namespace traversable_terrain {

FrameAccumulator::FrameAccumulator(const FrameAccumulatorParams& params)
  : params_(params) {}

void FrameAccumulator::setParams(const FrameAccumulatorParams& params) {
  std::lock_guard<std::mutex> lock(mutex_);
  params_ = params;
  // 如果缓冲区超过新的帧数限制，裁剪旧帧
  while (static_cast<int>(buffer_.size()) > params_.accumulate_frames) {
    buffer_.pop_front();
  }
}

void FrameAccumulator::addFrame(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                                 const Eigen::Isometry3f& pose,
                                 double timestamp) {
  if (!cloud || cloud->empty()) return;

  std::lock_guard<std::mutex> lock(mutex_);

  BufferedFrame frame;
  frame.cloud = cloud;  // 共享指针，不做深拷贝
  frame.pose = pose;
  frame.timestamp = timestamp;

  buffer_.push_back(frame);

  // 保持缓冲区大小不超过限制
  while (static_cast<int>(buffer_.size()) > params_.accumulate_frames) {
    buffer_.pop_front();
  }
}

pcl::PointCloud<pcl::PointXYZI>::Ptr FrameAccumulator::getAccumulatedCloud() const {
  std::lock_guard<std::mutex> lock(mutex_);

  auto accumulated = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();

  if (buffer_.empty()) return accumulated;

  // 单帧模式：直接返回最新帧（不做变换和降采样）
  if (params_.accumulate_frames <= 1 && buffer_.size() == 1) {
    *accumulated = *buffer_.back().cloud;
    return accumulated;
  }

  // 多帧累积：将所有帧变换到世界坐标系下合并
  // 注意：假设输入点云已经在世界坐标系下（SLAM 输出的 registered cloud）
  // 如果点云在传感器坐标系下，则需要用 pose 变换
  size_t total_points = 0;
  for (const auto& frame : buffer_) {
    if (frame.cloud) total_points += frame.cloud->size();
  }
  accumulated->reserve(total_points);

  for (const auto& frame : buffer_) {
    if (!frame.cloud || frame.cloud->empty()) continue;
    // 直接合并（假设点云已在世界坐标系下，即 SLAM registered cloud）
    *accumulated += *frame.cloud;
  }

  // 体素降采样
  if (params_.accumulate_voxel_size > 0.0f && !accumulated->empty()) {
    pcl::VoxelGrid<pcl::PointXYZI> voxel;
    voxel.setInputCloud(accumulated);
    voxel.setLeafSize(params_.accumulate_voxel_size,
                      params_.accumulate_voxel_size,
                      params_.accumulate_voxel_size);
    auto filtered = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
    voxel.filter(*filtered);
    return filtered;
  }

  return accumulated;
}

pcl::PointCloud<pcl::PointXYZI>::Ptr FrameAccumulator::getAccumulatedCloud(
    const Eigen::Isometry3f& target_pose) const {
  std::lock_guard<std::mutex> lock(mutex_);

  auto accumulated = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();

  if (buffer_.empty()) return accumulated;

  // 计算从世界坐标系到目标坐标系的变换
  Eigen::Isometry3f T_target_world = target_pose.inverse();

  size_t total_points = 0;
  for (const auto& frame : buffer_) {
    if (frame.cloud) total_points += frame.cloud->size();
  }
  accumulated->reserve(total_points);

  for (const auto& frame : buffer_) {
    if (!frame.cloud || frame.cloud->empty()) continue;

    // 将每帧点云从其位姿坐标系变换到目标坐标系
    // 如果点云在世界坐标系下：T_target_world * point
    // 如果点云在传感器坐标系下：T_target_world * T_world_sensor * point = T_target_sensor * point
    pcl::PointCloud<pcl::PointXYZI> transformed;
    pcl::transformPointCloud(*frame.cloud, transformed, T_target_world.matrix());
    *accumulated += transformed;
  }

  // 体素降采样
  if (params_.accumulate_voxel_size > 0.0f && !accumulated->empty()) {
    pcl::VoxelGrid<pcl::PointXYZI> voxel;
    voxel.setInputCloud(accumulated);
    voxel.setLeafSize(params_.accumulate_voxel_size,
                      params_.accumulate_voxel_size,
                      params_.accumulate_voxel_size);
    auto filtered = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
    voxel.filter(*filtered);
    return filtered;
  }

  return accumulated;
}

size_t FrameAccumulator::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return buffer_.size();
}

void FrameAccumulator::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  buffer_.clear();
}

Eigen::Isometry3f FrameAccumulator::getLatestPose() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (buffer_.empty()) return Eigen::Isometry3f::Identity();
  return buffer_.back().pose;
}

std::deque<BufferedFrame> FrameAccumulator::getBufferedFrames() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return buffer_;
}

}  // namespace traversable_terrain
