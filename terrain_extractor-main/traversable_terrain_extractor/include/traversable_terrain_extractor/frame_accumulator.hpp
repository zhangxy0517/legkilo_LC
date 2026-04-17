#pragma once

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <Eigen/Dense>
#include <deque>
#include <mutex>

namespace traversable_terrain {

/// 多帧点云累积器参数
struct FrameAccumulatorParams {
  int accumulate_frames = 5;        // 累积帧数（1 = 单帧模式）
  float accumulate_voxel_size = 0.05f;  // 累积后体素降采样尺寸（m）
};

/// 缓冲帧：存储点云和对应位姿
struct BufferedFrame {
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud;
  Eigen::Isometry3f pose;  // 该帧在世界坐标系下的位姿
  double timestamp;
};

/**
 * @brief 多帧点云累积器
 *
 * 维护一个固定大小的环形缓冲区，存储最近 N 帧的点云和对应位姿。
 * 利用 SLAM 提供的位姿将各帧点云变换到最新帧坐标系下，
 * 合并并体素降采样后返回稠密点云。
 *
 * 适配 Livox MID360 非重复扫描特性：通过多帧累积解决单帧稀疏问题。
 * 当 accumulate_frames=1 时退化为单帧模式，兼容传统多线 LiDAR。
 */
class FrameAccumulator {
public:
  explicit FrameAccumulator(const FrameAccumulatorParams& params = FrameAccumulatorParams{});

  /// 设置参数（可运行时更新）
  void setParams(const FrameAccumulatorParams& params);

  /// 获取当前参数
  const FrameAccumulatorParams& getParams() const { return params_; }

  /**
   * @brief 添加新帧到缓冲区
   * @param cloud 当前帧点云（传感器坐标系或世界坐标系）
   * @param pose 当前帧在世界坐标系下的位姿（T_world_sensor）
   * @param timestamp 时间戳
   */
  void addFrame(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                const Eigen::Isometry3f& pose,
                double timestamp = 0.0);

  /**
   * @brief 获取累积后的稠密点云
   *
   * 将缓冲区中所有帧的点云变换到最新帧的世界坐标系下，
   * 合并后进行体素降采样。
   *
   * @return 累积并降采样后的点云（世界坐标系）
   */
  pcl::PointCloud<pcl::PointXYZI>::Ptr getAccumulatedCloud() const;

  /**
   * @brief 获取累积后的稠密点云（变换到指定坐标系）
   * @param target_pose 目标坐标系位姿（T_world_target）
   * @return 累积并降采样后的点云（target 坐标系）
   */
  pcl::PointCloud<pcl::PointXYZI>::Ptr getAccumulatedCloud(
      const Eigen::Isometry3f& target_pose) const;

  /// 获取缓冲区中的帧数
  size_t size() const;

  /// 清空缓冲区
  void clear();

  /// 获取最新帧的位姿
  Eigen::Isometry3f getLatestPose() const;

  /// 获取缓冲区中所有帧（用于回环修正后的重建）
  std::deque<BufferedFrame> getBufferedFrames() const;

private:
  FrameAccumulatorParams params_;
  std::deque<BufferedFrame> buffer_;
  mutable std::mutex mutex_;
};

}  // namespace traversable_terrain
