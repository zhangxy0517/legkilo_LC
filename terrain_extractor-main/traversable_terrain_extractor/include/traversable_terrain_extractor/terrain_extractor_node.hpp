#pragma once

#include <memory>
#include <shared_mutex>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <std_msgs/msg/bool.hpp>

#include "traversable_terrain_extractor/types.hpp"
#include "traversable_terrain_extractor/preprocessing.hpp"
#include "traversable_terrain_extractor/ground_segmentation.hpp"
#include "traversable_terrain_extractor/normal_estimator.hpp"
#include "traversable_terrain_extractor/feature_computer.hpp"
#include "traversable_terrain_extractor/terrain_classifier.hpp"
#include "traversable_terrain_extractor/elevation_grid.hpp"
#include "traversable_terrain_extractor/map_accumulator.hpp"
#include "traversable_terrain_extractor/occupancy_grid_projector.hpp"
#include "traversable_terrain_extractor/srv/save_traversable_map.hpp"

// 新增 pipeline 组件
#include "traversable_terrain_extractor/frame_accumulator.hpp"
#include "traversable_terrain_extractor/elevation_map.hpp"
#include "traversable_terrain_extractor/traversability_analyzer.hpp"

namespace traversable_terrain {

class TerrainExtractorNode : public rclcpp::Node {
public:
  explicit TerrainExtractorNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
  // ===== 回调 =====
  void cloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void odomCallback(const nav_msgs::msg::Odometry::SharedPtr msg);

  /// 回环修正通知回调：收到后重建高程图
  void loopClosureCallback(const std_msgs::msg::Bool::SharedPtr msg);

  // 新版实时处理流水线（使用 FrameAccumulator + ElevationMap + TraversabilityAnalyzer）
  void processNewPipeline(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                          const Eigen::Vector3f& robot_pos,
                          double timestamp);

  // 旧版处理流水线（保留兼容）
  void processLegacyPipeline(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
                             const Eigen::Vector3f& robot_pos);

  // Service
  void saveMapCallback(
    const std::shared_ptr<traversable_terrain_extractor::srv::SaveTraversableMap::Request> request,
    std::shared_ptr<traversable_terrain_extractor::srv::SaveTraversableMap::Response> response);

  // Helper: build classified PointXYZITerrain cloud from grid
  pcl::PointCloud<PointXYZITerrain>::Ptr buildClassifiedCloud(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& input,
    const pcl::PointCloud<pcl::Normal>::Ptr& normals,
    const ElevationGrid& grid) const;

  // Helper: build visualization markers
  visualization_msgs::msg::MarkerArray buildTerrainMarkers(
    const ElevationGrid& grid) const;

  // Helper: save PCD file
  bool savePCD(const std::string& path, bool traversable_only) const;

  // Helper: save occupancy grid as PGM+YAML
  bool saveOccupancyGrid(const std::string& pgm_path, const std::string& yaml_path,
                         const nav_msgs::msg::OccupancyGrid& grid) const;

  // Helper: save CSV
  bool saveCSV(const std::string& path, bool traversable_only) const;

  // Declare and load parameters
  void declareParameters();
  void loadParameters();

  // ===== 旧版 Pipeline 组件（保留兼容）=====
  std::unique_ptr<Preprocessing> preprocessing_;
  std::unique_ptr<GroundSegmentation> ground_segmentation_;
  std::unique_ptr<NormalEstimator> normal_estimator_;
  std::unique_ptr<FeatureComputer> feature_computer_;
  std::unique_ptr<TerrainClassifier> terrain_classifier_;
  std::unique_ptr<MapAccumulator> map_accumulator_;
  std::unique_ptr<OccupancyGridProjector> occupancy_projector_;

  // 旧版 Elevation grid (per-frame, rebuilt each callback)
  ElevationGrid elevation_grid_;

  // ===== 新版 Pipeline 组件 =====
  std::unique_ptr<FrameAccumulator> frame_accumulator_;
  std::unique_ptr<ElevationMap> elevation_map_;
  std::unique_ptr<TraversabilityAnalyzer> traversability_analyzer_;

  // Thread safety
  mutable std::shared_mutex map_mutex_;

  // Robot state
  Eigen::Vector3f robot_position_ = Eigen::Vector3f::Zero();
  Eigen::Quaternionf robot_orientation_ = Eigen::Quaternionf::Identity();
  bool odom_received_ = false;
  std::mutex odom_mutex_;

  // ROS interfaces
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr loop_closure_sub_;

  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr traversable_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr classified_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr ground_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr normal_debug_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;

  // 新版可视化话题
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr elevation_map_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr traversability_map_pub_;

  rclcpp::Service<traversable_terrain_extractor::srv::SaveTraversableMap>::SharedPtr save_service_;

  // Config
  std::string map_frame_id_ = "map";
  std::string default_save_dir_ = "/tmp/traversable_maps";
  bool use_new_pipeline_ = true;   // 是否使用新版 pipeline
  bool debug_mode_ = true;         // 调试模式
  std::string loop_closure_topic_ = "/legkilo/loop_closure_notify";  // 回环修正通知话题
  float loop_correction_threshold_ = 0.5f;  // 回环修正幅度阈值（m）
};

}  // namespace traversable_terrain
