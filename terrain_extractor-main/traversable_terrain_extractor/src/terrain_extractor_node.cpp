#include "traversable_terrain_extractor/terrain_extractor_node.hpp"

#include <pcl_conversions/pcl_conversions.h>
#include <pcl/io/pcd_io.h>
#include <std_msgs/msg/bool.hpp>

#include <filesystem>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <sstream>

namespace traversable_terrain {

TerrainExtractorNode::TerrainExtractorNode(const rclcpp::NodeOptions& options)
  : Node("terrain_extractor", options) {

  declareParameters();
  loadParameters();

  // Initialize pipeline components (旧版 + 新版共用)
  preprocessing_ = std::make_unique<Preprocessing>();
  preprocessing_->setLogger(this->get_logger());
  ground_segmentation_ = std::make_unique<GroundSegmentation>();
  normal_estimator_ = std::make_unique<NormalEstimator>();
  feature_computer_ = std::make_unique<FeatureComputer>();
  feature_computer_->setLogger(this->get_logger());
  terrain_classifier_ = std::make_unique<TerrainClassifier>();
  terrain_classifier_->setLogger(this->get_logger());
  map_accumulator_ = std::make_unique<MapAccumulator>();
  occupancy_projector_ = std::make_unique<OccupancyGridProjector>();

  // 新版 pipeline 组件
  frame_accumulator_ = std::make_unique<FrameAccumulator>();
  elevation_map_ = std::make_unique<ElevationMap>();
  traversability_analyzer_ = std::make_unique<TraversabilityAnalyzer>();

  // Apply parameters to all components
  loadParameters();

  // Subscribers
  cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
    this->get_parameter("input_cloud_topic").as_string(),
    rclcpp::QoS(rclcpp::KeepLast(10)).reliable(),
    std::bind(&TerrainExtractorNode::cloudCallback, this, std::placeholders::_1));

  odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
    this->get_parameter("input_odom_topic").as_string(),
    rclcpp::SensorDataQoS(),
    std::bind(&TerrainExtractorNode::odomCallback, this, std::placeholders::_1));

  // Publishers
  traversable_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "~/traversable_cloud", 10);
  classified_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "~/classified_cloud", 10);
  ground_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "~/ground_cloud", 10);
  normal_debug_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "~/normal_debug_cloud", 10);
  grid_pub_ = this->create_publisher<nav_msgs::msg::OccupancyGrid>(
    "~/occupancy_grid", 10);
  marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
    "~/terrain_markers", 10);

  // 新版可视化话题
  elevation_map_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "~/elevation_map", 10);
  traversability_map_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "~/traversability_map", 10);

  // 回环修正通知订阅
  loop_closure_sub_ = this->create_subscription<std_msgs::msg::Bool>(
    loop_closure_topic_,
    rclcpp::QoS(rclcpp::KeepLast(5)).reliable(),
    std::bind(&TerrainExtractorNode::loopClosureCallback, this, std::placeholders::_1));

  // Service
  save_service_ = this->create_service<traversable_terrain_extractor::srv::SaveTraversableMap>(
    "~/save_map",
    std::bind(&TerrainExtractorNode::saveMapCallback, this,
              std::placeholders::_1, std::placeholders::_2));

  RCLCPP_INFO(this->get_logger(), "Terrain Extractor Node initialized (pipeline: %s)",
              use_new_pipeline_ ? "new" : "legacy");

  // 注册 ROS2 动态参数回调，支持运行时修改可通行性阈值和调试开关
  auto param_callback = [this](const std::vector<rclcpp::Parameter>& params)
      -> rcl_interfaces::msg::SetParametersResult {
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;

    for (const auto& param : params) {
      const auto& name = param.get_name();

      // 调试开关
      if (name == "debug_mode") {
        debug_mode_ = param.as_bool();
        RCLCPP_INFO(this->get_logger(), "[DynParam] debug_mode = %s",
                    debug_mode_ ? "true" : "false");
      }
      // 可通行性阈值
      else if (name == "traversability.max_slope_deg" && traversability_analyzer_) {
        auto tp = traversability_analyzer_->getParams();
        tp.max_slope_deg = static_cast<float>(param.as_double());
        traversability_analyzer_->setParams(tp);
        RCLCPP_INFO(this->get_logger(), "[DynParam] max_slope_deg = %.1f", tp.max_slope_deg);
      }
      else if (name == "traversability.max_roughness" && traversability_analyzer_) {
        auto tp = traversability_analyzer_->getParams();
        tp.max_roughness = static_cast<float>(param.as_double());
        traversability_analyzer_->setParams(tp);
        RCLCPP_INFO(this->get_logger(), "[DynParam] max_roughness = %.3f", tp.max_roughness);
      }
      else if (name == "traversability.max_step_height" && traversability_analyzer_) {
        auto tp = traversability_analyzer_->getParams();
        tp.max_step_height = static_cast<float>(param.as_double());
        traversability_analyzer_->setParams(tp);
        RCLCPP_INFO(this->get_logger(), "[DynParam] max_step_height = %.3f", tp.max_step_height);
      }
    }
    return result;
  };
  this->add_on_set_parameters_callback(param_callback);
}

void TerrainExtractorNode::cloudCallback(
  const sensor_msgs::msg::PointCloud2::SharedPtr msg) {

  auto start_time = std::chrono::steady_clock::now();

  // Convert ROS message to PCL cloud
  auto input_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
  pcl::fromROSMsg(*msg, *input_cloud);

  if (input_cloud->empty()) {
    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                         "Received empty cloud");
    return;
  }

  // Guard: wait for first odometry before processing
  // (sensor position needed for correct normal viewpoint and Z passthrough)
  {
    std::lock_guard<std::mutex> odom_lock(odom_mutex_);
    if (!odom_received_) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
                           "Waiting for first odometry message...");
      return;
    }
  }

  // === 1. Preprocessing ===
  // Pass current sensor Z so PassThrough uses relative offsets
  float sensor_z = 0.0f;
  {
    std::lock_guard<std::mutex> odom_lock(odom_mutex_);
    sensor_z = robot_position_.z();
  }
  auto filtered = preprocessing_->process(input_cloud, sensor_z);
  if (filtered->empty()) {
    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                         "Cloud empty after preprocessing");
    return;
  }

  // 获取机器人位姿
  Eigen::Vector3f robot_pos;
  {
    std::lock_guard<std::mutex> odom_lock(odom_mutex_);
    robot_pos = robot_position_;
  }

  // 根据配置选择 pipeline
  if (use_new_pipeline_) {
    double timestamp = rclcpp::Time(msg->header.stamp).seconds();
    processNewPipeline(filtered, robot_pos, timestamp);

    auto end_time = std::chrono::steady_clock::now();
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time - start_time).count();
    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
                         "[NewPipeline] took %ld ms | Points: %zu",
                         elapsed_ms, filtered->size());
    return;
  }

  // ===== 旧版 Pipeline（以下为原有代码）=====

  // === 2. Ground Segmentation ===
  auto seg_result = ground_segmentation_->segment(filtered);

  RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
    "[GroundSeg] ground=%zu  non_ground=%zu  (method: %s)",
    seg_result.ground ? seg_result.ground->size() : 0,
    seg_result.non_ground ? seg_result.non_ground->size() : 0,
    "patchwork");

  // Publish ground cloud (always publish, don't check subscription count)
  if (seg_result.ground && !seg_result.ground->empty()) {
    sensor_msgs::msg::PointCloud2 ground_msg;
    pcl::toROSMsg(*seg_result.ground, ground_msg);
    ground_msg.header.stamp = this->now();
    ground_msg.header.frame_id = map_frame_id_;
    ground_pub_->publish(ground_msg);
  }

  // === 3. Normal Estimation on ALL filtered points ===
  Eigen::Vector3f sensor_pos;
  {
    std::lock_guard<std::mutex> odom_lock(odom_mutex_);
    sensor_pos = robot_position_;
  }
  auto normals = normal_estimator_->estimate(filtered, sensor_pos);

  // === 3.1 Publish normal_z debug cloud (XYZRGB, colored by normal_z) ===
  // Color mapping:
  //   nz < 0    → Red    (flipped normals, bad)
  //   0 ~ 0.3   → Orange (wall / near-vertical)
  //   0.3 ~ 0.5 → Yellow (steep slope / stair candidate)
  //   0.5 ~ 0.8 → Cyan   (moderate slope / ramp)
  //   0.8 ~ 1.0 → Green  (flat ground)
  // RViz: add PointCloud2, topic ~/normal_debug_cloud, Color Transformer = RGB
  if (normal_debug_pub_->get_subscription_count() > 0 && normals && normals->size() == filtered->size()) {
    auto debug_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
    debug_cloud->reserve(filtered->size());

    for (size_t i = 0; i < filtered->size(); ++i) {
      const auto& pt = (*filtered)[i];
      const auto& n = (*normals)[i];
      float nz = std::isfinite(n.normal_z) ? n.normal_z : 0.0f;

      pcl::PointXYZRGB cp;
      cp.x = pt.x; cp.y = pt.y; cp.z = pt.z;

      if (nz < 0.0f) {
        cp.r = 255; cp.g = 0;   cp.b = 0;     // Red: flipped
      } else if (nz < 0.3f) {
        cp.r = 255; cp.g = 140; cp.b = 0;     // Orange: wall
      } else if (nz < 0.5f) {
        cp.r = 255; cp.g = 255; cp.b = 0;     // Yellow: steep
      } else if (nz < 0.8f) {
        cp.r = 0;   cp.g = 220; cp.b = 220;   // Cyan: ramp/stair
      } else {
        cp.r = 0;   cp.g = 255; cp.b = 0;     // Green: ground
      }

      debug_cloud->push_back(cp);
    }

    debug_cloud->width = debug_cloud->size();
    debug_cloud->height = 1;
    debug_cloud->is_dense = true;

    sensor_msgs::msg::PointCloud2 debug_msg;
    pcl::toROSMsg(*debug_cloud, debug_msg);
    debug_msg.header.stamp = this->now();
    debug_msg.header.frame_id = map_frame_id_;
    normal_debug_pub_->publish(debug_msg);
  }

  // === 3.5 Split by normal direction: upward-facing vs wall/flipped ===
  // Only points with normal_z >= threshold enter feature computation.
  // normal_z < 0 means flipped normal → reject (NOT abs!)
  // normal_z in [0, 0.3) → wall → reject
  // normal_z >= 0.3 → ground/stair/ramp candidate
  auto traversable_candidates = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
  auto traversable_normals = std::make_shared<pcl::PointCloud<pcl::Normal>>();
  auto wall_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();

  constexpr float wall_normal_z_thresh = 0.3f;

  for (size_t i = 0; i < filtered->size(); ++i) {
    const auto& pt = (*filtered)[i];
    if (i >= normals->size()) break;
    const auto& n = (*normals)[i];

    // Use raw normal_z (NOT abs!). Negative means flipped → wall/bad
    float nz = std::isfinite(n.normal_z) ? n.normal_z : 0.0f;

    if (nz >= wall_normal_z_thresh) {
      // Normal points upward → ground, stair, or ramp candidate
      traversable_candidates->push_back(pt);
      traversable_normals->push_back(n);
    } else {
      // nz < 0.3: wall, ceiling, or flipped normal → exclude
      wall_cloud->push_back(pt);
    }
  }

  traversable_candidates->width = traversable_candidates->size();
  traversable_candidates->height = 1;
  traversable_candidates->is_dense = true;

  RCLCPP_DEBUG(this->get_logger(),
    "Normal split: traversable_candidates=%zu  walls=%zu  (thresh nz>=%.2f)",
    traversable_candidates->size(), wall_cloud->size(), wall_normal_z_thresh);

  // === 4. Feature Computation — on traversable candidates only ===
  ElevationGrid frame_grid(0.5f);
  if (!traversable_candidates->empty()) {
    feature_computer_->compute(frame_grid, traversable_candidates, traversable_normals);
  }

  // === 5. Terrain Classification ===
  terrain_classifier_->classify(frame_grid);

  // === 6. Build classified cloud ===
  auto classified_cloud = std::make_shared<pcl::PointCloud<PointXYZITerrain>>();
  classified_cloud->reserve(filtered->size());

  // 6a. Traversable candidates → classified by elevation grid
  for (size_t i = 0; i < traversable_candidates->size(); ++i) {
    const auto& pt = (*traversable_candidates)[i];
    auto cell_idx = frame_grid.worldToCell(pt.x, pt.y);
    const auto& cell = frame_grid.getCell(cell_idx);

    PointXYZITerrain out_pt;
    out_pt.x = pt.x;
    out_pt.y = pt.y;
    out_pt.z = pt.z;
    out_pt.intensity = pt.intensity;
    out_pt.slope = cell.mean_slope;
    out_pt.roughness = cell.roughness;
    out_pt.curvature = cell.curvature;
    out_pt.height_variance = cell.height_var;
    out_pt.terrain_class = static_cast<uint8_t>(cell.classification);
    out_pt.traversable = cell.traversable ? 1 : 0;
    classified_cloud->push_back(out_pt);
  }

  // 6b. Wall points → NON_TRAVERSABLE (vertical surfaces, never traversable)
  for (const auto& pt : *wall_cloud) {
    PointXYZITerrain out_pt;
    out_pt.x = pt.x;
    out_pt.y = pt.y;
    out_pt.z = pt.z;
    out_pt.intensity = pt.intensity;
    out_pt.slope = 90.0f;
    out_pt.roughness = 0.0f;
    out_pt.curvature = 0.0f;
    out_pt.height_variance = 0.0f;
    out_pt.terrain_class = static_cast<uint8_t>(TerrainClass::NON_TRAVERSABLE);
    out_pt.traversable = 0;
    classified_cloud->push_back(out_pt);
  }

  classified_cloud->width = classified_cloud->size();
  classified_cloud->height = 1;
  classified_cloud->is_dense = true;

  // === 7. Map Accumulation (thread-safe) ===
  {
    std::unique_lock<std::shared_mutex> lock(map_mutex_);
    map_accumulator_->accumulate(classified_cloud);

    // Get robot position and prune
    Eigen::Vector3f pos;
    {
      std::lock_guard<std::mutex> odom_lock(odom_mutex_);
      pos = robot_position_;
    }
    map_accumulator_->prune(pos);

    // Update stored elevation grid for occupancy projection
    elevation_grid_ = frame_grid;
  }

  // === 8. Publish results (as XYZRGB for correct RViz coloring) ===
  auto now = this->now();

  // Helper: terrain class → RGB color
  auto terrainToRGB = [](uint8_t tc) -> std::array<uint8_t, 3> {
    switch (static_cast<TerrainClass>(tc)) {
      case TerrainClass::GROUND:          return {0, 200, 0};      // Green
      case TerrainClass::STAIRS:          return {0, 120, 255};    // Blue
      case TerrainClass::RAMP:            return {255, 200, 0};    // Yellow
      case TerrainClass::NON_TRAVERSABLE: return {255, 0, 0};      // Red
      case TerrainClass::UNKNOWN:
      default:                            return {128, 128, 128};  // Gray
    }
  };

  // Helper: convert PointXYZITerrain cloud to XYZRGB colored by terrain class
  auto toColoredCloud = [&terrainToRGB](
      const pcl::PointCloud<PointXYZITerrain>::Ptr& src)
      -> pcl::PointCloud<pcl::PointXYZRGB>::Ptr {
    auto rgb = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
    rgb->reserve(src->size());
    for (const auto& pt : *src) {
      pcl::PointXYZRGB cp;
      cp.x = pt.x; cp.y = pt.y; cp.z = pt.z;
      auto c = terrainToRGB(pt.terrain_class);
      cp.r = c[0]; cp.g = c[1]; cp.b = c[2];
      rgb->push_back(cp);
    }
    rgb->width = rgb->size();
    rgb->height = 1;
    rgb->is_dense = true;
    return rgb;
  };

  // Classified cloud (all points, colored by terrain class)
  if (classified_pub_->get_subscription_count() > 0) {
    auto colored = toColoredCloud(classified_cloud);
    sensor_msgs::msg::PointCloud2 classified_msg;
    pcl::toROSMsg(*colored, classified_msg);
    classified_msg.header.stamp = now;
    classified_msg.header.frame_id = map_frame_id_;
    classified_pub_->publish(classified_msg);
  }

  // Traversable cloud (accumulated, only traversable points)
  if (traversable_pub_->get_subscription_count() > 0) {
    pcl::PointCloud<PointXYZITerrain>::Ptr trav_cloud;
    {
      std::shared_lock<std::shared_mutex> lock(map_mutex_);
      trav_cloud = map_accumulator_->getTraversableCloud();
    }
    auto colored = toColoredCloud(trav_cloud);
    sensor_msgs::msg::PointCloud2 trav_msg;
    pcl::toROSMsg(*colored, trav_msg);
    trav_msg.header.stamp = now;
    trav_msg.header.frame_id = map_frame_id_;
    traversable_pub_->publish(trav_msg);
  }

  // Occupancy grid
  if (grid_pub_->get_subscription_count() > 0) {
    Eigen::Vector3f pos;
    {
      std::lock_guard<std::mutex> odom_lock(odom_mutex_);
      pos = robot_position_;
    }
    auto occ_grid = occupancy_projector_->project(frame_grid, pos);
    occ_grid.header.stamp = now;
    grid_pub_->publish(occ_grid);
  }

  // Terrain markers
  if (marker_pub_->get_subscription_count() > 0) {
    auto markers = buildTerrainMarkers(frame_grid);
    marker_pub_->publish(markers);
  }

  auto end_time = std::chrono::steady_clock::now();
  auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
    end_time - start_time).count();

  RCLCPP_DEBUG(this->get_logger(),
               "Pipeline took %ld ms | Points: %zu → %zu | Cells: %zu | Map: %zu",
               elapsed_ms, input_cloud->size(), filtered->size(),
               frame_grid.size(), map_accumulator_->size());
}

void TerrainExtractorNode::odomCallback(
  const nav_msgs::msg::Odometry::SharedPtr msg) {
  std::lock_guard<std::mutex> lock(odom_mutex_);
  robot_position_.x() = static_cast<float>(msg->pose.pose.position.x);
  robot_position_.y() = static_cast<float>(msg->pose.pose.position.y);
  robot_position_.z() = static_cast<float>(msg->pose.pose.position.z);
  robot_orientation_.w() = static_cast<float>(msg->pose.pose.orientation.w);
  robot_orientation_.x() = static_cast<float>(msg->pose.pose.orientation.x);
  robot_orientation_.y() = static_cast<float>(msg->pose.pose.orientation.y);
  robot_orientation_.z() = static_cast<float>(msg->pose.pose.orientation.z);
  odom_received_ = true;
}

pcl::PointCloud<PointXYZITerrain>::Ptr
TerrainExtractorNode::buildClassifiedCloud(
  const pcl::PointCloud<pcl::PointXYZI>::Ptr& input,
  const pcl::PointCloud<pcl::Normal>::Ptr& normals,
  const ElevationGrid& grid) const {

  auto cloud = std::make_shared<pcl::PointCloud<PointXYZITerrain>>();
  cloud->reserve(input->size());

  for (size_t i = 0; i < input->size(); ++i) {
    const auto& pt = (*input)[i];
    auto cell_idx = grid.worldToCell(pt.x, pt.y);
    const auto& cell = grid.getCell(cell_idx);

    PointXYZITerrain out_pt;
    out_pt.x = pt.x;
    out_pt.y = pt.y;
    out_pt.z = pt.z;
    out_pt.intensity = pt.intensity;
    out_pt.slope = cell.mean_slope;
    out_pt.roughness = cell.roughness;
    out_pt.curvature = cell.curvature;
    out_pt.height_variance = cell.height_var;
    out_pt.terrain_class = static_cast<uint8_t>(cell.classification);
    out_pt.traversable = cell.traversable ? 1 : 0;
    cloud->push_back(out_pt);
  }

  cloud->width = cloud->size();
  cloud->height = 1;
  cloud->is_dense = true;
  return cloud;
}

visualization_msgs::msg::MarkerArray
TerrainExtractorNode::buildTerrainMarkers(const ElevationGrid& grid) const {
  visualization_msgs::msg::MarkerArray markers;

  // Clear previous markers
  visualization_msgs::msg::Marker clear_marker;
  clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
  clear_marker.header.frame_id = map_frame_id_;
  markers.markers.push_back(clear_marker);

  // Color map for terrain classes
  auto getColor = [](TerrainClass tc) -> std::array<float, 4> {
    switch (tc) {
      case TerrainClass::GROUND:          return {0.0f, 0.8f, 0.0f, 0.6f};  // Green
      case TerrainClass::STAIRS:          return {0.0f, 0.5f, 1.0f, 0.8f};  // Blue
      case TerrainClass::RAMP:            return {1.0f, 0.8f, 0.0f, 0.8f};  // Yellow
      case TerrainClass::NON_TRAVERSABLE: return {1.0f, 0.0f, 0.0f, 0.6f};  // Red
      case TerrainClass::UNKNOWN:
      default:                            return {0.5f, 0.5f, 0.5f, 0.3f};  // Gray
    }
  };

  int id = 0;
  for (const auto& [cell_idx, cell] : grid.cells()) {
    if (cell.point_count < 2) continue;

    auto world_pos = grid.cellToWorld(cell_idx);
    auto color = getColor(cell.classification);

    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = map_frame_id_;
    marker.ns = "terrain";
    marker.id = id++;
    marker.type = visualization_msgs::msg::Marker::CUBE;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.position.x = world_pos.x();
    marker.pose.position.y = world_pos.y();
    marker.pose.position.z = cell.mean_z;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = grid.resolution();
    marker.scale.y = grid.resolution();
    marker.scale.z = std::max(0.05f, cell.heightRange());
    marker.color.r = color[0];
    marker.color.g = color[1];
    marker.color.b = color[2];
    marker.color.a = color[3];
    marker.lifetime = rclcpp::Duration::from_seconds(1.0);
    markers.markers.push_back(marker);
  }

  return markers;
}

void TerrainExtractorNode::saveMapCallback(
  const std::shared_ptr<traversable_terrain_extractor::srv::SaveTraversableMap::Request> request,
  std::shared_ptr<traversable_terrain_extractor::srv::SaveTraversableMap::Response> response) {

  RCLCPP_INFO(this->get_logger(), "Save map request received");

  // Determine output directory
  std::string output_dir = request->output_directory.empty()
    ? default_save_dir_ : request->output_directory;

  // Create directory if needed
  try {
    std::filesystem::create_directories(output_dir);
  } catch (const std::exception& e) {
    response->success = false;
    response->message = std::string("Failed to create directory: ") + e.what();
    return;
  }

  // Generate timestamp for filenames
  auto now = std::chrono::system_clock::now();
  auto time = std::chrono::system_clock::to_time_t(now);
  std::stringstream ss;
  ss << std::put_time(std::localtime(&time), "%Y%m%d_%H%M%S");
  std::string timestamp = ss.str();

  response->success = true;
  uint32_t total = 0, traversable = 0;

  // Count points
  {
    std::shared_lock<std::shared_mutex> lock(map_mutex_);
    for (const auto& [key, voxel] : map_accumulator_->voxelMap()) {
      total++;
      if (voxel.traversable) traversable++;
    }
  }

  // Save PCD
  if (request->save_pcd) {
    std::string pcd_path = output_dir + "/terrain_" + timestamp + ".pcd";
    if (savePCD(pcd_path, request->traversable_only)) {
      response->pcd_path = pcd_path;
      RCLCPP_INFO(this->get_logger(), "PCD saved: %s", pcd_path.c_str());
    } else {
      response->success = false;
      response->message += "PCD save failed. ";
    }
  }

  // Save OccupancyGrid (PGM + YAML)
  if (request->save_occupancy_grid) {
    std::string pgm_path = output_dir + "/terrain_" + timestamp + ".pgm";
    std::string yaml_path = output_dir + "/terrain_" + timestamp + ".yaml";

    nav_msgs::msg::OccupancyGrid occ_grid;
    {
      std::shared_lock<std::shared_mutex> lock(map_mutex_);
      occ_grid = occupancy_projector_->project(elevation_grid_);
    }

    if (saveOccupancyGrid(pgm_path, yaml_path, occ_grid)) {
      response->grid_pgm_path = pgm_path;
      response->grid_yaml_path = yaml_path;
      RCLCPP_INFO(this->get_logger(), "Grid saved: %s, %s",
                  pgm_path.c_str(), yaml_path.c_str());
    } else {
      response->success = false;
      response->message += "Grid save failed. ";
    }
  }

  // Save CSV
  if (request->save_csv) {
    std::string csv_path = output_dir + "/terrain_" + timestamp + ".csv";
    if (saveCSV(csv_path, request->traversable_only)) {
      response->csv_path = csv_path;
      RCLCPP_INFO(this->get_logger(), "CSV saved: %s", csv_path.c_str());
    } else {
      response->success = false;
      response->message += "CSV save failed. ";
    }
  }

  response->total_points = total;
  response->traversable_points = traversable;

  if (response->success) {
    response->message = "Map saved successfully";
  }
}

bool TerrainExtractorNode::savePCD(const std::string& path, bool traversable_only) const {
  try {
    pcl::PointCloud<PointXYZITerrain>::Ptr cloud;
    {
      std::shared_lock<std::shared_mutex> lock(map_mutex_);
      cloud = traversable_only
        ? map_accumulator_->getTraversableCloud()
        : map_accumulator_->getAccumulatedCloud();
    }

    if (cloud->empty()) {
      RCLCPP_WARN(this->get_logger(), "No points to save");
      return false;
    }

    pcl::io::savePCDFileBinaryCompressed(path, *cloud);
    return true;
  } catch (const std::exception& e) {
    RCLCPP_ERROR(this->get_logger(), "PCD save error: %s", e.what());
    return false;
  }
}

bool TerrainExtractorNode::saveOccupancyGrid(
  const std::string& pgm_path, const std::string& yaml_path,
  const nav_msgs::msg::OccupancyGrid& grid) const {
  try {
    int width = grid.info.width;
    int height = grid.info.height;

    if (width == 0 || height == 0) {
      RCLCPP_WARN(this->get_logger(), "Empty grid, nothing to save");
      return false;
    }

    // Write PGM (P5 binary format)
    std::ofstream pgm(pgm_path, std::ios::binary);
    if (!pgm.is_open()) return false;

    pgm << "P5\n" << width << " " << height << "\n255\n";

    for (int y = height - 1; y >= 0; --y) {  // Flip Y for image
      for (int x = 0; x < width; ++x) {
        int8_t val = grid.data[y * width + x];
        uint8_t pixel;
        if (val < 0) {
          pixel = 205;  // Unknown (gray)
        } else {
          // 0 = white (free), 100 = black (occupied)
          pixel = static_cast<uint8_t>(255 - std::min(100, static_cast<int>(val)) * 255 / 100);
        }
        pgm.write(reinterpret_cast<char*>(&pixel), 1);
      }
    }
    pgm.close();

    // Write YAML (nav2_map_server compatible)
    std::ofstream yaml(yaml_path);
    if (!yaml.is_open()) return false;

    // Extract just the filename for the image path
    std::string pgm_filename = std::filesystem::path(pgm_path).filename().string();

    yaml << "image: " << pgm_filename << "\n";
    yaml << "mode: trinary\n";
    yaml << "resolution: " << grid.info.resolution << "\n";
    yaml << "origin: ["
         << grid.info.origin.position.x << ", "
         << grid.info.origin.position.y << ", "
         << "0.0]\n";
    yaml << "negate: 0\n";
    yaml << "occupied_thresh: 0.65\n";
    yaml << "free_thresh: 0.25\n";
    yaml.close();

    return true;
  } catch (const std::exception& e) {
    RCLCPP_ERROR(this->get_logger(), "Grid save error: %s", e.what());
    return false;
  }
}

bool TerrainExtractorNode::saveCSV(const std::string& path, bool traversable_only) const {
  try {
    std::ofstream csv(path);
    if (!csv.is_open()) return false;

    csv << "x,y,z,intensity,slope,roughness,curvature,height_variance,terrain_class,traversable\n";

    std::shared_lock<std::shared_mutex> lock(map_mutex_);
    for (const auto& [key, voxel] : map_accumulator_->voxelMap()) {
      if (traversable_only && !voxel.traversable) continue;

      csv << voxel.position.x() << ","
          << voxel.position.y() << ","
          << voxel.position.z() << ","
          << voxel.intensity << ","
          << voxel.slope << ","
          << voxel.roughness << ","
          << voxel.curvature << ","
          << voxel.height_variance << ","
          << static_cast<int>(voxel.terrain_class) << ","
          << static_cast<int>(voxel.traversable) << "\n";
    }

    csv.close();
    return true;
  } catch (const std::exception& e) {
    RCLCPP_ERROR(this->get_logger(), "CSV save error: %s", e.what());
    return false;
  }
}

void TerrainExtractorNode::declareParameters() {
  // General
  this->declare_parameter("map_frame_id", "map");
  this->declare_parameter("default_save_directory", "/tmp/traversable_maps");
  this->declare_parameter("input_cloud_topic", "/lio_sam/mapping/cloud_registered");
  this->declare_parameter("input_odom_topic", "/lio_sam/mapping/odometry");

  // Preprocessing
  this->declare_parameter("preprocessing.voxel_size", 0.1);
  this->declare_parameter("preprocessing.min_distance", 0.5);
  this->declare_parameter("preprocessing.max_distance", 50.0);
  this->declare_parameter("preprocessing.z_offset_below", 3.0);  // meters below sensor
  this->declare_parameter("preprocessing.z_offset_above", 1.0);  // meters above sensor
  this->declare_parameter("preprocessing.sor_mean_k", 10);
  this->declare_parameter("preprocessing.sor_std_thresh", 1.0);
  this->declare_parameter("preprocessing.enable_sor", true);
  this->declare_parameter("preprocessing.debug_mode", false);

  // Ground segmentation
  this->declare_parameter("ground_segmentation.method", "patchwork_pp");
  this->declare_parameter("ground_segmentation.ransac_distance_threshold", 0.15);
  this->declare_parameter("ground_segmentation.ransac_max_iterations", 200);
  this->declare_parameter("ground_segmentation.ransac_normal_z_min", 0.85);
  this->declare_parameter("ground_segmentation.pw_num_rings", 4);
  this->declare_parameter("ground_segmentation.pw_num_sectors", 16);
  this->declare_parameter("ground_segmentation.pw_max_range", 50.0);
  this->declare_parameter("ground_segmentation.pw_min_range", 0.5);
  this->declare_parameter("ground_segmentation.pw_uprightness_thresh", 0.7);
  this->declare_parameter("ground_segmentation.pw_elevation_thresh", 0.5);
  this->declare_parameter("ground_segmentation.pw_flatness_thresh", 0.02);
  this->declare_parameter("ground_segmentation.pw_min_points_per_patch", 5);
  // Patchwork++ 参数
  this->declare_parameter("ground_segmentation.pp_verbose", false);
  this->declare_parameter("ground_segmentation.pp_enable_RNR", true);
  this->declare_parameter("ground_segmentation.pp_enable_RVPF", true);
  this->declare_parameter("ground_segmentation.pp_enable_TGR", true);
  this->declare_parameter("ground_segmentation.pp_num_iter", 3);
  this->declare_parameter("ground_segmentation.pp_num_lpr", 20);
  this->declare_parameter("ground_segmentation.pp_num_min_pts", 10);
  this->declare_parameter("ground_segmentation.pp_num_zones", 4);
  this->declare_parameter("ground_segmentation.pp_num_rings_of_interest", 4);
  this->declare_parameter("ground_segmentation.pp_RNR_ver_angle_thr", -15.0);
  this->declare_parameter("ground_segmentation.pp_RNR_intensity_thr", 0.2);
  this->declare_parameter("ground_segmentation.pp_sensor_height", 0.3);
  this->declare_parameter("ground_segmentation.pp_th_seeds", 0.125);
  this->declare_parameter("ground_segmentation.pp_th_dist", 0.125);
  this->declare_parameter("ground_segmentation.pp_th_seeds_v", 0.25);
  this->declare_parameter("ground_segmentation.pp_th_dist_v", 0.1);
  this->declare_parameter("ground_segmentation.pp_max_range", 80.0);
  this->declare_parameter("ground_segmentation.pp_min_range", 0.5);
  this->declare_parameter("ground_segmentation.pp_uprightness_thr", 0.707);
  this->declare_parameter("ground_segmentation.pp_adaptive_seed_selection_margin", -1.2);
  this->declare_parameter("ground_segmentation.pp_num_sectors_each_zone", std::vector<int64_t>{16, 32, 54, 32});
  this->declare_parameter("ground_segmentation.pp_num_rings_each_zone", std::vector<int64_t>{2, 4, 4, 4});
  this->declare_parameter("ground_segmentation.pp_max_flatness_storage", 1000);
  this->declare_parameter("ground_segmentation.pp_max_elevation_storage", 1000);

  // Normal estimation
  this->declare_parameter("normal_estimation.search_radius", 0.3);
  this->declare_parameter("normal_estimation.omp_num_threads", 4);

  // Feature computation
  this->declare_parameter("feature_computation.grid_resolution", 0.3);
  this->declare_parameter("feature_computation.stair_min_step_height", 0.10);
  this->declare_parameter("feature_computation.stair_max_step_height", 0.25);
  this->declare_parameter("feature_computation.stair_min_steps", 2);
  this->declare_parameter("feature_computation.stair_search_length", 3.0);
  this->declare_parameter("feature_computation.ramp_min_length", 1.5);
  this->declare_parameter("feature_computation.ramp_min_slope_deg", 5.0);
  this->declare_parameter("feature_computation.ramp_max_slope_deg", 25.0);
  this->declare_parameter("feature_computation.ramp_slope_consistency", 5.0);
  this->declare_parameter("feature_computation.min_points_per_cell", 2);
  this->declare_parameter("feature_computation.debug_mode", false);

  // Terrain classification
  this->declare_parameter("terrain_classification.ground_max_slope_deg", 15.0);
  this->declare_parameter("terrain_classification.ground_max_roughness", 0.05);
  this->declare_parameter("terrain_classification.ground_max_height_var", 0.03);
  this->declare_parameter("terrain_classification.ground_max_curvature", 0.1);
  this->declare_parameter("terrain_classification.stair_min_slope_deg", 20.0);
  this->declare_parameter("terrain_classification.stair_max_slope_deg", 50.0);
  this->declare_parameter("terrain_classification.ramp_min_slope_deg", 5.0);
  this->declare_parameter("terrain_classification.ramp_max_slope_deg", 25.0);
  this->declare_parameter("terrain_classification.max_traversable_slope_deg", 30.0);
  this->declare_parameter("terrain_classification.stairs_traversable", true);
  this->declare_parameter("terrain_classification.ramps_traversable", true);
  this->declare_parameter("terrain_classification.min_observations", 2);
  this->declare_parameter("terrain_classification.debug_mode", false);

  // Map accumulator
  this->declare_parameter("map_accumulator.voxel_size", 0.15);
  this->declare_parameter("map_accumulator.sliding_window_radius", 80.0);
  this->declare_parameter("map_accumulator.max_points", 5000000);
  this->declare_parameter("map_accumulator.ema_alpha", 0.3);
  this->declare_parameter("map_accumulator.min_observations", 2);

  // Occupancy grid
  this->declare_parameter("occupancy_grid.resolution", 0.2);
  this->declare_parameter("occupancy_grid.range", 100.0);
  this->declare_parameter("occupancy_grid.robot_centric", false);

  // 新版 Pipeline 参数
  this->declare_parameter("use_new_pipeline", true);
  this->declare_parameter("debug_mode", true);
  this->declare_parameter("loop_closure_topic", "/legkilo/loop_closure_notify");
  this->declare_parameter("loop_correction_threshold", 0.5);

  // Frame Accumulator
  this->declare_parameter("frame_accumulator.accumulate_frames", 5);
  this->declare_parameter("frame_accumulator.accumulate_voxel_size", 0.05);

  // Elevation Map
  this->declare_parameter("elevation_map.map_size", 20.0);
  this->declare_parameter("elevation_map.resolution", 0.1);
  this->declare_parameter("elevation_map.ema_alpha", 0.3);
  this->declare_parameter("elevation_map.confidence_decay", 0.95);
  this->declare_parameter("elevation_map.min_height", -5.0);
  this->declare_parameter("elevation_map.max_height", 10.0);
  // 高程图后处理
  this->declare_parameter("elevation_map.fill_hole_iterations", 3);
  this->declare_parameter("elevation_map.fill_hole_min_neighbors", 3);
  this->declare_parameter("elevation_map.median_filter_kernel", 3);
  this->declare_parameter("elevation_map.fill_max_height_diff", 0.3);

  // Traversability
  this->declare_parameter("traversability.terrain_type", "outdoor");
  this->declare_parameter("traversability.max_slope_deg", 30.0);
  this->declare_parameter("traversability.max_roughness", 0.05);
  this->declare_parameter("traversability.max_step_height", 0.15);
  this->declare_parameter("traversability.min_points_per_cell", 3);
  this->declare_parameter("traversability.stair_min_step", 0.08);
  this->declare_parameter("traversability.stair_max_step", 0.25);
  this->declare_parameter("traversability.stair_max_slope_deg", 50.0);
  this->declare_parameter("traversability.enable_conditional", true);
}

void TerrainExtractorNode::loadParameters() {
  map_frame_id_ = this->get_parameter("map_frame_id").as_string();
  default_save_dir_ = this->get_parameter("default_save_directory").as_string();

  // Preprocessing
  if (preprocessing_) {
    PreprocessingParams pp;
    pp.voxel_size = static_cast<float>(this->get_parameter("preprocessing.voxel_size").as_double());
    pp.min_distance = static_cast<float>(this->get_parameter("preprocessing.min_distance").as_double());
    pp.max_distance = static_cast<float>(this->get_parameter("preprocessing.max_distance").as_double());
    pp.z_offset_below = static_cast<float>(this->get_parameter("preprocessing.z_offset_below").as_double());
    pp.z_offset_above = static_cast<float>(this->get_parameter("preprocessing.z_offset_above").as_double());
    pp.sor_mean_k = this->get_parameter("preprocessing.sor_mean_k").as_int();
    pp.sor_std_thresh = static_cast<float>(this->get_parameter("preprocessing.sor_std_thresh").as_double());
    pp.enable_sor = this->get_parameter("preprocessing.enable_sor").as_bool();
    pp.debug_mode = this->get_parameter("preprocessing.debug_mode").as_bool();
    preprocessing_->setParams(pp);
  }

  // Ground segmentation
  if (ground_segmentation_) {
    GroundSegmentationParams gsp;
    std::string method = this->get_parameter("ground_segmentation.method").as_string();
    if (method == "ransac") {
      gsp.method = GroundSegMethod::RANSAC;
    } else if (method == "patchwork_pp") {
      gsp.method = GroundSegMethod::PATCHWORK_PP;
    } else {
      gsp.method = GroundSegMethod::PATCHWORK;
    }
    // RANSAC 参数
    gsp.ransac_distance_threshold = static_cast<float>(this->get_parameter("ground_segmentation.ransac_distance_threshold").as_double());
    gsp.ransac_max_iterations = this->get_parameter("ground_segmentation.ransac_max_iterations").as_int();
    gsp.ransac_normal_z_min = static_cast<float>(this->get_parameter("ground_segmentation.ransac_normal_z_min").as_double());
    // 旧版 Patchwork 参数
    gsp.pw_num_rings = this->get_parameter("ground_segmentation.pw_num_rings").as_int();
    gsp.pw_num_sectors = this->get_parameter("ground_segmentation.pw_num_sectors").as_int();
    gsp.pw_max_range = static_cast<float>(this->get_parameter("ground_segmentation.pw_max_range").as_double());
    gsp.pw_min_range = static_cast<float>(this->get_parameter("ground_segmentation.pw_min_range").as_double());
    gsp.pw_uprightness_thresh = static_cast<float>(this->get_parameter("ground_segmentation.pw_uprightness_thresh").as_double());
    gsp.pw_elevation_thresh = static_cast<float>(this->get_parameter("ground_segmentation.pw_elevation_thresh").as_double());
    gsp.pw_flatness_thresh = static_cast<float>(this->get_parameter("ground_segmentation.pw_flatness_thresh").as_double());
    gsp.pw_min_points_per_patch = this->get_parameter("ground_segmentation.pw_min_points_per_patch").as_int();
    // Patchwork++ 参数
    gsp.pp_verbose = this->get_parameter("ground_segmentation.pp_verbose").as_bool();
    gsp.pp_enable_RNR = this->get_parameter("ground_segmentation.pp_enable_RNR").as_bool();
    gsp.pp_enable_RVPF = this->get_parameter("ground_segmentation.pp_enable_RVPF").as_bool();
    gsp.pp_enable_TGR = this->get_parameter("ground_segmentation.pp_enable_TGR").as_bool();
    gsp.pp_num_iter = this->get_parameter("ground_segmentation.pp_num_iter").as_int();
    gsp.pp_num_lpr = this->get_parameter("ground_segmentation.pp_num_lpr").as_int();
    gsp.pp_num_min_pts = this->get_parameter("ground_segmentation.pp_num_min_pts").as_int();
    gsp.pp_num_zones = this->get_parameter("ground_segmentation.pp_num_zones").as_int();
    gsp.pp_num_rings_of_interest = this->get_parameter("ground_segmentation.pp_num_rings_of_interest").as_int();
    gsp.pp_RNR_ver_angle_thr = this->get_parameter("ground_segmentation.pp_RNR_ver_angle_thr").as_double();
    gsp.pp_RNR_intensity_thr = this->get_parameter("ground_segmentation.pp_RNR_intensity_thr").as_double();
    gsp.pp_sensor_height = this->get_parameter("ground_segmentation.pp_sensor_height").as_double();
    gsp.pp_th_seeds = this->get_parameter("ground_segmentation.pp_th_seeds").as_double();
    gsp.pp_th_dist = this->get_parameter("ground_segmentation.pp_th_dist").as_double();
    gsp.pp_th_seeds_v = this->get_parameter("ground_segmentation.pp_th_seeds_v").as_double();
    gsp.pp_th_dist_v = this->get_parameter("ground_segmentation.pp_th_dist_v").as_double();
    gsp.pp_max_range = this->get_parameter("ground_segmentation.pp_max_range").as_double();
    gsp.pp_min_range = this->get_parameter("ground_segmentation.pp_min_range").as_double();
    gsp.pp_uprightness_thr = this->get_parameter("ground_segmentation.pp_uprightness_thr").as_double();
    gsp.pp_adaptive_seed_selection_margin = this->get_parameter("ground_segmentation.pp_adaptive_seed_selection_margin").as_double();
    auto sectors_vec = this->get_parameter("ground_segmentation.pp_num_sectors_each_zone").as_integer_array();
    gsp.pp_num_sectors_each_zone.clear();
    for (auto v : sectors_vec) gsp.pp_num_sectors_each_zone.push_back(static_cast<int>(v));
    auto rings_vec = this->get_parameter("ground_segmentation.pp_num_rings_each_zone").as_integer_array();
    gsp.pp_num_rings_each_zone.clear();
    for (auto v : rings_vec) gsp.pp_num_rings_each_zone.push_back(static_cast<int>(v));
    gsp.pp_max_flatness_storage = this->get_parameter("ground_segmentation.pp_max_flatness_storage").as_int();
    gsp.pp_max_elevation_storage = this->get_parameter("ground_segmentation.pp_max_elevation_storage").as_int();
    ground_segmentation_->setParams(gsp);
    RCLCPP_INFO(this->get_logger(), "Ground segmentation method: %s", method.c_str());
  }

  // Normal estimation
  if (normal_estimator_) {
    NormalEstimatorParams nep;
    nep.search_radius = static_cast<float>(this->get_parameter("normal_estimation.search_radius").as_double());
    nep.omp_num_threads = this->get_parameter("normal_estimation.omp_num_threads").as_int();
    normal_estimator_->setParams(nep);
  }

  // Feature computation
  if (feature_computer_) {
    FeatureComputerParams fcp;
    fcp.grid_resolution = static_cast<float>(this->get_parameter("feature_computation.grid_resolution").as_double());
    fcp.stair_min_step_height = static_cast<float>(this->get_parameter("feature_computation.stair_min_step_height").as_double());
    fcp.stair_max_step_height = static_cast<float>(this->get_parameter("feature_computation.stair_max_step_height").as_double());
    fcp.stair_min_steps = this->get_parameter("feature_computation.stair_min_steps").as_int();
    fcp.stair_search_length = static_cast<float>(this->get_parameter("feature_computation.stair_search_length").as_double());
    fcp.ramp_min_length = static_cast<float>(this->get_parameter("feature_computation.ramp_min_length").as_double());
    fcp.ramp_min_slope_deg = static_cast<float>(this->get_parameter("feature_computation.ramp_min_slope_deg").as_double());
    fcp.ramp_max_slope_deg = static_cast<float>(this->get_parameter("feature_computation.ramp_max_slope_deg").as_double());
    fcp.ramp_slope_consistency = static_cast<float>(this->get_parameter("feature_computation.ramp_slope_consistency").as_double());
    fcp.min_points_per_cell = this->get_parameter("feature_computation.min_points_per_cell").as_int();
    fcp.debug_mode = this->get_parameter("feature_computation.debug_mode").as_bool();
    feature_computer_->setParams(fcp);
  }

  // Terrain classification
  if (terrain_classifier_) {
    TerrainClassifierParams tcp;
    tcp.ground_max_slope_deg = static_cast<float>(this->get_parameter("terrain_classification.ground_max_slope_deg").as_double());
    tcp.ground_max_roughness = static_cast<float>(this->get_parameter("terrain_classification.ground_max_roughness").as_double());
    tcp.ground_max_height_var = static_cast<float>(this->get_parameter("terrain_classification.ground_max_height_var").as_double());
    tcp.ground_max_curvature = static_cast<float>(this->get_parameter("terrain_classification.ground_max_curvature").as_double());
    tcp.stair_min_slope_deg = static_cast<float>(this->get_parameter("terrain_classification.stair_min_slope_deg").as_double());
    tcp.stair_max_slope_deg = static_cast<float>(this->get_parameter("terrain_classification.stair_max_slope_deg").as_double());
    tcp.ramp_min_slope_deg = static_cast<float>(this->get_parameter("terrain_classification.ramp_min_slope_deg").as_double());
    tcp.ramp_max_slope_deg = static_cast<float>(this->get_parameter("terrain_classification.ramp_max_slope_deg").as_double());
    tcp.max_traversable_slope_deg = static_cast<float>(this->get_parameter("terrain_classification.max_traversable_slope_deg").as_double());
    tcp.stairs_traversable = this->get_parameter("terrain_classification.stairs_traversable").as_bool();
    tcp.ramps_traversable = this->get_parameter("terrain_classification.ramps_traversable").as_bool();
    tcp.min_observations = this->get_parameter("terrain_classification.min_observations").as_int();
    tcp.debug_mode = this->get_parameter("terrain_classification.debug_mode").as_bool();
    terrain_classifier_->setParams(tcp);
  }

  // Map accumulator
  if (map_accumulator_) {
    MapAccumulatorParams map;
    map.voxel_size = static_cast<float>(this->get_parameter("map_accumulator.voxel_size").as_double());
    map.sliding_window_radius = static_cast<float>(this->get_parameter("map_accumulator.sliding_window_radius").as_double());
    map.max_points = this->get_parameter("map_accumulator.max_points").as_int();
    map.ema_alpha = static_cast<float>(this->get_parameter("map_accumulator.ema_alpha").as_double());
    map.min_observations = this->get_parameter("map_accumulator.min_observations").as_int();
    map_accumulator_->setParams(map);
  }

  // Occupancy grid
  if (occupancy_projector_) {
    OccupancyGridProjectorParams ogp;
    ogp.resolution = static_cast<float>(this->get_parameter("occupancy_grid.resolution").as_double());
    ogp.range = static_cast<float>(this->get_parameter("occupancy_grid.range").as_double());
    ogp.robot_centric = this->get_parameter("occupancy_grid.robot_centric").as_bool();
    ogp.frame_id = map_frame_id_;
    occupancy_projector_->setParams(ogp);
  }

  // 新版 Pipeline 参数
  use_new_pipeline_ = this->get_parameter("use_new_pipeline").as_bool();
  debug_mode_ = this->get_parameter("debug_mode").as_bool();
  loop_closure_topic_ = this->get_parameter("loop_closure_topic").as_string();
  loop_correction_threshold_ = static_cast<float>(this->get_parameter("loop_correction_threshold").as_double());

  // Frame Accumulator
  if (frame_accumulator_) {
    FrameAccumulatorParams fap;
    fap.accumulate_frames = this->get_parameter("frame_accumulator.accumulate_frames").as_int();
    fap.accumulate_voxel_size = static_cast<float>(this->get_parameter("frame_accumulator.accumulate_voxel_size").as_double());
    frame_accumulator_->setParams(fap);
  }

  // Elevation Map
  if (elevation_map_) {
    ElevationMapParams emp;
    emp.map_size = static_cast<float>(this->get_parameter("elevation_map.map_size").as_double());
    emp.resolution = static_cast<float>(this->get_parameter("elevation_map.resolution").as_double());
    emp.ema_alpha = static_cast<float>(this->get_parameter("elevation_map.ema_alpha").as_double());
    emp.confidence_decay = static_cast<float>(this->get_parameter("elevation_map.confidence_decay").as_double());
    emp.min_height = static_cast<float>(this->get_parameter("elevation_map.min_height").as_double());
    emp.max_height = static_cast<float>(this->get_parameter("elevation_map.max_height").as_double());
    // 后处理参数
    emp.fill_hole_iterations = this->get_parameter("elevation_map.fill_hole_iterations").as_int();
    emp.fill_hole_min_neighbors = this->get_parameter("elevation_map.fill_hole_min_neighbors").as_int();
    emp.median_filter_kernel = this->get_parameter("elevation_map.median_filter_kernel").as_int();
    emp.fill_max_height_diff = static_cast<float>(this->get_parameter("elevation_map.fill_max_height_diff").as_double());
    elevation_map_->setParams(emp);
  }

  // Traversability
  if (traversability_analyzer_) {
    TraversabilityParams tp;
    tp.terrain_type = this->get_parameter("traversability.terrain_type").as_string();
    tp.max_slope_deg = static_cast<float>(this->get_parameter("traversability.max_slope_deg").as_double());
    tp.max_roughness = static_cast<float>(this->get_parameter("traversability.max_roughness").as_double());
    tp.max_step_height = static_cast<float>(this->get_parameter("traversability.max_step_height").as_double());
    tp.min_points_per_cell = this->get_parameter("traversability.min_points_per_cell").as_int();
    tp.stair_min_step = static_cast<float>(this->get_parameter("traversability.stair_min_step").as_double());
    tp.stair_max_step = static_cast<float>(this->get_parameter("traversability.stair_max_step").as_double());
    tp.stair_max_slope_deg = static_cast<float>(this->get_parameter("traversability.stair_max_slope_deg").as_double());
    tp.enable_conditional = this->get_parameter("traversability.enable_conditional").as_bool();
    traversability_analyzer_->setParams(tp);
    RCLCPP_INFO(this->get_logger(), "Traversability terrain_type: %s", tp.terrain_type.c_str());
  }
}

// ===== 新版实时处理流水线 =====
void TerrainExtractorNode::processNewPipeline(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud,
    const Eigen::Vector3f& robot_pos,
    double timestamp) {

  // 1. 多帧累积
  Eigen::Isometry3f pose = Eigen::Isometry3f::Identity();
  pose.translation() = robot_pos;
  {
    std::lock_guard<std::mutex> odom_lock(odom_mutex_);
    pose.linear() = robot_orientation_.toRotationMatrix();
  }
  frame_accumulator_->addFrame(cloud, pose, timestamp);
  auto accumulated = frame_accumulator_->getAccumulatedCloud();

  if (!accumulated || accumulated->empty()) {
    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                         "[NewPipeline] Accumulated cloud is empty");
    return;
  }

  // 2. Patchwork++ 地面分割
  auto seg_result = ground_segmentation_->segment(accumulated);

  RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 3000,
    "[NewPipeline] ground=%zu  non_ground=%zu  accumulated=%zu",
    seg_result.ground ? seg_result.ground->size() : 0,
    seg_result.non_ground ? seg_result.non_ground->size() : 0,
    accumulated->size());

  // 发布地面点云（调试模式）
  if (debug_mode_ && seg_result.ground && !seg_result.ground->empty()) {
    sensor_msgs::msg::PointCloud2 ground_msg;
    pcl::toROSMsg(*seg_result.ground, ground_msg);
    ground_msg.header.stamp = this->now();
    ground_msg.header.frame_id = map_frame_id_;
    ground_pub_->publish(ground_msg);
  }

  // 3. 用地面点更新高程图
  if (seg_result.ground && !seg_result.ground->empty()) {
    elevation_map_->updateWithCloud(seg_result.ground, robot_pos, timestamp);
  }

  // 4. 可通行性分析
  auto trav_result = traversability_analyzer_->analyze(*elevation_map_);

  // 5. 发布 OccupancyGrid（始终发布）
  {
    auto occ_grid = occupancy_projector_->projectFromTraversability(trav_result);
    occ_grid.header.stamp = this->now();
    occ_grid.header.frame_id = map_frame_id_;
    grid_pub_->publish(occ_grid);
  }

  // 6. 调试可视化（仅在 debug_mode 开启时发布）
  if (debug_mode_) {
    auto now = this->now();

    // 发布高程图可视化（以高度着色的点云）
    if (elevation_map_pub_->get_subscription_count() > 0) {
      auto elev_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
      int gs = elevation_map_->getGridSize();
      for (int gy = 0; gy < gs; ++gy) {
        for (int gx = 0; gx < gs; ++gx) {
          const auto& cell = elevation_map_->getCell(gx, gy);
          if (!cell.isValid()) continue;
          auto world = elevation_map_->gridToWorld(gx, gy);
          pcl::PointXYZRGB pt;
          pt.x = world.x();
          pt.y = world.y();
          pt.z = cell.mean_height;
          // 颜色映射：低→蓝，高→红
          float h_norm = std::clamp((cell.mean_height + 2.0f) / 4.0f, 0.0f, 1.0f);
          pt.r = static_cast<uint8_t>(h_norm * 255);
          pt.g = static_cast<uint8_t>((1.0f - std::abs(h_norm - 0.5f) * 2.0f) * 255);
          pt.b = static_cast<uint8_t>((1.0f - h_norm) * 255);
          elev_cloud->push_back(pt);
        }
      }
      elev_cloud->width = elev_cloud->size();
      elev_cloud->height = 1;
      elev_cloud->is_dense = true;
      sensor_msgs::msg::PointCloud2 elev_msg;
      pcl::toROSMsg(*elev_cloud, elev_msg);
      elev_msg.header.stamp = now;
      elev_msg.header.frame_id = map_frame_id_;
      elevation_map_pub_->publish(elev_msg);
    }

    // 发布可通行性地图可视化（绿=可通行，红=不可通行，黄=有条件，灰=未知）
    if (traversability_map_pub_->get_subscription_count() > 0) {
      auto trav_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
      int gs = trav_result.grid_size;
      int half = gs / 2;
      for (int gy = 0; gy < gs; ++gy) {
        for (int gx = 0; gx < gs; ++gx) {
          const auto& tcell = trav_result.cells[gy * gs + gx];
          if (tcell.label == TraversabilityLabel::UNKNOWN) continue;

          float wx = (static_cast<float>(gx - half) + 0.5f) * trav_result.resolution + trav_result.center.x();
          float wy = (static_cast<float>(gy - half) + 0.5f) * trav_result.resolution + trav_result.center.y();

          // 从高程图获取高度
          int egx, egy;
          float wz = 0.0f;
          if (elevation_map_->worldToGrid(wx, wy, egx, egy)) {
            const auto& ecell = elevation_map_->getCell(egx, egy);
            if (ecell.isValid()) wz = ecell.mean_height;
          }

          pcl::PointXYZRGB pt;
          pt.x = wx;
          pt.y = wy;
          pt.z = wz + 0.05f;  // 略微抬高以避免与地面重叠
          switch (tcell.label) {
            case TraversabilityLabel::TRAVERSABLE:
              pt.r = 0; pt.g = 255; pt.b = 0; break;
            case TraversabilityLabel::NON_TRAVERSABLE:
              pt.r = 255; pt.g = 0; pt.b = 0; break;
            case TraversabilityLabel::CONDITIONALLY_TRAVERSABLE:
              pt.r = 255; pt.g = 255; pt.b = 0; break;
            default:
              pt.r = 128; pt.g = 128; pt.b = 128; break;
          }
          trav_cloud->push_back(pt);
        }
      }
      trav_cloud->width = trav_cloud->size();
      trav_cloud->height = 1;
      trav_cloud->is_dense = true;
      sensor_msgs::msg::PointCloud2 trav_msg;
      pcl::toROSMsg(*trav_cloud, trav_msg);
      trav_msg.header.stamp = now;
      trav_msg.header.frame_id = map_frame_id_;
      traversability_map_pub_->publish(trav_msg);
    }
  }
}

void TerrainExtractorNode::loopClosureCallback(
    const std_msgs::msg::Bool::SharedPtr msg) {
  if (!msg->data || !use_new_pipeline_) return;

  RCLCPP_INFO(this->get_logger(), "[LoopClosure] Received loop closure notification, rebuilding elevation map...");

  // 清空当前高程图
  if (elevation_map_) {
    elevation_map_->reset();
  }

  // 利用 FrameAccumulator 缓冲区中的历史帧重建高程图
  if (frame_accumulator_ && elevation_map_) {
    auto frames = frame_accumulator_->getBufferedFrames();
    Eigen::Vector3f robot_pos;
    {
      std::lock_guard<std::mutex> odom_lock(odom_mutex_);
      robot_pos = robot_position_;
    }

    for (const auto& frame : frames) {
      if (frame.cloud && !frame.cloud->empty()) {
        // 对每帧执行地面分割后更新高程图
        auto seg_result = ground_segmentation_->segment(frame.cloud);
        if (seg_result.ground && !seg_result.ground->empty()) {
          Eigen::Vector3f frame_pos = frame.pose.translation();
          elevation_map_->updateWithCloud(seg_result.ground, frame_pos, frame.timestamp);
        }
      }
    }

    RCLCPP_INFO(this->get_logger(),
                "[LoopClosure] Elevation map rebuilt from %zu buffered frames, valid cells: %zu",
                frames.size(), elevation_map_->getValidCellCount());
  }
}

void TerrainExtractorNode::processLegacyPipeline(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& /*cloud*/,
    const Eigen::Vector3f& /*robot_pos*/) {
  // 旧版 pipeline 逻辑已在 cloudCallback 中实现，此方法为占位符
}

}  // namespace traversable_terrain
