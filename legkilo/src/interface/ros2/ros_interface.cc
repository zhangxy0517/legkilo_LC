#include "interface/ros2/ros_interface.h"

#include <glog/logging.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <utility>

#include <pcl_conversions/pcl_conversions.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include "common/timer_utils.hpp"
#include "common/yaml_helper.hpp"
#include "core/slam/KILO.h"
#include "preprocess/kinematics.h"
#include "preprocess/lidar_processing.h"

namespace legkilo {

#define THREAD_SLEEP(ms) std::this_thread::sleep_for(std::chrono::milliseconds(ms))

RosInterface::RosInterface(const rclcpp::NodeOptions& options) 
    : Node("leg_kilo_node", options) {
    
    RCLCPP_INFO(this->get_logger(), "Ros Interface is being Constructed");

    // QoS 设置：在 ROS 2 中，10000 的深度通常对应 KeepLast
    auto qos = rclcpp::QoS(rclcpp::KeepLast(100)); // 适当减小深度以节省内存

    pub_odom_world_ = this->create_publisher<nav_msgs::msg::Odometry>("/Odometry", qos);
    pub_path_ = this->create_publisher<nav_msgs::msg::Path>("/path", qos);
    pub_pointcloud_world_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered", qos);
    pub_pointcloud_body_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered_body", qos);
    pub_loop_markers_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/loop_closure_markers", qos);

    // 在线地形提取话题
    pub_terrain_grid_ = this->create_publisher<nav_msgs::msg::OccupancyGrid>("/terrain/occupancy_grid", qos);
    pub_terrain_ground_cloud_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/terrain/ground_cloud", qos);
    pub_terrain_elevation_map_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/terrain/elevation_map", qos);
    pub_terrain_traversability_map_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/terrain/traversability_map", qos);

    if (pub_joint_tf_enable_) {
        pub_joint_state_ = this->create_publisher<sensor_msgs::msg::JointState>("/joint_states", qos);
    }

    tf_br_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    odom_world_.header.frame_id = "camera_init";
    odom_world_.child_frame_id = "base_link";
    path_world_.header.frame_id = "camera_init";
    path_world_.header.stamp = this->get_clock()->now();
    pose_path_.header.frame_id = "camera_init";
}

RosInterface::~RosInterface() {
    RCLCPP_INFO(this->get_logger(), "Ros Interface is being Destructed");

    // ① 首先停止回环检测线程，确保其不再访问任何共享资源
    // 注意：仅停止线程，不销毁 handler，保存器析构时仍需通过回调访问关键帧数据
#ifdef HAS_GTSAM
    if (loop_closure_handler_) {
        LOG(INFO) << "Stopping loop closure handler...";
        loop_closure_handler_->stop();
        LOG(INFO) << "Loop closure handler stopped (not yet destroyed).";
    }
#endif

    // ② join 数据接收线程（lidar/imu/kinematic）
    if (lidar_thread_ && lidar_thread_->joinable()) lidar_thread_->join();
    if (imu_thread_ && imu_thread_->joinable()) imu_thread_->join();
    if (kinematic_thread_ && kinematic_thread_->joinable()) kinematic_thread_->join();

    // ③ 销毁异步 I/O 工作线程，等待所有待写入任务完成
    if (async_io_worker_) {
        LOG(INFO) << "Flushing async I/O worker...";
        async_io_worker_.reset();
        LOG(INFO) << "Async I/O worker destroyed.";
    }

    // ④ 显式销毁保存器，确保在 glog 等资源释放之前完成文件写入
    //    保存器析构时会通过回调访问 loop_closure_handler_ 获取关键帧数据，
    //    因此必须在 loop_closure_handler_ 销毁之前执行
    // ③.5 停止在线地形提取处理器（在保存器之前销毁，避免回调访问已释放资源）
    if (terrain_online_processor_) {
        LOG(INFO) << "Stopping terrain online processor...";
        terrain_online_processor_.reset();
        LOG(INFO) << "Terrain online processor destroyed.";
    }

    // ④.1 统一执行一次异常帧检测，将结果分发给所有保存组件
    //      避免三个 Saver 各自独立检测导致重复日志和不一致
    std::unordered_set<size_t> shared_outlier_ids;
#ifdef HAS_GTSAM
    if (loop_closure_handler_ && outlier_filter_enable_) {
        auto keyframes = loop_closure_handler_->getAllKeyframes();
        if (!keyframes.empty()) {
            shared_outlier_ids = detectOutlierKeyframes(keyframes, outlier_dist_thresh_);
        }
    }
#endif

    // ④.2 将统一检测结果分发给各 Saver，然后显式执行保存
    if (ply_saver_) {
        LOG(INFO) << "Flushing PLY saver...";
        ply_saver_->setExternalOutlierIds(shared_outlier_ids);
        ply_saver_.reset();
        LOG(INFO) << "PLY saver destroyed.";
    }
    if (terrain_ply_saver_) {
        LOG(INFO) << "Running offline terrain extraction before shutdown...";
        terrain_ply_saver_->runExtraction(&shared_outlier_ids);
        LOG(INFO) << "Flushing Terrain PLY saver...";
        terrain_ply_saver_.reset();
        LOG(INFO) << "Terrain PLY saver destroyed.";
    }
    if (traj_saver_) {
        traj_saver_->runRewrite(&shared_outlier_ids);
        traj_saver_.reset();
    }

    // ⑤ 保存器已销毁，安全销毁 loop_closure_handler_
#ifdef HAS_GTSAM
    if (loop_closure_handler_) {
        loop_closure_handler_.reset();
        LOG(INFO) << "Loop closure handler destroyed.";
    }
#endif
}

bool RosInterface::initParamAndReset(const std::string& config_file) {
    YamlHelper yaml_helper(config_file);

    /* Topic and options*/
    options::kLidarTopic = yaml_helper.get<std::string>("lidar_topic");
    options::kImuUse = yaml_helper.get<bool>("only_imu_use", true);
    options::kKinAndImuUse = static_cast<bool>(!options::kImuUse);
    options::kRedundancy = yaml_helper.get<bool>("redundancy", false);
    
    dynamic_time_adjust_enable_ = yaml_helper.get<bool>("dynamic_time_adjust_enable", false);
    lidar_time_offset_ = 0.0;
    time_offset_calculated_ = false;
    first_lidar_time_ = 0.0;
    first_kin_imu_time_ = 0.0;
    
    if (options::kImuUse) { options::kImuTopic = yaml_helper.get<std::string>("imu_topic"); }
    if (options::kKinAndImuUse) { 
        options::kKinematicTopic = yaml_helper.get<std::string>("kinematic_topic");
        options::kKinematicType = yaml_helper.get<std::string>("kinematic_type");
    }

    /* 模块初始化 */
    kilo_ = std::make_unique<KILO>(config_file);

    /* kinematics*/
    Kinematics::Config kinematics_config;
    kinematics_config.leg_offset_x = yaml_helper.get<double>("leg_offset_x");
    kinematics_config.leg_offset_y = yaml_helper.get<double>("leg_offset_y");
    kinematics_config.leg_calf_length = yaml_helper.get<double>("leg_calf_length");
    kinematics_config.leg_thigh_length = yaml_helper.get<double>("leg_thigh_length");
    kinematics_config.leg_thigh_offset = yaml_helper.get<double>("leg_thigh_offset");
    kinematics_config.contact_force_threshold_up = yaml_helper.get<double>("contact_force_threshold_up");
    kinematics_config.contact_force_threshold_down = yaml_helper.get<double>("contact_force_threshold_down");
    kinematics_ = std::make_unique<Kinematics>(kinematics_config);

    /* lidar processing*/
    LidarProcessing::Config lidar_process_config;
    lidar_process_config.blind_ = yaml_helper.get<float>("blind");
    lidar_process_config.filter_num_ = yaml_helper.get<int>("filter_num");
    lidar_process_config.time_scale_ = yaml_helper.get<double>("time_scale");
    lidar_process_config.point_stamp_correct_ = yaml_helper.get<bool>("point_stamp_correct", false);
    lidar_process_config.lidar_type_ = static_cast<common::LidarType>(yaml_helper.get<int>("lidar_type"));
    lidar_processing_ = std::make_unique<LidarProcessing>(lidar_process_config);

    pub_joint_tf_enable_ = yaml_helper.get<bool>("pub_joint_tf_enable");

    // 发布跳帧控制参数
    pub_cloud_skip_frames_ = yaml_helper.get<int>("pub_cloud_skip_frames", 1);
    pub_path_skip_frames_ = yaml_helper.get<int>("pub_path_skip_frames", 1);

    // 数据中断恢复参数
    gap_drop_thresh_ = yaml_helper.get<int>("gap_drop_thresh", 2);
    if (gap_drop_thresh_ < 1 || gap_drop_thresh_ > 10) {
        LOG(WARNING) << "[RosInterface] gap_drop_thresh=" << gap_drop_thresh_
                     << " 超出合理范围 [1, 10]，已 clamp";
        gap_drop_thresh_ = std::max(1, std::min(10, gap_drop_thresh_));
    }
    gap_recovery_rebuild_enable_ = yaml_helper.get<bool>("gap_recovery_rebuild_enable", true);
    LOG(INFO) << "[RosInterface] 数据中断恢复参数: gap_drop_thresh=" << gap_drop_thresh_
              << ", gap_recovery_rebuild_enable=" << gap_recovery_rebuild_enable_;

    // 性能监控参数
    bool log_timing_enable = yaml_helper.get<bool>("log_timing_enable", false);
    Timer::setLogTimingEnable(log_timing_enable);

    // 解析全局外参矩阵（仅在保存轨迹和点云时施加，用于 Z 轴对齐）
    {
        auto ge_R = yaml_helper.get<std::vector<double>>("global_extrinsic_R", {1,0,0,0,1,0,0,0,1});
        auto ge_T = yaml_helper.get<std::vector<double>>("global_extrinsic_T", {0,0,0});
        if (ge_R.size() != 9) {
            LOG(WARNING) << "[RosInterface] global_extrinsic_R 元素数量不为9，使用单位矩阵";
            ge_R = {1,0,0,0,1,0,0,0,1};
        }
        if (ge_T.size() != 3) {
            LOG(WARNING) << "[RosInterface] global_extrinsic_T 元素数量不为3，使用零向量";
            ge_T = {0,0,0};
        }
        Eigen::Matrix3d R;
        R << ge_R[0], ge_R[1], ge_R[2],
             ge_R[3], ge_R[4], ge_R[5],
             ge_R[6], ge_R[7], ge_R[8];
        Eigen::Vector3d T(ge_T[0], ge_T[1], ge_T[2]);
        global_extrinsic_ = Eigen::Isometry3d::Identity();
        global_extrinsic_.linear() = R;
        global_extrinsic_.translation() = T;

        bool is_identity = R.isIdentity(1e-9) && T.isZero(1e-9);
        if (is_identity) {
            LOG(INFO) << "[RosInterface] 全局外参: 单位矩阵（未配置）";
        } else {
            LOG(INFO) << "[RosInterface] 全局外参 R:\n" << R;
            LOG(INFO) << "[RosInterface] 全局外参 T: " << T.transpose();
        }
    }

    const bool save_traj_enable = yaml_helper.get<bool>("save_traj_enable", false);
    if (save_traj_enable) { traj_saver_ = std::make_unique<TrajectorySaver>(); }

    const bool save_ply_enable = yaml_helper.get<bool>("save_ply_enable", true);
    const double ply_voxel_leaf_size = yaml_helper.get<double>("ply_voxel_leaf_size", 0.1);
    const double keyframe_cloud_voxel_size = yaml_helper.get<double>("keyframe_cloud_voxel_size", 0.0);
    if (save_ply_enable) {
        ply_saver_ = std::make_unique<PlySaver>(ply_voxel_leaf_size, keyframe_cloud_voxel_size);
    }

    // 地形提取保存器（可选功能）
    const bool terrain_extract_enable = yaml_helper.get<bool>("terrain_extract_enable", false);
    if (terrain_extract_enable) {
        TerrainExtractConfig tc;
        tc.enable = true;
        tc.terrain_extract_mode = yaml_helper.get<std::string>("terrain_extract.terrain_extract_mode", "offline");
        tc.voxel_size = yaml_helper.get<double>("terrain_extract.voxel_size", 0.1);
        tc.enable_sor = yaml_helper.get<bool>("terrain_extract.enable_sor", true);
        tc.sor_mean_k = yaml_helper.get<int>("terrain_extract.sor_mean_k", 10);
        tc.sor_std_thresh = yaml_helper.get<double>("terrain_extract.sor_std_thresh", 1.0);
        tc.ground_seg_method = yaml_helper.get<std::string>("terrain_extract.ground_seg_method", "patchwork");
        tc.pw_num_rings = yaml_helper.get<int>("terrain_extract.pw_num_rings", 2);
        tc.pw_num_sectors = yaml_helper.get<int>("terrain_extract.pw_num_sectors", 8);
        tc.pw_max_range = yaml_helper.get<double>("terrain_extract.pw_max_range", 200.0);
        tc.pw_min_range = yaml_helper.get<double>("terrain_extract.pw_min_range", 0.5);
        tc.pw_uprightness_thresh = yaml_helper.get<double>("terrain_extract.pw_uprightness_thresh", 0.5);
        tc.pw_elevation_thresh = yaml_helper.get<double>("terrain_extract.pw_elevation_thresh", 0.5);
        tc.pw_flatness_thresh = yaml_helper.get<double>("terrain_extract.pw_flatness_thresh", 0.1);
        tc.pw_min_points_per_patch = yaml_helper.get<int>("terrain_extract.pw_min_points_per_patch", 3);
        tc.normal_search_radius = yaml_helper.get<double>("terrain_extract.normal_search_radius", 0.5);
        tc.normal_omp_threads = yaml_helper.get<int>("terrain_extract.normal_omp_threads", 4);
        tc.grid_resolution = yaml_helper.get<double>("terrain_extract.grid_resolution", 0.5);
        tc.min_points_per_cell = yaml_helper.get<int>("terrain_extract.min_points_per_cell", 1);
        tc.ground_max_slope_deg = yaml_helper.get<double>("terrain_extract.ground_max_slope_deg", 40.0);
        tc.ground_max_roughness = yaml_helper.get<double>("terrain_extract.ground_max_roughness", 0.5);
        tc.ground_max_height_var = yaml_helper.get<double>("terrain_extract.ground_max_height_var", 0.4);
        tc.ground_max_curvature = yaml_helper.get<double>("terrain_extract.ground_max_curvature", 2.0);
        tc.max_traversable_slope_deg = yaml_helper.get<double>("terrain_extract.max_traversable_slope_deg", 30.0);
        tc.stairs_traversable = yaml_helper.get<bool>("terrain_extract.stairs_traversable", true);
        tc.ramps_traversable = yaml_helper.get<bool>("terrain_extract.ramps_traversable", true);
        tc.min_observations = yaml_helper.get<int>("terrain_extract.min_observations", 1);
        tc.save_traversable_only = yaml_helper.get<bool>("terrain_extract.save_traversable_only", true);
        tc.save_voxel_size = yaml_helper.get<double>("terrain_extract.save_voxel_size", 0.0);
        tc.terrain_ground_voxel_size = yaml_helper.get<double>("terrain_extract.terrain_ground_voxel_size", 0.05);

        // 新版 Pipeline 参数
        tc.use_new_pipeline = yaml_helper.get<bool>("terrain_extract.use_new_pipeline", true);
        tc.ground_seg_method = yaml_helper.get<std::string>("terrain_extract.ground_seg_method", "patchwork_pp");
        // Patchwork++ 参数
        tc.pp_sensor_height = yaml_helper.get<double>("terrain_extract.pp_sensor_height", 0.3);
        tc.pp_enable_RNR = yaml_helper.get<bool>("terrain_extract.pp_enable_RNR", true);
        tc.pp_enable_RVPF = yaml_helper.get<bool>("terrain_extract.pp_enable_RVPF", true);
        tc.pp_enable_TGR = yaml_helper.get<bool>("terrain_extract.pp_enable_TGR", true);
        tc.pp_max_range = yaml_helper.get<double>("terrain_extract.pp_max_range", 80.0);
        tc.pp_min_range = yaml_helper.get<double>("terrain_extract.pp_min_range", 0.5);
        // 高程图参数
        tc.elevation_map_size = yaml_helper.get<double>("terrain_extract.elevation_map_size", 100.0);
        tc.elevation_map_resolution = yaml_helper.get<double>("terrain_extract.elevation_map_resolution", 0.1);
        tc.elevation_ema_alpha = yaml_helper.get<double>("terrain_extract.elevation_ema_alpha", 0.3);
        tc.elevation_confidence_decay = yaml_helper.get<double>("terrain_extract.elevation_confidence_decay", 0.95);
        // 可通行性参数
        tc.terrain_type = yaml_helper.get<std::string>("terrain_extract.terrain_type", "outdoor");
        tc.trav_max_slope_deg = yaml_helper.get<double>("terrain_extract.max_slope_deg", 30.0);
        tc.trav_max_roughness = yaml_helper.get<double>("terrain_extract.max_roughness", 0.05);
        tc.trav_max_step_height = yaml_helper.get<double>("terrain_extract.max_step_height", 0.15);
        tc.trav_min_points_per_cell = yaml_helper.get<int>("terrain_extract.min_points_per_cell", 3);
        tc.trav_enable_conditional = yaml_helper.get<bool>("terrain_extract.enable_conditional", true);

        // 地面点高度过滤参数
        tc.ground_height_filter_enable = yaml_helper.get<bool>("terrain_extract.ground_height_filter_enable", true);
        tc.ground_height_filter_k = yaml_helper.get<int>("terrain_extract.ground_height_filter_k", 20);
        tc.ground_height_filter_std_mult = yaml_helper.get<double>("terrain_extract.ground_height_filter_std_mult", 2.0);

        // 高程图后处理参数
        tc.fill_hole_iterations = yaml_helper.get<int>("terrain_extract.fill_hole_iterations", 3);
        tc.fill_hole_min_neighbors = yaml_helper.get<int>("terrain_extract.fill_hole_min_neighbors", 3);
        tc.median_filter_kernel = yaml_helper.get<int>("terrain_extract.median_filter_kernel", 3);
        tc.fill_max_height_diff = yaml_helper.get<double>("terrain_extract.fill_max_height_diff", 0.3);

        // 存储地形提取模式，供在线模式使用
        terrain_extract_mode_ = tc.terrain_extract_mode;
        terrain_extract_config_ = tc;

        // 根据模式决定是否创建离线保存器
        if (tc.terrain_extract_mode == "offline" || tc.terrain_extract_mode == "both") {
            terrain_ply_saver_ = std::make_unique<TerrainPlySaver>(tc);
            LOG(INFO) << "[RosInterface] 离线地形提取保存器已初始化";
        }

        // 在线模式：创建 TerrainOnlineProcessor 并启动工作线程
        if (tc.terrain_extract_mode == "online" || tc.terrain_extract_mode == "both") {
            terrain_debug_mode_ = yaml_helper.get<bool>("terrain_extract.debug_mode", false);
            terrain_online_processor_ = std::make_unique<TerrainOnlineProcessor>(tc);
            terrain_online_processor_->setDebugMode(terrain_debug_mode_);

            // 设置结果回调：在工作线程中发布 ROS2 话题
            terrain_online_processor_->setResultCallback(
                [this](const nav_msgs::msg::OccupancyGrid& grid,
                       const pcl::PointCloud<pcl::PointXYZI>::Ptr& ground_cloud,
                       const traversable_terrain::TraversabilityResult& trav_result) {
                    // 发布 OccupancyGrid
                    if (pub_terrain_grid_) {
                        pub_terrain_grid_->publish(grid);
                    }

                    // 调试模式：发布地面点云
                    if (terrain_debug_mode_ && pub_terrain_ground_cloud_ && ground_cloud && !ground_cloud->empty()) {
                        sensor_msgs::msg::PointCloud2 cloud_msg;
                        pcl::toROSMsg(*ground_cloud, cloud_msg);
                        cloud_msg.header.frame_id = "map";
                        cloud_msg.header.stamp = grid.header.stamp;
                        pub_terrain_ground_cloud_->publish(cloud_msg);
                    }

                    // 调试模式：发布可通行性地图（高度着色点云）
                    if (terrain_debug_mode_ && pub_terrain_traversability_map_) {
                        auto trav_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
                        float res = trav_result.resolution;
                        int gs = trav_result.grid_size;
                        // 从 center 和 grid_size 计算 origin
                        float half_size = gs * res * 0.5f;
                        float ox = trav_result.center.x() - half_size;
                        float oy = trav_result.center.y() - half_size;
                        for (int y = 0; y < gs; ++y) {
                            for (int x = 0; x < gs; ++x) {
                                const auto& cell = trav_result.cells[y * gs + x];
                                if (cell.label == traversable_terrain::TraversabilityLabel::UNKNOWN) continue;
                                pcl::PointXYZI pt;
                                pt.x = ox + (x + 0.5f) * res;
                                pt.y = oy + (y + 0.5f) * res;
                                pt.z = 0.0f;  // TraversabilityCell 不含高程，使用 0
                                // 用 intensity 编码可通行性标签
                                switch (cell.label) {
                                    case traversable_terrain::TraversabilityLabel::TRAVERSABLE: pt.intensity = 1.0f; break;
                                    case traversable_terrain::TraversabilityLabel::CONDITIONALLY_TRAVERSABLE: pt.intensity = 0.5f; break;
                                    case traversable_terrain::TraversabilityLabel::NON_TRAVERSABLE: pt.intensity = 0.0f; break;
                                    default: pt.intensity = -1.0f; break;
                                }
                                trav_cloud->push_back(pt);
                            }
                        }
                        if (!trav_cloud->empty()) {
                            trav_cloud->width = trav_cloud->size();
                            trav_cloud->height = 1;
                            trav_cloud->is_dense = true;
                            sensor_msgs::msg::PointCloud2 trav_msg;
                            pcl::toROSMsg(*trav_cloud, trav_msg);
                            trav_msg.header.frame_id = "map";
                            trav_msg.header.stamp = grid.header.stamp;
                            pub_terrain_traversability_map_->publish(trav_msg);
                        }
                    }

                    // 调试模式：发布高程图可视化（高度着色点云）
                    if (terrain_debug_mode_ && pub_terrain_elevation_map_) {
                        auto elev_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
                        float res = trav_result.resolution;
                        int gs = trav_result.grid_size;
                        float half_size = gs * res * 0.5f;
                        float ox = trav_result.center.x() - half_size;
                        float oy = trav_result.center.y() - half_size;
                        for (int y = 0; y < gs; ++y) {
                            for (int x = 0; x < gs; ++x) {
                                const auto& cell = trav_result.cells[y * gs + x];
                                if (cell.label == traversable_terrain::TraversabilityLabel::UNKNOWN) continue;
                                pcl::PointXYZI pt;
                                pt.x = ox + (x + 0.5f) * res;
                                pt.y = oy + (y + 0.5f) * res;
                                pt.z = cell.slope * 0.01f;  // 用 slope 近似高程可视化
                                pt.intensity = cell.roughness;  // 用 roughness 着色
                                elev_cloud->push_back(pt);
                            }
                        }
                        if (!elev_cloud->empty()) {
                            elev_cloud->width = elev_cloud->size();
                            elev_cloud->height = 1;
                            elev_cloud->is_dense = true;
                            sensor_msgs::msg::PointCloud2 elev_msg;
                            pcl::toROSMsg(*elev_cloud, elev_msg);
                            elev_msg.header.frame_id = "map";
                            elev_msg.header.stamp = grid.header.stamp;
                            pub_terrain_elevation_map_->publish(elev_msg);
                        }
                    }
                });

            terrain_online_processor_->start();
            LOG(INFO) << "[RosInterface] 在线地形提取处理器已初始化并启动"
                      << " (debug=" << (terrain_debug_mode_ ? "true" : "false") << ")";
        }

        LOG(INFO) << "[RosInterface] 地形提取模式: " << tc.terrain_extract_mode;
    }

    // 将全局外参矩阵传递给所有保存器
    if (traj_saver_) traj_saver_->setGlobalExtrinsic(global_extrinsic_);
    if (ply_saver_) ply_saver_->setGlobalExtrinsic(global_extrinsic_);
    if (terrain_ply_saver_) terrain_ply_saver_->setGlobalExtrinsic(global_extrinsic_);

    // 初始化异步 I/O 工作线程（用于 PLY/轨迹保存）
    if (save_traj_enable || save_ply_enable) {
        async_io_worker_ = std::make_unique<AsyncIOWorker>(10);
    }

#ifdef HAS_GTSAM
    /* 回环检测模块 */
    loop_closure_enable_ = yaml_helper.get<bool>("loop_closure_enable", true);
    if (loop_closure_enable_) {
        LoopClosureConfig lc_config;
        lc_config.enable = true;

        // 关键帧管理参数
        lc_config.keyframe_config.keyframe_dist_thresh = yaml_helper.get<double>("keyframe_dist_thresh", 1.0);
        lc_config.keyframe_config.keyframe_angle_thresh = yaml_helper.get<double>("keyframe_angle_thresh", 0.5);
        const int max_keyframes_raw = yaml_helper.get<int>("max_keyframes", 2000);
        lc_config.keyframe_config.max_keyframes = max_keyframes_raw > 0 ? static_cast<size_t>(max_keyframes_raw) : 2000;
        lc_config.keyframe_config.keyframe_cloud_voxel_size = yaml_helper.get<double>("keyframe_cloud_voxel_size", 0.0);

        // ISC 描述符参数
        lc_config.isc_config.ring_num = yaml_helper.get<int>("isc_ring_num", 60);
        lc_config.isc_config.sector_num = yaml_helper.get<int>("isc_sector_num", 60);
        lc_config.isc_config.max_range = yaml_helper.get<double>("isc_max_range", 80.0);
        lc_config.isc_config.dist_thresh = yaml_helper.get<double>("isc_dist_thresh", 0.3);
        lc_config.isc_config.skip_recent = yaml_helper.get<int>("loop_skip_recent", 50);
        const int max_descriptors_raw = yaml_helper.get<int>("isc_max_descriptors", max_keyframes_raw > 0 ? max_keyframes_raw : 2000);
        lc_config.isc_config.max_descriptors = max_descriptors_raw > 0 ? static_cast<size_t>(max_descriptors_raw) : lc_config.keyframe_config.max_keyframes;
        lc_config.isc_config.height_weight = yaml_helper.get<double>("isc_height_weight", 0.7);
        lc_config.isc_config.min_valid_col_percent = yaml_helper.get<int>("isc_min_valid_col_percent", 20);
        lc_config.isc_config.candidate_top_k = yaml_helper.get<int>("isc_candidate_top_k", 10);
        lc_config.isc_config.coarse_thresh_ratio = yaml_helper.get<double>("isc_coarse_thresh_ratio", 2.0);
        lc_config.isc_config.num_threads = yaml_helper.get<int>("isc_num_threads", 4);

        // 多帧累积参数
        lc_config.isc_accumulate_frames = yaml_helper.get<int>("isc_accumulate_frames", 5);

        // GICP 几何验证参数
        lc_config.gicp_config.min_inliers = yaml_helper.get<int>("loop_gicp_min_inliers", 100);
        lc_config.gicp_config.min_registration_points = yaml_helper.get<int>("loop_gicp_min_registration_points", 100);
        lc_config.gicp_config.fitness_thresh = yaml_helper.get<double>("loop_gicp_fitness_thresh", 0.3);
        lc_config.gicp_config.max_correspondence_dist = yaml_helper.get<double>("loop_gicp_max_corr_dist", 2.0);
        lc_config.gicp_config.max_iterations = yaml_helper.get<int>("loop_gicp_max_iterations", 50);
        lc_config.gicp_config.num_threads = yaml_helper.get<int>("loop_gicp_num_threads", 4);
        lc_config.gicp_config.downsampling_resolution = yaml_helper.get<double>("loop_gicp_ds_resolution", 0.5);

        // GICP Sparse-to-Dense 模式参数
        lc_config.gicp_config.dense_enable = yaml_helper.get<bool>("loop_gicp_dense_enable", false);
        lc_config.gicp_config.dense_nearby_frames = yaml_helper.get<int>("loop_gicp_dense_nearby_frames", 3);
        if (lc_config.gicp_config.dense_nearby_frames < 1 || lc_config.gicp_config.dense_nearby_frames > 10) {
            LOG(WARNING) << "[RosInterface] loop_gicp_dense_nearby_frames 超出合理范围 ("
                         << lc_config.gicp_config.dense_nearby_frames << ")，clamp 到 [1, 10]";
            lc_config.gicp_config.dense_nearby_frames = std::clamp(lc_config.gicp_config.dense_nearby_frames, 1, 10);
        }

        // GICP 重叠率校验参数
        lc_config.gicp_config.min_overlap_ratio = yaml_helper.get<double>("loop_gicp_min_overlap_ratio", 0.5);
        if (lc_config.gicp_config.min_overlap_ratio <= 0.0 || lc_config.gicp_config.min_overlap_ratio > 1.0) {
            LOG(WARNING) << "[RosInterface] loop_gicp_min_overlap_ratio=" << lc_config.gicp_config.min_overlap_ratio
                         << " 超出有效范围 (0.0, 1.0]，回退到默认值 0.5";
            lc_config.gicp_config.min_overlap_ratio = 0.5;
        }

        // 线程资源控制参数
        lc_config.loop_thread_sleep_ms = yaml_helper.get<int>("loop_thread_sleep_ms", 10);
        const int loop_max_queue_size_raw = yaml_helper.get<int>("loop_max_queue_size", 5);
        lc_config.max_queue_size = loop_max_queue_size_raw > 0 ? static_cast<size_t>(loop_max_queue_size_raw) : 5;

        // 终端提示详细程度
        lc_config.verbose = yaml_helper.get<bool>("loop_closure_verbose", false);
        lc_config.isc_config.verbose = lc_config.verbose;  // ISC 模块共享 verbose 设置

        // 调试模式：GICP 验证通过后跳过位姿图优化
        lc_config.debug = yaml_helper.get<bool>("loop_closure_debug", false);

        // 回环位姿修正量上限
        lc_config.max_correction_dist = yaml_helper.get<double>("loop_max_correction_dist", 5.0);
        if (lc_config.max_correction_dist <= 0.0) {
            LOG(WARNING) << "[RosInterface] loop_max_correction_dist 非法，回退到 5.0";
            lc_config.max_correction_dist = 5.0;
        }

        // 候选帧空间距离阈值（默认 = max_correction_dist * 2.0）
        lc_config.candidate_max_dist = yaml_helper.get<double>("loop_candidate_max_dist", -1.0);
        if (lc_config.candidate_max_dist <= 0.0) {
            lc_config.candidate_max_dist = lc_config.max_correction_dist * 2.0;
            LOG(INFO) << "[RosInterface] loop_candidate_max_dist 未配置或非法，使用默认值 max_correction_dist*2.0 = "
                      << lc_config.candidate_max_dist;
        }

        // 连续回环冷却帧数（默认 0 = 禁用冷却机制）
        lc_config.cooldown_frames = yaml_helper.get<int>("loop_cooldown_frames", 0);
        if (lc_config.cooldown_frames < 0) {
            LOG(WARNING) << "[RosInterface] loop_cooldown_frames 为负数 (" << lc_config.cooldown_frames
                         << ")，修正为 0（禁用冷却机制）";
            lc_config.cooldown_frames = 0;
        }

        // 邻近轨迹回环检测参数
        lc_config.proximity_loop_enable = yaml_helper.get<bool>("proximity_loop_enable", false);
        lc_config.proximity_search_radius = yaml_helper.get<double>("proximity_search_radius", -1.0);
        lc_config.proximity_max_correction_dist = yaml_helper.get<double>("proximity_max_correction_dist", -1.0);

        // GICP 一致性校验参数
        lc_config.consistency_ratio_thresh = yaml_helper.get<double>("consistency_ratio_thresh", 0.3);
        if (lc_config.consistency_ratio_thresh < 0.0 || lc_config.consistency_ratio_thresh > 1.0) {
            LOG(WARNING) << "[RosInterface] consistency_ratio_thresh=" << lc_config.consistency_ratio_thresh
                         << " 不合理（范围0.0~1.0），使用默认值 0.3";
            lc_config.consistency_ratio_thresh = 0.3;
        }
        lc_config.min_dist_for_consistency_check = yaml_helper.get<double>("min_dist_for_consistency_check", 1.0);
        if (lc_config.min_dist_for_consistency_check < 0.0) {
            LOG(WARNING) << "[RosInterface] min_dist_for_consistency_check=" << lc_config.min_dist_for_consistency_check
                         << " 不合理（必须>=0），使用默认值 1.0";
            lc_config.min_dist_for_consistency_check = 1.0;
        }

        // GICP 配准结果与初始猜测的旋转一致性检查参数
        lc_config.max_yaw_deviation = yaml_helper.get<double>("loop_max_yaw_deviation", 30.0);
        if (lc_config.max_yaw_deviation < 5.0 || lc_config.max_yaw_deviation > 180.0) {
            LOG(WARNING) << "[RosInterface] loop_max_yaw_deviation=" << lc_config.max_yaw_deviation
                         << " 超出有效范围 [5.0, 180.0]，回退到默认值 30.0";
            lc_config.max_yaw_deviation = 30.0;
        }

        // 边界帧补偿失败阈值倍数
        lc_config.boundary_fail_multiplier = yaml_helper.get<double>("boundary_fail_multiplier", 8.0);
        if (lc_config.boundary_fail_multiplier <= 1.0) {
            LOG(WARNING) << "[RosInterface] boundary_fail_multiplier=" << lc_config.boundary_fail_multiplier
                         << " 不合理（必须>1.0），使用默认值 8.0";
            lc_config.boundary_fail_multiplier = 8.0;
        }
        LOG(INFO) << "[RosInterface] 边界帧补偿失败阈值: "
                  << std::fixed << std::setprecision(2)
                  << (lc_config.keyframe_config.keyframe_dist_thresh * lc_config.boundary_fail_multiplier)
                  << "m (keyframe_dist=" << lc_config.keyframe_config.keyframe_dist_thresh
                  << "m × " << lc_config.boundary_fail_multiplier << ")";

        // 非边界帧严重异常阈值倍数（error_thresh = keyframe_dist_thresh × odom_error_multiplier）
        lc_config.odom_error_multiplier = yaml_helper.get<double>("odom_error_multiplier", 5.0);
        if (lc_config.odom_error_multiplier <= 1.0) {
            LOG(WARNING) << "[RosInterface] odom_error_multiplier=" << lc_config.odom_error_multiplier
                         << " 不合理（必须>1.0），使用默认值 5.0";
            lc_config.odom_error_multiplier = 5.0;
        }
        LOG(INFO) << "[RosInterface] 非边界帧严重异常阈值: "
                  << std::fixed << std::setprecision(2)
                  << (lc_config.keyframe_config.keyframe_dist_thresh * lc_config.odom_error_multiplier)
                  << "m (keyframe_dist=" << lc_config.keyframe_config.keyframe_dist_thresh
                  << "m × " << lc_config.odom_error_multiplier << ")";

        // 连续跳过计数器触发强制接纳的阈值
        lc_config.max_consecutive_skip = yaml_helper.get<int>("max_consecutive_skip", 3);
        if (lc_config.max_consecutive_skip < 1) {
            LOG(WARNING) << "[RosInterface] max_consecutive_skip=" << lc_config.max_consecutive_skip
                         << " 不合理（必须>=1），使用默认值 3";
            lc_config.max_consecutive_skip = 3;
        }
        LOG(INFO) << "[RosInterface] 连续跳过强制接纳阈值: " << lc_config.max_consecutive_skip << " 次";

        // 跨帧因子跳过帧数硬上限
        lc_config.max_skip_frames = yaml_helper.get<int>("max_skip_frames", 5);
        if (lc_config.max_skip_frames < 1) {
            LOG(WARNING) << "[RosInterface] max_skip_frames=" << lc_config.max_skip_frames
                         << " 不合理（必须>=1），使用默认值 5";
            lc_config.max_skip_frames = 5;
        }
        LOG(INFO) << "[RosInterface] 跨帧因子跳过帧数硬上限: " << lc_config.max_skip_frames << " 帧";

        // 位姿图优化噪声参数
        lc_config.pose_graph_config.odom_trans_noise = yaml_helper.get<double>("loop_pg_odom_trans_noise", 0.1);
        lc_config.pose_graph_config.odom_rot_noise = yaml_helper.get<double>("loop_pg_odom_rot_noise", 0.05);
        lc_config.pose_graph_config.prior_trans_noise = yaml_helper.get<double>("loop_pg_prior_trans_noise", 0.01);
        lc_config.pose_graph_config.prior_rot_noise = yaml_helper.get<double>("loop_pg_prior_rot_noise", 0.01);

        // 信息矩阵异常时的回退噪声模型 sigma 值 [rot_x, rot_y, rot_z, trans_x, trans_y, trans_z]
        {
            auto fallback_vec = yaml_helper.get<std::vector<double>>("loop_pg_fallback_noise_sigmas", {});
            if (fallback_vec.size() == 6) {
                for (size_t i = 0; i < 6; ++i) {
                    lc_config.pose_graph_config.fallback_noise_sigmas[i] = fallback_vec[i];
                }
                LOG(INFO) << "[RosInterface] 回退噪声模型 sigma: ["
                          << fallback_vec[0] << ", " << fallback_vec[1] << ", " << fallback_vec[2] << ", "
                          << fallback_vec[3] << ", " << fallback_vec[4] << ", " << fallback_vec[5] << "]";
            } else if (!fallback_vec.empty()) {
                LOG(WARNING) << "[RosInterface] loop_pg_fallback_noise_sigmas 长度不为6（实际="
                             << fallback_vec.size() << "），使用默认值 [0.05, 0.05, 0.05, 0.1, 0.1, 0.1]";
            }
        }
        if (lc_config.proximity_loop_enable) {
            double effective_radius = lc_config.proximity_search_radius > 0.0
                                         ? lc_config.proximity_search_radius
                                         : lc_config.max_correction_dist;
            double effective_prox_corr = lc_config.proximity_max_correction_dist > 0.0
                                             ? lc_config.proximity_max_correction_dist
                                             : lc_config.max_correction_dist;
            LOG(INFO) << "[RosInterface] 邻近轨迹回环检测: 已启用"
                      << ", 搜索半径=" << effective_radius << " m"
                      << (lc_config.proximity_search_radius <= 0.0 ? "（回退使用 max_correction_dist）" : "")
                      << ", 安全阀阈值=" << effective_prox_corr << " m"
                      << (lc_config.proximity_max_correction_dist <= 0.0 ? "（回退使用 max_correction_dist）" : "");
        } else {
            LOG(INFO) << "[RosInterface] 邻近轨迹回环检测: 已禁用";
        }

        // 回环修正后地图重建关键帧数量
        loop_rebuild_keyframe_num_ = yaml_helper.get<int>("loop_rebuild_keyframe_num", 5);
        if (loop_rebuild_keyframe_num_ < 1) loop_rebuild_keyframe_num_ = 1;
        if (loop_rebuild_keyframe_num_ > 20) loop_rebuild_keyframe_num_ = 20;
        LOG(INFO) << "[RosInterface] 回环重建关键帧数量: " << loop_rebuild_keyframe_num_;

        if (lc_config.keyframe_config.keyframe_dist_thresh <= 0.0) {
            LOG(WARNING) << "[RosInterface] keyframe_dist_thresh 非法，回退到 1.0";
            lc_config.keyframe_config.keyframe_dist_thresh = 1.0;
        }
        if (lc_config.keyframe_config.keyframe_angle_thresh <= 0.0) {
            LOG(WARNING) << "[RosInterface] keyframe_angle_thresh 非法，回退到 0.5";
            lc_config.keyframe_config.keyframe_angle_thresh = 0.5;
        }
        if (max_keyframes_raw <= 0) {
            LOG(WARNING) << "[RosInterface] max_keyframes 非法，回退到 2000";
        }
        if (lc_config.keyframe_config.keyframe_cloud_voxel_size < 0.0) {
            LOG(WARNING) << "[RosInterface] keyframe_cloud_voxel_size 非法，回退到 0.0";
            lc_config.keyframe_config.keyframe_cloud_voxel_size = 0.0;
        }
        if (lc_config.isc_config.ring_num <= 0) {
            LOG(WARNING) << "[RosInterface] isc_ring_num 非法，回退到 60";
            lc_config.isc_config.ring_num = 60;
        }
        if (lc_config.isc_config.sector_num <= 0) {
            LOG(WARNING) << "[RosInterface] isc_sector_num 非法，回退到 60";
            lc_config.isc_config.sector_num = 60;
        }
        if (lc_config.isc_config.max_range <= 0.0) {
            LOG(WARNING) << "[RosInterface] isc_max_range 非法，回退到 80.0";
            lc_config.isc_config.max_range = 80.0;
        }
        if (lc_config.isc_config.dist_thresh <= 0.0) {
            LOG(WARNING) << "[RosInterface] isc_dist_thresh 非法，回退到 0.3";
            lc_config.isc_config.dist_thresh = 0.3;
        }
        lc_config.isc_config.skip_recent = std::max(0, lc_config.isc_config.skip_recent);
        // ISC 权重参数校验
        if (lc_config.isc_config.height_weight < 0.0 || lc_config.isc_config.height_weight > 1.0) {
            LOG(WARNING) << "[RosInterface] isc_height_weight 不在 [0,1] 范围内（"
                         << lc_config.isc_config.height_weight << "），clamp 到有效范围";
            lc_config.isc_config.height_weight = std::max(0.0, std::min(1.0, lc_config.isc_config.height_weight));
        }
        // ISC 有效列占比校验
        if (lc_config.isc_config.min_valid_col_percent < 5 || lc_config.isc_config.min_valid_col_percent > 50) {
            LOG(WARNING) << "[RosInterface] isc_min_valid_col_percent 不在 [5,50] 范围内（"
                         << lc_config.isc_config.min_valid_col_percent << "），clamp 到有效范围";
            lc_config.isc_config.min_valid_col_percent = std::max(5, std::min(50, lc_config.isc_config.min_valid_col_percent));
        }
        // ISC 两阶段搜索参数校验
        if (lc_config.isc_config.candidate_top_k < 5 || lc_config.isc_config.candidate_top_k > 50) {
            LOG(WARNING) << "[RosInterface] isc_candidate_top_k 不在 [5,50] 范围内（"
                         << lc_config.isc_config.candidate_top_k << "），clamp 到有效范围";
            lc_config.isc_config.candidate_top_k = std::max(5, std::min(50, lc_config.isc_config.candidate_top_k));
        }
        if (lc_config.isc_config.coarse_thresh_ratio < 1.0 || lc_config.isc_config.coarse_thresh_ratio > 5.0) {
            LOG(WARNING) << "[RosInterface] isc_coarse_thresh_ratio 不在 [1.0,5.0] 范围内（"
                         << lc_config.isc_config.coarse_thresh_ratio << "），clamp 到有效范围";
            lc_config.isc_config.coarse_thresh_ratio = std::max(1.0, std::min(5.0, lc_config.isc_config.coarse_thresh_ratio));
        }
        if (lc_config.isc_config.num_threads <= 0) {
            LOG(WARNING) << "[RosInterface] isc_num_threads 非法，回退到 4";
            lc_config.isc_config.num_threads = 4;
        }
        // 多帧累积帧数校验
        if (lc_config.isc_accumulate_frames < 1 || lc_config.isc_accumulate_frames > 20) {
            LOG(WARNING) << "[RosInterface] isc_accumulate_frames 不在 [1,20] 范围内（"
                         << lc_config.isc_accumulate_frames << "），clamp 到有效范围";
            lc_config.isc_accumulate_frames = std::max(1, std::min(20, lc_config.isc_accumulate_frames));
        }
        if (max_descriptors_raw <= 0) {
            LOG(WARNING) << "[RosInterface] isc_max_descriptors 非法，回退到 max_keyframes";
            lc_config.isc_config.max_descriptors = lc_config.keyframe_config.max_keyframes;
        }
        if (lc_config.gicp_config.min_inliers <= 0) {
            LOG(WARNING) << "[RosInterface] loop_gicp_min_inliers 非法，回退到 100";
            lc_config.gicp_config.min_inliers = 100;
        }
        if (lc_config.gicp_config.min_registration_points <= 0) {
            LOG(WARNING) << "[RosInterface] loop_gicp_min_registration_points 非法，回退到 100";
            lc_config.gicp_config.min_registration_points = 100;
        }
        if (lc_config.gicp_config.fitness_thresh <= 0.0) {
            LOG(WARNING) << "[RosInterface] loop_gicp_fitness_thresh 非法，回退到 0.3";
            lc_config.gicp_config.fitness_thresh = 0.3;
        }
        if (lc_config.gicp_config.max_correspondence_dist <= 0.0) {
            LOG(WARNING) << "[RosInterface] loop_gicp_max_corr_dist 非法，回退到 2.0";
            lc_config.gicp_config.max_correspondence_dist = 2.0;
        }
        if (lc_config.gicp_config.max_iterations <= 0) {
            LOG(WARNING) << "[RosInterface] loop_gicp_max_iterations 非法，回退到 50";
            lc_config.gicp_config.max_iterations = 50;
        }
        if (lc_config.gicp_config.num_threads <= 0) {
            LOG(WARNING) << "[RosInterface] loop_gicp_num_threads 非法，回退到 4";
            lc_config.gicp_config.num_threads = 4;
        }
        if (lc_config.gicp_config.downsampling_resolution <= 0.0) {
            LOG(WARNING) << "[RosInterface] loop_gicp_ds_resolution 非法，回退到 0.5";
            lc_config.gicp_config.downsampling_resolution = 0.5;
        }
        lc_config.loop_thread_sleep_ms = std::max(0, lc_config.loop_thread_sleep_ms);
        if (loop_max_queue_size_raw <= 0) {
            LOG(WARNING) << "[RosInterface] loop_max_queue_size 非法，回退到 5";
            lc_config.max_queue_size = 5;
        }

        LOG(INFO) << "[RosInterface] 回环参数摘要: keyframe_dist="
                  << lc_config.keyframe_config.keyframe_dist_thresh
                  << ", keyframe_angle=" << lc_config.keyframe_config.keyframe_angle_thresh
                  << ", max_keyframes=" << lc_config.keyframe_config.max_keyframes
                  << ", isc(ring/sector/range/dist/skip)="
                  << lc_config.isc_config.ring_num << "/"
                  << lc_config.isc_config.sector_num << "/"
                  << lc_config.isc_config.max_range << "/"
                  << lc_config.isc_config.dist_thresh << "/"
                  << lc_config.isc_config.skip_recent
                  << ", isc_search(top_k/coarse_ratio/threads)="
                  << lc_config.isc_config.candidate_top_k << "/"
                  << lc_config.isc_config.coarse_thresh_ratio << "/"
                  << lc_config.isc_config.num_threads
                  << ", gicp(inliers/min_reg_pts/fitness/corr/iter/threads/ds)="
                  << lc_config.gicp_config.min_inliers << "/"
                  << lc_config.gicp_config.min_registration_points << "/"
                  << lc_config.gicp_config.fitness_thresh << "/"
                  << lc_config.gicp_config.max_correspondence_dist << "/"
                  << lc_config.gicp_config.max_iterations << "/"
                  << lc_config.gicp_config.num_threads << "/"
                  << lc_config.gicp_config.downsampling_resolution
                  << ", dense=" << (lc_config.gicp_config.dense_enable ? "ON" : "OFF")
                  << "(nearby=" << lc_config.gicp_config.dense_nearby_frames << ")"
                  << ", queue=" << lc_config.max_queue_size
                  << ", sleep_ms=" << lc_config.loop_thread_sleep_ms
                  << ", verbose=" << lc_config.verbose
                  << ", debug=" << lc_config.debug
                  << ", max_corr_dist=" << lc_config.max_correction_dist
                  << ", cand_max_dist=" << lc_config.candidate_max_dist
                  << ", cooldown=" << lc_config.cooldown_frames
                  << ", pg_noise(odom_t/odom_r/prior_t/prior_r)="
                  << lc_config.pose_graph_config.odom_trans_noise << "/"
                  << lc_config.pose_graph_config.odom_rot_noise << "/"
                  << lc_config.pose_graph_config.prior_trans_noise << "/"
                  << lc_config.pose_graph_config.prior_rot_noise;

        loop_closure_handler_ = std::make_unique<LoopClosureHandler>(lc_config);
        loop_closure_handler_->start();
        // 保存预筛选阈值（关键帧阈值的 50%），用于前端推送前的轻量级运动量判断
        loop_push_dist_thresh_ = lc_config.keyframe_config.keyframe_dist_thresh * 0.5;
        loop_push_angle_thresh_ = lc_config.keyframe_config.keyframe_angle_thresh * 0.5;

        // 连接保存器与回环检测模块：设置关键帧回调，使析构时能获取最终优化位姿
        LoopClosureHandler* lch_ptr = loop_closure_handler_.get();
        if (ply_saver_) {
            ply_saver_->setKeyframeCallback([lch_ptr]() -> std::vector<Keyframe> {
                if (!lch_ptr) return {};
                return lch_ptr->getAllKeyframes();
            });
            LOG(INFO) << "[RosInterface] PLY 保存器已连接关键帧回调";
        }
        if (terrain_ply_saver_) {
            terrain_ply_saver_->setKeyframeCallback([lch_ptr]() -> std::vector<Keyframe> {
                if (!lch_ptr) return {};
                return lch_ptr->getAllKeyframes();
            });
            LOG(INFO) << "[RosInterface] 地形提取保存器已连接关键帧回调";
        }
        if (traj_saver_) {
            traj_saver_->setKeyframeCallback([lch_ptr]() -> std::vector<Keyframe> {
                if (!lch_ptr) return {};
                return lch_ptr->getAllKeyframes();
            });
            LOG(INFO) << "[RosInterface] 轨迹保存器已连接关键帧回调";
        }

        // 异常关键帧过滤参数
        {
            outlier_filter_enable_ = yaml_helper.get<bool>("outlier_filter_enable", true);
            double outlier_dist_multiplier = yaml_helper.get<double>("outlier_dist_multiplier", 5.0);
            if (outlier_dist_multiplier <= 1.0) {
                LOG(WARNING) << "[RosInterface] outlier_dist_multiplier=" << outlier_dist_multiplier
                             << " 不合理（必须>1.0），使用默认值 5.0";
                outlier_dist_multiplier = 5.0;
            }
            outlier_dist_thresh_ =
                lc_config.keyframe_config.keyframe_dist_thresh * outlier_dist_multiplier;
            if (ply_saver_) {
                ply_saver_->setOutlierFilterParams(outlier_filter_enable_, outlier_dist_thresh_);
            }
            if (terrain_ply_saver_) {
                terrain_ply_saver_->setOutlierFilterParams(outlier_filter_enable_, outlier_dist_thresh_);
            }
            if (traj_saver_) {
                traj_saver_->setOutlierFilterParams(outlier_filter_enable_, outlier_dist_thresh_);
            }
            LOG(INFO) << "[RosInterface] 异常帧过滤: enable=" << outlier_filter_enable_
                      << " thresh=" << std::fixed << std::setprecision(2) << outlier_dist_thresh_
                      << "m (keyframe_dist=" << lc_config.keyframe_config.keyframe_dist_thresh
                      << "m × " << outlier_dist_multiplier << ")";
        }

        LOG(INFO) << "[RosInterface] 回环检测模块已启用并启动";
    }
#else
    // 未编译 GTSAM：检查用户是否在配置中启用了回环检测，若是则输出降级提示
    {
        const bool lc_requested = yaml_helper.get<bool>("loop_closure_enable", true);
        if (lc_requested) {
            LOG(WARNING) << "\033[33m[RosInterface] 回环检测需要 GTSAM 支持，当前未编译，已自动禁用\033[0m";
        }
    }
#endif

    // PLY 分辨率处理链路启动提示
    if (save_ply_enable && ply_saver_) {
#ifdef HAS_GTSAM
        if (loop_closure_enable_) {
            // 回环启用：绿色提示
            const double effective_res = (keyframe_cloud_voxel_size > 0.0)
                ? std::max(keyframe_cloud_voxel_size, ply_voxel_leaf_size)
                : ply_voxel_leaf_size;
            if (keyframe_cloud_voxel_size > 0.0) {
                LOG(INFO) << "\033[32m[PLY] 模式: 关键帧重建（回环启用）"
                          << "\n  降采样链路: cloud_raw → 关键帧降采样(" << keyframe_cloud_voxel_size
                          << "m) → PLY降采样(" << ply_voxel_leaf_size << "m)"
                          << "\n  有效分辨率: " << effective_res << "m\033[0m";
            } else {
                LOG(INFO) << "\033[32m[PLY] 模式: 关键帧重建（回环启用）"
                          << "\n  降采样链路: cloud_raw → PLY降采样(" << ply_voxel_leaf_size << "m)"
                          << "\n  有效分辨率: " << effective_res << "m\033[0m";
            }
            // verbose 详细参数
            if (yaml_helper.get<bool>("loop_closure_verbose", false)) {
                const double voxel_grid_res = yaml_helper.get<double>("voxel_grid_resolution", 0.5);
                LOG(INFO) << "\033[36m[PLY] 详细参数:"
                          << "\n  keyframe_cloud_voxel_size = " << keyframe_cloud_voxel_size << " m"
                          << "\n  ply_voxel_leaf_size       = " << ply_voxel_leaf_size << " m"
                          << "\n  voxel_grid_resolution     = " << voxel_grid_res << " m (VoxelMap, 仅配准用)\033[0m";
            }
        } else {
            // 回环未启用：黄色警告
            const double voxel_grid_res = yaml_helper.get<double>("voxel_grid_resolution", 0.5);
            const double effective_res = std::max(voxel_grid_res, ply_voxel_leaf_size);
            LOG(WARNING) << "\033[33m[PLY] 模式: 逐帧累积（回环未启用）"
                         << "\n  降采样链路: cloud_down_world(VoxelMap " << voxel_grid_res
                         << "m) → PLY降采样(" << ply_voxel_leaf_size << "m)"
                         << "\n  有效分辨率: " << effective_res << "m"
                         << "\n  提示: 启用回环检测(loop_closure_enable=true)可获得更高分辨率的PLY输出\033[0m";
        }
#else
        // 未编译 GTSAM，始终走逐帧累积路径
        {
            const double voxel_grid_res = yaml_helper.get<double>("voxel_grid_resolution", 0.5);
            const double effective_res = std::max(voxel_grid_res, ply_voxel_leaf_size);
            LOG(WARNING) << "\033[33m[PLY] 模式: 逐帧累积（回环未启用）"
                         << "\n  降采样链路: cloud_down_world(VoxelMap " << voxel_grid_res
                         << "m) → PLY降采样(" << ply_voxel_leaf_size << "m)"
                         << "\n  有效分辨率: " << effective_res << "m"
                         << "\n  提示: 启用回环检测(loop_closure_enable=true)可获得更高分辨率的PLY输出\033[0m";
        }
#endif
    }

    return true;
}

void RosInterface::init(const std::string& config_file) {
    this->initParamAndReset(config_file);
    
    this->subscribeLidar();
    if (options::kImuUse) { this->subscribeImu(); }
    if (options::kKinAndImuUse) { this->subscribeKinematicImu(); }
}

void RosInterface::subscribeLidar() {
    lidar_thread_ = std::make_unique<std::thread>(&RosInterface::lidarLoop, this);
}

void RosInterface::subscribeImu() {
    imu_thread_ = std::make_unique<std::thread>(&RosInterface::imuLoop, this);
}

void RosInterface::subscribeKinematicImu() {
    kinematic_thread_ = std::make_unique<std::thread>(&RosInterface::kinematicImuLoop, this);
}


void RosInterface::lidarLoop() {
    auto group = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    auto sub_opt = rclcpp::SubscriptionOptions();
    sub_opt.callback_group = group;

    sub_lidar_raw_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        options::kLidarTopic, 10, 
        std::bind(&RosInterface::lidarCallBack, this, std::placeholders::_1), 
        sub_opt);

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_callback_group(group, this->get_node_base_interface());
    while (rclcpp::ok() && !options::FLAG_EXIT.load()) {
        executor.spin_some(std::chrono::milliseconds(10));
    }
}

void RosInterface::imuLoop() {
    auto group = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    auto sub_opt = rclcpp::SubscriptionOptions();
    sub_opt.callback_group = group;

    sub_imu_raw_ = this->create_subscription<sensor_msgs::msg::Imu>(
        options::kImuTopic, 100, 
        std::bind(&RosInterface::imuCallBack, this, std::placeholders::_1), 
        sub_opt);

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_callback_group(group, this->get_node_base_interface());
    while (rclcpp::ok() && !options::FLAG_EXIT.load()) {
        executor.spin_some(std::chrono::milliseconds(5));
    }
}

void RosInterface::kinematicImuLoop() {
#ifdef HAS_GO2_DRIVER
    auto group = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    auto sub_opt = rclcpp::SubscriptionOptions();
    sub_opt.callback_group = group;

    sub_kinematic_raw_ = this->create_subscription<go2_driver::msg::LegSensor>(
        options::kKinematicTopic, 100, 
        std::bind(&RosInterface::kinematicImuCallBack, this, std::placeholders::_1), 
        sub_opt);

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_callback_group(group, this->get_node_base_interface());
    while (rclcpp::ok() && !options::FLAG_EXIT.load()) {
        executor.spin_some(std::chrono::milliseconds(5));
    }
#else
    LOG(WARNING) << "go2_driver not available, kinematic IMU loop disabled";
#endif
}

void RosInterface::lidarCallBack(const sensor_msgs::msg::PointCloud2::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    double timestamp = rclcpp::Time(msg->header.stamp).seconds();
    static double last_scan_time = timestamp;
    
    if (dynamic_time_adjust_enable_) {
        if (first_lidar_time_ == 0.0) {
            first_lidar_time_ = timestamp;
            LOG(INFO) << "[TimeSync] First lidar timestamp: " << std::fixed << std::setprecision(6)
                      << first_lidar_time_;
            if (first_kin_imu_time_ > 0.0 && !time_offset_calculated_) {
                lidar_time_offset_ = first_kin_imu_time_ - first_lidar_time_;
                time_offset_calculated_ = true;
                LOG(INFO) << "[TimeSync] Calculated lidar_time_offset: " << lidar_time_offset_
                          << "s (kin_imu - lidar)";
            }
        }
    }

    Timer::measure("Lidar Processing", [&, this]() {
        if (timestamp < last_scan_time) {
            RCLCPP_WARN(this->get_logger(), "Time inconsistency detected in Lidar data stream");
            lidar_cache_.clear();
        }

        common::LidarScan lidar_scan;
        lidar_processing_->processing(msg, lidar_scan);
        
        if (dynamic_time_adjust_enable_ && time_offset_calculated_) {
            lidar_scan.lidar_end_time_ += lidar_time_offset_;
            lidar_scan.lidar_begin_time_ += lidar_time_offset_;
        }
        
        lidar_cache_.push_back(lidar_scan);
        last_scan_time = timestamp;
    });

    last_scan_time = timestamp;
}

void RosInterface::imuCallBack(const sensor_msgs::msg::Imu::SharedPtr msg) {
    static sensor_msgs::msg::Imu last_imu_msg;
    
    if (options::kRedundancy) {
        if (msg->linear_acceleration.z == last_imu_msg.linear_acceleration.z &&
            msg->angular_velocity.z == last_imu_msg.angular_velocity.z) {
            return;
        }
    }

    double timestamp = rclcpp::Time(msg->header.stamp).seconds();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (timestamp < last_timestamp_imu_) {
            RCLCPP_WARN(this->get_logger(), "Time inconsistency detected in Imu data stream");
            imu_cache_.clear();
        }

        imu_cache_.push_back(msg);
        last_imu_msg = *msg;
        last_timestamp_imu_ = timestamp;
    }
}

#ifdef HAS_GO2_DRIVER
void RosInterface::kinematicImuCallBack(const go2_driver::msg::LegSensor::SharedPtr msg) {
    static go2_driver::msg::LegSensor last_highstate_msg;

    if (options::kRedundancy) {
        if (msg->imu_state.accelerometer[2] == last_highstate_msg.imu_state.accelerometer[2] &&
            msg->imu_state.gyroscope[2] == last_highstate_msg.imu_state.gyroscope[2]) {
            return;
        }
    }

    double timestamp = rclcpp::Time(msg->header.stamp).seconds();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        
        if (dynamic_time_adjust_enable_) {
            if (first_kin_imu_time_ == 0.0) {
                first_kin_imu_time_ = timestamp;
                LOG(INFO) << "[TimeSync] First kin_imu timestamp: " << std::fixed << std::setprecision(6)
                          << first_kin_imu_time_;
                if (first_lidar_time_ > 0.0 && !time_offset_calculated_) {
                    lidar_time_offset_ = first_kin_imu_time_ - first_lidar_time_;
                    time_offset_calculated_ = true;
                    LOG(INFO) << "[TimeSync] Calculated lidar_time_offset: " << lidar_time_offset_
                              << "s (kin_imu - lidar)";
                }
            }
        }
        
        if (timestamp < last_timestamp_kin_imu_) {
            RCLCPP_WARN(this->get_logger(), "Time inconsistency detected in Kin. Imu data stream");
            kin_imu_cache_.clear();
        }

        common::KinImuMeas kin_imu_meas;
        kinematics_->processing(*msg, kin_imu_meas);
        kin_imu_cache_.push_back(kin_imu_meas);
        last_timestamp_kin_imu_ = timestamp;
        last_highstate_msg = *msg;
    }

    if (pub_joint_tf_enable_) {
        static std::vector<std::string> joint_names = {
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"};
        
        sensor_msgs::msg::JointState joint_state;
        joint_state.header.stamp = msg->header.stamp;
        joint_state.name = joint_names;
        for (int i = 0; i < 12; ++i) {
            joint_state.position.push_back(msg->q[i]);
            joint_state.velocity.push_back(msg->dq[i]);
        }
        pub_joint_state_->publish(joint_state);
    }
}
#endif  // HAS_GO2_DRIVER

bool RosInterface::syncPackage() {
    static bool lidar_push_ = false;
    static bool caches_cleared_after_sync_ = false;
    std::lock_guard<std::mutex> lk(mutex_);

    if (options::kImuUse) {
        if (lidar_cache_.empty() || imu_cache_.empty()) return false;
        if (!lidar_push_) {
            measure_.lidar_scan_ = lidar_cache_.front();
            lidar_end_time_ = measure_.lidar_scan_.lidar_end_time_;
            lidar_push_ = true;
        }
        if (last_timestamp_imu_ < lidar_end_time_) return false;

        measure_.imus_.clear();
        while (!imu_cache_.empty()) {
            double imu_time = rclcpp::Time(imu_cache_.front()->header.stamp).seconds();
            if (imu_time > lidar_end_time_) break;
            measure_.imus_.push_back(imu_cache_.front());
            imu_cache_.pop_front();
        }
        // 检查 IMU 收集结果是否为空
        // 此处 last_timestamp_imu_ >= lidar_end_time_ 已成立（第512行），
        // 但收集循环仍为空，说明 imu_cache_ 中所有数据时间戳都 > lidar_end_time_，
        // 即这帧 LiDAR 已过时。必须丢弃它并重置 lidar_push_，否则会永远卡死。
        if (measure_.imus_.empty()) {
            LOG(WARNING) << "[SyncPackage] No IMU data collected before lidar_end_time="
                         << std::fixed << std::setprecision(6) << lidar_end_time_
                         << ", oldest IMU in cache is newer. Dropping stale lidar frame.";
            lidar_cache_.pop_front();
            lidar_push_ = false;
            // 数据中断检测：累计连续丢弃帧数
            gap_consecutive_drop_count_++;
            if (gap_consecutive_drop_count_ >= gap_drop_thresh_ && !gap_detected_) {
                gap_detected_ = true;
                LOG(WARNING) << "[SyncPackage] 数据中断检测: 连续丢弃 " << gap_consecutive_drop_count_
                             << " 帧 (阈值=" << gap_drop_thresh_
                             << "), lidar_end_time=" << std::fixed << std::setprecision(6) << lidar_end_time_;
            }
            return false;
        }
        // 成功同步一帧：检查是否需要标记中断恢复
        if (gap_detected_) {
            measure_.gap_recovered = true;
            measure_.gap_drop_count = gap_consecutive_drop_count_;
            LOG(INFO) << "[SyncPackage] 数据中断恢复: 连续丢弃 " << gap_consecutive_drop_count_
                      << " 帧后成功同步, 将触发地图补充";
            gap_detected_ = false;
            gap_consecutive_drop_count_ = 0;
        } else {
            gap_consecutive_drop_count_ = 0;  // 单帧偶发丢弃不触发
        }
        lidar_cache_.pop_front();
        lidar_push_ = false;
        return true;
    }

    if (options::kKinAndImuUse) {
        if (dynamic_time_adjust_enable_) {
            if (!time_offset_calculated_) {
                return false;
            }
            if (!caches_cleared_after_sync_) {
                LOG(INFO) << "[TimeSync] Clearing caches after time offset calculation. "
                          << "lidar_cache=" << lidar_cache_.size()
                          << ", kin_imu_cache=" << kin_imu_cache_.size();
                lidar_cache_.clear();
                kin_imu_cache_.clear();
                lidar_push_ = false;
                caches_cleared_after_sync_ = true;
                return false;
            }
        }
        
        if (lidar_cache_.empty() || kin_imu_cache_.empty()) return false;
        
        if (!lidar_push_) {
            measure_.lidar_scan_ = lidar_cache_.front();
            lidar_end_time_ = measure_.lidar_scan_.lidar_end_time_;
            lidar_push_ = true;
        }
        
        if (last_timestamp_kin_imu_ < lidar_end_time_) {
            return false;
        }

        measure_.kin_imus_.clear();
        
        while (!kin_imu_cache_.empty()) {
            if (kin_imu_cache_.front().time_stamp_ > lidar_end_time_) break;
            measure_.kin_imus_.push_back(kin_imu_cache_.front());
            kin_imu_cache_.pop_front();
        }
        // 检查 KinImu 收集结果是否为空
        // 同 kImuUse 分支：last_timestamp_kin_imu_ >= lidar_end_time_ 已成立，
        // 但所有 KinImu 数据时间戳都 > lidar_end_time_，说明 LiDAR 帧已过时，必须丢弃。
        if (measure_.kin_imus_.empty()) {
            LOG(WARNING) << "[SyncPackage] No KinImu data collected before lidar_end_time="
                         << std::fixed << std::setprecision(6) << lidar_end_time_
                         << ", oldest KinImu in cache is newer. Dropping stale lidar frame.";
            lidar_cache_.pop_front();
            lidar_push_ = false;
            // 数据中断检测：累计连续丢弃帧数
            gap_consecutive_drop_count_++;
            if (gap_consecutive_drop_count_ >= gap_drop_thresh_ && !gap_detected_) {
                gap_detected_ = true;
                LOG(WARNING) << "[SyncPackage] 数据中断检测: 连续丢弃 " << gap_consecutive_drop_count_
                             << " 帧 (阈值=" << gap_drop_thresh_
                             << "), lidar_end_time=" << std::fixed << std::setprecision(6) << lidar_end_time_;
            }
            return false;
        }
        // 成功同步一帧：检查是否需要标记中断恢复
        if (gap_detected_) {
            measure_.gap_recovered = true;
            measure_.gap_drop_count = gap_consecutive_drop_count_;
            LOG(INFO) << "[SyncPackage] 数据中断恢复: 连续丢弃 " << gap_consecutive_drop_count_
                      << " 帧后成功同步, 将触发地图补充";
            gap_detected_ = false;
            gap_consecutive_drop_count_ = 0;
        } else {
            gap_consecutive_drop_count_ = 0;  // 单帧偶发丢弃不触发
        }
        lidar_cache_.pop_front();
        lidar_push_ = false;
        
        static int sync_count = 0;
        if (sync_count < 5) {
            LOG(INFO) << "[SyncPackage] Synced! kin_imus_count=" << measure_.kin_imus_.size();
            sync_count++;
        }
        return true;
    }
    return false;
}

void RosInterface::publishOdomTFPath(double end_time) {
    auto ros_time = rclcpp::Time(static_cast<uint64_t>(end_time * 1e9));

    // Odometry
    odom_world_.header.stamp = ros_time;
    odom_world_.pose.pose.position.x = kilo_->getPos()(0);
    odom_world_.pose.pose.position.y = kilo_->getPos()(1);
    odom_world_.pose.pose.position.z = kilo_->getPos()(2);
    q_eigen_ = Eigen::Quaterniond(kilo_->getRot());
    odom_world_.pose.pose.orientation.w = q_eigen_.w();
    odom_world_.pose.pose.orientation.x = q_eigen_.x();
    odom_world_.pose.pose.orientation.y = q_eigen_.y();
    odom_world_.pose.pose.orientation.z = q_eigen_.z();
    pub_odom_world_->publish(odom_world_);

    // TF
    geometry_msgs::msg::TransformStamped t;
    t.header.stamp = ros_time;
    t.header.frame_id = "camera_init";
    t.child_frame_id = "base_link";
    t.transform.translation.x = odom_world_.pose.pose.position.x;
    t.transform.translation.y = odom_world_.pose.pose.position.y;
    t.transform.translation.z = odom_world_.pose.pose.position.z;
    t.transform.rotation = odom_world_.pose.pose.orientation;
    tf_br_->sendTransform(t);

    // Path（每帧追加数据，但按跳帧间隔发布）
    pose_path_.header.stamp = ros_time;
    pose_path_.pose = odom_world_.pose.pose;
    path_world_.poses.push_back(pose_path_);
    if (pub_path_skip_frames_ <= 1 || frame_count_ % pub_path_skip_frames_ == 0) {
        pub_path_->publish(path_world_);
    }
}

void RosInterface::publishPointcloudWorld(double end_time) {
    sensor_msgs::msg::PointCloud2 pcl_msg;
    pcl::toROSMsg(*cloud_down_world_, pcl_msg);
    pcl_msg.header.stamp = rclcpp::Time(static_cast<uint64_t>(end_time * 1e9));
    pcl_msg.header.frame_id = "camera_init";
    pub_pointcloud_world_->publish(pcl_msg);
}

void RosInterface::publishPointcloudBody(double end_time) {
    if (cloud_down_body_ && !cloud_down_body_->points.empty()) {
        sensor_msgs::msg::PointCloud2 pcl_msg;
        pcl::toROSMsg(*cloud_down_body_, pcl_msg);
        pcl_msg.header.stamp = rclcpp::Time(static_cast<uint64_t>(end_time * 1e9));
        pcl_msg.header.frame_id = "base_link";
        pub_pointcloud_body_->publish(pcl_msg);
    }
}

void RosInterface::runReset() {
    cloud_raw_.reset(new PointCloudType());
    cloud_down_body_.reset(new PointCloudType());
    cloud_down_world_.reset(new PointCloudType());
    success_pts_size = 0;
}

void RosInterface::run() {
    if (!this->syncPackage()) return;
    this->runReset();

    cloud_raw_ = measure_.lidar_scan_.cloud_;
    double end_time = measure_.lidar_scan_.lidar_end_time_;
    
    if (!kilo_->process(measure_, cloud_down_body_, cloud_down_world_, success_pts_size)) {
        RCLCPP_WARN(this->get_logger(), "KILO processing failed");
        return;
    }

#ifdef HAS_GTSAM
    // 检查并应用回环修正量到前端 ESKF 状态
    if (loop_closure_enable_ && loop_closure_handler_) {
        LoopCorrection correction = loop_closure_handler_->consumeCorrection();
        if (correction.valid) {
            // 获取最近 N 帧关键帧用于多帧地图重建
            auto recent_kfs = loop_closure_handler_->getRecentKeyframes(
                static_cast<size_t>(loop_rebuild_keyframe_num_));
            kilo_->applyLoopCorrection(correction, cloud_down_body_, recent_kfs);
            RCLCPP_INFO(this->get_logger(),
                        "Loop correction applied: delta_pos=%.4f m, max_correction=%.4f m",
                        correction.delta_pos.norm(), correction.max_correction);

            // 同步更新历史轨迹路径：对 path_world_.poses 中的所有历史点执行左乘 delta 变换
            if (!path_world_.poses.empty()) {
                const Eigen::Matrix3d& delta_rot = correction.delta_rot;
                const Eigen::Vector3d& delta_pos = correction.delta_pos;
                const Eigen::Quaterniond delta_q(delta_rot);

                for (auto& pose_stamped : path_world_.poses) {
                    // 提取旧位置
                    Eigen::Vector3d old_pos(pose_stamped.pose.position.x,
                                            pose_stamped.pose.position.y,
                                            pose_stamped.pose.position.z);
                    // 左乘修正：new_pos = delta_rot * old_pos + delta_pos
                    Eigen::Vector3d new_pos = delta_rot * old_pos + delta_pos;
                    pose_stamped.pose.position.x = new_pos.x();
                    pose_stamped.pose.position.y = new_pos.y();
                    pose_stamped.pose.position.z = new_pos.z();

                    // 提取旧姿态
                    Eigen::Quaterniond old_rot(pose_stamped.pose.orientation.w,
                                              pose_stamped.pose.orientation.x,
                                              pose_stamped.pose.orientation.y,
                                              pose_stamped.pose.orientation.z);
                    // 左乘修正：new_rot = delta_rot * old_rot
                    Eigen::Quaterniond new_rot = (delta_q * old_rot).normalized();
                    pose_stamped.pose.orientation.w = new_rot.w();
                    pose_stamped.pose.orientation.x = new_rot.x();
                    pose_stamped.pose.orientation.y = new_rot.y();
                    pose_stamped.pose.orientation.z = new_rot.z();
                }
                LOG(INFO) << "\033[36m[RosInterface] 历史轨迹路径已同步修正: "
                          << path_world_.poses.size() << " 个路径点\033[0m";
            }

            // 使用修正后的 ESKF 位姿重新变换 cloud_down_world_
            // 确保后续发布和保存的点云使用最新位姿，并复用 KILO 内部统一的外参变换逻辑
            if (cloud_down_body_ && !cloud_down_body_->empty()) {
                kilo_->transformLidarCloudToWorld(cloud_down_body_, cloud_down_world_);
                LOG(INFO) << "[RosInterface] 已使用回环修正后的位姿重新变换当前帧点云";
            }

            // 同步修正已保存/缓存的点云和轨迹数据
            // PLY：修正 global_map_ 中所有已累积的历史点 + 队列中待消费的帧
            // PCD：修正 buffer_ 中尚未写入磁盘的点 + 队列中待消费的帧（已写入磁盘的文件不修正）
            // 轨迹：修正所有已写入的轨迹点并重写文件
            const Eigen::Matrix3d& delta_rot = correction.delta_rot;
            const Eigen::Vector3d& delta_pos = correction.delta_pos;
            if (ply_saver_) {
                ply_saver_->applyCorrection(delta_rot, delta_pos);
            }
            if (traj_saver_) {
                traj_saver_->applyCorrection(delta_rot, delta_pos);
            }

            // 通知在线地形提取处理器重建高程图
            if (terrain_online_processor_) {
                terrain_online_processor_->onLoopClosure();
            }
        }
    }
#endif

    RCLCPP_DEBUG(this->get_logger(), "pcl raw size: %zu  pcl down size: %zu",
                 cloud_raw_->points.size(), cloud_down_body_->points.size());
    RCLCPP_DEBUG(this->get_logger(), "useful pcl percent: %.2f %%",
                 100.0 * static_cast<double>(success_pts_size) / cloud_down_body_->points.size());

    Timer::measure("ROS Publish", [&, this]() {
        this->publishOdomTFPath(end_time);

        // 点云发布跳帧控制：按配置的间隔发布，减少序列化和带宽开销
        if (pub_cloud_skip_frames_ <= 1 || frame_count_ % pub_cloud_skip_frames_ == 0) {
            this->publishPointcloudWorld(end_time);
            this->publishPointcloudBody(end_time);
        }
    });

    frame_count_++;

    if (traj_saver_) {
        double t = end_time;
        Eigen::Matrix3d rot = kilo_->getRot();
        Eigen::Vector3d pos = kilo_->getPos();
        if (async_io_worker_) {
            async_io_worker_->submit([this, t, rot, pos]() {
                traj_saver_->write(t, rot, pos);
            });
        } else {
            traj_saver_->write(t, rot, pos);
        }
    }
    if (ply_saver_) {
        // 【双重修正修复】深拷贝点云，原理同上
        CloudPtr cloud_copy(new PointCloudType(*cloud_down_world_));
        if (async_io_worker_) {
            async_io_worker_->submit([this, cloud_copy]() {
                ply_saver_->save(cloud_copy);
            });
        } else {
            ply_saver_->save(cloud_copy);
        }
    }

    // 在线地形提取：将当前帧 body 坐标系点云和位姿提交给在线处理器
    if (terrain_online_processor_ && cloud_down_body_ && !cloud_down_body_->empty()) {
        Eigen::Isometry3d current_pose = Eigen::Isometry3d::Identity();
        current_pose.linear() = kilo_->getRot();
        current_pose.translation() = kilo_->getPos();
        // 深拷贝点云，避免与 SLAM 主循环的 runReset() 产生数据竞争
        CloudPtr cloud_body_copy = std::make_shared<PointCloudType>(*cloud_down_body_);
        terrain_online_processor_->processFrame(cloud_body_copy, current_pose, end_time);
    }

#ifdef HAS_GTSAM
    // 将当前帧数据推送给回环检测线程
    // 【调用顺序保证】此处在 consumeCorrection() + applyLoopCorrection() 之后执行，
    //   因此 getRot()/getPos() 返回的是已包含回环修正的位姿，cloud_down_world_ 也已重新变换。
    //   cloud_local_for_loop 由 body→IMU 刚体变换生成，不依赖世界坐标系位姿，不受回环修正影响。
    // 深拷贝点云，避免回环线程与前端共享同一块 PCL 点云内存（runReset() 会重置 cloud_down_world_）
    if (loop_closure_enable_ && loop_closure_handler_) {
        // 前置检查：cloud_down_body_ 为空时跳过整个推送流程
        // 根因：初始化阶段 cloud_down_body_ 尚未被正确填充，若此时推送会导致
        //       关键帧 ID=0 的 cloud_local 为空，后续位姿图优化无法重新变换该帧的 cloud_world
        if (!cloud_down_body_ || cloud_down_body_->empty()) {
            LOG(WARNING) << "\033[33m[RosInterface] cloud_down_body_ 为空，跳过回环关键帧推送\033[0m";
        } else {

        Eigen::Isometry3d current_pose = Eigen::Isometry3d::Identity();
        current_pose.linear() = kilo_->getRot();
        current_pose.translation() = kilo_->getPos();

        // 前端预筛选：运动量不足时跳过点云拷贝和队列推送，大幅减少 CPU 开销
        bool should_push = true;
        if (has_loop_push_pose_) {
            double dist = (current_pose.translation() - last_loop_push_pose_.translation()).norm();
            Eigen::Matrix3d delta_rot = last_loop_push_pose_.rotation().transpose() * current_pose.rotation();
            double trace = std::min(3.0, std::max(-1.0, delta_rot.trace()));
            double angle = std::acos((trace - 1.0) / 2.0);
            should_push = (dist >= loop_push_dist_thresh_ || angle >= loop_push_angle_thresh_);
        }

        if (should_push) {
            // 优先使用 cloud_raw_（LiDAR 预处理后、VoxelMap 降采样前的原始点云），
            // 使关键帧点云密度由 keyframe_cloud_voxel_size 独立控制，不受 VoxelMap 配准参数约束。
            // 深拷贝避免与 KILO 主循环产生数据竞争（runReset() 会重置 cloud_raw_）。
            CloudPtr cloud_src;
            bool using_raw = false;
            if (cloud_raw_ && !cloud_raw_->empty()) {
                cloud_src = std::make_shared<PointCloudType>(*cloud_raw_);
                using_raw = true;
            } else {
                // 回退：cloud_raw_ 为空时使用 cloud_down_body_（已经过 0.5m 降采样）
                LOG(WARNING) << "\033[33m[RosInterface] cloud_raw_ 为空，回退使用 cloud_down_body_ 推送关键帧\033[0m";
                cloud_src = std::make_shared<PointCloudType>(*cloud_down_body_);
            }

            // 生成 IMU/body 局部坐标系点云（LiDAR→IMU 刚体变换）
            CloudPtr cloud_local_for_loop = std::make_shared<PointCloudType>();
            kilo_->transformLidarCloudToImu(cloud_src, cloud_local_for_loop);

            // 生成世界坐标系点云（LiDAR→World 刚体变换，使用当前 ESKF 状态）
            CloudPtr cloud_for_loop = std::make_shared<PointCloudType>();
            kilo_->transformLidarCloudToWorld(cloud_src, cloud_for_loop);

            // 可选：为地形提取保存未降采样的原始局部点云
            // 仅在 terrain_ply_saver_ 启用时生成，避免不必要的内存开销
            // 当 using_raw=true 时，cloud_local_for_loop 已经是 cloud_raw_ 的 LiDAR→IMU 变换结果，
            // 直接深拷贝即可，无需重复变换
            CloudPtr cloud_raw_local_for_terrain = nullptr;
            if (terrain_ply_saver_ && using_raw && cloud_local_for_loop && !cloud_local_for_loop->empty()) {
                cloud_raw_local_for_terrain = std::make_shared<PointCloudType>(*cloud_local_for_loop);
            }

            if (cloud_local_for_loop->empty()) {
                LOG(WARNING) << "[RosInterface] 回环局部点云为空，跳过本帧推送（避免无效关键帧进入回环检测）";
            } else {
                if (!has_loop_push_pose_) {
                    size_t raw_local_pts = cloud_raw_local_for_terrain ? cloud_raw_local_for_terrain->points.size() : 0;
                    size_t local_pts = cloud_local_for_loop->points.size();
                    LOG(INFO) << "\033[32m[RosInterface] 首次推送回环关键帧，"
                              << (using_raw ? "使用 cloud_raw_" : "回退使用 cloud_down_body_")
                              << "，cloud_raw 点数=" << (cloud_raw_ ? cloud_raw_->points.size() : 0)
                              << ", cloud_local 点数=" << local_pts
                              << (cloud_raw_local_for_terrain ? ", cloud_raw_local 点数=" + std::to_string(raw_local_pts) : "")
                              << "\033[0m";
                    // 验证 cloud_raw_local 是否确实是未降采样的原始点云
                    // 注意：此时 cloud_local_for_loop 尚未经过 downsampleKeyframeCloud()，
                    // 两者点数应相同（都是原始 body 坐标系点云）。
                    // 真正的对比应在 KeyframeManager 存储后进行（cloud_local 被降采样，cloud_raw_local 不降采样）。
                    if (cloud_raw_local_for_terrain && raw_local_pts == local_pts) {
                        LOG(INFO) << "[RosInterface] cloud_raw_local 与 cloud_local 点数相同 ("
                                  << raw_local_pts << ")，这是预期行为（pushKeyframe 内部会对 cloud_local 降采样）";
                    }
                }
                loop_closure_handler_->pushKeyframe(end_time, current_pose, cloud_for_loop,
                                                     cloud_local_for_loop, cloud_raw_local_for_terrain);
                last_loop_push_pose_ = current_pose;
                has_loop_push_pose_ = true;
            }
        }

        } // else: cloud_down_body_ 非空

        // 发布回环可视化标记（独立于关键帧推送，始终执行）
        this->publishLoopMarkers();
    }
#endif
}

void RosInterface::publishLoopMarkers() {
#ifdef HAS_GTSAM
    if (!loop_closure_handler_) return;

    visualization_msgs::msg::MarkerArray marker_array;
    auto stamp = this->get_clock()->now();

    // ======== 清除所有旧 Marker，防止滑窗淘汰后残留 ========
    {
        visualization_msgs::msg::Marker delete_all;
        delete_all.header.frame_id = "camera_init";
        delete_all.header.stamp = stamp;
        delete_all.action = visualization_msgs::msg::Marker::DELETEALL;
        marker_array.markers.push_back(delete_all);
    }

    // ======== 关键帧蓝色圆点 + 序号标注 ========
    auto kf_id_positions = loop_closure_handler_->getAllKeyframeIdPositions();
    for (size_t i = 0; i < kf_id_positions.size(); ++i) {
        const auto& [kf_id, kf_pos] = kf_id_positions[i];

        // 蓝色球体
        visualization_msgs::msg::Marker sphere;
        sphere.header.frame_id = "camera_init";
        sphere.header.stamp = stamp;
        sphere.ns = "keyframe_markers";
        sphere.id = static_cast<int>(i);
        sphere.type = visualization_msgs::msg::Marker::SPHERE;
        sphere.action = visualization_msgs::msg::Marker::ADD;
        sphere.pose.position.x = kf_pos.x();
        sphere.pose.position.y = kf_pos.y();
        sphere.pose.position.z = kf_pos.z();
        sphere.pose.orientation.w = 1.0;
        sphere.scale.x = 0.12;
        sphere.scale.y = 0.12;
        sphere.scale.z = 0.12;
        sphere.color.r = 0.0f;
        sphere.color.g = 0.4f;
        sphere.color.b = 1.0f;
        sphere.color.a = 0.9f;
        marker_array.markers.push_back(sphere);

        // 序号文本标注（位于球体上方）
        visualization_msgs::msg::Marker text;
        text.header.frame_id = "camera_init";
        text.header.stamp = stamp;
        text.ns = "keyframe_id_texts";
        text.id = static_cast<int>(i);
        text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text.action = visualization_msgs::msg::Marker::ADD;
        text.pose.position.x = kf_pos.x();
        text.pose.position.y = kf_pos.y();
        text.pose.position.z = kf_pos.z() + 0.2;  // 文本位于球体上方 0.2m
        text.pose.orientation.w = 1.0;
        text.scale.z = 0.15;  // 文本字号
        text.color.r = 1.0f;
        text.color.g = 1.0f;
        text.color.b = 1.0f;
        text.color.a = 0.9f;
        text.text = std::to_string(kf_id);
        marker_array.markers.push_back(text);
    }

    // ======== 回环边可视化 ========
    auto edges = loop_closure_handler_->getLoopEdgesWithPose();

    // 回环边 Marker ID 偏移量，避免与关键帧圆点 ID 冲突
    const int edge_id_offset = 10000;

    for (size_t i = 0; i < edges.size(); ++i) {
        geometry_msgs::msg::Point p1, p2;
        p1.x = edges[i].from_pos.x();
        p1.y = edges[i].from_pos.y();
        p1.z = edges[i].from_pos.z();
        p2.x = edges[i].to_pos.x();
        p2.y = edges[i].to_pos.y();
        p2.z = edges[i].to_pos.z();

        // 黄色连线 Marker (LINE_STRIP)，连接匹配的两个关键帧
        visualization_msgs::msg::Marker line;
        line.header.frame_id = "camera_init";
        line.header.stamp = stamp;
        line.ns = "loop_closure_lines";
        line.id = edge_id_offset + static_cast<int>(i);
        line.type = visualization_msgs::msg::Marker::LINE_STRIP;
        line.action = visualization_msgs::msg::Marker::ADD;
        line.scale.x = 0.1;  // 线宽
        line.color.r = 1.0f;
        line.color.g = 1.0f;
        line.color.b = 0.0f;
        line.color.a = 0.8f;
        line.points.push_back(p1);
        line.points.push_back(p2);
        marker_array.markers.push_back(line);
    }

    if (!marker_array.markers.empty()) {
        pub_loop_markers_->publish(marker_array);
    }
#endif
}

}  // namespace legkilo