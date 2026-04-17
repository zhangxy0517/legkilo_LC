#include "core/slam/KILO.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <thread>
#include <utility>
#include <rclcpp/rclcpp.hpp>
#include "common/math_utils.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include "common/glog_utils.hpp"
#include "common/timer_utils.hpp"
#include "common/yaml_helper.hpp"
#include "core/slam/eskf.h"
#include "core/slam/voxel_map.h"
#include "preprocess/state_initial.hpp"
#include "core/loop_closure/keyframe_manager.h"

#ifdef HAS_GTSAM
#include "core/loop_closure/loop_closure_handler.h"
#endif

namespace legkilo {

namespace {
inline bool time_list(PointType& x, PointType& y) { return (x.curvature < y.curvature); }
}  // namespace

KILO::KILO(const std::string& config_file) {
#ifdef _OPENMP
    // 保留 2 个核心给前端主线程和回环检测线程，其余用于 OpenMP 并行
    int num_threads = std::max(1, omp_get_max_threads() - 2);
    omp_set_num_threads(num_threads);
    LOG(INFO) << "[KILO] OpenMP 已启用，使用 " << num_threads << " 个线程（总核心数: " << omp_get_max_threads() + 2 << "）";
#endif
    initializeFromYaml(config_file);
}
KILO::~KILO() = default;

void KILO::initializeFromYaml(const std::string& config_file) {
    YamlHelper yaml_helper(config_file);

    // Mode
    imu_mode_only_ = yaml_helper.get<bool>("only_imu_use", true);

    // ESKF
    ESKF::Config eskf_config;
    eskf_config.vel_process_cov = yaml_helper.get<double>("vel_process_cov");
    eskf_config.imu_acc_process_cov = yaml_helper.get<double>("imu_acc_process_cov");
    eskf_config.imu_gyr_process_cov = yaml_helper.get<double>("imu_gyr_process_cov");
    eskf_config.acc_bias_process_cov = yaml_helper.get<double>("acc_bias_process_cov");
    eskf_config.gyr_bias_process_cov = yaml_helper.get<double>("gyr_bias_process_cov");
    eskf_config.kin_bias_process_cov = yaml_helper.get<double>("kin_bias_process_cov");
    eskf_config.contact_process_cov = yaml_helper.get<double>("contact_process_cov");
    eskf_config.imu_acc_meas_noise = yaml_helper.get<double>("imu_acc_meas_noise");
    eskf_config.imu_acc_z_meas_noise = yaml_helper.get<double>("imu_acc_z_meas_noise");
    eskf_config.imu_gyr_meas_noise = yaml_helper.get<double>("imu_gyr_meas_noise");
    eskf_config.kin_meas_noise = yaml_helper.get<double>("kin_meas_noise");
    eskf_config.chd_meas_noise = yaml_helper.get<double>("chd_meas_noise");
    eskf_config.contact_meas_noise = yaml_helper.get<double>("contact_meas_noise");
    eskf_config.lidar_point_meas_ratio = yaml_helper.get<double>("lidar_point_meas_ratio");
    eskf_ = std::make_unique<ESKF>(eskf_config);

    // Init method
    gravity_ = yaml_helper.get<double>("gravity", 9.81);
    if (imu_mode_only_) {
        state_initial_ = std::make_unique<StateInitialByImu>(gravity_);
    } else {
        state_initial_ = std::make_unique<StateInitialByKinImu>(gravity_);
    }

    // Voxel map
    VoxelMapConfig voxel_map_config;
    voxel_map_config.is_pub_plane_map_ = yaml_helper.get<bool>("pub_plane_en");
    voxel_map_config.max_layer_ = yaml_helper.get<int>("max_layer");
    voxel_map_config.max_voxel_size_ = yaml_helper.get<double>("voxel_size");
    voxel_map_config.planner_threshold_ = yaml_helper.get<double>("min_eigen_value");
    voxel_map_config.sigma_num_ = yaml_helper.get<double>("sigma_num");
    voxel_map_config.beam_err_ = yaml_helper.get<double>("beam_err");
    voxel_map_config.dept_err_ = yaml_helper.get<double>("dept_err");
    voxel_map_config.layer_init_num_ = yaml_helper.get<std::vector<int>>("layer_init_num");
    voxel_map_config.max_points_num_ = yaml_helper.get<int>("max_points_num");
    voxel_map_config.map_sliding_en = yaml_helper.get<bool>("map_sliding_en");
    voxel_map_config.half_map_size = yaml_helper.get<int>("half_map_size");
    voxel_map_config.sliding_thresh = yaml_helper.get<double>("sliding_thresh");
    map_manager_ = std::make_unique<VoxelMapManager>(voxel_map_config);

    // Extrinsic
    std::vector<double> ext_t = yaml_helper.get<std::vector<double>>("extrinsic_T");
    std::vector<double> ext_R = yaml_helper.get<std::vector<double>>("extrinsic_R");
    ext_rot_ << MAT_FROM_ARRAY(ext_R);
    ext_t_ << VEC_FROM_ARRAY(ext_t);
    map_manager_->extT_ = ext_t_;
    map_manager_->extR_ = ext_rot_;

    // Downsample
    float voxel_grid_resolution = yaml_helper.get<float>("voxel_grid_resolution");
    voxel_grid_.setLeafSize(voxel_grid_resolution, voxel_grid_resolution, voxel_grid_resolution);

    // 数据中断恢复参数
    gap_recovery_rebuild_enable_ = yaml_helper.get<bool>("gap_recovery_rebuild_enable", true);
    gap_recovery_success_ratio_ = yaml_helper.get<double>("gap_recovery_success_ratio", 0.3);
    gap_recovery_monitor_frames_ = yaml_helper.get<int>("gap_recovery_monitor_frames", 5);
    gap_recovery_max_retries_ = yaml_helper.get<int>("gap_recovery_max_retries", 1);
}

Vec3D KILO::getPos() const { return eskf_->getPos(); }
Mat3D KILO::getRot() const { return eskf_->getRot(); }

void KILO::applyLoopCorrection(const LoopCorrection& correction, const CloudPtr& cloud_down_body,
                               const std::vector<Keyframe>& recent_keyframes) {
    if (!correction.valid) return;

    // 修正量阈值检查：平移 < 1e-4 m 且旋转 < 1e-4 rad 时跳过，避免数值噪声
    double trans_norm = correction.delta_pos.norm();
    Eigen::AngleAxisd aa(correction.delta_rot);
    double rot_angle = std::abs(aa.angle());
    if (trans_norm < 1e-4 && rot_angle < 1e-4) {
        LOG(INFO) << "[KILO] 回环修正量过小，跳过应用: "
                  << "平移=" << trans_norm << " m, 旋转=" << rot_angle << " rad";
        return;
    }

    // 1. 应用位姿修正量到 ESKF 状态
    //    delta = T_new * T_old^{-1}，即全局左乘修正
    //    new_pos = delta_rot * old_pos + delta_pos
    //    new_rot = delta_rot * old_rot
    //    new_vel = delta_rot * old_vel （速度在世界坐标系下表达，需随旋转修正同步旋转）
    //    new_grav = delta_rot * old_grav （重力向量在世界坐标系下表达，需随旋转修正同步旋转）
    State& state = eskf_->state();
    state.pos_ = correction.delta_rot * state.pos_ + correction.delta_pos;
    state.rot_ = correction.delta_rot * state.rot_;
    state.vel_ = correction.delta_rot * state.vel_;

    // 1.1 同步旋转重力向量，确保 IMU 预测中重力补偿方向与修正后的坐标系一致
    double grav_norm_before = state.grav_.norm();
    state.grav_ = correction.delta_rot * state.grav_;
    double grav_norm_after = state.grav_.norm();

    // 1.2 防御性兜底：立即执行重力约束检查，防止异常重力状态持续多帧
    eskf_->enforceGravityConstraint();

    double grav_norm_corrected = state.grav_.norm();
    double grav_change_ratio = std::abs(grav_norm_after - grav_norm_before) / grav_norm_before;
    if (grav_change_ratio > 0.01) {
        LOG(WARNING) << "[KILO] 重力向量模长异常变化: "
                     << "修正前模长=" << grav_norm_before
                     << ", 旋转后模长=" << grav_norm_after
                     << ", 约束后模长=" << grav_norm_corrected
                     << ", 模长变化=" << std::abs(grav_norm_after - grav_norm_before)
                     << " (" << grav_change_ratio * 100.0 << "%)";
    } else {
        LOG(INFO) << "[KILO] 重力向量已同步旋转: "
                  << "修正前模长=" << grav_norm_before
                  << ", 修正后模长=" << grav_norm_after
                  << ", 模长变化=" << std::abs(grav_norm_after - grav_norm_before);
    }

    // 2. 缩小位置和旋转的协方差，反映回环约束带来的确定性提升
    constexpr double kCovShrinkFactor = 0.5;  // 协方差缩小为原来的 50%
    const double s = std::sqrt(kCovShrinkFactor);  // 行列缩放因子
    StateCov& cov = eskf_->cov();
    cov.block<6, 6>(0, 0) *= kCovShrinkFactor;
    cov.block<6, DIM_STATE - 6>(0, 6) *= s;
    cov.block<DIM_STATE - 6, 6>(6, 0) *= s;

    // 3. 协方差下限钳位
    for (int i = 0; i < 3; ++i) {
        if (cov(i, i) < 1e-4) cov(i, i) = 1e-4;
    }
    for (int i = 3; i < 6; ++i) {
        if (cov(i, i) < 0.01) cov(i, i) = 0.01;
    }

    LOG(INFO) << "[KILO] 回环修正已应用: "
              << "平移修正=" << correction.delta_pos.transpose()
              << " (模长=" << correction.delta_pos.norm() << " m)"
              << ", 最大修正=" << correction.max_correction << " m";

    // 4. 体素地图清空与重建：使修正后的位姿与地图保持一致
    if (init_flag_) {
        LOG(WARNING) << "[KILO] 初始化阶段收到回环修正，跳过地图重建";
        return;
    }

    // 4.1 清空旧地图
    int cleared_voxels = map_manager_->clearMap();

    // 4.2 使用多帧关键帧点云重建地图
    Eigen::Matrix3d rot_cov = eskf_->getRotCov();
    Eigen::Matrix3d pos_cov = eskf_->getPosCov();

    // 收集有效的关键帧点云数据
    std::vector<std::pair<CloudPtr, Eigen::Isometry3d>> frames;
    for (const auto& kf : recent_keyframes) {
        if (kf.cloud_local && !kf.cloud_local->empty()) {
            frames.emplace_back(kf.cloud_local, kf.pose);
        }
    }

    if (!frames.empty()) {
        // 使用多帧关键帧点云重建
        map_manager_->rebuildFromMultipleFrames(frames, rot_cov, pos_cov);

        LOG(INFO) << "[KILO] 多帧地图重建完成: 清空体素=" << cleared_voxels
                  << ", 使用关键帧数=" << frames.size()
                  << ", 重建后体素数=" << map_manager_->voxel_map_.size();
    } else if (cloud_down_body && !cloud_down_body->empty()) {
        // 回退：仅使用当前帧点云重建
        LOG(WARNING) << "[KILO] 关键帧点云均为空，回退使用当前帧点云重建";
        Eigen::Matrix3d rot = eskf_->getRot();
        Eigen::Vector3d pos = eskf_->getPos();
        map_manager_->rebuildFromCloud(cloud_down_body, rot, pos, rot_cov, pos_cov);

        LOG(INFO) << "[KILO] 单帧地图重建完成: 清空体素=" << cleared_voxels
                  << ", 重建点云大小=" << cloud_down_body->size()
                  << ", 重建后体素数=" << map_manager_->voxel_map_.size();
    } else {
        LOG(WARNING) << "[KILO] 回环修正后无可用点云，跳过地图重建";
    }

    // 4.3 更新滑窗位置，避免下一帧 mapSliding() 因位姿跳变而误删体素
    Eigen::Vector3d pos = eskf_->getPos();
    map_manager_->position_last_ = pos;
    map_manager_->last_slide_position = pos;
}

void KILO::transformLidarCloudToWorld(const CloudPtr& cloud_lidar, CloudPtr& cloud_world) const {
    if (!cloud_world) {
        cloud_world.reset(new PointCloudType());
    }
    cloud_world->clear();

    if (!cloud_lidar || cloud_lidar->empty()) {
        return;
    }

    cloud_world->points.resize(cloud_lidar->points.size());
    for (size_t i = 0; i < cloud_lidar->points.size(); ++i) {
        pointLidarToWorld(cloud_lidar->points[i], cloud_world->points[i]);
    }
}

void KILO::transformLidarCloudToImu(const CloudPtr& cloud_lidar, CloudPtr& cloud_imu) const {
    if (!cloud_imu) {
        cloud_imu.reset(new PointCloudType());
    }
    cloud_imu->clear();

    if (!cloud_lidar || cloud_lidar->empty()) {
        return;
    }

    cloud_imu->points.resize(cloud_lidar->points.size());
    for (size_t i = 0; i < cloud_lidar->points.size(); ++i) {
        const auto& pt_in = cloud_lidar->points[i];
        auto& pt_out = cloud_imu->points[i];

        Eigen::Vector3d pt_lidar(pt_in.x, pt_in.y, pt_in.z);
        Eigen::Vector3d pt_imu = ext_rot_ * pt_lidar + ext_t_;
        pt_out.x = static_cast<float>(pt_imu.x());
        pt_out.y = static_cast<float>(pt_imu.y());
        pt_out.z = static_cast<float>(pt_imu.z());
        pt_out.intensity = pt_in.intensity;
        pt_out.curvature = pt_in.curvature;

        Eigen::Vector3d n_lidar(pt_in.normal_x, pt_in.normal_y, pt_in.normal_z);
        Eigen::Vector3d n_imu = ext_rot_ * n_lidar;
        pt_out.normal_x = static_cast<float>(n_imu.x());
        pt_out.normal_y = static_cast<float>(n_imu.y());
        pt_out.normal_z = static_cast<float>(n_imu.z());
    }
}

void KILO::cloudLidarToWorld(const CloudPtr& cloud_lidar, CloudPtr& cloud_world) {
    cloud_world->clear();
    cloud_world->points.resize(cloud_lidar->points.size());
    for (size_t i = 0; i < cloud_lidar->points.size(); ++i) {
        pointLidarToWorld(cloud_lidar->points[i], cloud_world->points[i]);
    }
}

inline void KILO::pointLidarToWorld(const PointType& point_lidar, PointType& point_world) const {
    Eigen::Vector3d pt_lidar(point_lidar.x, point_lidar.y, point_lidar.z);
    Eigen::Vector3d pt_imu = ext_rot_ * pt_lidar + ext_t_;
    Eigen::Vector3d pt_world = eskf_->getRot() * pt_imu + eskf_->getPos();

    point_world.x = static_cast<float>(pt_world(0));
    point_world.y = static_cast<float>(pt_world(1));
    point_world.z = static_cast<float>(pt_world(2));
    point_world.intensity = point_lidar.intensity;
    // 法向量旋转到世界坐标系
    Eigen::Vector3d n_lidar(point_lidar.normal_x, point_lidar.normal_y, point_lidar.normal_z);
    Eigen::Vector3d n_world = eskf_->getRot() * ext_rot_ * n_lidar;
    point_world.normal_x = static_cast<float>(n_world(0));
    point_world.normal_y = static_cast<float>(n_world(1));
    point_world.normal_z = static_cast<float>(n_world(2));
    point_world.curvature = point_lidar.curvature;  // 保留曲率
}

bool KILO::predictUpdatePoint(double current_time, size_t idx_i, size_t idx_j, const PointCloudType& cloud_down_body,
                              PointCloudType& cloud_down_world, size_t& success_pts_size_out) {
    // 1) Predict state
    double dt_cov = current_time - last_state_update_time_;
    eskf_->predict(dt_cov, false, true);
    double dt = current_time - last_state_predict_time_;
    eskf_->predict(dt, true, false);
    last_state_predict_time_ = current_time;

    // 2) Residuals
    size_t points_size = idx_j - idx_i;
    std::vector<PointToPlane> ptpl_list;
    std::vector<pointWithVar> pv_list(points_size);
    ptpl_list.reserve(points_size);
    for (size_t i = 0; i < points_size; ++i) {
        PointType const& cur_pt = cloud_down_body.points[i + idx_i];

        // 2.1 point var(body and world) compute
        pointWithVar& cur_pt_var = pv_list[i];
        cur_pt_var.point_b << cur_pt.x, cur_pt.y, cur_pt.z;
        cur_pt_var.point_i = ext_rot_ * cur_pt_var.point_b + ext_t_;
        cur_pt_var.point_w = eskf_->getRot() * cur_pt_var.point_i + eskf_->getPos();
        cloud_down_world.points[idx_i + i].x = cur_pt_var.point_w(0);
        cloud_down_world.points[idx_i + i].y = cur_pt_var.point_w(1);
        cloud_down_world.points[idx_i + i].z = cur_pt_var.point_w(2);
        cloud_down_world.points[idx_i + i].intensity = cur_pt.intensity;  // 保留原始强度值
        // 法向量旋转到世界坐标系
        Eigen::Vector3d n_body(cur_pt.normal_x, cur_pt.normal_y, cur_pt.normal_z);
        Eigen::Vector3d n_world = eskf_->getRot() * ext_rot_ * n_body;
        cloud_down_world.points[idx_i + i].normal_x = static_cast<float>(n_world(0));
        cloud_down_world.points[idx_i + i].normal_y = static_cast<float>(n_world(1));
        cloud_down_world.points[idx_i + i].normal_z = static_cast<float>(n_world(2));
        cloud_down_world.points[idx_i + i].curvature = cur_pt.curvature;  // 保留曲率
        calcBodyCov(cur_pt_var.point_b, map_manager_->config_setting_.dept_err_,
                    map_manager_->config_setting_.beam_err_, cur_pt_var.body_var);
        cur_pt_var.point_crossmat << SKEW_SYM_MATRIX(cur_pt_var.point_i);
        Mat3D rot_extR = eskf_->getRot() * ext_rot_;
        Mat3D rot_crossmat = eskf_->getRot() * cur_pt_var.point_crossmat;
        cur_pt_var.var = rot_extR * cur_pt_var.body_var * rot_extR.transpose() +
                         rot_crossmat * eskf_->getRotCov() * rot_crossmat.transpose() + eskf_->getPosCov();

        // 2.2 residual
        float loc_xyz[3];
        for (int j = 0; j < 3; j++) {
            loc_xyz[j] = cur_pt_var.point_w[j] / map_manager_->config_setting_.max_voxel_size_;
            if (loc_xyz[j] < 0) { loc_xyz[j] -= 1.0; }
        }
        Eigen::Vector3i position((int)loc_xyz[0], (int)loc_xyz[1], (int)loc_xyz[2]);
        auto iter = map_manager_->voxel_map_.find(position);
        if (iter != map_manager_->voxel_map_.end()) {
            VoxelOctoTree* current_octo = iter->second;
            PointToPlane single_ptpl;
            bool is_success = false;
            double prob = 0;
            int fail_reason = 1;  // 默认：无有效平面
            map_manager_->build_single_residual(cur_pt_var, current_octo, 0, is_success, prob, single_ptpl, fail_reason);
            if (!is_success) {
                Eigen::Vector3i near_position = position;
                if (loc_xyz[0] > (current_octo->voxel_center_[0] + current_octo->quater_length_)) {
                    near_position.x() = near_position.x() + 1;
                } else if (loc_xyz[0] < (current_octo->voxel_center_[0] - current_octo->quater_length_)) {
                    near_position.x() = near_position.x() - 1;
                }
                if (loc_xyz[1] > (current_octo->voxel_center_[1] + current_octo->quater_length_)) {
                    near_position.y() = near_position.y() + 1;
                } else if (loc_xyz[1] < (current_octo->voxel_center_[1] - current_octo->quater_length_)) {
                    near_position.y() = near_position.y() - 1;
                }
                if (loc_xyz[2] > (current_octo->voxel_center_[2] + current_octo->quater_length_)) {
                    near_position.z() = near_position.z() + 1;
                } else if (loc_xyz[2] < (current_octo->voxel_center_[2] - current_octo->quater_length_)) {
                    near_position.z() = near_position.z() - 1;
                }
                auto iter_near = map_manager_->voxel_map_.find(near_position);
                if (iter_near != map_manager_->voxel_map_.end()) {
                    map_manager_->build_single_residual(cur_pt_var, iter_near->second, 0, is_success, prob,
                                                        single_ptpl, fail_reason);
                }
            }
            if (is_success) {
                ++success_pts_size_out;
                ptpl_list.push_back(single_ptpl);
                ++match_diag_.matched;
            } else {
                // 统计失败原因
                switch (fail_reason) {
                    case 1: ++match_diag_.no_plane; break;
                    case 2: ++match_diag_.range_reject; break;
                    case 3: ++match_diag_.sigma_reject; break;
                    default: ++match_diag_.no_plane; break;
                }
            }
        } else {
            ++match_diag_.voxel_not_found;
        }
    }

    // 3) KF update with points
    size_t effect_num = ptpl_list.size();
    bool eskf_update = effect_num > 0;
    if (eskf_update) {
        ObsShared obs_shared;
        obs_shared.pt_h.resize(effect_num, 6);
        obs_shared.pt_R.resize(effect_num);
        obs_shared.pt_z.resize(effect_num);
        for (size_t k = 0; k < effect_num; ++k) {
            Vec3D crossmat_rotT_u = ptpl_list[k].point_crossmat_ * eskf_->getRot().transpose() * ptpl_list[k].normal_;
            obs_shared.pt_h.row(k) << crossmat_rotT_u(0), crossmat_rotT_u(1), crossmat_rotT_u(2),
                ptpl_list[k].normal_(0), ptpl_list[k].normal_(1), ptpl_list[k].normal_(2);

            obs_shared.pt_z(k) = -ptpl_list[k].dis_to_plane_;

            Eigen::Matrix<double, 1, 6> J_nq;
            J_nq.block<1, 3>(0, 0) = ptpl_list[k].point_w_ - ptpl_list[k].center_;
            J_nq.block<1, 3>(0, 3) = -ptpl_list[k].normal_;
            Mat3D var;
            var = eskf_->getRot() * ext_rot_ * ptpl_list[k].body_cov_ * ext_rot_.transpose() *
                  eskf_->getRot().transpose();
            double single_l = J_nq * ptpl_list[k].plane_var_ * J_nq.transpose();
            obs_shared.pt_R(k) = eskf_->config().lidar_point_meas_ratio *
                                 (single_l + ptpl_list[k].normal_.transpose() * var * ptpl_list[k].normal_);
        }
        eskf_->updateByPoints(obs_shared);
        last_state_update_time_ = current_time;
    }

    // 4) voxel map update
    if (eskf_update) {
        for (size_t i = 0; i < points_size; ++i) {
            // recompute world with updated state and update var
            pv_list[i].point_w = eskf_->getRot() * pv_list[i].point_i + eskf_->getPos();
            cloud_down_world.points[idx_i + i].x = pv_list[i].point_w(0);
            cloud_down_world.points[idx_i + i].y = pv_list[i].point_w(1);
            cloud_down_world.points[idx_i + i].z = pv_list[i].point_w(2);
            // intensity 已在第一次赋值时设置，此处无需重复

            Mat3D rot_extR = eskf_->getRot() * ext_rot_;
            Mat3D rot_crossmat = eskf_->getRot() * pv_list[i].point_crossmat;
            pv_list[i].var = rot_extR * pv_list[i].body_var * rot_extR.transpose() +
                             rot_crossmat * eskf_->getRotCov() * rot_crossmat.transpose() + eskf_->getPosCov();
        }
    }
    Timer::measure("Voxel Map Update", [&, this]() {
        map_manager_->UpdateVoxelMap(pv_list);
    });
    return effect_num > 0;
}

bool KILO::predictUpdateImu(const sensor_msgs::msg::Imu::SharedPtr& imu) {
    double current_time = rclcpp::Time(imu->header.stamp).seconds();
    double dt_cov = current_time - last_state_update_time_;
    eskf_->predict(dt_cov, false, true);
    double dt = current_time - last_state_predict_time_;
    eskf_->predict(dt, true, false);
    last_state_predict_time_ = current_time;

    ObsShared obs_shared;
    obs_shared.ki_R.resize(6);
    obs_shared.ki_z.resize(6);
    Vec3D imu_acc(imu->linear_acceleration.x, imu->linear_acceleration.y, imu->linear_acceleration.z);
    Vec3D imu_gyr(imu->angular_velocity.x, imu->angular_velocity.y, imu->angular_velocity.z);
    obs_shared.ki_z.block<3, 1>(0, 0) = (gravity_ / acc_norm_) * imu_acc - eskf_->state().imu_a_ - eskf_->state().ba_;
    obs_shared.ki_z.block<3, 1>(3, 0) = imu_gyr - eskf_->state().imu_w_ - eskf_->state().bw_;

    obs_shared.ki_R << eskf_->config().imu_acc_meas_noise, eskf_->config().imu_acc_meas_noise,
        eskf_->config().imu_acc_z_meas_noise, eskf_->config().imu_gyr_meas_noise, eskf_->config().imu_gyr_meas_noise,
        eskf_->config().imu_gyr_meas_noise;

    eskf_->updateByImu(obs_shared);
    last_state_update_time_ = current_time;
    return true;
}

bool KILO::predictUpdateKinImu(const common::KinImuMeas& kin_imu) {
    double current_time = kin_imu.time_stamp_;
    double dt_cov = current_time - last_state_update_time_;
    eskf_->predict(dt_cov, false, true);
    double dt = current_time - last_state_predict_time_;
    eskf_->predict(dt, true, false);
    last_state_predict_time_ = current_time;

    int contact_nums = 0;
    for (int i = 0; i < 4; ++i) {
        if (kin_imu.contact_[i]) { contact_nums++; }
    }

    ObsShared obs_shared;
    obs_shared.ki_R.resize(6 + 3 * contact_nums);
    obs_shared.ki_z.resize(6 + 3 * contact_nums);
    obs_shared.ki_h.resize(6 + 3 * contact_nums, DIM_STATE);
    obs_shared.ki_h.setZero();

    obs_shared.ki_h.block<6, 6>(0, 9) = Eigen::Matrix<double, 6, 6>::Identity();
    obs_shared.ki_h.block<6, 6>(0, 18) = Eigen::Matrix<double, 6, 6>::Identity();
    Vec3D imu_acc(kin_imu.acc_[0], kin_imu.acc_[1], kin_imu.acc_[2]);
    Vec3D imu_gyr(kin_imu.gyr_[0], kin_imu.gyr_[1], kin_imu.gyr_[2]);
    obs_shared.ki_z.block<3, 1>(0, 0) = (gravity_ / acc_norm_) * imu_acc - eskf_->state().imu_a_ - eskf_->state().ba_;
    obs_shared.ki_z.block<3, 1>(3, 0) = imu_gyr - eskf_->state().imu_w_ - eskf_->state().bw_;

    obs_shared.ki_R.block<6, 1>(0, 0) << eskf_->config().imu_acc_meas_noise, eskf_->config().imu_acc_meas_noise,
        eskf_->config().imu_acc_z_meas_noise, eskf_->config().imu_gyr_meas_noise, eskf_->config().imu_gyr_meas_noise,
        eskf_->config().imu_gyr_meas_noise;

    int idx = 0;
    Mat3D w_skew = SKEW_SYM_MATRIX(eskf_->state().imu_w_);
    for (int i = 0; i < 4; ++i) {
        if (kin_imu.contact_[i]) {
            Vec3D foot_pos(kin_imu.foot_pos_[i][0], kin_imu.foot_pos_[i][1], kin_imu.foot_pos_[i][2]);
            Vec3D foot_vel(kin_imu.foot_vel_[i][0], kin_imu.foot_vel_[i][1], kin_imu.foot_vel_[i][2]);

            Vec3D w_skew_pos_vel = w_skew * foot_pos + foot_vel;

            obs_shared.ki_h.block<3, 3>(6 + 3 * idx, 0) = -eskf_->getRot() * SKEW_SYM_MATRIX(w_skew_pos_vel);
            obs_shared.ki_h.block<3, 3>(6 + 3 * idx, 6) = Mat3D::Identity();
            obs_shared.ki_h.block<3, 3>(6 + 3 * idx, 21) = -eskf_->getRot() * SKEW_SYM_MATRIX(foot_pos);

            obs_shared.ki_z.block<3, 1>(6 + 3 * idx, 0) = -eskf_->getVel() - eskf_->getRot() * w_skew_pos_vel;

            obs_shared.ki_R.block<3, 1>(6 + 3 * idx, 0) << eskf_->config().kin_meas_noise,
                eskf_->config().kin_meas_noise, eskf_->config().kin_meas_noise;
            idx++;
        }
    }

    eskf_->updateByKinImu(obs_shared);
    last_state_update_time_ = current_time;
    return true;
}

bool KILO::process(common::MeasGroup measure, CloudPtr& cloud_down_body_out, CloudPtr& cloud_down_world_out,
                   size_t& success_pts_size_out) {
    success_pts_size_out = 0;

    CloudPtr cloud_raw = measure.lidar_scan_.cloud_;
    auto& imus = measure.imus_;
    auto& kin_imus = measure.kin_imus_;
    double begin_time = measure.lidar_scan_.lidar_begin_time_;
    double end_time = measure.lidar_scan_.lidar_end_time_;

    if (cloud_raw->points.empty() || (imu_mode_only_ && imus.empty()) || (!imu_mode_only_ && kin_imus.empty())) {
        LOG(WARNING) << "Data packet is not ready: "
                     << "cloud_empty=" << cloud_raw->points.empty()
                     << ", imu_mode_only=" << imu_mode_only_
                     << ", imus_size=" << imus.size()
                     << ", kin_imus_size=" << kin_imus.size();
        return false;
    }

    // First-frame initialization
    if (init_flag_) {
        state_initial_->processing(measure, *eskf_);

        // 对初始化帧进行降采样，保持与后续帧一致的点云密度
        CloudPtr cloud_init_down(new PointCloudType());
        voxel_grid_.setInputCloud(cloud_raw);
        voxel_grid_.filter(*cloud_init_down);
        if (cloud_init_down->points.empty()) {
            LOG(WARNING) << "[KILO] 初始化帧降采样后点云为空，回退使用原始点云";
            cloud_init_down = cloud_raw;
        } else {
            LOG(INFO) << "[KILO] 初始化帧降采样: " << cloud_raw->size() << " -> " << cloud_init_down->size() << " 点";
        }

        cloud_down_world_out.reset(new PointCloudType());
        this->cloudLidarToWorld(cloud_init_down, cloud_down_world_out);
        map_manager_->feats_down_body_ = cloud_init_down;
        map_manager_->feats_down_world_ = cloud_down_world_out;
        map_manager_->BuildVoxelMap(eskf_->getRot(), eskf_->getRotCov(), eskf_->getPosCov());

        auto gravity_vec = eskf_->state().grav_;
        auto bw = eskf_->state().bw_;
        LOG(INFO) << "Initialization is finished";
        LOG(INFO) << "Gravity is initialized to " << std::fixed << std::setprecision(3) << gravity_vec(0) << " "
                  << gravity_vec(1) << " " << gravity_vec(2);
        LOG(INFO) << "IMU bw is initialized to " << bw(0) << " " << bw(1) << " " << bw(2);

        init_flag_ = false;
        acc_norm_ = state_initial_->getAccNorm();
        last_state_predict_time_ = end_time;
        last_state_update_time_ = end_time;
        return true;
    }

    // Downsampling
    Timer::measure("Downsampling", [&, this]() {
        cloud_down_body_out.reset(new PointCloudType());
        voxel_grid_.setInputCloud(cloud_raw);
        voxel_grid_.filter(*cloud_down_body_out);
    });

    // Prepare output container size
    cloud_down_world_out.reset(new PointCloudType());
    cloud_down_world_out->points.resize(cloud_down_body_out->points.size());

    // State predict/update & Map update（细粒度计时）

    // 1. 点云排序
    Timer::measure("Point Sorting", [&]() {
        auto& pts = cloud_down_body_out->points;
        std::sort(pts.begin(), pts.end(), time_list);
    });

    // 2. ESKF 预测/更新循环
    match_diag_.reset();  // 重置每帧诊断统计
    Timer::measure("State Predict/Update", [&, this]() {
        auto& pts = cloud_down_body_out->points;
        const size_t pts_size = pts.size();
        size_t idx_i = 0;
        while (idx_i < pts_size) {
            double cur_point_time = begin_time + pts[idx_i].curvature;
            size_t idx_j = idx_i + 1;
            while (idx_j < pts_size && pts[idx_i].curvature == pts[idx_j].curvature) { idx_j++; }

            if (imu_mode_only_) {
                while (!imus.empty() && rclcpp::Time(imus.front()->header.stamp).seconds() < cur_point_time) {
                    this->predictUpdateImu(imus.front());
                    imus.pop_front();
                }
            } else {
                while (!kin_imus.empty() && kin_imus.front().time_stamp_ < cur_point_time) {
                    this->predictUpdateKinImu(kin_imus.front());
                    kin_imus.pop_front();
                }
            }

            this->predictUpdatePoint(cur_point_time, idx_i, idx_j, *cloud_down_body_out, *cloud_down_world_out,
                                     success_pts_size_out);
            idx_i = idx_j;
        }
    });

    // 地图滑窗：更新 position_last_ 并在启用时执行滑窗
    map_manager_->position_last_ = eskf_->getPos();
    if (map_manager_->config_setting_.map_sliding_en) {
        int removed = map_manager_->mapSliding();
        if (removed > 0) {
            LOG(INFO) << "[KILO] 地图滑窗: 清除 " << removed
                      << " 个体素, 当前地图大小=" << map_manager_->voxel_map_.size();
        }
    }

    // 数据中断恢复：状态机入口
    if (measure.gap_recovered && !init_flag_) {
        // 边界情况：恢复期间再次中断，记录前一次为失败
        if (recovery_state_ == RecoveryState::RECOVERING) {
            gap_history_.push_back(GapRecord{current_gap_timestamp_, current_gap_drop_count_, false});
            LOG(WARNING) << "[KILO] 恢复期间再次发生数据中断, 前一次中断(时刻="
                         << std::fixed << std::setprecision(6) << current_gap_timestamp_
                         << ", 丢弃" << current_gap_drop_count_ << "帧)记录为恢复失败"
                         << ", 累计中断次数=" << gap_history_.size();
        }

        if (gap_recovery_rebuild_enable_) {
            // 进入恢复模式
            recovery_state_ = RecoveryState::RECOVERING;
            current_gap_timestamp_ = end_time;
            current_gap_drop_count_ = measure.gap_drop_count;
            recovery_retry_count_ = 0;
            recovery_frames_used_ = 0;
            low_match_count_ = 0;

            size_t size_before = map_manager_->voxel_map_.size();
            map_manager_->rebuildFromCloud(cloud_down_body_out, eskf_->getRot(), eskf_->getPos(),
                                           eskf_->getRotCov(), eskf_->getPosCov());
            size_t size_after = map_manager_->voxel_map_.size();
            LOG(INFO) << "[KILO] 数据中断恢复: 进入恢复模式, 增量地图补充完成"
                      << ", 中断时刻=" << std::fixed << std::setprecision(6) << current_gap_timestamp_
                      << ", 丢弃帧数=" << current_gap_drop_count_
                      << ", 补充前体素数=" << size_before
                      << ", 补充后体素数=" << size_after
                      << ", 使用点云数=" << cloud_down_body_out->size();
            recovery_monitor_countdown_ = gap_recovery_monitor_frames_;
        } else {
            LOG(INFO) << "[KILO] 数据中断已恢复, 但地图补充已禁用 (gap_recovery_rebuild_enable=false)";
        }
    }

    // 更新诊断统计的总点数
    match_diag_.total_points = cloud_down_body_out->size();

    // 运行时健康监控
    ++frame_count_;
    size_t cloud_size = cloud_down_body_out->size();
    if (cloud_size > 0) {
        double useful_ratio = static_cast<double>(success_pts_size_out) / static_cast<double>(cloud_size);

        // 恢复模式状态机：监控与退出
        if (recovery_state_ == RecoveryState::RECOVERING) {
            recovery_frames_used_++;
            recovery_monitor_countdown_--;

            LOG(INFO) << "[KILO] [恢复监控] 帧" << frame_count_
                      << " (剩余" << recovery_monitor_countdown_ << "帧"
                      << ", 重试" << recovery_retry_count_ << "/" << gap_recovery_max_retries_ << "): "
                      << "总点数=" << match_diag_.total_points
                      << ", 匹配成功=" << match_diag_.matched
                      << " (" << std::fixed << std::setprecision(1)
                      << (useful_ratio * 100.0) << "%)"
                      << ", 体素未找到=" << match_diag_.voxel_not_found
                      << ", 无有效平面=" << match_diag_.no_plane
                      << ", 距离超范围=" << match_diag_.range_reject
                      << ", sigma拒绝=" << match_diag_.sigma_reject
                      << " | 体素地图大小=" << map_manager_->voxel_map_.size();

            if (useful_ratio >= gap_recovery_success_ratio_) {
                // 恢复成功：匹配率达标，立即退出恢复模式
                recovery_state_ = RecoveryState::NORMAL;
                recovery_monitor_countdown_ = 0;
                low_match_count_ = 0;
                gap_history_.push_back(GapRecord{current_gap_timestamp_, current_gap_drop_count_, true});
                LOG(INFO) << "[KILO] ★ 数据中断恢复成功 ★"
                          << " | 中断时刻=" << std::fixed << std::setprecision(6) << current_gap_timestamp_
                          << " | 丢弃帧数=" << current_gap_drop_count_
                          << " | 恢复耗费帧数=" << recovery_frames_used_
                          << " | 恢复后匹配率=" << std::fixed << std::setprecision(1) << (useful_ratio * 100.0) << "%"
                          << " | 累计中断次数=" << gap_history_.size();
            } else if (recovery_monitor_countdown_ <= 0) {
                if (useful_ratio < 0.2) {
                    // 匹配率极低：尝试重试或放弃
                    if (recovery_retry_count_ < gap_recovery_max_retries_) {
                        // 二次地图补充
                        recovery_retry_count_++;
                        size_t size_before = map_manager_->voxel_map_.size();
                        map_manager_->rebuildFromCloud(cloud_down_body_out, eskf_->getRot(), eskf_->getPos(),
                                                       eskf_->getRotCov(), eskf_->getPosCov());
                        size_t size_after = map_manager_->voxel_map_.size();
                        recovery_monitor_countdown_ = gap_recovery_monitor_frames_;
                        LOG(WARNING) << "[KILO] 恢复效果不佳, 执行第" << recovery_retry_count_ << "次二次地图补充"
                                     << ", 匹配率=" << std::fixed << std::setprecision(1) << (useful_ratio * 100.0) << "%"
                                     << ", 补充前体素数=" << size_before
                                     << ", 补充后体素数=" << size_after
                                     << ", 重新监控" << gap_recovery_monitor_frames_ << "帧";
                    } else {
                        // 放弃恢复
                        recovery_state_ = RecoveryState::NORMAL;
                        recovery_monitor_countdown_ = 0;
                        low_match_count_ = 0;
                        gap_history_.push_back(GapRecord{current_gap_timestamp_, current_gap_drop_count_, false});
                        LOG(ERROR) << "[KILO] ✖ 数据中断恢复失败 ✖"
                                   << " | 中断时刻=" << std::fixed << std::setprecision(6) << current_gap_timestamp_
                                   << " | 丢弃帧数=" << current_gap_drop_count_
                                   << " | 恢复耗费帧数=" << recovery_frames_used_
                                   << " | 最终匹配率=" << std::fixed << std::setprecision(1) << (useful_ratio * 100.0) << "%"
                                   << " | 已重试" << recovery_retry_count_ << "次"
                                   << " | 累计中断次数=" << gap_history_.size()
                                   << " | 建议检查传感器状态";
                    }
                } else {
                    // 监控帧耗尽但匹配率 ≥ 20%：视为部分恢复成功
                    recovery_state_ = RecoveryState::NORMAL;
                    recovery_monitor_countdown_ = 0;
                    low_match_count_ = 0;
                    gap_history_.push_back(GapRecord{current_gap_timestamp_, current_gap_drop_count_, true});
                    LOG(INFO) << "[KILO] ★ 数据中断恢复成功(部分) ★"
                              << " | 中断时刻=" << std::fixed << std::setprecision(6) << current_gap_timestamp_
                              << " | 丢弃帧数=" << current_gap_drop_count_
                              << " | 恢复耗费帧数=" << recovery_frames_used_
                              << " | 恢复后匹配率=" << std::fixed << std::setprecision(1) << (useful_ratio * 100.0) << "%"
                              << " | 累计中断次数=" << gap_history_.size();
                }
            }
            // 恢复模式期间跳过正常健康监控告警
        } else {
            // 正常模式：健康监控
            if (useful_ratio < 0.3) {
                ++low_match_count_;

                // 输出详细的匹配失败原因分解日志
                LOG(WARNING) << "[KILO] 匹配诊断 (帧" << frame_count_ << "): "
                             << "总点数=" << match_diag_.total_points
                             << ", 匹配成功=" << match_diag_.matched
                             << " (" << std::fixed << std::setprecision(1)
                             << (useful_ratio * 100.0) << "%)"
                             << ", 体素未找到=" << match_diag_.voxel_not_found
                             << ", 无有效平面=" << match_diag_.no_plane
                             << ", 距离超范围=" << match_diag_.range_reject
                             << ", sigma拒绝=" << match_diag_.sigma_reject
                             << " | 体素地图大小=" << map_manager_->voxel_map_.size();

                // 连续 3 帧 useful_ratio < 20%：地图重建可能未生效
                if (low_match_count_ >= 3 && useful_ratio < 0.2) {
                    LOG(WARNING) << "[KILO] 地图重建可能未生效: 连续 " << low_match_count_
                                 << " 帧 useful_ratio < 20%, 当前=" << std::fixed << std::setprecision(1)
                                 << (useful_ratio * 100.0) << "%";
                }
                if (low_match_count_ >= 10) {
                    LOG(WARNING) << "[KILO] 匹配退化警告: 连续 " << low_match_count_
                                 << " 帧 useful_ratio < 30%, 当前=" << std::fixed << std::setprecision(1)
                                 << (useful_ratio * 100.0) << "%";
                }
            } else {
                low_match_count_ = 0;
            }
        }
    }

    // 每 100 帧输出一次系统状态摘要
    if (frame_count_ % 100 == 0) {
        std::string gap_info;
        if (!gap_history_.empty()) {
            gap_info = " [历史中断: " + std::to_string(gap_history_.size()) + "次]";
        }
        LOG(INFO) << "[KILO] 帧=" << frame_count_
                  << " 体素地图大小=" << map_manager_->voxel_map_.size()
                  << gap_info;
    }

    // 检查 ESKF 位置协方差对角元素
    Mat3D pos_cov = eskf_->getPosCov();
    if (pos_cov(0, 0) > 100.0 || pos_cov(1, 1) > 100.0 || pos_cov(2, 2) > 100.0) {
        LOG(WARNING) << "[KILO] 位置协方差过大: diag=["
                     << pos_cov(0, 0) << ", " << pos_cov(1, 1) << ", " << pos_cov(2, 2) << "]";
    }

    // 未启用滑窗时，地图过大提示
    if (!map_manager_->config_setting_.map_sliding_en && map_manager_->voxel_map_.size() > 10000) {
        if (frame_count_ % 100 == 0) {
            LOG(INFO) << "[KILO] 地图大小=" << map_manager_->voxel_map_.size()
                      << " 超过 10000，建议启用 map_sliding_en";
        }
    }

    return true;
}

}  // namespace legkilo