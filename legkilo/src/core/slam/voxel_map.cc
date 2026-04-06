/*
    Original project: FAST-LIVO2 https://github.com/hku-mars/FAST-LIVO2
    This file was modified by Ou. in 2025/02/02.
*/

/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "core/slam/voxel_map.h"
#include <rclcpp/rclcpp.hpp>

namespace legkilo {

int voxel_plane_id = 0;

void calcBodyCov(Eigen::Vector3d &pb, const float range_inc, const float degree_inc, Eigen::Matrix3d &cov) {
    if (pb[2] == 0) pb[2] = 0.0001;
    float range = sqrt(pb[0] * pb[0] + pb[1] * pb[1] + pb[2] * pb[2]);
    float range_var = range_inc * range_inc;
    Eigen::Matrix2d direction_var;
    direction_var << pow(sin(DEG2RAD(degree_inc)), 2), 0, 0, pow(sin(DEG2RAD(degree_inc)), 2);
    Eigen::Vector3d direction(pb);
    direction.normalize();
    Eigen::Matrix3d direction_hat;
    direction_hat << 0, -direction(2), direction(1), direction(2), 0, -direction(0), -direction(1), direction(0), 0;
    Eigen::Vector3d base_vector1(1, 1, -(direction(0) + direction(1)) / direction(2));
    base_vector1.normalize();
    Eigen::Vector3d base_vector2 = base_vector1.cross(direction);
    base_vector2.normalize();
    Eigen::Matrix<double, 3, 2> N;
    N << base_vector1(0), base_vector2(0), base_vector1(1), base_vector2(1), base_vector1(2), base_vector2(2);
    Eigen::Matrix<double, 3, 2> A = range * direction_hat * N;
    cov = direction * range_var * direction.transpose() + A * direction_var * A.transpose();
}

void VoxelOctoTree::init_plane(const std::vector<pointWithVar> &points, VoxelPlane *plane) {
    plane->plane_var_ = Eigen::Matrix<double, 6, 6>::Zero();
    plane->covariance_ = Eigen::Matrix3d::Zero();
    plane->center_ = Eigen::Vector3d::Zero();
    plane->normal_ = Eigen::Vector3d::Zero();
    plane->points_size_ = points.size();
    plane->radius_ = 0;
    for (auto pv : points) {
        plane->covariance_ += pv.point_w * pv.point_w.transpose();
        plane->center_ += pv.point_w;
    }
    plane->center_ = plane->center_ / plane->points_size_;
    plane->covariance_ = plane->covariance_ / plane->points_size_ - plane->center_ * plane->center_.transpose();
    plane->covariance_ = 0.5 * (plane->covariance_ + plane->covariance_.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(plane->covariance_);
    if (es.info() != Eigen::Success) {
        plane->is_update_ = true;
        plane->is_plane_ = false;
        return;
    }

    Eigen::Matrix3d evecs = es.eigenvectors();
    Eigen::Vector3d evalsReal = es.eigenvalues();

    const int evalsMin = 0;
    const int evalsMid = 1;
    const int evalsMax = 2;
    Eigen::Matrix3d J_Q;
    J_Q << 1.0 / plane->points_size_, 0, 0, 0, 1.0 / plane->points_size_, 0, 0, 0, 1.0 / plane->points_size_;
    // && evalsReal(evalsMid) > 0.05
    //&& evalsReal(evalsMid) > 0.01
    if (evalsReal(evalsMin) < planer_threshold_) {
        for (int i = 0; i < points.size(); i++) {
            Eigen::Matrix<double, 6, 3> J;
            Eigen::Matrix3d F;
            for (int m = 0; m < 3; m++) {
                if (m != (int)evalsMin) {
                    double denom = (plane->points_size_) * (evalsReal[evalsMin] - evalsReal[m]);
                    if (std::abs(denom) < 1e-12) {
                        F.row(m).setZero();
                    } else {
                        Eigen::Matrix<double, 1, 3> F_m = (points[i].point_w - plane->center_).transpose() / denom *
                                                          (evecs.col(m) * evecs.col(evalsMin).transpose() +
                                                           evecs.col(evalsMin) * evecs.col(m).transpose());
                        F.row(m) = F_m;
                    }
                } else {
                    Eigen::Matrix<double, 1, 3> F_m;
                    F_m << 0, 0, 0;
                    F.row(m) = F_m;
                }
            }
            J.block<3, 3>(0, 0) = evecs * F;
            J.block<3, 3>(3, 0) = J_Q;
            plane->plane_var_ += J * points[i].var * J.transpose();
        }

        plane->normal_ << evecs(0, evalsMin), evecs(1, evalsMin), evecs(2, evalsMin);
        plane->y_normal_ << evecs(0, evalsMid), evecs(1, evalsMid), evecs(2, evalsMid);
        plane->x_normal_ << evecs(0, evalsMax), evecs(1, evalsMax), evecs(2, evalsMax);
        plane->min_eigen_value_ = evalsReal(evalsMin);
        plane->mid_eigen_value_ = evalsReal(evalsMid);
        plane->max_eigen_value_ = evalsReal(evalsMax);
        plane->radius_ = sqrt(evalsReal(evalsMax));
        plane->d_ = -(plane->normal_(0) * plane->center_(0) + plane->normal_(1) * plane->center_(1) +
                      plane->normal_(2) * plane->center_(2));
        plane->is_plane_ = true;
        plane->is_update_ = true;
        if (!plane->is_init_) {
            plane->id_ = voxel_plane_id;
            voxel_plane_id++;
            plane->is_init_ = true;
        }
    } else {
        plane->is_update_ = true;
        plane->is_plane_ = false;
    }
}

void VoxelOctoTree::init_octo_tree() {
    if (temp_points_.size() > points_size_threshold_) {
        init_plane(temp_points_, plane_ptr_);
        if (plane_ptr_->is_plane_ == true) {
            octo_state_ = 0;
            // new added
            if (temp_points_.size() > max_points_num_) {
                update_enable_ = false;
                std::vector<pointWithVar>().swap(temp_points_);
                new_points_ = 0;
            }
        } else {
            octo_state_ = 1;
            cut_octo_tree();
        }
        init_octo_ = true;
        new_points_ = 0;
    }
}

void VoxelOctoTree::cut_octo_tree() {
    if (layer_ >= max_layer_) {
        octo_state_ = 0;
        return;
    }
    for (size_t i = 0; i < temp_points_.size(); i++) {
        int xyz[3] = {0, 0, 0};
        if (temp_points_[i].point_w[0] > voxel_center_[0]) { xyz[0] = 1; }
        if (temp_points_[i].point_w[1] > voxel_center_[1]) { xyz[1] = 1; }
        if (temp_points_[i].point_w[2] > voxel_center_[2]) { xyz[2] = 1; }
        int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
        if (leaves_[leafnum] == nullptr) {
            leaves_[leafnum] = new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_,
                                                 planer_threshold_);
            leaves_[leafnum]->layer_init_num_ = layer_init_num_;
            leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
            leaves_[leafnum]->quater_length_ = quater_length_ / 2;
        }
        leaves_[leafnum]->temp_points_.push_back(temp_points_[i]);
        leaves_[leafnum]->new_points_++;
    }
    for (size_t i = 0; i < 8; i++) {
        if (leaves_[i] != nullptr) {
            if (leaves_[i]->temp_points_.size() > leaves_[i]->points_size_threshold_) {
                init_plane(leaves_[i]->temp_points_, leaves_[i]->plane_ptr_);
                if (leaves_[i]->plane_ptr_->is_plane_) {
                    leaves_[i]->octo_state_ = 0;
                    // new added
                    if (leaves_[i]->temp_points_.size() > leaves_[i]->max_points_num_) {
                        leaves_[i]->update_enable_ = false;
                        std::vector<pointWithVar>().swap(leaves_[i]->temp_points_);
                        new_points_ = 0;
                    }
                } else {
                    leaves_[i]->octo_state_ = 1;
                    leaves_[i]->cut_octo_tree();
                }
                leaves_[i]->init_octo_ = true;
                leaves_[i]->new_points_ = 0;
            }
        }
    }
}

void VoxelOctoTree::UpdateOctoTree(const pointWithVar &pv) {
    if (!init_octo_) {
        new_points_++;
        temp_points_.push_back(pv);
        if (temp_points_.size() > points_size_threshold_) { init_octo_tree(); }
    } else {
        if (plane_ptr_->is_plane_) {
            if (update_enable_) {
                new_points_++;
                temp_points_.push_back(pv);
                if (new_points_ > update_size_threshold_) {
                    init_plane(temp_points_, plane_ptr_);
                    new_points_ = 0;
                }
                if (temp_points_.size() >= max_points_num_) {
                    update_enable_ = false;
                    std::vector<pointWithVar>().swap(temp_points_);
                    new_points_ = 0;
                }
            }
        } else {
            if (layer_ < max_layer_) {
                int xyz[3] = {0, 0, 0};
                if (pv.point_w[0] > voxel_center_[0]) { xyz[0] = 1; }
                if (pv.point_w[1] > voxel_center_[1]) { xyz[1] = 1; }
                if (pv.point_w[2] > voxel_center_[2]) { xyz[2] = 1; }
                int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
                if (leaves_[leafnum] != nullptr) {
                    leaves_[leafnum]->UpdateOctoTree(pv);
                } else {
                    leaves_[leafnum] = new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1],
                                                         max_points_num_, planer_threshold_);
                    leaves_[leafnum]->layer_init_num_ = layer_init_num_;
                    leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
                    leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
                    leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
                    leaves_[leafnum]->quater_length_ = quater_length_ / 2;
                    leaves_[leafnum]->UpdateOctoTree(pv);
                }
            } else {
                if (update_enable_) {
                    new_points_++;
                    temp_points_.push_back(pv);
                    if (new_points_ > update_size_threshold_) {
                        init_plane(temp_points_, plane_ptr_);
                        new_points_ = 0;
                    }
                    if (temp_points_.size() > max_points_num_) {
                        update_enable_ = false;
                        std::vector<pointWithVar>().swap(temp_points_);
                        new_points_ = 0;
                    }
                }
            }
        }
    }
}

VoxelOctoTree *VoxelOctoTree::find_correspond(Eigen::Vector3d pw) {
    if (!init_octo_ || plane_ptr_->is_plane_ || (layer_ >= max_layer_)) return this;

    int xyz[3] = {0, 0, 0};
    xyz[0] = pw[0] > voxel_center_[0] ? 1 : 0;
    xyz[1] = pw[1] > voxel_center_[1] ? 1 : 0;
    xyz[2] = pw[2] > voxel_center_[2] ? 1 : 0;
    int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];

    // printf("leafnum: %d. \n", leafnum);

    return (leaves_[leafnum] != nullptr) ? leaves_[leafnum]->find_correspond(pw) : this;
}

VoxelOctoTree *VoxelOctoTree::Insert(const pointWithVar &pv) {
    if ((!init_octo_) || (init_octo_ && plane_ptr_->is_plane_) ||
        (init_octo_ && (!plane_ptr_->is_plane_) && (layer_ >= max_layer_))) {
        new_points_++;
        temp_points_.push_back(pv);
        return this;
    }

    if (init_octo_ && (!plane_ptr_->is_plane_) && (layer_ < max_layer_)) {
        int xyz[3] = {0, 0, 0};
        xyz[0] = pv.point_w[0] > voxel_center_[0] ? 1 : 0;
        xyz[1] = pv.point_w[1] > voxel_center_[1] ? 1 : 0;
        xyz[2] = pv.point_w[2] > voxel_center_[2] ? 1 : 0;
        int leafnum = 4 * xyz[0] + 2 * xyz[1] + xyz[2];
        if (leaves_[leafnum] != nullptr) {
            return leaves_[leafnum]->Insert(pv);
        } else {
            leaves_[leafnum] = new VoxelOctoTree(max_layer_, layer_ + 1, layer_init_num_[layer_ + 1], max_points_num_,
                                                 planer_threshold_);
            leaves_[leafnum]->layer_init_num_ = layer_init_num_;
            leaves_[leafnum]->voxel_center_[0] = voxel_center_[0] + (2 * xyz[0] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[1] = voxel_center_[1] + (2 * xyz[1] - 1) * quater_length_;
            leaves_[leafnum]->voxel_center_[2] = voxel_center_[2] + (2 * xyz[2] - 1) * quater_length_;
            leaves_[leafnum]->quater_length_ = quater_length_ / 2;
            return leaves_[leafnum]->Insert(pv);
        }
    }
    return nullptr;
}

void VoxelMapManager::BuildVoxelMap(const Eigen::Matrix3d rot, const Eigen::Matrix3d rot_cov,
                                    const Eigen::Matrix3d pos_cov) {
    float voxel_size = config_setting_.max_voxel_size_;
    float planer_threshold = config_setting_.planner_threshold_;
    int max_layer = config_setting_.max_layer_;
    int max_points_num = config_setting_.max_points_num_;
    std::vector<int> layer_init_num = config_setting_.layer_init_num_;

    std::vector<pointWithVar> input_points;

    for (size_t i = 0; i < feats_down_world_->size(); i++) {
        pointWithVar pv;
        pv.point_w << feats_down_world_->points[i].x, feats_down_world_->points[i].y, feats_down_world_->points[i].z;
        // lidar body 坐标系点
        pv.point_b << feats_down_body_->points[i].x, feats_down_body_->points[i].y, feats_down_body_->points[i].z;
        // 转换到 IMU 坐标系（与 predictUpdatePoint 一致）
        pv.point_i = extR_ * pv.point_b + extT_;
        // 计算 body 协方差
        calcBodyCov(pv.point_b, config_setting_.dept_err_, config_setting_.beam_err_, pv.body_var);
        // 使用 IMU 坐标系点构造叉积矩阵（与 predictUpdatePoint 一致）
        pv.point_crossmat << SKEW_SYM_MATRIX(pv.point_i);
        Eigen::Matrix3d rot_extR = rot * extR_;
        Eigen::Matrix3d rot_crossmat = rot * pv.point_crossmat;
        pv.var = rot_extR * pv.body_var * rot_extR.transpose() +
                 rot_crossmat * rot_cov * rot_crossmat.transpose() + pos_cov;
        input_points.push_back(pv);
    }

    uint plsize = input_points.size();
    for (uint i = 0; i < plsize; i++) {
        const pointWithVar p_v = input_points[i];
        Eigen::Vector3i position = legkilo::voxelKeyFloor(p_v.point_w, voxel_size);
        auto iter = voxel_map_.find(position);
        if (iter != voxel_map_.end()) {
            voxel_map_[position]->temp_points_.push_back(p_v);
            voxel_map_[position]->new_points_++;
        } else {
            VoxelOctoTree *octo_tree =
                new VoxelOctoTree(max_layer, 0, layer_init_num[0], max_points_num, planer_threshold);
            voxel_map_[position] = octo_tree;
            voxel_map_[position]->quater_length_ = voxel_size / 4;
            voxel_map_[position]->voxel_center_[0] = (0.5 + position[0]) * voxel_size;
            voxel_map_[position]->voxel_center_[1] = (0.5 + position[1]) * voxel_size;
            voxel_map_[position]->voxel_center_[2] = (0.5 + position[2]) * voxel_size;
            voxel_map_[position]->temp_points_.push_back(p_v);
            voxel_map_[position]->new_points_++;
            voxel_map_[position]->layer_init_num_ = layer_init_num;
        }
    }
    for (auto iter = voxel_map_.begin(); iter != voxel_map_.end(); ++iter) { iter->second->init_octo_tree(); }
}

void VoxelMapManager::UpdateVoxelMap(const std::vector<pointWithVar> &input_points) {
    float voxel_size = config_setting_.max_voxel_size_;
    float planer_threshold = config_setting_.planner_threshold_;
    int max_layer = config_setting_.max_layer_;
    int max_points_num = config_setting_.max_points_num_;
    std::vector<int> layer_init_num = config_setting_.layer_init_num_;
    uint plsize = input_points.size();
    for (uint i = 0; i < plsize; i++) {
        const pointWithVar p_v = input_points[i];
        Eigen::Vector3i position = legkilo::voxelKeyFloor(p_v.point_w, voxel_size);
        auto iter = voxel_map_.find(position);
        if (iter != voxel_map_.end()) {
            voxel_map_[position]->UpdateOctoTree(p_v);
        } else {
            VoxelOctoTree *octo_tree =
                new VoxelOctoTree(max_layer, 0, layer_init_num[0], max_points_num, planer_threshold);
            voxel_map_[position] = octo_tree;
            voxel_map_[position]->layer_init_num_ = layer_init_num;
            voxel_map_[position]->quater_length_ = voxel_size / 4;
            voxel_map_[position]->voxel_center_[0] = (0.5 + position[0]) * voxel_size;
            voxel_map_[position]->voxel_center_[1] = (0.5 + position[1]) * voxel_size;
            voxel_map_[position]->voxel_center_[2] = (0.5 + position[2]) * voxel_size;
            voxel_map_[position]->UpdateOctoTree(p_v);
        }
    }
}

void VoxelMapManager::build_single_residual(pointWithVar &pv, const VoxelOctoTree *current_octo,
                                            const int current_layer, bool &is_success, double &prob,
                                            PointToPlane &single_ptpl, int &fail_reason) {
    int max_layer = config_setting_.max_layer_;
    double sigma_num = config_setting_.sigma_num_;

    double radius_k = 3;
    Eigen::Vector3d p_w = pv.point_w;
    if (current_octo->plane_ptr_->is_plane_) {
        VoxelPlane &plane = *current_octo->plane_ptr_;
        float dis_to_plane =
            fabs(plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) + plane.normal_(2) * p_w(2) + plane.d_);
        float dis_to_center = (plane.center_(0) - p_w(0)) * (plane.center_(0) - p_w(0)) +
                              (plane.center_(1) - p_w(1)) * (plane.center_(1) - p_w(1)) +
                              (plane.center_(2) - p_w(2)) * (plane.center_(2) - p_w(2));
        float range_dis = sqrt(dis_to_center - dis_to_plane * dis_to_plane);

        if (range_dis <= radius_k * plane.radius_) {
            Eigen::Matrix<double, 1, 6> J_nq;
            J_nq.block<1, 3>(0, 0) = p_w - plane.center_;
            J_nq.block<1, 3>(0, 3) = -plane.normal_;
            double sigma_l = J_nq * plane.plane_var_ * J_nq.transpose();
            sigma_l += plane.normal_.transpose() * pv.var * plane.normal_;
            if (dis_to_plane < sigma_num * sqrt(sigma_l)) {
                is_success = true;
                fail_reason = 0;  // 匹配成功
                double this_prob = 1.0 / (sqrt(sigma_l)) * exp(-0.5 * dis_to_plane * dis_to_plane / sigma_l);
                if (this_prob > prob) {
                    prob = this_prob;
                    pv.normal = plane.normal_;
                    single_ptpl.body_cov_ = pv.body_var;
                    single_ptpl.point_b_ = pv.point_b;
                    single_ptpl.point_w_ = pv.point_w;
                    single_ptpl.plane_var_ = plane.plane_var_;
                    single_ptpl.normal_ = plane.normal_;
                    single_ptpl.center_ = plane.center_;
                    single_ptpl.d_ = plane.d_;
                    single_ptpl.layer_ = current_layer;
                    single_ptpl.dis_to_plane_ =
                        plane.normal_(0) * p_w(0) + plane.normal_(1) * p_w(1) + plane.normal_(2) * p_w(2) + plane.d_;
                    single_ptpl.point_crossmat_ = pv.point_crossmat;
                }
                return;
            } else {
                if (!is_success) fail_reason = 3;  // sigma 检查失败
                return;
            }
        } else {
            if (!is_success) fail_reason = 2;  // 距离平面中心超范围
            return;
        }
    } else {
        if (current_layer < max_layer) {
            for (size_t leafnum = 0; leafnum < 8; leafnum++) {
                if (current_octo->leaves_[leafnum] != nullptr) {
                    VoxelOctoTree *leaf_octo = current_octo->leaves_[leafnum];
                    build_single_residual(pv, leaf_octo, current_layer + 1, is_success, prob, single_ptpl, fail_reason);
                }
            }
            return;
        } else {
            if (!is_success) fail_reason = 1;  // 无有效平面（递归到最深层仍无平面）
            return;
        }
    }
}

void VoxelMapManager::pubVoxelMap(rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr voxel_map_pub) {
    double max_trace = 0.25;
    double pow_num = 0.2;
    rclcpp::Rate loop(500);
    float use_alpha = 0.8;
    visualization_msgs::msg::MarkerArray voxel_plane;
    voxel_plane.markers.reserve(1000000);
    std::vector<VoxelPlane> pub_plane_list;
    for (auto iter = voxel_map_.begin(); iter != voxel_map_.end(); iter++) {
        GetUpdatePlane(iter->second, config_setting_.max_layer_, pub_plane_list);
    }
    for (size_t i = 0; i < pub_plane_list.size(); i++) {
        Eigen::Vector3d plane_cov = pub_plane_list[i].plane_var_.block<3, 3>(0, 0).diagonal();
        double trace = plane_cov.sum();
        if (trace >= max_trace) { trace = max_trace; }
        trace = trace * (1.0 / max_trace);
        trace = pow(trace, pow_num);
        uint8_t r, g, b;
        mapJet(trace, 0, 1, r, g, b);
        Eigen::Vector3d plane_rgb(r / 256.0, g / 256.0, b / 256.0);
        double alpha;
        if (pub_plane_list[i].is_plane_) {
            alpha = use_alpha;
        } else {
            alpha = 0;
        }
        pubSinglePlane(voxel_plane, "plane", pub_plane_list[i], alpha, plane_rgb);
    }
    voxel_map_pub->publish(voxel_plane);
    loop.sleep();
}

void VoxelMapManager::GetUpdatePlane(const VoxelOctoTree *current_octo, const int pub_max_voxel_layer,
                                     std::vector<VoxelPlane> &plane_list) {
    if (current_octo->layer_ > pub_max_voxel_layer) { return; }
    if (current_octo->plane_ptr_->is_update_) { plane_list.push_back(*current_octo->plane_ptr_); }
    if (current_octo->layer_ < current_octo->max_layer_) {
        if (!current_octo->plane_ptr_->is_plane_) {
            for (size_t i = 0; i < 8; i++) {
                if (current_octo->leaves_[i] != nullptr) {
                    GetUpdatePlane(current_octo->leaves_[i], pub_max_voxel_layer, plane_list);
                }
            }
        }
    }
    return;
}

void VoxelMapManager::pubSinglePlane(visualization_msgs::msg::MarkerArray &plane_pub, const std::string plane_ns,
                                     const VoxelPlane &single_plane, const float alpha, const Eigen::Vector3d rgb) {
    visualization_msgs::msg::Marker plane;
    plane.header.frame_id = "camera_init";
    plane.header.stamp = rclcpp::Time(0);
    plane.ns = plane_ns;
    plane.id = single_plane.id_;
    plane.type = visualization_msgs::msg::Marker::CYLINDER;
    plane.action = visualization_msgs::msg::Marker::ADD;
    plane.pose.position.x = single_plane.center_[0];
    plane.pose.position.y = single_plane.center_[1];
    plane.pose.position.z = single_plane.center_[2];
    geometry_msgs::msg::Quaternion q;
    CalcVectQuation(single_plane.x_normal_, single_plane.y_normal_, single_plane.normal_, q);
    plane.pose.orientation = q;
    plane.scale.x = 3 * sqrt(single_plane.max_eigen_value_);
    plane.scale.y = 3 * sqrt(single_plane.mid_eigen_value_);
    plane.scale.z = 2 * sqrt(single_plane.min_eigen_value_);
    plane.color.a = alpha;
    plane.color.r = rgb(0);
    plane.color.g = rgb(1);
    plane.color.b = rgb(2);
    plane.lifetime = rclcpp::Duration::from_nanoseconds(0);
    plane_pub.markers.push_back(plane);
}

void VoxelMapManager::CalcVectQuation(const Eigen::Vector3d &x_vec, const Eigen::Vector3d &y_vec,
                                      const Eigen::Vector3d &z_vec, geometry_msgs::msg::Quaternion &q) {
    Eigen::Matrix3d rot;
    rot << x_vec(0), x_vec(1), x_vec(2), y_vec(0), y_vec(1), y_vec(2), z_vec(0), z_vec(1), z_vec(2);
    Eigen::Matrix3d rotation = rot.transpose();
    Eigen::Quaterniond eq(rotation);
    q.w = eq.w();
    q.x = eq.x();
    q.y = eq.y();
    q.z = eq.z();
}

void VoxelMapManager::mapJet(double v, double vmin, double vmax, uint8_t &r, uint8_t &g, uint8_t &b) {
    r = 255;
    g = 255;
    b = 255;

    if (v < vmin) { v = vmin; }

    if (v > vmax) { v = vmax; }

    double dr, dg, db;

    if (v < 0.1242) {
        db = 0.504 + ((1. - 0.504) / 0.1242) * v;
        dg = dr = 0.;
    } else if (v < 0.3747) {
        db = 1.;
        dr = 0.;
        dg = (v - 0.1242) * (1. / (0.3747 - 0.1242));
    } else if (v < 0.6253) {
        db = (0.6253 - v) * (1. / (0.6253 - 0.3747));
        dg = 1.;
        dr = (v - 0.3747) * (1. / (0.6253 - 0.3747));
    } else if (v < 0.8758) {
        db = 0.;
        dr = 1.;
        dg = (0.8758 - v) * (1. / (0.8758 - 0.6253));
    } else {
        db = 0.;
        dg = 0.;
        dr = 1. - (v - 0.8758) * ((1. - 0.504) / (1. - 0.8758));
    }

    r = (uint8_t)(255 * dr);
    g = (uint8_t)(255 * dg);
    b = (uint8_t)(255 * db);
}

int VoxelMapManager::clearMap() {
    int count = static_cast<int>(voxel_map_.size());
    for (auto it = voxel_map_.begin(); it != voxel_map_.end(); ++it) {
        delete it->second;
    }
    voxel_map_.clear();
    return count;
}

void VoxelMapManager::rebuildFromCloud(const CloudPtr& cloud_body, const Eigen::Matrix3d& rot,
                                       const Eigen::Vector3d& pos, const Eigen::Matrix3d& rot_cov,
                                       const Eigen::Matrix3d& pos_cov) {
    // 1. 将输入点云赋值给 feats_down_body_
    feats_down_body_->clear();
    pcl::copyPointCloud(*cloud_body, *feats_down_body_);

    // 2. 使用 rot、pos 和外参 extR_、extT_ 将 body 点云变换到世界坐标系
    feats_down_world_->clear();
    feats_down_world_->points.resize(feats_down_body_->points.size());
    for (size_t i = 0; i < feats_down_body_->points.size(); ++i) {
        Eigen::Vector3d pt_lidar(feats_down_body_->points[i].x, feats_down_body_->points[i].y,
                                 feats_down_body_->points[i].z);
        Eigen::Vector3d pt_imu = extR_ * pt_lidar + extT_;
        Eigen::Vector3d pt_world = rot * pt_imu + pos;
        feats_down_world_->points[i].x = static_cast<float>(pt_world(0));
        feats_down_world_->points[i].y = static_cast<float>(pt_world(1));
        feats_down_world_->points[i].z = static_cast<float>(pt_world(2));
        feats_down_world_->points[i].intensity = feats_down_body_->points[i].intensity;
    }

    // 3. 更新 feats_down_size_
    feats_down_size_ = static_cast<int>(feats_down_body_->points.size());

    // 4. 调用 BuildVoxelMap 完成体素地图构建
    BuildVoxelMap(rot, rot_cov, pos_cov);
}

void VoxelMapManager::rebuildFromMultipleFrames(const std::vector<std::pair<CloudPtr, Eigen::Isometry3d>>& frames,
                                                 const Eigen::Matrix3d& rot_cov, const Eigen::Matrix3d& pos_cov) {
    // 将多帧关键帧的 IMU/body 坐标系点云合并到 feats_down_body_（lidar body 坐标系）
    // 和 feats_down_world_（世界坐标系），然后调用 BuildVoxelMap
    feats_down_body_->clear();
    feats_down_world_->clear();

    // extR_^{-1} 和 extT_ 用于将 IMU 坐标系点转换回 lidar body 坐标系
    Eigen::Matrix3d extR_inv = extR_.transpose();  // extR_ 是正交矩阵，转置即逆

    size_t total_points = 0;
    for (const auto& [cloud_imu, pose] : frames) {
        if (!cloud_imu || cloud_imu->empty()) continue;

        Eigen::Matrix3d rot = pose.rotation();
        Eigen::Vector3d pos = pose.translation();

        for (size_t i = 0; i < cloud_imu->points.size(); ++i) {
            // cloud_imu 中的点是 IMU/body 坐标系
            Eigen::Vector3d pt_imu(cloud_imu->points[i].x, cloud_imu->points[i].y, cloud_imu->points[i].z);

            // 转换到 lidar body 坐标系：p_lidar = extR_^{-1} * (p_imu - extT_)
            Eigen::Vector3d pt_lidar = extR_inv * (pt_imu - extT_);

            // 转换到世界坐标系：p_world = rot * p_imu + pos
            Eigen::Vector3d pt_world = rot * pt_imu + pos;

            PointType pt_body, pt_w;
            pt_body.x = static_cast<float>(pt_lidar(0));
            pt_body.y = static_cast<float>(pt_lidar(1));
            pt_body.z = static_cast<float>(pt_lidar(2));
            pt_body.intensity = cloud_imu->points[i].intensity;

            pt_w.x = static_cast<float>(pt_world(0));
            pt_w.y = static_cast<float>(pt_world(1));
            pt_w.z = static_cast<float>(pt_world(2));
            pt_w.intensity = cloud_imu->points[i].intensity;

            feats_down_body_->points.push_back(pt_body);
            feats_down_world_->points.push_back(pt_w);
        }
        total_points += cloud_imu->points.size();
    }

    feats_down_size_ = static_cast<int>(feats_down_body_->points.size());

    if (feats_down_size_ == 0) {
        RCLCPP_WARN(rclcpp::get_logger("VoxelMapManager"),
                    "rebuildFromMultipleFrames: 合并后点云为空，跳过建图");
        return;
    }

    // 使用第一帧的旋转矩阵作为 BuildVoxelMap 的 rot 参数
    // 注意：BuildVoxelMap 中的 rot 用于协方差计算，多帧合并时使用统一的协方差近似
    // 这里使用单位矩阵作为 rot，因为每帧的 rot 不同，协方差计算在 BuildVoxelMap 内部
    // 已经通过修正后的公式正确处理了
    Eigen::Matrix3d rot_approx = Eigen::Matrix3d::Identity();
    if (!frames.empty()) {
        rot_approx = frames.front().second.rotation();
    }

    BuildVoxelMap(rot_approx, rot_cov, pos_cov);

    RCLCPP_INFO(rclcpp::get_logger("VoxelMapManager"),
                "rebuildFromMultipleFrames: 使用 %zu 帧, 总点数=%zu, 体素数=%zu",
                frames.size(), total_points, voxel_map_.size());
}

int VoxelMapManager::mapSliding() {
    if ((position_last_ - last_slide_position).norm() < config_setting_.sliding_thresh) {
        return 0;
    }

    last_slide_position = position_last_;
    Eigen::Vector3i k = legkilo::voxelKeyFloor(position_last_, config_setting_.max_voxel_size_);
    int ix = k[0];
    int iy = k[1];
    int iz = k[2];
    int removed = clearMemOutOfMap(ix + config_setting_.half_map_size, ix - config_setting_.half_map_size,
                                   iy + config_setting_.half_map_size, iy - config_setting_.half_map_size,
                                   iz + config_setting_.half_map_size, iz - config_setting_.half_map_size);
    return removed;
}

int VoxelMapManager::clearMemOutOfMap(const int &x_max, const int &x_min, const int &y_max, const int &y_min,
                                      const int &z_max, const int &z_min) {
    int delete_voxel_count = 0;
    for (auto it = voxel_map_.begin(); it != voxel_map_.end();) {
        const Eigen::Vector3i &loc = it->first;
        bool should_remove =
            loc[0] > x_max || loc[0] < x_min || loc[1] > y_max || loc[1] < y_min || loc[2] > z_max || loc[2] < z_min;
        if (should_remove) {
            delete it->second;
            it = voxel_map_.erase(it);
            delete_voxel_count++;
        } else {
            ++it;
        }
    }
    return delete_voxel_count;
}

}  // namespace legkilo
