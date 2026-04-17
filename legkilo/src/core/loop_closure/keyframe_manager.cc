#include "core/loop_closure/keyframe_manager.h"

#include <cmath>
#include <iomanip>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <glog/logging.h>
#include <pcl/filters/voxel_grid.h>

namespace legkilo {

KeyframeManager::KeyframeManager(const KeyframeManagerConfig& config) : config_(config) {
    // 初始化关键帧点云降采样滤波器
    if (config_.keyframe_cloud_voxel_size > 0.0) {
        kf_voxel_grid_.setLeafSize(
            static_cast<float>(config_.keyframe_cloud_voxel_size),
            static_cast<float>(config_.keyframe_cloud_voxel_size),
            static_cast<float>(config_.keyframe_cloud_voxel_size));
        LOG(INFO) << "[KeyframeManager] 关键帧点云降采样分辨率: " << config_.keyframe_cloud_voxel_size << " m";
    }
}

std::optional<size_t> KeyframeManager::tryAddKeyframe(double timestamp,
                                                       const Eigen::Isometry3d& pose,
                                                       const CloudPtr& cloud_world,
                                                       const CloudPtr& cloud_local,
                                                       std::string* reject_reason,
                                                       const Eigen::Isometry3d* override_ref_pose,
                                                       const CloudPtr& cloud_raw_local) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    // 第一帧始终作为关键帧
    if (!has_first_keyframe_) {
        Keyframe kf;
        kf.id = next_id_++;
        kf.timestamp = timestamp;
        kf.pose = pose;
        kf.cloud_world = downsampleKeyframeCloud(cloud_world);
        kf.cloud_local = downsampleKeyframeCloud(cloud_local);
        kf.cloud_raw_local = cloud_raw_local;  // 可选：未降采样的原始点云（仅地形提取使用）

        keyframes_.push_back(kf);
        // 注意：利用关键帧 ID 单调递增 + deque 连续存储的特性，
        // 通过 id - front().id 即可 O(1) 定位 deque 中的偏移量，无需额外映射。
        has_first_keyframe_ = true;

        LOG(INFO) << "[KeyframeManager] 添加第一个关键帧 ID=" << kf.id;
        return kf.id;
    }

    // 与上一关键帧比较距离和角度
    // 当提供 override_ref_pose 时，使用该位姿替代 last_kf.pose 进行运动量计算
    // 用于边界帧场景：prev_kf 的 ISAM2 优化位姿与对齐后的 pose 配对计算运动量
    const Keyframe& last_kf = keyframes_.back();
    const Eigen::Isometry3d& ref_pose = override_ref_pose ? *override_ref_pose : last_kf.pose;
    double dist = computeDistance(ref_pose, pose);
    double angle = computeAngle(ref_pose, pose);

    if (dist < config_.keyframe_dist_thresh && angle < config_.keyframe_angle_thresh) {
        if (reject_reason) {
            std::ostringstream oss;
            oss << "运动量不足: 平移=" << std::fixed << std::setprecision(3) << dist
                << "m (阈值>=" << config_.keyframe_dist_thresh << "m)"
                << ", 旋转=" << std::setprecision(3) << angle
                << "rad (阈值>=" << config_.keyframe_angle_thresh << "rad)";
            *reject_reason = oss.str();
        }
        return std::nullopt;  // 运动量不足，不选为关键帧
    }

    // 添加新关键帧
    Keyframe kf;
    kf.id = next_id_++;
    kf.timestamp = timestamp;
    kf.pose = pose;
    kf.cloud_world = downsampleKeyframeCloud(cloud_world);
    kf.cloud_local = downsampleKeyframeCloud(cloud_local);
    kf.cloud_raw_local = cloud_raw_local;  // 可选：未降采样的原始点云（仅地形提取使用）

    keyframes_.push_back(kf);

    // 执行滑动窗口策略
    enforceMaxKeyframes();

    LOG(INFO) << "[KeyframeManager] 添加关键帧 ID=" << kf.id
              << " dist=" << dist << "m angle=" << angle << "rad"
              << " 总数=" << keyframes_.size();
    return kf.id;
}

std::optional<Keyframe> KeyframeManager::getKeyframe(size_t id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    if (keyframes_.empty()) {
        return std::nullopt;
    }
    // 利用关键帧 ID 单调递增（next_id_++）且 deque 按插入顺序存储的特性，
    // 通过 id - front().id 直接计算 deque 偏移量，实现 O(1) 查找。
    // 这比之前的 O(N) 线性搜索在 max_keyframes=2000 时显著更快。
    size_t front_id = keyframes_.front().id;
    if (id < front_id) {
        return std::nullopt;  // 该关键帧已被滑动窗口移除
    }
    size_t offset = id - front_id;
    if (offset >= keyframes_.size()) {
        return std::nullopt;  // ID 超出当前 deque 范围（尚未添加）
    }
    // 防御性检查：确认 deque 中该位置的关键帧 ID 确实匹配
    const auto& kf = keyframes_[offset];
    if (kf.id != id) {
        // 理论上不应发生（除非 ID 分配逻辑被修改），回退到线性搜索
        LOG(WARNING) << "[KeyframeManager] O(1) 查找 ID 不匹配: 期望=" << id << " 实际=" << kf.id << "，回退线性搜索";
        for (const auto& k : keyframes_) {
            if (k.id == id) return k;
        }
        return std::nullopt;
    }
    return kf;
}

bool KeyframeManager::updateKeyframePose(size_t id, const Eigen::Isometry3d& new_pose) {
    std::unique_lock<std::shared_mutex> lock(mutex_);

    // O(1) 定位关键帧（与 getKeyframe 相同的偏移量计算策略）
    Keyframe* kf_ptr = nullptr;
    if (!keyframes_.empty()) {
        size_t front_id = keyframes_.front().id;
        if (id >= front_id) {
            size_t offset = id - front_id;
            if (offset < keyframes_.size() && keyframes_[offset].id == id) {
                kf_ptr = &keyframes_[offset];
            }
        }
    }
    // 回退线性搜索（防御性）
    if (!kf_ptr) {
        for (auto& k : keyframes_) {
            if (k.id == id) { kf_ptr = &k; break; }
        }
    }
    if (kf_ptr) {
        auto& kf = *kf_ptr;
        {
            kf.pose = new_pose;

            // 使用新位姿和 cloud_local 重新计算 cloud_world
            if (kf.cloud_local && !kf.cloud_local->empty()) {
                if (!kf.cloud_world) {
                    kf.cloud_world = std::make_shared<PointCloudType>();
                }
                kf.cloud_world->clear();
                kf.cloud_world->points.resize(kf.cloud_local->points.size());

                Eigen::Matrix3d rot = new_pose.rotation();
                Eigen::Vector3d trans = new_pose.translation();

                for (size_t i = 0; i < kf.cloud_local->points.size(); ++i) {
                    const auto& pt_in = kf.cloud_local->points[i];
                    auto& pt_out = kf.cloud_world->points[i];

                    Eigen::Vector3d p(pt_in.x, pt_in.y, pt_in.z);
                    Eigen::Vector3d p_out = rot * p + trans;
                    pt_out.x = static_cast<float>(p_out.x());
                    pt_out.y = static_cast<float>(p_out.y());
                    pt_out.z = static_cast<float>(p_out.z());
                    pt_out.intensity = pt_in.intensity;
                    pt_out.curvature = pt_in.curvature;

                    // 变换法向量
                    Eigen::Vector3d n(pt_in.normal_x, pt_in.normal_y, pt_in.normal_z);
                    Eigen::Vector3d n_out = rot * n;
                    pt_out.normal_x = static_cast<float>(n_out.x());
                    pt_out.normal_y = static_cast<float>(n_out.y());
                    pt_out.normal_z = static_cast<float>(n_out.z());
                }
            } else {
                LOG(WARNING) << "[KeyframeManager] 关键帧 ID=" << id
                             << " 的 cloud_local 为空，仅更新位姿，cloud_world 未重新变换";
            }

            return true;
        }
    }
    LOG(WARNING) << "[KeyframeManager] 更新位姿失败，未找到关键帧 ID=" << id;
    return false;
}

bool KeyframeManager::markKeyframeInvalid(size_t id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);

    // O(1) 定位关键帧
    Keyframe* kf_ptr = nullptr;
    if (!keyframes_.empty()) {
        size_t front_id = keyframes_.front().id;
        if (id >= front_id) {
            size_t offset = id - front_id;
            if (offset < keyframes_.size() && keyframes_[offset].id == id) {
                kf_ptr = &keyframes_[offset];
            }
        }
    }
    // 回退线性搜索（防御性）
    if (!kf_ptr) {
        for (auto& k : keyframes_) {
            if (k.id == id) { kf_ptr = &k; break; }
        }
    }
    if (kf_ptr) {
        kf_ptr->is_invalid = true;
        LOG(WARNING) << "[KeyframeManager] 关键帧 ID=" << id << " 已标记为无效（边界帧补偿失败）";
        return true;
    }
    LOG(WARNING) << "[KeyframeManager] 标记无效失败，未找到关键帧 ID=" << id;
    return false;
}

double KeyframeManager::computeDistance(const Eigen::Isometry3d& p1, const Eigen::Isometry3d& p2) {
    return (p1.translation() - p2.translation()).norm();
}

double KeyframeManager::computeAngle(const Eigen::Isometry3d& p1, const Eigen::Isometry3d& p2) {
    // 计算相对旋转的角度
    Eigen::Matrix3d delta_rot = p1.rotation().transpose() * p2.rotation();
    // 使用 AngleAxis 提取旋转角度
    double trace = delta_rot.trace();
    // clamp trace 到 [-1, 3] 范围，避免数值误差
    // 旋转矩阵 trace ∈ [-1, 3]，clamp 后 (trace-1)/2 ∈ [-1, 1]，传入 acos 安全
    trace = std::min(3.0, std::max(-1.0, trace));
    double angle = std::acos((trace - 1.0) / 2.0);
    return angle;
}

void KeyframeManager::enforceMaxKeyframes() {
    while (keyframes_.size() > config_.max_keyframes) {
        size_t removed_id = keyframes_.front().id;
        // 不再需要维护 id_to_index_ 映射，O(1) 查找基于 ID 单调递增特性
        keyframes_.pop_front();
        LOG(INFO) << "[KeyframeManager] 滑动窗口移除关键帧 ID=" << removed_id;
    }
}

CloudPtr KeyframeManager::downsampleKeyframeCloud(const CloudPtr& cloud) {
    if (config_.keyframe_cloud_voxel_size <= 0.0 || !cloud || cloud->empty()) {
        return cloud;  // 不降采样，直接返回原始点云
    }
    CloudPtr cloud_filtered(new PointCloudType());
    kf_voxel_grid_.setInputCloud(cloud);
    kf_voxel_grid_.filter(*cloud_filtered);
    return cloud_filtered;
}

std::vector<Keyframe> KeyframeManager::getRecentKeyframes(size_t n) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<Keyframe> result;
    if (keyframes_.empty() || n == 0) {
        return result;
    }
    size_t count = std::min(n, keyframes_.size());
    result.reserve(count);
    // 从最新的关键帧开始，向前取 count 帧
    for (size_t i = 0; i < count; ++i) {
        result.push_back(keyframes_[keyframes_.size() - 1 - i]);
    }
    return result;
}

std::vector<Keyframe> KeyframeManager::getAllKeyframes() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<Keyframe> result;
    result.reserve(keyframes_.size());
    for (const auto& kf : keyframes_) {
        Keyframe copy;
        copy.id = kf.id;
        copy.timestamp = kf.timestamp;
        copy.pose = kf.pose;
        copy.is_invalid = kf.is_invalid;
        // 深拷贝 cloud_local，确保不修改原始数据
        if (kf.cloud_local && !kf.cloud_local->empty()) {
            copy.cloud_local = std::make_shared<PointCloudType>(*kf.cloud_local);
        }
        // 深拷贝 cloud_raw_local（可选，仅地形提取使用）
        if (kf.cloud_raw_local && !kf.cloud_raw_local->empty()) {
            copy.cloud_raw_local = std::make_shared<PointCloudType>(*kf.cloud_raw_local);
        }
        // 不拷贝 cloud_world，重建时会重新计算
        copy.cloud_world = nullptr;
        result.push_back(std::move(copy));
    }
    return result;
}

std::vector<Eigen::Vector3d> KeyframeManager::getAllKeyframePositions() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<Eigen::Vector3d> positions;
    positions.reserve(keyframes_.size());
    for (const auto& kf : keyframes_) {
        // 跳过已被标记为无效的帧，避免可视化中出现异常位置的标记点
        if (kf.is_invalid) continue;
        positions.push_back(kf.pose.translation());
    }
    return positions;
}

std::vector<std::pair<size_t, Eigen::Vector3d>> KeyframeManager::getAllKeyframeIdPositions() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<std::pair<size_t, Eigen::Vector3d>> result;
    result.reserve(keyframes_.size());
    for (const auto& kf : keyframes_) {
        // 跳过已被标记为无效的帧，避免可视化中出现异常位置的标记点
        if (kf.is_invalid) continue;
        result.emplace_back(kf.id, kf.pose.translation());
    }
    return result;
}

std::vector<Keyframe> KeyframeManager::getNearbyKeyframes(size_t center_id, int n) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<Keyframe> result;

    if (keyframes_.empty() || n <= 0) {
        return result;
    }

    // O(1) 定位 center 帧在 deque 中的偏移量
    size_t front_id = keyframes_.front().id;
    if (center_id < front_id) {
        return result;  // 该关键帧已被滑动窗口移除
    }
    size_t center_offset = center_id - front_id;
    if (center_offset >= keyframes_.size()) {
        return result;  // ID 超出当前 deque 范围
    }
    // 防御性检查：确认 deque 中该位置的关键帧 ID 确实匹配
    if (keyframes_[center_offset].id != center_id) {
        LOG(WARNING) << "[KeyframeManager] getNearbyKeyframes: O(1) 查找 ID 不匹配: 期望="
                     << center_id << " 实际=" << keyframes_[center_offset].id;
        return result;
    }

    // 计算实际可取的前后范围（处理边界情况）
    size_t start = (center_offset >= static_cast<size_t>(n)) ? (center_offset - n) : 0;
    size_t end = std::min(center_offset + static_cast<size_t>(n), keyframes_.size() - 1);

    result.reserve(end - start + 1);
    for (size_t i = start; i <= end; ++i) {
        result.push_back(keyframes_[i]);
    }
    return result;
}

size_t KeyframeManager::applyDeltaCorrection(size_t from_id_exclusive, const Eigen::Isometry3d& delta) {
    std::unique_lock<std::shared_mutex> lock(mutex_);

    size_t corrected_count = 0;
    for (auto& kf : keyframes_) {
        if (kf.id <= from_id_exclusive) {
            continue;  // 跳过已被优化覆盖的关键帧
        }

        // 左乘 delta 修正位姿
        Eigen::Isometry3d new_pose = delta * kf.pose;
        kf.pose = new_pose;

        // 使用修正后的位姿重新变换 cloud_world（复用 updateKeyframePose 中的逻辑）
        if (kf.cloud_local && !kf.cloud_local->empty()) {
            if (!kf.cloud_world) {
                kf.cloud_world = std::make_shared<PointCloudType>();
            }
            kf.cloud_world->clear();
            kf.cloud_world->points.resize(kf.cloud_local->points.size());

            Eigen::Matrix3d rot = new_pose.rotation();
            Eigen::Vector3d trans = new_pose.translation();

            for (size_t i = 0; i < kf.cloud_local->points.size(); ++i) {
                const auto& pt_in = kf.cloud_local->points[i];
                auto& pt_out = kf.cloud_world->points[i];

                Eigen::Vector3d p(pt_in.x, pt_in.y, pt_in.z);
                Eigen::Vector3d p_out = rot * p + trans;
                pt_out.x = static_cast<float>(p_out.x());
                pt_out.y = static_cast<float>(p_out.y());
                pt_out.z = static_cast<float>(p_out.z());
                pt_out.intensity = pt_in.intensity;
                pt_out.curvature = pt_in.curvature;

                // 变换法向量
                Eigen::Vector3d n(pt_in.normal_x, pt_in.normal_y, pt_in.normal_z);
                Eigen::Vector3d n_out = rot * n;
                pt_out.normal_x = static_cast<float>(n_out.x());
                pt_out.normal_y = static_cast<float>(n_out.y());
                pt_out.normal_z = static_cast<float>(n_out.z());
            }
        }

        corrected_count++;
    }

    return corrected_count;
}

std::optional<KeyframeManager::NearestKeyframeResult> KeyframeManager::findNearestKeyframe(
    const Eigen::Vector3d& position,
    double radius,
    const std::unordered_set<size_t>& skip_ids,
    size_t query_id,
    int skip_recent) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);

    // 基于 ID 的跳过：仅搜索 ID ≤ max_allowed_id 的关键帧
    // 当 query_id < skip_recent 时（系统启动初期），搜索范围为空
    const size_t max_allowed_id = (static_cast<int>(query_id) >= skip_recent)
                                      ? (query_id - static_cast<size_t>(skip_recent))
                                      : 0;
    if (static_cast<int>(query_id) < skip_recent) {
        return std::nullopt;
    }

    double best_dist = std::numeric_limits<double>::max();
    size_t best_id = 0;
    bool found = false;

    for (const auto& kf : keyframes_) {
        // 基于 ID 跳过最近帧（与 ISC 通道语义一致）
        if (kf.id > max_allowed_id) {
            continue;
        }

        // 跳过已在去重集合中的帧
        if (skip_ids.count(kf.id) > 0) {
            continue;
        }

        // 跳过已被标记为无效的帧（边界帧补偿失败）
        if (kf.is_invalid) {
            continue;
        }

        double dist = (kf.pose.translation() - position).norm();
        if (dist <= radius && dist < best_dist) {
            best_dist = dist;
            best_id = kf.id;
            found = true;
        }
    }

    if (!found) {
        return std::nullopt;
    }

    NearestKeyframeResult result;
    result.id = best_id;
    result.distance = best_dist;
    return result;
}

}  // namespace legkilo