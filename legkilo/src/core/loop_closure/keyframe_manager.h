#ifndef LEG_KILO_CORE_LOOP_CLOSURE_KEYFRAME_MANAGER_H_
#define LEG_KILO_CORE_LOOP_CLOSURE_KEYFRAME_MANAGER_H_

#include <deque>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_set>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <pcl/filters/voxel_grid.h>

#include "common/pcl_types.h"

namespace legkilo {

/// @brief 关键帧数据结构
struct Keyframe {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    size_t id = 0;                                              ///< 关键帧唯一 ID
    double timestamp = 0.0;                                     ///< 时间戳
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();     ///< 世界坐标系下的位姿
    CloudPtr cloud_world = nullptr;                             ///< 降采样后的世界坐标系点云
    CloudPtr cloud_local = nullptr;                             ///< 降采样后的 IMU/body 局部坐标系点云
    CloudPtr cloud_raw_local = nullptr;                         ///< 未降采样的原始 IMU/body 局部坐标系点云（可选，仅地形提取使用）
    bool is_invalid = false;                                    ///< 标记因边界帧补偿失败而被判定为无效的关键帧，保存时跳过
};

/// @brief 关键帧管理器配置
struct KeyframeManagerConfig {
    double keyframe_dist_thresh = 1.0;    ///< 关键帧距离阈值 (m)
    double keyframe_angle_thresh = 0.5;   ///< 关键帧角度阈值 (rad)
    size_t max_keyframes = 2000;          ///< 最大关键帧数量
    double keyframe_cloud_voxel_size = 0.0;  ///< 关键帧点云降采样分辨率 (m)，0 表示不降采样
};

/// @brief 关键帧管理器
/// 负责根据运动量自动选择关键帧，管理关键帧数据，提供查询和位姿更新接口
class KeyframeManager {
   public:
    explicit KeyframeManager(const KeyframeManagerConfig& config);
    ~KeyframeManager() = default;

    /// @brief 尝试将当前帧添加为关键帧
    /// @param timestamp 当前帧时间戳
    /// @param pose 当前帧位姿（世界坐标系）
    /// @param cloud_world 降采样后的世界坐标系点云
    /// @param cloud_local 降采样后的 IMU/body 局部坐标系点云，用于 ISC、GICP 和优化后 world 点云重建
    /// @param reject_reason 可选输出参数，当未被选为关键帧时记录拒绝原因
    /// @param override_ref_pose 可选参数，当提供时使用该位姿替代 last_kf.pose 进行运动量计算
    ///        用于边界帧场景：prev_kf 的位姿来自 ISAM2 优化，需要与对齐后的 pose 配对计算运动量
    /// @param cloud_raw_local 可选参数，未降采样的原始 IMU/body 局部坐标系点云（仅地形提取使用）
    /// @return 如果被选为关键帧则返回关键帧 ID，否则返回 std::nullopt
    std::optional<size_t> tryAddKeyframe(double timestamp,
                                          const Eigen::Isometry3d& pose,
                                          const CloudPtr& cloud_world,
                                          const CloudPtr& cloud_local,
                                          std::string* reject_reason = nullptr,
                                          const Eigen::Isometry3d* override_ref_pose = nullptr,
                                          const CloudPtr& cloud_raw_local = nullptr);

    /// @brief 按帧 ID 查询关键帧
    /// @param id 关键帧 ID
    /// @return 关键帧副本，如果不存在则返回 std::nullopt
    std::optional<Keyframe> getKeyframe(size_t id) const;

    /// @brief 更新指定关键帧的位姿（供后端优化回写）
    /// @param id 关键帧 ID
    /// @param new_pose 优化后的新位姿
    /// @return 是否更新成功
    bool updateKeyframePose(size_t id, const Eigen::Isometry3d& new_pose);

    /// @brief 将指定关键帧标记为无效（因边界帧补偿失败）
    /// @param id 关键帧 ID
    /// @return 是否标记成功（帧存在则成功）
    bool markKeyframeInvalid(size_t id);

    /// @brief 获取关键帧数量
    size_t size() const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return keyframes_.size();
    }

    /// @brief 获取最新关键帧 ID
    size_t latestId() const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return next_id_ > 0 ? next_id_ - 1 : 0;
    }

    /// @brief 获取最近 N 帧关键帧（按时间从新到旧排列）
    /// @param n 需要获取的关键帧数量
    /// @return 最近 N 帧关键帧的副本，如果不足 N 帧则返回所有可用关键帧
    std::vector<Keyframe> getRecentKeyframes(size_t n) const;

    /// @brief 获取所有关键帧的深拷贝（仅含 id、timestamp、pose、cloud_local、cloud_raw_local）
    /// @note 用于析构时基于最终优化位姿重建全局点云和轨迹。
    ///       不拷贝 cloud_world（重建时会重新计算），以控制内存峰值。
    ///       cloud_local / cloud_raw_local 通过 make_shared 深拷贝，确保不修改原始数据。
    /// @return 所有关键帧的轻量级副本
    std::vector<Keyframe> getAllKeyframes() const;

    /// @brief 获取所有关键帧的位置（用于可视化）
    /// @return 所有关键帧位置的列表
    std::vector<Eigen::Vector3d> getAllKeyframePositions() const;

    /// @brief 获取所有关键帧的 ID 和位置（用于可视化标注序号）
    /// @return (关键帧ID, 位置) 的列表
    std::vector<std::pair<size_t, Eigen::Vector3d>> getAllKeyframeIdPositions() const;

    /// @brief 获取指定帧前后各 N 帧的关键帧列表（用于 GICP Dense 模式点云合并）
    /// @param center_id 中心关键帧 ID
    /// @param n 前后各取的帧数
    /// @return 以 center_id 为中心、前后各 n 帧的关键帧副本列表（含 center 帧自身），按 ID 升序排列。
    ///         若 center_id 不存在则返回空列表；前后不足 n 帧时返回实际可用帧
    std::vector<Keyframe> getNearbyKeyframes(size_t center_id, int n) const;

    /// @brief 邻近搜索结果
    struct NearestKeyframeResult {
        size_t id;          ///< 最近邻关键帧 ID
        double distance;    ///< 与查询位置的欧氏距离 (m)
    };

    /// @brief 对未被优化覆盖的新关键帧执行 delta 左乘补偿
    /// @param from_id_exclusive 优化覆盖的最大关键帧 ID（不含），ID > from_id_exclusive 的关键帧将被补偿
    /// @param delta 左乘修正量（new_pose = delta * old_pose）
    /// @return 实际补偿的关键帧数量
    size_t applyDeltaCorrection(size_t from_id_exclusive, const Eigen::Isometry3d& delta);

    /// @brief 搜索距离指定位置最近的历史关键帧（用于邻近轨迹回环检测）
    /// @param position 查询位置（世界坐标系）
    /// @param radius 搜索半径 (m)，仅考虑距离 ≤ radius 的关键帧
    /// @param skip_ids 需要跳过的关键帧 ID 集合（如已匹配的帧）
    /// @param query_id 当前查询帧的关键帧 ID
    /// @param skip_recent 跳过最近 N 帧，仅搜索 ID ≤ query_id - skip_recent 的关键帧，
    ///        与 ISC 通道基于 ID 的跳过语义一致，避免滑动窗口移除导致的偏差
    /// @return 距离最近的满足条件的关键帧 ID 和距离，若无满足条件的则返回 std::nullopt
    std::optional<NearestKeyframeResult> findNearestKeyframe(
        const Eigen::Vector3d& position,
        double radius,
        const std::unordered_set<size_t>& skip_ids,
        size_t query_id,
        int skip_recent) const;

   private:
    /// @brief 计算两个位姿之间的平移距离
    static double computeDistance(const Eigen::Isometry3d& p1, const Eigen::Isometry3d& p2);

    /// @brief 计算两个位姿之间的旋转角度 (rad)
    static double computeAngle(const Eigen::Isometry3d& p1, const Eigen::Isometry3d& p2);

    /// @brief 执行滑动窗口策略，移除最早的关键帧
    void enforceMaxKeyframes();

    /// @brief 对关键帧点云进行降采样
    CloudPtr downsampleKeyframeCloud(const CloudPtr& cloud);

    KeyframeManagerConfig config_;
    std::deque<Keyframe> keyframes_;                        ///< 关键帧队列（按时间顺序，ID 单调递增）
    // 注意：已移除原先无意义的 id_to_index_ 映射（value == key）。
    // 利用关键帧 ID 单调递增（next_id_++）且 deque 按插入顺序存储的特性，
    // 通过 id - front().id 即可 O(1) 定位 deque 中的偏移量。
    size_t next_id_ = 0;                                    ///< 下一个关键帧 ID
    bool has_first_keyframe_ = false;                       ///< 是否已有第一个关键帧
    pcl::VoxelGrid<PointType> kf_voxel_grid_;               ///< 关键帧点云降采样滤波器
    mutable std::shared_mutex mutex_;                       ///< 读写锁，保护多线程并发访问
};

}  // namespace legkilo

#endif  // LEG_KILO_CORE_LOOP_CLOSURE_KEYFRAME_MANAGER_H_