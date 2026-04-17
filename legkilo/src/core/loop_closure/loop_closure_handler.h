#ifndef LEG_KILO_CORE_LOOP_CLOSURE_LOOP_CLOSURE_HANDLER_H_
#define LEG_KILO_CORE_LOOP_CLOSURE_LOOP_CLOSURE_HANDLER_H_

#include <algorithm>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <pcl/filters/voxel_grid.h>

#include "common/pcl_types.h"
#include "core/loop_closure/intensity_scan_context.h"
#include "core/loop_closure/keyframe_manager.h"
#include "core/loop_closure/loop_gicp_verifier.h"
#include "core/loop_closure/pose_graph_optimizer.h"

namespace legkilo {

/// @brief 回环检测总配置
struct LoopClosureConfig {
    // 关键帧管理
    KeyframeManagerConfig keyframe_config;

    // ISC 描述符
    ISCConfig isc_config;

    // 多帧累积
    int isc_accumulate_frames = 5;  ///< ISC 描述符多帧累积帧数（1=单帧模式）

    // GICP 几何验证
    LoopGicpConfig gicp_config;

    // 总开关
    bool enable = false;

    // 线程资源控制
    int loop_thread_sleep_ms = 10;   // 每次回环处理后休眠毫秒数，主动让出 CPU
    size_t max_queue_size = 5;       // 关键帧队列最大长度，超出时丢弃最旧帧

    // 终端提示详细程度控制
    bool verbose = false;  // true: 输出所有级别提示（候选/成功/失败）; false: 仅输出成功提示

    // 调试模式：GICP 几何验证完成后跳过位姿图优化和回环边添加
    bool debug = false;

    // 回环预检查阈值 (m)，预估修正量超过此值×1.2 时拒绝添加回环因子
    double max_correction_dist = 5.0;

    // GICP 配准结果一致性校验参数
    double consistency_ratio_thresh = 0.3;        ///< T_trans_norm / spatial_distance 的最小比率阈值
    double min_dist_for_consistency_check = 1.0;  ///< 帧间空间距离低于此值时跳过一致性校验 (m)

    // GICP 配准结果与初始猜测的旋转一致性检查
    double max_yaw_deviation = 30.0;  ///< 配准结果 yaw 与初始猜测 yaw 的最大允许偏差 (°)

    // 候选帧与当前帧的空间距离阈值 (m)，超过此值拒绝候选
    // 默认值 -1.0 表示使用 max_correction_dist * 2.0
    double candidate_max_dist = -1.0;

    // 连续回环冷却帧数，成功应用回环后跳过 N 帧的候选检索
    // 0 表示禁用冷却机制
    int cooldown_frames = 0;

    // 邻近轨迹回环检测（Proximity Loop Closure）
    bool proximity_loop_enable = false;       ///< 邻近回环总开关（默认关闭）
    double proximity_search_radius = -1.0;    ///< 邻近搜索半径 (m)，≤0 时回退使用 max_correction_dist
    /// 邻近回环预检查阈值 (m)，≤0 时回退使用 max_correction_dist
    /// 邻近回环用于修正长程漂移，修正量通常大于 ISC 回环，因此需要独立的更宽松的预检查阈值
    double proximity_max_correction_dist = -1.0;

    // 边界帧补偿失败阈值倍数（boundary_fail_thresh = keyframe_dist_thresh × boundary_fail_multiplier）
    // 推荐范围 2.0 ~ 8.0，越小越严格；超过阈值的边界帧将被标记为无效帧（is_invalid）
    double boundary_fail_multiplier = 8.0;

    // 非边界帧严重异常阈值倍数（error_thresh = keyframe_dist_thresh × odom_error_multiplier）
    // 超过此阈值的非边界帧里程计因子将被拒绝，必须 > 1.0（默认 5.0）
    double odom_error_multiplier = 5.0;

    // 连续跳过计数器触发强制接纳的阈值（默认 3）
    // 当非边界帧里程计因子连续被拒绝达到此次数时，强制接纳当前帧（使用放松噪声模型）
    int max_consecutive_skip = 3;

    // 跨帧因子跳过帧数硬上限（默认 5）
    // 当跨帧因子跳过的中间帧数超过此值时，无条件强制接纳当前帧
    int max_skip_frames = 5;

    // 位姿图优化噪声参数
    PoseGraphConfig pose_graph_config;
};

/// @brief 回环连接信息（仅存储 ID，位姿在发布时实时查询）
struct LoopEdge {
    size_t from_id;
    size_t to_id;
};

/// @brief 带位姿的回环连接信息（用于可视化发布）
struct LoopEdgeWithPose {
    size_t from_id;
    size_t to_id;
    Eigen::Vector3d from_pos;
    Eigen::Vector3d to_pos;
};

/// @brief 回环位姿修正量（用于前端状态校正）
struct LoopCorrection {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Matrix3d delta_rot = Eigen::Matrix3d::Identity();  ///< 旋转修正量（左乘）
    Eigen::Vector3d delta_pos = Eigen::Vector3d::Zero();      ///< 平移修正量
    double max_correction = 0.0;                               ///< 最大修正量 (m)
    bool valid = false;                                        ///< 是否有效
};

/// @brief 待处理的关键帧数据
struct KeyframeInput {
    double timestamp;
    Eigen::Isometry3d pose;
    CloudPtr cloud_world;
    CloudPtr cloud_local;  ///< IMU/body 局部坐标系点云
    CloudPtr cloud_raw_local;  ///< 未降采样的原始 IMU/body 局部坐标系点云（可选，仅地形提取使用）
    /// @brief 入队时 correction_pending_ 的快照值
    /// 用于消除跨线程竞态：在前端线程 pushKeyframe() 时记录，
    /// 回环线程 processKeyframe() 时读取，替代实时查询 correction_pending_.load()
    bool needs_delta_correction = false;
};

/// @brief 回环检测主控制器
/// 组合关键帧管理、ISC 描述符、GICP 验证、GTSAM 优化，在独立后台线程中异步运行
class LoopClosureHandler {
   public:
    explicit LoopClosureHandler(const LoopClosureConfig& config);
    ~LoopClosureHandler();

    /// @brief 启动后台回环检测线程
    void start();

    /// @brief 停止后台线程
    void stop();

    /// @brief 将新帧数据推入处理队列（线程安全，供前端调用）
    /// @param timestamp 时间戳
    /// @param pose 当前帧位姿
    /// @param cloud_world 降采样后的世界坐标系点云
    /// @param cloud_local 降采样后的 IMU/body 局部坐标系点云
    /// @param cloud_raw_local 未降采样的原始 IMU/body 局部坐标系点云（可选，仅地形提取使用）
    void pushKeyframe(double timestamp, const Eigen::Isometry3d& pose,
                      const CloudPtr& cloud_world, const CloudPtr& cloud_local,
                      const CloudPtr& cloud_raw_local = nullptr);

    /// @brief 获取所有已检测到的回环边（仅 ID）
    std::vector<LoopEdge> getLoopEdges() const;

    /// @brief 获取所有已检测到的回环边（含实时位姿，用于可视化）
    /// @note 位姿从 KeyframeManager 实时查询，始终反映最新优化结果
    std::vector<LoopEdgeWithPose> getLoopEdgesWithPose() const;

    /// @brief 获取回环检测次数
    size_t getLoopCount() const { return loop_count_.load(); }

    /// @brief 获取并消费最新的位姿修正量（线程安全，仅可消费一次）
    /// @return 如果有新的修正量则返回有效的 LoopCorrection，否则返回 valid=false
    LoopCorrection consumeCorrection();

    /// @brief 获取最近 N 帧关键帧（代理 KeyframeManager::getRecentKeyframes）
    /// @param n 需要获取的关键帧数量
    /// @return 最近 N 帧关键帧的副本
    std::vector<Keyframe> getRecentKeyframes(size_t n) const;

    /// @brief 获取所有关键帧的深拷贝（代理 KeyframeManager::getAllKeyframes）
    /// @note 用于析构时基于最终优化位姿重建全局点云和轨迹
    /// @return 所有关键帧的轻量级副本，若 KeyframeManager 为空则返回空向量
    std::vector<Keyframe> getAllKeyframes() const;

    /// @brief 获取所有关键帧位置（代理 KeyframeManager::getAllKeyframePositions，用于可视化）
    /// @return 所有关键帧位置的列表
    std::vector<Eigen::Vector3d> getAllKeyframePositions() const;

    /// @brief 获取所有关键帧的 ID 和位置（代理 KeyframeManager::getAllKeyframeIdPositions，用于可视化标注序号）
    /// @return (关键帧ID, 位置) 的列表
    std::vector<std::pair<size_t, Eigen::Vector3d>> getAllKeyframeIdPositions() const;

    /// @brief 刷新暂缓的里程计因子（在修正量被消费后调用）
    /// @note 仅在回环线程中调用，不在主线程中调用，避免跨线程访问 deferred_odom_factors_
    void flushDeferredOdomFactors();

   private:
    /// @brief 后台回环检测线程主函数
    void loopDetectionThread();

    /// @brief 处理单个关键帧
    void processKeyframe(KeyframeInput input);

    /// @brief 多帧累积点云缓冲区条目
    struct FrameBuffer {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        CloudPtr cloud_local;       ///< 局部坐标系点云
        Eigen::Isometry3d pose;     ///< 对应的世界坐标系位姿
    };

    /// @brief 清理引用已被滑动窗口移除的关键帧的无效回环边
    void pruneStaleLoopEdges();

    /// @brief 统一清除所有边界帧相关状态变量
    /// 将 has_boundary_info_、last_optimized_kf_id_、boundary_delta_、
    /// boundary_query_old_pose_、boundary_query_id_、boundary_frame_counter_ 重置为初始值。
    /// 用于替代分散在多处的手动清除代码，避免遗漏字段重置。
    void clearBoundaryInfo();

    /// @brief 检查边界帧补偿是否失败（相对平移超过 boundary_fail_thresh）
    /// 封装公共逻辑：阈值计算、ERROR 日志、ensureInitialValue、markKeyframeInvalid
    /// @param from_id 起始帧 ID
    /// @param to_id 目标帧 ID
    /// @param rel_trans 里程计因子的相对平移量 (m)
    /// @param to_pose 目标帧位姿（用于 ensureInitialValue）
    /// @param path_name 调用路径名称（用于日志区分，如"暂缓路径"、"直接路径"、"flush 路径"）
    /// @return true 表示补偿失败（调用方应跳过该因子），false 表示补偿正常
    bool checkBoundaryCompensationFailure(size_t from_id, size_t to_id,
                                          double rel_trans,
                                          const Eigen::Isometry3d& to_pose,
                                          const std::string& path_name);

    /// @brief 使用新位姿重新变换 cloud_world（从 cloud_local 重建）
    /// @param input 关键帧输入数据，cloud_world 将被原地替换
    /// @param new_pose 新的世界坐标系位姿
    /// @note 包含法向量旋转和 curvature/intensity 拷贝，与 KeyframeManager::updateKeyframePose() 一致
    void retransformCloudWorld(KeyframeInput& input, const Eigen::Isometry3d& new_pose);

    /// @brief 回环候选来源标识
    enum class LoopSource {
        ISC,        ///< ISC 描述符匹配
        Proximity   ///< 空间邻近搜索
    };

    /// @brief 执行 GICP 几何验证及后续位姿图优化流水线（ISC 和 Proximity 共用）
    /// @param match_id 匹配帧 ID
    /// @param query_id 当前帧 ID（查询帧）
    /// @param init_guess GICP 初始猜测（T_match_query）
    /// @param source 回环候选来源（用于日志区分）
    /// @param isc_score ISC 得分（仅 ISC 来源有效，Proximity 传 -1.0）
    /// @return true 表示回环验证成功并已应用优化，false 表示验证失败或被安全阀拒绝
    bool executeLoopVerification(size_t match_id, size_t query_id,
                                 const Eigen::Isometry3d& init_guess,
                                 LoopSource source, double isc_score);

    LoopClosureConfig config_;

    // 子模块
    std::unique_ptr<KeyframeManager> keyframe_manager_;
    std::unique_ptr<IntensityScanContext> isc_;
    std::unique_ptr<LoopGicpVerifier> gicp_verifier_;
    std::unique_ptr<PoseGraphOptimizer> pose_graph_;

    // 线程安全的输入队列
    std::deque<KeyframeInput> input_queue_;
    mutable std::mutex queue_mutex_;

    // 回环边（用于可视化）
    std::vector<LoopEdge> loop_edges_;
    mutable std::mutex edges_mutex_;

    // 后台线程
    std::unique_ptr<std::thread> loop_thread_;
    std::atomic<bool> running_{false};
    std::atomic<size_t> loop_count_{0};

    // [H-03 Fix] 使用 std::optional<size_t> 替代 int = -1，避免 -1 被隐式转换为
    // SIZE_MAX 导致被误判为有效关键帧 ID 的类型符号不匹配问题。
    std::optional<size_t> last_keyframe_id_;

    // 多帧累积点云缓冲区（滑动窗口，存储最近帧的 cloud_local 和位姿）
    std::deque<FrameBuffer> frame_buffer_;
    pcl::VoxelGrid<PointType> accumulate_voxel_grid_;  ///< 累积点云降采样滤波器

    // 回环位姿修正量（供前端消费）
    LoopCorrection pending_correction_;
    mutable std::mutex correction_mutex_;

    // 已成功匹配的历史帧 ID 集合（用于去重，防止同一历史帧被重复匹配）
    std::unordered_set<size_t> matched_frame_ids_;

    // 连续回环冷却计数器，> 0 时跳过候选检索
    int cooldown_counter_ = 0;

    // 回环修正未消费标志位（atomic，跨线程安全）
    // 生命周期：executeLoopVerification() 中设置 true → consumeCorrection() 中清除 false
    std::atomic<bool> correction_pending_{false};

    /// @brief 暂缓的里程计因子（仅回环线程访问，无需加锁）
    struct DeferredOdomFactor {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        size_t from_id;
        size_t to_id;
        Eigen::Isometry3d from_pose;
        Eigen::Isometry3d to_pose;
        bool needs_delta_correction = false;  ///< 入队时帧的 delta 修正状态，flush 时据此选择初始值计算方式
        double noise_scale = 1.0;  ///< 噪声放松倍数（边界帧场景下 > 1.0，降低因子约束力）
    };
    std::vector<DeferredOdomFactor> deferred_odom_factors_;

    /// @brief 回环优化产生的 delta 变换（仅回环线程读写，无需 atomic 或加锁）
    /// 生命周期：executeLoopVerification() 中设置 → loopDetectionThread() 中 flushDeferredOdomFactors() 后清除
    /// 与 correction_pending_ 解耦，避免前端 consumeCorrection() 清除标志位导致"夹缝帧"漏补偿
    Eigen::Isometry3d pending_delta_ = Eigen::Isometry3d::Identity();
    bool has_pending_delta_ = false;  ///< 是否有待处理的 delta（仅回环线程读写）

    /// @brief 边界帧检测相关变量（仅回环线程读写，无需加锁）
    /// last_optimized_kf_id_: 最近一次 ISAM2 优化覆盖的最大关键帧 ID
    ///   生命周期：executeLoopVerification() 中设置 → processKeyframe() 中边界帧对齐后清除
    ///   用于检测边界帧：prev_kf->id <= last_optimized_kf_id_ 且当前帧 > last_optimized_kf_id_
    size_t last_optimized_kf_id_ = 0;
    bool has_boundary_info_ = false;  ///< 是否有待处理的边界帧信息

    /// @brief 边界帧专用 delta 变换（独立于 pending_delta_，不受 has_pending_delta_ 清除影响）
    /// 生命周期：executeLoopVerification() 中保存 → processKeyframe() 中边界帧对齐后由 clearBoundaryInfo() 清除
    /// 【独立存储必要性】pending_delta_ 在 loopDetectionThread() 的 flush 阶段被重置为 Identity，
    ///   而 boundary_delta_ 需要保留到边界帧成功处理后才清除。关键场景：
    ///   executeLoopVerification() → [帧入队] → flush(pending_delta_ 重置) → processKeyframe(边界帧)
    ///   此时场景C的近似公式 boundary_delta_.inverse() * prev_kf->pose 仍需要有效的 delta 值，
    ///   若复用 pending_delta_ 则会因其已被重置为 Identity 而导致公式错误。
    Eigen::Isometry3d boundary_delta_ = Eigen::Isometry3d::Identity();

    /// @brief 边界帧对齐精确公式所需变量（仅回环线程读写，无需加锁）
    /// boundary_query_old_pose_: query_id 帧在 ISAM2 优化前的旧位姿
    ///   用于精确推导 prev_kf 在修正前的位姿，避免依赖 delta 均匀性假设
    /// boundary_query_id_: 触发边界帧信息的 query_id
    ///   用于 processKeyframe() 中验证 prev_kf->id == query_id
    /// boundary_frame_counter_: 边界帧安全超时计数器
    ///   防止 has_boundary_info_ 永久残留
    Eigen::Isometry3d boundary_query_old_pose_ = Eigen::Isometry3d::Identity();
    size_t boundary_query_id_ = 0;
    size_t boundary_frame_counter_ = 0;

    /// @brief 边界帧对齐精确公式所需的旧位姿映射（仅回环线程读写，无需加锁）
    /// 存储 ISAM2 优化覆盖范围内所有帧在优化前的旧位姿 (id -> old_pose)。
    /// 用于场景C（prev_kf != query_id）时精确查找 prev_kf 的旧位姿，
    /// 避免依赖 delta 均匀性假设的近似公式 boundary_delta_.inverse() * prev_kf->pose。
    /// 生命周期：executeLoopVerification() 中保存 → clearBoundaryInfo() 中清除
    std::map<size_t, Eigen::Isometry3d> boundary_old_poses_;

    /// @brief 非边界帧里程计因子连续跳过计数器（仅回环线程读写，无需加锁）
    /// 当连续跳过次数达到 config_.max_consecutive_skip 时，强制接纳当前帧
    /// 生命周期：非边界帧异常时递增 → 里程计因子成功添加后重置为 0
    int consecutive_skip_count_ = 0;

    /// @brief 安全阀触发标志（仅回环线程读写，无需加锁）
    /// 当安全阀触发回滚位姿后设置为 true，下一个关键帧到来时检查此标志
    /// 若存在丢帧则为该帧添加先验因子（重启帧），否则按正常流程处理
    bool safety_valve_triggered_ = false;

    /// @brief 安全阀回滚统一辅助方法
    /// 封装快照恢复 + KeyframeManager 位姿回滚 + 安全阀标记的完整流程，
    /// 仅在 NaN/Inf 安全阀触发时调用。
    /// @param old_poses 优化前的旧位姿映射（用于回滚 KeyframeManager 和兜底方案）
    /// @param reason 回滚原因描述（用于日志记录）
    /// @return true 表示回滚成功
    bool rollbackOptimization(const std::map<size_t, Eigen::Isometry3d>& old_poses,
                              const std::string& reason);
};

}  // namespace legkilo

#endif  // LEG_KILO_CORE_LOOP_CLOSURE_LOOP_CLOSURE_HANDLER_H_