#ifndef LEG_KILO_CORE_LOOP_CLOSURE_LOOP_CLOSURE_HANDLER_H_
#define LEG_KILO_CORE_LOOP_CLOSURE_LOOP_CLOSURE_HANDLER_H_

#include <algorithm>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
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

    // 回环位姿修正量上限 (m)，超过此值拒绝应用修正
    double max_correction_dist = 5.0;

    // 候选帧与当前帧的空间距离阈值 (m)，超过此值拒绝候选
    // 默认值 -1.0 表示使用 max_correction_dist * 2.0
    double candidate_max_dist = -1.0;

    // 连续回环冷却帧数，成功应用回环后跳过 N 帧的候选检索
    // 0 表示禁用冷却机制
    int cooldown_frames = 0;

    // 邻近轨迹回环检测（Proximity Loop Closure）
    bool proximity_loop_enable = false;       ///< 邻近回环总开关（默认关闭）
    double proximity_search_radius = -1.0;    ///< 邻近搜索半径 (m)，≤0 时回退使用 max_correction_dist
    /// 邻近回环位姿修正量上限 (m)，≤0 时回退使用 max_correction_dist
    /// 邻近回环用于修正长程漂移，修正量通常大于 ISC 回环，因此需要独立的更宽松的安全阀
    double proximity_max_correction_dist = -1.0;
    /// 邻近回环候选帧空间距离阈值 (m)，≤0 时回退使用 proximity_search_radius
    /// 用于对邻近搜索结果进行二次距离预筛选
    double proximity_candidate_max_dist = -1.0;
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
    void pushKeyframe(double timestamp, const Eigen::Isometry3d& pose,
                      const CloudPtr& cloud_world, const CloudPtr& cloud_local);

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

   private:
    /// @brief 后台回环检测线程主函数
    void loopDetectionThread();

    /// @brief 处理单个关键帧
    void processKeyframe(const KeyframeInput& input);

    /// @brief 多帧累积点云缓冲区条目
    struct FrameBuffer {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        CloudPtr cloud_local;       ///< 局部坐标系点云
        Eigen::Isometry3d pose;     ///< 对应的世界坐标系位姿
    };

    /// @brief 清理引用已被滑动窗口移除的关键帧的无效回环边
    void pruneStaleLoopEdges();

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
    void executeLoopVerification(size_t match_id, size_t query_id,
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

    // 上一个关键帧 ID（用于添加里程计因子）
    int last_keyframe_id_ = -1;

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
};

}  // namespace legkilo

#endif  // LEG_KILO_CORE_LOOP_CLOSURE_LOOP_CLOSURE_HANDLER_H_