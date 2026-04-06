#ifndef LEG_KILO_CORE_LOOP_CLOSURE_INTENSITY_SCAN_CONTEXT_H_
#define LEG_KILO_CORE_LOOP_CLOSURE_INTENSITY_SCAN_CONTEXT_H_

#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "common/pcl_types.h"

namespace legkilo {

/// @brief ISC 配置参数
struct ISCConfig {
    int ring_num = 60;            ///< 极坐标环数
    int sector_num = 60;          ///< 极坐标扇区数
    double max_range = 80.0;      ///< 最大距离 (m)
    double dist_thresh = 0.3;     ///< 相似度阈值（低于此值视为回环候选）
    int skip_recent = 50;         ///< 跳过最近的帧数
    size_t max_descriptors = 2000; ///< 描述符数据库最大容量（超出时移除最早的），应 >= max_keyframes 以避免 ISC 检索到已被移除的关键帧
    double height_weight = 0.7;   ///< 高度通道权重（强度权重 = 1.0 - height_weight）
    int min_valid_col_percent = 20; ///< 有效列最低占比（%），低于此值返回最大距离
    bool verbose = false;         ///< 是否输出描述符质量诊断日志
};

/// @brief ISC 描述符（高度 + 强度两个矩阵）
struct ISCDescriptor {
    Eigen::MatrixXd height_context;     ///< 高度描述符矩阵 (ring_num x sector_num)
    Eigen::MatrixXd intensity_context;  ///< 强度描述符矩阵 (ring_num x sector_num)
};

/// @brief 回环候选结果
struct LoopCandidate {
    size_t query_id = 0;        ///< 查询关键帧 ID
    size_t match_id = 0;        ///< 匹配的历史关键帧 ID
    double score = 0.0;         ///< ISC 距离得分（越小越相似）
    double height_dist = 0.0;   ///< 高度通道距离分量
    double intensity_dist = 0.0;///< 强度通道距离分量
    int best_shift = 0;         ///< 最佳列移位量
};

/// @brief Intensity Scan Context 场景描述与回环候选检测
/// 利用点云的几何高度和强度信息生成极坐标描述符，通过列移位匹配实现旋转不变的回环检索
class IntensityScanContext {
   public:
    explicit IntensityScanContext(const ISCConfig& config);
    ~IntensityScanContext() = default;

    /// @brief 从点云生成 ISC 描述符
    /// @param cloud 输入点云（局部坐标系，以传感器为中心，需包含 intensity 字段）
    /// @return ISC 描述符
    ISCDescriptor generateDescriptor(const CloudPtr& cloud) const;

    /// @brief 将描述符添加到数据库
    /// @param keyframe_id 关键帧 ID
    /// @param descriptor ISC 描述符
    void addDescriptor(size_t keyframe_id, const ISCDescriptor& descriptor);

    /// @brief 检测回环候选
    /// @param query_id 当前查询关键帧 ID
    /// @param query_desc 当前关键帧的 ISC 描述符
    /// @param reject_reason 可选输出参数，当未找到候选时记录拒绝原因
    /// @return 如果找到回环候选则返回 LoopCandidate，否则返回 std::nullopt
    std::optional<LoopCandidate> detectLoopClosure(size_t query_id, const ISCDescriptor& query_desc,
                                                    std::string* reject_reason = nullptr) const;

   private:
    /// @brief 计算两个 ISC 描述符之间的距离（使用列移位匹配处理旋转不变性）
    /// @param desc1 描述符1
    /// @param desc2 描述符2
    /// @param best_shift 输出最佳列移位量
    /// @param best_h_dist 输出最佳移位下的高度距离分量
    /// @param best_i_dist 输出最佳移位下的强度距离分量
    /// @return 最小距离得分
    double computeDistance(const ISCDescriptor& desc1, const ISCDescriptor& desc2,
                           int& best_shift, double& best_h_dist, double& best_i_dist) const;

    /// @brief 计算两个矩阵在给定列移位下的余弦距离
    double columnShiftDistance(const Eigen::MatrixXd& m1, const Eigen::MatrixXd& m2, int shift) const;

    ISCConfig config_;
    std::vector<size_t> keyframe_ids_;              ///< 已存储的关键帧 ID 列表
    std::vector<ISCDescriptor> descriptors_;        ///< 描述符数据库
};

}  // namespace legkilo

#endif  // LEG_KILO_CORE_LOOP_CLOSURE_INTENSITY_SCAN_CONTEXT_H_
