#include "core/loop_closure/intensity_scan_context.h"

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

#include <glog/logging.h>

namespace legkilo {

IntensityScanContext::IntensityScanContext(const ISCConfig& config) : config_(config) {}

ISCDescriptor IntensityScanContext::generateDescriptor(const CloudPtr& cloud) const {
    const int R = config_.ring_num;
    const int S = config_.sector_num;
    const double max_range = config_.max_range;
    const double ring_step = max_range / R;
    const double sector_step = 2.0 * M_PI / S;

    ISCDescriptor desc;
    desc.height_context = Eigen::MatrixXd::Zero(R, S);
    desc.intensity_context = Eigen::MatrixXd::Zero(R, S);

    // 用于计算平均强度的计数矩阵
    Eigen::MatrixXi count = Eigen::MatrixXi::Zero(R, S);

    if (!cloud || cloud->points.empty()) {
        return desc;
    }

    // 使用传感器原点 (0, 0, 0) 作为极坐标中心（输入为局部坐标系点云）
    // 设计决策：使用固定的传感器原点替代点云质心，消除非重复扫描导致的质心帧间波动，
    // 提高同一地点重访时描述符的一致性。

    for (const auto& pt : cloud->points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
            continue;
        }

        // 基于传感器原点的极坐标（直接使用点的 x, y 坐标）
        double range = std::sqrt(pt.x * pt.x + pt.y * pt.y);

        if (range > max_range || range < 1e-6) {
            continue;
        }

        // 计算极坐标索引
        double angle = std::atan2(pt.y, pt.x) + M_PI;  // [0, 2*PI)
        int ring_idx = static_cast<int>(range / ring_step);
        int sector_idx = static_cast<int>(angle / sector_step);

        // 边界保护：atan2 返回 π 时 angle=2π 导致 sector_idx==S；
        // range==max_range 时 ring_idx==R，均需 clamp
        ring_idx = std::min(ring_idx, R - 1);
        sector_idx = std::min(sector_idx, S - 1);
        ring_idx = std::max(ring_idx, 0);
        sector_idx = std::max(sector_idx, 0);

        // 高度取最大值（直接使用 z 坐标，不再减去质心高度）
        double height = pt.z;
        if (!std::isfinite(height)) {
            height = 0.0;
        }
        if (height > desc.height_context(ring_idx, sector_idx) || count(ring_idx, sector_idx) == 0) {
            desc.height_context(ring_idx, sector_idx) = height;
        }

        // 强度累加（后续取平均）
        desc.intensity_context(ring_idx, sector_idx) += pt.intensity;
        count(ring_idx, sector_idx) += 1;
    }

    // 计算平均强度
    for (int r = 0; r < R; ++r) {
        for (int s = 0; s < S; ++s) {
            if (count(r, s) > 0) {
                desc.intensity_context(r, s) /= count(r, s);
            }
        }
    }

    // NaN/Inf 防护：将描述符矩阵中的非有限值置零
    for (int r = 0; r < R; ++r) {
        for (int s = 0; s < S; ++s) {
            if (!std::isfinite(desc.height_context(r, s))) {
                desc.height_context(r, s) = 0.0;
            }
            if (!std::isfinite(desc.intensity_context(r, s))) {
                desc.intensity_context(r, s) = 0.0;
            }
        }
    }

    // 归一化处理：将高度和强度矩阵映射到统一值域，消除量纲差异
    // 高度矩阵归一化：除以最大绝对值，映射到 [-1, 1]
    double max_abs_height = desc.height_context.cwiseAbs().maxCoeff();
    if (max_abs_height > 1e-6) {
        desc.height_context /= max_abs_height;
    }

    // 强度矩阵归一化：除以最大值，映射到 [0, 1]
    double max_intensity = desc.intensity_context.maxCoeff();
    if (max_intensity > 1e-6) {
        desc.intensity_context /= max_intensity;
    }

    // 描述符质量评估日志（verbose 模式）
    if (config_.verbose) {
        int total_bins = R * S;
        int nonzero_bins = 0;
        for (int r = 0; r < R; ++r) {
            for (int s = 0; s < S; ++s) {
                if (count(r, s) > 0) {
                    nonzero_bins++;
                }
            }
        }
        double fill_rate = static_cast<double>(nonzero_bins) / total_bins * 100.0;
        if (fill_rate < 15.0) {
            LOG(WARNING) << "[ISC] 描述符填充率过低: " << std::fixed << std::setprecision(1)
                         << fill_rate << "% (" << nonzero_bins << "/" << total_bins
                         << " bins)，建议降低分辨率或增加累积帧数";
        } else {
            LOG(INFO) << "[ISC] 描述符填充率: " << std::fixed << std::setprecision(1)
                      << fill_rate << "% (" << nonzero_bins << "/" << total_bins << " bins)";
        }
    }

    return desc;
}

void IntensityScanContext::addDescriptor(size_t keyframe_id, const ISCDescriptor& descriptor) {
    keyframe_ids_.push_back(keyframe_id);
    descriptors_.push_back(descriptor);

    // 容量限制：超过最大数量时移除最早的描述符
    while (config_.max_descriptors > 0 && descriptors_.size() > config_.max_descriptors) {
        keyframe_ids_.erase(keyframe_ids_.begin());
        descriptors_.erase(descriptors_.begin());
    }
}

std::optional<LoopCandidate> IntensityScanContext::detectLoopClosure(size_t query_id,
                                                                      const ISCDescriptor& query_desc,
                                                                      std::string* reject_reason) const {
    if (descriptors_.empty()) {
        if (reject_reason) {
            *reject_reason = "描述符数据库为空（尚无历史关键帧）";
        }
        return std::nullopt;
    }

    double best_score = std::numeric_limits<double>::max();
    size_t best_match_id = 0;
    int best_shift = 0;
    double best_h_dist = 1.0;
    double best_i_dist = 1.0;

    // 确定搜索范围：跳过最近的 skip_recent 帧
    int search_end = static_cast<int>(descriptors_.size()) - config_.skip_recent;
    if (search_end <= 0) {
        if (reject_reason) {
            *reject_reason = "历史帧不足: 当前描述符数=" + std::to_string(descriptors_.size())
                           + ", 需跳过最近" + std::to_string(config_.skip_recent) + "帧"
                           + ", 可搜索范围<=0";
        }
        return std::nullopt;  // 历史帧不够，无法检索
    }

    for (int i = 0; i < search_end; ++i) {
        int shift = 0;
        double h_dist = 0.0, i_dist = 0.0;
        double score = computeDistance(query_desc, descriptors_[i], shift, h_dist, i_dist);

        // NaN 防护：跳过距离计算结果为 NaN 的候选
        if (!std::isfinite(score)) {
            continue;
        }

        if (score < best_score) {
            best_score = score;
            best_match_id = keyframe_ids_[i];
            best_shift = shift;
            best_h_dist = h_dist;
            best_i_dist = i_dist;
        }
    }

    if (best_score < config_.dist_thresh) {
        LoopCandidate candidate;
        candidate.query_id = query_id;
        candidate.match_id = best_match_id;
        candidate.score = best_score;
        candidate.height_dist = best_h_dist;
        candidate.intensity_dist = best_i_dist;
        candidate.best_shift = best_shift;

        LOG(INFO) << "[ISC] 检测到回环候选: 当前帧=" << query_id
                  << " 匹配帧=" << best_match_id
                  << " 得分=" << best_score
                  << " (高度=" << best_h_dist << ", 强度=" << best_i_dist << ")"
                  << " 移位=" << best_shift;
        return candidate;
    }

    if (reject_reason) {
        std::ostringstream oss;
        oss << "ISC得分未达阈值: 最佳得分=" << std::fixed << std::setprecision(4) << best_score
            << " (高度=" << best_h_dist << ", 强度=" << best_i_dist << ")"
            << " (阈值<" << config_.dist_thresh << ")"
            << ", 最佳匹配帧=" << best_match_id
            << ", 搜索范围=" << search_end << "帧";
        *reject_reason = oss.str();
    }

    return std::nullopt;
}

double IntensityScanContext::computeDistance(const ISCDescriptor& desc1,
                                             const ISCDescriptor& desc2,
                                             int& best_shift,
                                             double& best_h_dist,
                                             double& best_i_dist) const {
    const int S = config_.sector_num;
    double min_dist = std::numeric_limits<double>::max();
    best_shift = 0;
    best_h_dist = 1.0;
    best_i_dist = 1.0;

    const double hw = config_.height_weight;
    const double iw = 1.0 - hw;

    // 列移位匹配：遍历所有可能的列移位量
    for (int shift = 0; shift < S; ++shift) {
        // 高度和强度距离的加权组合
        double h_dist = columnShiftDistance(desc1.height_context, desc2.height_context, shift);
        double i_dist = columnShiftDistance(desc1.intensity_context, desc2.intensity_context, shift);
        double combined_dist = hw * h_dist + iw * i_dist;

        if (combined_dist < min_dist) {
            min_dist = combined_dist;
            best_shift = shift;
            best_h_dist = h_dist;
            best_i_dist = i_dist;
        }
    }

    return min_dist;
}

double IntensityScanContext::columnShiftDistance(const Eigen::MatrixXd& m1,
                                                 const Eigen::MatrixXd& m2,
                                                 int shift) const {
    const int cols = m1.cols();

    double total_dist = 0.0;
    int valid_cols = 0;

    for (int s = 0; s < cols; ++s) {
        int s_shifted = (s + shift) % cols;

        // 获取两列
        Eigen::VectorXd col1 = m1.col(s);
        Eigen::VectorXd col2 = m2.col(s_shifted);

        double norm1 = col1.norm();
        double norm2 = col2.norm();

        // 跳过全零列
        if (norm1 < 1e-6 || norm2 < 1e-6) {
            continue;
        }

        // 余弦距离 = 1 - cos(theta)
        double cos_sim = col1.dot(col2) / (norm1 * norm2);
        cos_sim = std::min(1.0, std::max(-1.0, cos_sim));  // clamp
        total_dist += (1.0 - cos_sim);
        valid_cols++;
    }

    if (valid_cols == 0) {
        return 1.0;  // 无有效列时返回最大距离
    }

    // 鲁棒性保护：当有效列数过少（不足总列数的 min_valid_col_percent%）时，
    // 认为描述符重叠区域不足以做出可靠判断，返回最大距离以避免虚假低距离导致的误匹配。
    const int min_valid_cols = std::max(1, cols * config_.min_valid_col_percent / 100);
    if (valid_cols < min_valid_cols) {
        return 1.0;
    }

    return total_dist / valid_cols;
}

}  // namespace legkilo
