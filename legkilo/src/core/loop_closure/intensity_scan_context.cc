#include "core/loop_closure/intensity_scan_context.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

#include <glog/logging.h>

#ifdef _OPENMP
#include <omp.h>
#endif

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

ISCDescriptorCache IntensityScanContext::computeCache(const ISCDescriptor& desc) const {
    ISCDescriptorCache cache;

    // ring_key 计算：对描述符矩阵按行取均值，得到 R 维紧凑特征向量
    cache.ring_key_height = desc.height_context.rowwise().mean();
    cache.ring_key_intensity = desc.intensity_context.rowwise().mean();

    // col_norms 计算：对描述符矩阵按列取 L2 范数，得到 S 维向量
    cache.height_col_norms = desc.height_context.colwise().norm();
    cache.intensity_col_norms = desc.intensity_context.colwise().norm();

    // valid_col_mask 计算：两通道的 col_norm 均 > 1e-6 的列标记为有效
    const int S = static_cast<int>(desc.height_context.cols());
    cache.valid_col_mask.resize(S, false);
    cache.valid_col_count = 0;
    for (int s = 0; s < S; ++s) {
        if (cache.height_col_norms(s) > 1e-6 && cache.intensity_col_norms(s) > 1e-6) {
            cache.valid_col_mask[s] = true;
            cache.valid_col_count++;
        }
    }

    return cache;
}

void IntensityScanContext::addDescriptor(size_t keyframe_id, const ISCDescriptor& descriptor) {
    keyframe_ids_.push_back(keyframe_id);
    descriptors_.push_back(descriptor);
    caches_.push_back(computeCache(descriptor));

    // 容量限制：超过最大数量时移除最早的描述符（同步移除缓存）
    while (config_.max_descriptors > 0 && descriptors_.size() > config_.max_descriptors) {
        keyframe_ids_.erase(keyframe_ids_.begin());
        descriptors_.erase(descriptors_.begin());
        caches_.erase(caches_.begin());
    }
}

double IntensityScanContext::computeCoarseDistance(const ISCDescriptorCache& cache1,
                                                    const ISCDescriptorCache& cache2) const {
    const double hw = config_.height_weight;
    const double iw = 1.0 - hw;

    // 安全检查：确保 ring_key 向量非空且维度一致
    if (cache1.ring_key_height.size() == 0 || cache2.ring_key_height.size() == 0 ||
        cache1.ring_key_height.size() != cache2.ring_key_height.size() ||
        cache1.ring_key_intensity.size() != cache2.ring_key_intensity.size()) {
        return 1.0;
    }

    // 基于 ring_key 的余弦距离（R 维向量间的距离）
    auto cosine_dist = [](const Eigen::VectorXd& v1, const Eigen::VectorXd& v2) -> double {
        double n1 = v1.norm();
        double n2 = v2.norm();
        if (n1 < 1e-6 || n2 < 1e-6) {
            return 1.0;
        }
        double cos_sim = v1.dot(v2) / (n1 * n2);
        cos_sim = std::min(1.0, std::max(-1.0, cos_sim));
        return 1.0 - cos_sim;
    };

    double h_dist = cosine_dist(cache1.ring_key_height, cache2.ring_key_height);
    double i_dist = cosine_dist(cache1.ring_key_intensity, cache2.ring_key_intensity);

    return hw * h_dist + iw * i_dist;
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

    // 确定搜索范围：基于关键帧 ID 跳过最近的 skip_recent 帧
    // 【语义统一】使用关键帧 ID 而非描述符数据库索引来确定搜索上界，
    // 与 Proximity（KeyframeManager::findNearestKeyframe）的 skip_recent 语义保持一致。
    // 当存在滑动窗口移除或无效帧跳过时，描述符数据库大小可能与关键帧 deque 大小不同，
    // 基于 ID 的跳过确保两者跳过的实际帧范围相同。
    int search_end = 0;
    if (query_id >= static_cast<size_t>(config_.skip_recent)) {
        size_t skip_threshold_id = query_id - static_cast<size_t>(config_.skip_recent);
        // 在 keyframe_ids_ 中找到第一个 ID > skip_threshold_id 的位置作为搜索上界
        // keyframe_ids_ 按添加顺序排列（ID 单调递增），可用 upper_bound
        auto it = std::upper_bound(keyframe_ids_.begin(), keyframe_ids_.end(), skip_threshold_id);
        search_end = static_cast<int>(std::distance(keyframe_ids_.begin(), it));
    }
    if (search_end <= 0) {
        if (reject_reason) {
            *reject_reason = "历史帧不足: 当前描述符数=" + std::to_string(descriptors_.size())
                           + ", 查询帧ID=" + std::to_string(query_id)
                           + ", 需跳过最近" + std::to_string(config_.skip_recent) + "帧(基于ID)"
                           + ", 可搜索范围<=0";
        }
        return std::nullopt;
    }

    // 为查询描述符临时计算缓存
    ISCDescriptorCache query_cache = computeCache(query_desc);

    // 安全检查：确保查询描述符和缓存的维度一致
    if (query_desc.height_context.rows() != config_.ring_num ||
        query_desc.height_context.cols() != config_.sector_num) {
        LOG(ERROR) << "[ISC] 查询描述符维度异常: " << query_desc.height_context.rows()
                   << "x" << query_desc.height_context.cols()
                   << " (期望 " << config_.ring_num << "x" << config_.sector_num << ")";
        if (reject_reason) {
            *reject_reason = "查询描述符维度异常";
        }
        return std::nullopt;
    }

    // ========== 阶段1：粗筛（ring_key 快速距离计算）==========
    auto t_coarse_start = std::chrono::high_resolution_clock::now();

    const double coarse_thresh = config_.dist_thresh * config_.coarse_thresh_ratio;
    const int top_k = std::min(config_.candidate_top_k, search_end);

    // 收集所有粗筛距离
    std::vector<std::pair<double, int>> coarse_scores;  // (距离, 索引)
    coarse_scores.reserve(search_end);

#ifdef _OPENMP
    if (search_end > 100) {
        // OpenMP 并行粗筛
        const int num_threads = std::max(1, config_.num_threads);
        std::vector<std::vector<std::pair<double, int>>> thread_results(num_threads);

        #pragma omp parallel num_threads(num_threads)
        {
            int tid = omp_get_thread_num();
            thread_results[tid].reserve(search_end / num_threads + 1);

            #pragma omp for schedule(static)
            for (int i = 0; i < search_end; ++i) {
                double dist = computeCoarseDistance(query_cache, caches_[i]);
                if (std::isfinite(dist) && dist <= coarse_thresh) {
                    thread_results[tid].emplace_back(dist, i);
                }
            }
        }

        // 合并各线程结果
        for (const auto& tr : thread_results) {
            coarse_scores.insert(coarse_scores.end(), tr.begin(), tr.end());
        }
    } else {
#endif
        // 单线程粗筛（或 OpenMP 不可用时的回退路径）
        for (int i = 0; i < search_end; ++i) {
            double dist = computeCoarseDistance(query_cache, caches_[i]);
            if (std::isfinite(dist) && dist <= coarse_thresh) {
                coarse_scores.emplace_back(dist, i);
            }
        }
#ifdef _OPENMP
    }
#endif

    auto t_coarse_end = std::chrono::high_resolution_clock::now();

    // 如果粗筛无候选，直接返回
    if (coarse_scores.empty()) {
        if (config_.verbose) {
            double coarse_ms = std::chrono::duration<double, std::milli>(t_coarse_end - t_coarse_start).count();
            LOG(INFO) << "[ISC] 两阶段搜索: 总帧数=" << search_end
                      << ", 粗筛=" << std::fixed << std::setprecision(1) << coarse_ms
                      << "ms(候选0), 无候选通过粗筛阈值(" << coarse_thresh << ")";
        }
        if (reject_reason) {
            *reject_reason = "粗筛阶段无候选通过: 搜索范围=" + std::to_string(search_end)
                           + "帧, 粗筛阈值=" + std::to_string(coarse_thresh);
        }
        return std::nullopt;
    }

    // 选取 Top-K 候选（使用 partial_sort）
    int actual_k = std::min(top_k, static_cast<int>(coarse_scores.size()));
    std::partial_sort(coarse_scores.begin(), coarse_scores.begin() + actual_k,
                      coarse_scores.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
    coarse_scores.resize(actual_k);

    // ========== 阶段2：精匹配（仅对 Top-K 候选做列移位匹配）==========
    auto t_fine_start = std::chrono::high_resolution_clock::now();

    double best_score = std::numeric_limits<double>::max();
    size_t best_match_id = 0;
    int best_shift = 0;
    double best_h_dist = 1.0;
    double best_i_dist = 1.0;

    for (const auto& [coarse_dist, idx] : coarse_scores) {
        int shift = 0;
        double h_dist = 0.0, i_dist = 0.0;
        double score = computeDistance(query_desc, descriptors_[idx],
                                       query_cache, caches_[idx],
                                       shift, h_dist, i_dist);

        if (!std::isfinite(score)) {
            continue;
        }

        if (score < best_score) {
            best_score = score;
            best_match_id = keyframe_ids_[idx];
            best_shift = shift;
            best_h_dist = h_dist;
            best_i_dist = i_dist;
        }
    }

    auto t_fine_end = std::chrono::high_resolution_clock::now();

    // 性能诊断日志（verbose 模式）
    if (config_.verbose) {
        double coarse_ms = std::chrono::duration<double, std::milli>(t_coarse_end - t_coarse_start).count();
        double fine_ms = std::chrono::duration<double, std::milli>(t_fine_end - t_fine_start).count();
        LOG(INFO) << "[ISC] 两阶段搜索: 总帧数=" << search_end
                  << ", 粗筛=" << std::fixed << std::setprecision(1) << coarse_ms
                  << "ms(候选" << actual_k << ")"
                  << ", 精匹配=" << fine_ms << "ms"
                  << ", 最佳得分=" << std::setprecision(4) << best_score
                  << "(帧" << best_match_id << ")";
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
            << ", 搜索范围=" << search_end << "帧"
            << ", 粗筛候选=" << actual_k;
        *reject_reason = oss.str();
    }

    return std::nullopt;
}

double IntensityScanContext::computeDistance(const ISCDescriptor& desc1,
                                             const ISCDescriptor& desc2,
                                             const ISCDescriptorCache& cache1,
                                             const ISCDescriptorCache& cache2,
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

    // 合并两通道的有效列掩码（取交集：两通道对应列均有效才算有效）
    const int cols = static_cast<int>(desc1.height_context.cols());

    // 安全检查：确保缓存维度与描述符一致
    if (static_cast<int>(cache1.valid_col_mask.size()) != cols ||
        static_cast<int>(cache2.valid_col_mask.size()) != cols ||
        cache1.height_col_norms.size() != cols ||
        cache2.height_col_norms.size() != cols ||
        cache1.intensity_col_norms.size() != cols ||
        cache2.intensity_col_norms.size() != cols) {
        LOG(ERROR) << "[ISC] 缓存维度不匹配: cols=" << cols
                   << ", cache1.mask=" << cache1.valid_col_mask.size()
                   << ", cache2.mask=" << cache2.valid_col_mask.size()
                   << ", cache1.h_norms=" << cache1.height_col_norms.size()
                   << ", cache2.h_norms=" << cache2.height_col_norms.size();
        return 1.0;  // 返回最大距离，安全退出
    }

    // 列移位匹配：遍历所有可能的列移位量
    // 注意：有效列掩码需要根据移位量动态计算，因此传入两个独立的 valid_col_mask
    for (int shift = 0; shift < S; ++shift) {
        double h_dist = columnShiftDistance(desc1.height_context, desc2.height_context, shift,
                                            cache1.height_col_norms, cache2.height_col_norms,
                                            cache1.valid_col_mask, cache2.valid_col_mask);
        double i_dist = columnShiftDistance(desc1.intensity_context, desc2.intensity_context, shift,
                                            cache1.intensity_col_norms, cache2.intensity_col_norms,
                                            cache1.valid_col_mask, cache2.valid_col_mask);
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
                                                 int shift,
                                                 const Eigen::VectorXd& col_norms1,
                                                 const Eigen::VectorXd& col_norms2,
                                                 const std::vector<bool>& valid_mask1,
                                                 const std::vector<bool>& valid_mask2) const {
    const int cols = static_cast<int>(m1.cols());

    // 安全检查：shift 必须在 [0, cols) 范围内
    if (cols <= 0 || shift < 0 || shift >= cols) {
        return 1.0;
    }
    if (m2.cols() != cols || m1.rows() != m2.rows()) {
        return 1.0;
    }

    // 构造移位后的矩阵：通过 block 拼接实现循环移位
    Eigen::MatrixXd m2_shifted(m2.rows(), cols);
    if (shift == 0) {
        m2_shifted = m2;
    } else {
        // 循环左移 shift 列：[shift..end] + [0..shift)
        m2_shifted.leftCols(cols - shift) = m2.rightCols(cols - shift);
        m2_shifted.rightCols(shift) = m2.leftCols(shift);
    }

    // 构造移位后的 col_norms
    Eigen::VectorXd norms2_shifted(cols);
    if (shift == 0) {
        norms2_shifted = col_norms2;
    } else {
        norms2_shifted.head(cols - shift) = col_norms2.tail(cols - shift);
        norms2_shifted.tail(shift) = col_norms2.head(shift);
    }

    // 构造移位后的有效列掩码：对 desc2 的 valid_mask 做相同的循环左移，
    // 然后与 desc1 的 valid_mask 取交集，确保两通道在移位后的列对齐下均有效
    std::vector<bool> valid_mask_shifted(cols, false);
    for (int s = 0; s < cols; ++s) {
        // m2_shifted 的第 s 列对应原始 desc2 的第 (s+shift)%cols 列
        int orig_idx = (s + shift) % cols;
        valid_mask_shifted[s] = valid_mask1[s] && valid_mask2[orig_idx];
    }

    // 向量化计算所有列的 dot product
    Eigen::VectorXd dots = (m1.array() * m2_shifted.array()).colwise().sum();

    // 计算余弦距离并累加
    double total_dist = 0.0;
    int valid_cols = 0;

    for (int s = 0; s < cols; ++s) {
        // 使用移位后的有效列掩码：跳过两通道交集中无效的列
        if (!valid_mask_shifted[s]) {
            continue;
        }

        // 额外的单通道 norm 安全检查（防止除零）
        double n1 = col_norms1(s);
        double n2 = norms2_shifted(s);
        if (n1 < 1e-6 || n2 < 1e-6) {
            continue;
        }

        double cos_sim = dots(s) / (n1 * n2);
        cos_sim = std::min(1.0, std::max(-1.0, cos_sim));
        total_dist += (1.0 - cos_sim);
        valid_cols++;
    }

    if (valid_cols == 0) {
        return 1.0;
    }

    const int min_valid_cols = std::max(1, cols * config_.min_valid_col_percent / 100);
    if (valid_cols < min_valid_cols) {
        return 1.0;
    }

    return total_dist / valid_cols;
}

}  // namespace legkilo
