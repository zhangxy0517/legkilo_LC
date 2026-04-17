#ifndef LEG_KILO_PLY_SAVER_HPP
#define LEG_KILO_PLY_SAVER_HPP

#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

#include <cmath>
#include <functional>

#include <glog/logging.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/ply_io.h>

#include "common/safe_voxel_grid.hpp"
#include <boost/filesystem.hpp>
#include <Eigen/Core>

#include "common/pcl_types.h"
#include "common/keyframe_outlier_filter.hpp"
#include "core/loop_closure/keyframe_manager.h"

namespace legkilo {

namespace fs = boost::filesystem;

/**
 * @brief 全场景 PLY 保存器
 *
 * 将 SLAM 处理过程中所有帧的点云累积到一个全局缓冲区，
 * 在程序退出（析构）时一次性进行体素降采样并保存为一个
 * 包含完整场景的独立 PLY 二进制文件。
 *
 * 保存的属性：XYZ 坐标、强度（Intensity）、法向量（Normal）。
 * 颜色字段取决于点云类型是否包含 RGB/RGBA，当前 PointXYZINormal 不含颜色。
 */
class PlySaver {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    /**
     * @param voxel_leaf_size 最终保存前的体素降采样叶片大小，<=0 则使用默认值 0.1
     * @param keyframe_cloud_voxel_size 关键帧点云降采样分辨率（用于分辨率摘要计算），<=0 表示不降采样
     */
    explicit PlySaver(double voxel_leaf_size = 0.1, double keyframe_cloud_voxel_size = 0.0)
        : voxel_leaf_size_(voxel_leaf_size), keyframe_cloud_voxel_size_(keyframe_cloud_voxel_size) {
        if (voxel_leaf_size_ <= 0.0) voxel_leaf_size_ = 0.1;
        initOutputDir();
        global_map_.reset(new PointCloudType);
        worker_ = std::thread(&PlySaver::workerLoop, this);
    }

    ~PlySaver() {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stopping_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    /**
     * @brief 队列条目：点云 + 修正版本号
     *
     * correction_epoch 记录该帧入队时的修正版本号。
     * applyCorrection() 仅对 epoch < 当前版本的帧执行 delta 变换，
     * 避免对已在修正后坐标系中生成的帧进行双重修正。
     */
    struct QueueEntry {
        CloudConstPtr cloud;
        size_t epoch;  ///< 入队时的 correction_epoch_
    };

    /**
     * @brief 设置外部传入的异常帧 ID 集合，供 workerLoop 停止时使用
     *
     * 在析构前调用此方法，workerLoop 在停止时会使用此集合而非内部检测。
     * 这样可以避免重复检测，同时保持 workerLoop 的线程安全设计。
     *
     * @param outlier_ids 外部传入的异常帧 ID 集合
     */
    void setExternalOutlierIds(const std::unordered_set<size_t>& outlier_ids) {
        std::lock_guard<std::mutex> lk(mutex_);
        external_outlier_ids_ = outlier_ids;
        has_external_outlier_ids_ = true;
    }

    /**
     * @brief 设置关键帧回调函数，用于析构时获取全量关键帧数据进行逐帧重建
     * @param cb 回调函数，返回所有关键帧的深拷贝
     */
    void setKeyframeCallback(std::function<std::vector<Keyframe>()> cb) {
        std::lock_guard<std::mutex> lk(mutex_);
        get_all_keyframes_cb_ = std::move(cb);
        use_keyframe_rebuild_ = true;
    }

    /**
     * @brief 设置全局外参矩阵，仅在保存点云时施加变换
     * @param T 全局外参矩阵（4×4 齐次变换）
     */
    void setGlobalExtrinsic(const Eigen::Isometry3d& T) {
        std::lock_guard<std::mutex> lk(mutex_);
        global_extrinsic_ = T;
    }

    /**
     * @brief 设置异常帧过滤参数
     * @param enable 是否启用异常帧过滤
     * @param dist_thresh 异常检测距离阈值 (m)
     */
    void setOutlierFilterParams(bool enable, double dist_thresh) {
        std::lock_guard<std::mutex> lk(mutex_);
        outlier_filter_enable_ = enable;
        outlier_dist_thresh_ = dist_thresh;
    }

    /**
     * @brief 接收一帧点云，异步累积到全局地图缓冲区
     */
    void save(const CloudConstPtr& cloud) {
        if (!cloud || cloud->empty()) return;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            queue_.push_back({cloud, correction_epoch_});
        }
        cv_.notify_one();
    }

    /**
     * @brief 回环修正接口：对 global_map_ 中已累积的所有历史点执行左乘 delta 变换
     *
     * 变换公式：new_point = delta_rot * old_point + delta_pos
     * 法向量仅旋转：new_normal = delta_rot * old_normal
     *
     * 线程安全：通过 mutex_ 与 workerLoop 互斥，确保变换期间不会有新帧被合并。
     *
     * @param delta_rot 旋转修正量（3x3 旋转矩阵）
     * @param delta_pos 平移修正量（3x1 向量）
     */
    void applyCorrection(const Eigen::Matrix3d& delta_rot, const Eigen::Vector3d& delta_pos) {
        std::lock_guard<std::mutex> lk(mutex_);

        // 递增修正版本号：后续入队的帧将携带新 epoch，不会被再次修正
        ++correction_epoch_;

        // 1. 修正已累积到 global_map_ 中的所有点
        size_t map_count = 0;
        if (global_map_ && !global_map_->empty()) {
            for (auto& pt : global_map_->points) {
                Eigen::Vector3d p(pt.x, pt.y, pt.z);
                Eigen::Vector3d p_new = delta_rot * p + delta_pos;
                pt.x = static_cast<float>(p_new.x());
                pt.y = static_cast<float>(p_new.y());
                pt.z = static_cast<float>(p_new.z());

                // 法向量仅旋转，不平移
                Eigen::Vector3d n(pt.normal_x, pt.normal_y, pt.normal_z);
                Eigen::Vector3d n_new = delta_rot * n;
                pt.normal_x = static_cast<float>(n_new.x());
                pt.normal_y = static_cast<float>(n_new.y());
                pt.normal_z = static_cast<float>(n_new.z());
            }
            map_count = global_map_->size();
        }

        // 2. 修正队列中尚未被 workerLoop 消费的点云帧
        //    仅对 epoch < correction_epoch_ 的帧执行变换（跳过已在修正后坐标系中生成的帧）
        size_t queue_count = 0;
        size_t skipped_count = 0;
        for (auto& entry : queue_) {
            if (!entry.cloud || entry.cloud->empty()) continue;
            if (entry.epoch >= correction_epoch_) {
                // 该帧在本次或更新的修正之后入队，坐标已是最新，跳过
                ++skipped_count;
                continue;
            }
            // 深拷贝（因为原始指针是 const 的）
            auto corrected = std::make_shared<PointCloudType>(*entry.cloud);
            for (auto& pt : corrected->points) {
                Eigen::Vector3d p(pt.x, pt.y, pt.z);
                Eigen::Vector3d p_new = delta_rot * p + delta_pos;
                pt.x = static_cast<float>(p_new.x());
                pt.y = static_cast<float>(p_new.y());
                pt.z = static_cast<float>(p_new.z());

                Eigen::Vector3d n(pt.normal_x, pt.normal_y, pt.normal_z);
                Eigen::Vector3d n_new = delta_rot * n;
                pt.normal_x = static_cast<float>(n_new.x());
                pt.normal_y = static_cast<float>(n_new.y());
                pt.normal_z = static_cast<float>(n_new.z());
            }
            entry.cloud = corrected;
            // 更新 epoch 为当前版本，防止后续修正再次处理
            entry.epoch = correction_epoch_;
            queue_count += corrected->size();
        }

        LOG(INFO) << "\033[36m[PlySaver] 回环修正已应用: global_map=" << map_count
                  << " 点, queue=" << queue_count << " 点"
                  << " (跳过已修正帧: " << skipped_count << ")"
                  << ", epoch=" << correction_epoch_ << "\033[0m";
    }

   private:
    void initOutputDir() {
        const std::string base = std::string(ROOT_DIR) + "result/PLY/";
        ensureDir(base);
        const std::string stamp = nowString();
        output_dir_ = (fs::path(base) / stamp).string();
        ensureDir(output_dir_);
        LOG(INFO) << "PLY output dir: " << output_dir_;
    }

    void ensureDir(const std::string& dir) {
        try {
            if (!fs::exists(dir)) { fs::create_directories(dir); }
        } catch (const fs::filesystem_error& e) {
            throw std::runtime_error(std::string("Create Directory Failed: ") + e.what());
        }
    }

    std::string nowString() const {
        const auto now = std::chrono::system_clock::now();
        std::time_t t = std::chrono::system_clock::to_time_t(now);
        const std::tm* tm_ptr = std::localtime(&t);
        std::ostringstream oss;
        oss << std::put_time(tm_ptr, "%Y%m%d_%H%M%S");
        return oss.str();
    }

    /**
     * @brief 后台工作线程：持续将队列中的帧合并到全局地图，
     *        退出时执行降采样并保存为单个 PLY 文件。
     */
    void workerLoop() {
        while (true) {
            std::deque<QueueEntry> local_queue;
            bool should_stop = false;
            {
                std::unique_lock<std::mutex> lk(mutex_);
                cv_.wait(lk, [&] { return stopping_ || !queue_.empty(); });
                local_queue.swap(queue_);
                should_stop = stopping_;

                // 【数据竞争修复】在持有锁的状态下将帧合并到 global_map_，
                // 确保与 applyCorrection() 对 global_map_ 的修改互斥。
                for (const auto& entry : local_queue) {
                    if (!entry.cloud || entry.cloud->empty()) continue;
                    *global_map_ += *entry.cloud;
                    ++total_frames_;
                }
            }

            // 仅在停止时才执行一次性保存
            if (should_stop) {
                // downsampleAndSave 需要在锁保护下执行，防止与 applyCorrection 竞争
                std::lock_guard<std::mutex> lk(mutex_);
                // 当回调有效时，使用关键帧最终位姿逐帧重建；否则使用累积的 global_map_
                if (get_all_keyframes_cb_) {
                    // 如果外部设置了 outlier_ids，传递给 rebuildFromKeyframes
                    if (has_external_outlier_ids_) {
                        rebuildFromKeyframes(&external_outlier_ids_);
                    } else {
                        rebuildFromKeyframes();
                    }
                } else {
                    downsampleAndSave();
                }
                break;
            }
        }
    }

    /**
     * @brief 对全局地图进行体素降采样，然后保存为单个二进制 PLY 文件。
     *        PLY 文件包含：XYZ、强度（intensity）、法向量（normal_x/y/z）、曲率（curvature）。
     */
    void downsampleAndSave() {
        if (!global_map_ || global_map_->empty()) {
            LOG(INFO) << "PLY saver: no points accumulated, skip saving.";
            return;
        }

        LOG(INFO) << "PLY saver: accumulated " << total_frames_ << " frames, "
                  << global_map_->size() << " points before downsampling.";

        // 【数据完整性校验】过滤 NaN/Inf 坐标的点
        {
            const size_t total_before = global_map_->size();
            size_t nan_inf_count = 0;
            PointCloudType clean_cloud;
            clean_cloud.reserve(total_before);
            for (const auto& pt : global_map_->points) {
                if (std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z)) {
                    clean_cloud.push_back(pt);
                } else {
                    ++nan_inf_count;
                }
            }
            if (nan_inf_count > 0) {
                *global_map_ = std::move(clean_cloud);
                const double ratio = (total_before > 0)
                    ? (100.0 * static_cast<double>(nan_inf_count) / static_cast<double>(total_before))
                    : 0.0;
                if (ratio > 1.0) {
                    LOG(WARNING) << "\033[33m[PlySaver] NaN/Inf 点过滤: 移除 " << nan_inf_count
                                 << "/" << total_before << " 点 (" << std::fixed << std::setprecision(2)
                                 << ratio << "%)，可能存在数据竞争或上游数据质量问题!\033[0m";
                } else {
                    LOG(INFO) << "[PlySaver] NaN/Inf 点过滤: 移除 " << nan_inf_count
                              << "/" << total_before << " 点 (" << std::fixed << std::setprecision(2)
                              << ratio << "%)";
                }
            }
        }

        // 体素降采样（带溢出保护）
        PointCloudType cloud_ds;
        safeVoxelGridFilter<PointType>(
            global_map_, cloud_ds,
            static_cast<float>(voxel_leaf_size_), "PlySaver");

        // 保存为单个完整场景 PLY 文件
        const std::string filepath = (fs::path(output_dir_) / "full_scene.ply").string();
        const int ret = pcl::io::savePLYFileBinary(filepath, cloud_ds);
        if (ret != 0) {
            LOG(WARNING) << "Failed to save PLY: " << filepath;
        } else {
            LOG(INFO) << "Saved complete scene PLY: " << filepath
                      << ", points: " << cloud_ds.size();
            LOG(INFO) << "\033[33m[PlySaver] 保存模式: 逐帧累积，有效分辨率: "
                      << voxel_leaf_size_ << "m（建议启用回环检测以获得更高分辨率）\033[0m";
        }

        // 释放内存
        global_map_->clear();
    }

    /**
     * @brief 基于关键帧最终优化位姿逐帧重建全局点云并保存
     *
     * 遍历所有关键帧，使用各自的最终位姿将 cloud_local 变换到世界坐标系，
     * 累积后体素降采样保存为 full_scene.ply。
     * 确保 XYZ 刚体变换、法向量仅旋转、强度和曲率保持不变。
     */
    void rebuildFromKeyframes(const std::unordered_set<size_t>* external_outlier_ids = nullptr) {
        auto keyframes = get_all_keyframes_cb_();
        if (keyframes.empty()) {
            LOG(WARNING) << "\033[33m[PlySaver] 关键帧回调返回空列表，回退到累积点云保存\033[0m";
            downsampleAndSave();
            return;
        }

        // 异常帧检测：优先使用外部传入的结果，否则内部自行检测
        std::unordered_set<size_t> outlier_ids;
        if (external_outlier_ids) {
            outlier_ids = *external_outlier_ids;
        } else if (outlier_filter_enable_) {
            outlier_ids = detectOutlierKeyframes(keyframes, outlier_dist_thresh_);
        }

        // 统计 is_invalid 标记的帧
        size_t invalid_count = 0;
        for (const auto& kf : keyframes) {
            if (kf.is_invalid) {
                ++invalid_count;
            }
        }

        LOG(INFO) << "[PlySaver] 开始基于关键帧最终位姿逐帧重建，关键帧总数: " << keyframes.size()
                  << (invalid_count > 0 ? " (无效帧: " + std::to_string(invalid_count) + ")" : "")
                  << (outlier_ids.empty() ? "" : " (异常帧: " + std::to_string(outlier_ids.size()) + ")");
        auto t_start = std::chrono::steady_clock::now();

        CloudPtr rebuilt_map(new PointCloudType);
        size_t nan_inf_count = 0;
        size_t total_points = 0;
        size_t skipped_outliers = 0;
        bool has_valid_cloud = false;

        size_t skipped_invalid = 0;
        for (const auto& kf : keyframes) {
            // 跳过无效帧（边界帧补偿失败）
            if (kf.is_invalid) {
                ++skipped_invalid;
                continue;
            }
            // 跳过异常帧（outlier_filter 检测）
            if (!outlier_ids.empty() && outlier_ids.count(kf.id)) {
                ++skipped_outliers;
                continue;
            }
            if (!kf.cloud_local || kf.cloud_local->empty()) continue;
            has_valid_cloud = true;

            const Eigen::Isometry3d pose_ext = global_extrinsic_ * kf.pose;
            const Eigen::Matrix3d rot = pose_ext.rotation();
            const Eigen::Vector3d trans = pose_ext.translation();
            const size_t n = kf.cloud_local->points.size();

            // 临时缓冲区，用于存放变换后的点
            PointCloudType transformed;
            transformed.points.resize(n);

            size_t local_nan_inf = 0;
            #pragma omp parallel for reduction(+:local_nan_inf) schedule(static)
            for (size_t i = 0; i < n; ++i) {
                const auto& pt_in = kf.cloud_local->points[i];
                auto& pt_out = transformed.points[i];

                // 过滤 NaN/Inf 点
                if (!std::isfinite(pt_in.x) || !std::isfinite(pt_in.y) || !std::isfinite(pt_in.z)) {
                    pt_out.x = std::numeric_limits<float>::quiet_NaN();
                    pt_out.y = std::numeric_limits<float>::quiet_NaN();
                    pt_out.z = std::numeric_limits<float>::quiet_NaN();
                    local_nan_inf++;
                    continue;
                }

                // XYZ 刚体变换: p_world = R * p_local + t
                Eigen::Vector3d p(pt_in.x, pt_in.y, pt_in.z);
                Eigen::Vector3d p_world = rot * p + trans;
                pt_out.x = static_cast<float>(p_world.x());
                pt_out.y = static_cast<float>(p_world.y());
                pt_out.z = static_cast<float>(p_world.z());

                // 法向量仅旋转: n_world = R * n_local
                Eigen::Vector3d n_vec(pt_in.normal_x, pt_in.normal_y, pt_in.normal_z);
                Eigen::Vector3d n_world = rot * n_vec;
                pt_out.normal_x = static_cast<float>(n_world.x());
                pt_out.normal_y = static_cast<float>(n_world.y());
                pt_out.normal_z = static_cast<float>(n_world.z());

                // 强度和曲率保持不变
                pt_out.intensity = pt_in.intensity;
                pt_out.curvature = pt_in.curvature;
            }
            nan_inf_count += local_nan_inf;

            // 过滤掉标记为 NaN 的无效点后合并
            for (const auto& pt : transformed.points) {
                if (std::isfinite(pt.x)) {
                    rebuilt_map->points.push_back(pt);
                }
            }
            total_points += (n - local_nan_inf);
        }

        if (!has_valid_cloud) {
            LOG(WARNING) << "\033[33m[PlySaver] 所有关键帧的 cloud_local 均为空，回退到累积点云保存\033[0m";
            downsampleAndSave();
            return;
        }

        rebuilt_map->width = rebuilt_map->points.size();
        rebuilt_map->height = 1;
        rebuilt_map->is_dense = false;

        // 体素降采样（带溢出保护）
        PointCloudType cloud_ds;
        safeVoxelGridFilter<PointType>(
            rebuilt_map, cloud_ds,
            static_cast<float>(voxel_leaf_size_), "PlySaver");

        // 保存为 PLY 文件
        const std::string filepath = (fs::path(output_dir_) / "full_scene.ply").string();
        const int ret = pcl::io::savePLYFileBinary(filepath, cloud_ds);

        auto t_end = std::chrono::steady_clock::now();
        double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();

        // 计算有效分辨率：取关键帧降采样和PLY降采样中的较大值
        const double effective_resolution = (keyframe_cloud_voxel_size_ > 0.0)
            ? std::max(keyframe_cloud_voxel_size_, voxel_leaf_size_)
            : voxel_leaf_size_;

        if (ret != 0) {
            LOG(WARNING) << "[PlySaver] 基于关键帧重建的 PLY 保存失败: " << filepath;
        } else {
            LOG(INFO) << "\033[32m[PlySaver] 基于关键帧最终位姿重建完成:\033[0m"
                      << "\n  关键帧总数: " << keyframes.size()
                      << "\n  无效帧(is_invalid): " << skipped_invalid
                      << "\n  异常帧(outlier_filter): " << outlier_ids.size()
                      << " (实际跳过: " << skipped_outliers << ")"
                      << "\n  实际使用帧: " << (keyframes.size() - skipped_invalid - skipped_outliers)
                      << "\n  重建耗时: " << std::fixed << std::setprecision(2) << elapsed_sec << " s"
                      << "\n  累积点数: " << total_points
                      << "\n  降采样后点数: " << cloud_ds.size()
                      << "\n  NaN/Inf 过滤点数: " << nan_inf_count
                      << "\n  保存路径: " << filepath;
            LOG(INFO) << "\033[32m[PlySaver] 保存模式: 关键帧重建，有效分辨率: "
                      << effective_resolution << "m"
                      << (isGlobalExtrinsicIdentity() ? "" : "，已施加全局外参变换")
                      << "\033[0m";
        }

        // 释放内存
        global_map_->clear();
    }

   private:
    std::string output_dir_;
    double voxel_leaf_size_ = 0.1;
    double keyframe_cloud_voxel_size_ = 0.0;  // 关键帧点云降采样分辨率（用于分辨率摘要）
    bool use_keyframe_rebuild_ = false;       // 标记当前保存模式（关键帧重建 vs 逐帧累积）
    size_t total_frames_ = 0;
    CloudPtr global_map_;  // 全局地图缓冲区，累积所有帧

    // 关键帧回调函数（回环检测启用时设置）
    std::function<std::vector<Keyframe>()> get_all_keyframes_cb_;

    // 异常帧过滤参数
    bool outlier_filter_enable_ = false;
    double outlier_dist_thresh_ = 2.5;  ///< 默认阈值 (m)
    std::unordered_set<size_t> external_outlier_ids_;  ///< 外部传入的异常帧 ID 集合
    bool has_external_outlier_ids_ = false;            ///< 是否已设置外部异常帧 ID

    // 全局外参矩阵：仅在保存点云时施加，用于 Z 轴对齐
    Eigen::Isometry3d global_extrinsic_ = Eigen::Isometry3d::Identity();

    /// 判断全局外参是否为单位矩阵
    bool isGlobalExtrinsicIdentity() const {
        return global_extrinsic_.rotation().isIdentity(1e-9) &&
               global_extrinsic_.translation().isZero(1e-9);
    }

    // 线程相关
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<QueueEntry> queue_;
    bool stopping_ = false;
    size_t correction_epoch_ = 0;  ///< 修正版本号，每次 applyCorrection 递增
};

}  // namespace legkilo

#endif  // LEG_KILO_PLY_SAVER_HPP