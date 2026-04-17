#ifndef LEG_KILO_TERRAIN_ONLINE_PROCESSOR_HPP
#define LEG_KILO_TERRAIN_ONLINE_PROCESSOR_HPP

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include <glog/logging.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "common/pcl_types.h"
#include "common/terrain_ply_saver.hpp"  // TerrainExtractConfig

// terrain_extractor 组件
#include "traversable_terrain_extractor/frame_accumulator.hpp"
#include "traversable_terrain_extractor/ground_segmentation.hpp"
#include "traversable_terrain_extractor/elevation_map.hpp"
#include "traversable_terrain_extractor/traversability_analyzer.hpp"
#include "traversable_terrain_extractor/occupancy_grid_projector.hpp"

namespace legkilo {

/**
 * @brief 在线地形提取处理器
 *
 * 嵌入 legkilo 主节点，在 SLAM 主循环中接收每帧 body 坐标系点云和位姿，
 * 在独立工作线程中异步执行地形提取 pipeline：
 *   FrameAccumulator → Patchwork++（body 坐标系）→ ElevationMap → fillHoles →
 *   TraversabilityAnalyzer → OccupancyGrid
 *
 * 设计原则：
 * - 不阻塞 SLAM 主循环（异步处理 + 超时保护）
 * - 自动降频：当 SLAM 帧率下降超过 20% 时跳帧
 * - 回环修正后可重建高程图
 */
class TerrainOnlineProcessor {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    /// 处理结果回调类型
    using ResultCallback = std::function<void(
        const nav_msgs::msg::OccupancyGrid& grid,
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& ground_cloud,
        const traversable_terrain::TraversabilityResult& trav_result)>;

    explicit TerrainOnlineProcessor(const TerrainExtractConfig& config)
        : config_(config), running_(false) {
        initComponents();
        LOG(INFO) << "[TerrainOnlineProcessor] 在线地形提取处理器已初始化";
    }

    ~TerrainOnlineProcessor() {
        stop();
    }

    /// 启动工作线程
    void start() {
        if (running_) return;
        running_ = true;
        worker_thread_ = std::make_unique<std::thread>(&TerrainOnlineProcessor::workerLoop, this);
        LOG(INFO) << "[TerrainOnlineProcessor] 工作线程已启动";
    }

    /// 停止工作线程
    void stop() {
        if (!running_) return;
        running_ = false;
        cv_.notify_all();
        if (worker_thread_ && worker_thread_->joinable()) {
            worker_thread_->join();
        }
        worker_thread_.reset();
        LOG(INFO) << "[TerrainOnlineProcessor] 工作线程已停止";
    }

    /// 设置结果回调（在工作线程中调用）
    void setResultCallback(ResultCallback cb) {
        std::lock_guard<std::mutex> lock(cb_mutex_);
        result_callback_ = std::move(cb);
    }

    /**
     * @brief 提交新帧进行处理（非阻塞）
     *
     * 由 SLAM 主循环在 ESKF 更新后调用。
     * 如果工作线程正忙或需要降频，则跳过当前帧。
     *
     * @param cloud_local body 坐标系点云
     * @param pose 当前帧在世界坐标系下的位姿
     * @param timestamp 时间戳
     */
    void processFrame(const CloudPtr& cloud_local,
                      const Eigen::Isometry3d& pose,
                      double timestamp) {
        if (!running_) return;

        // 更新帧率统计
        updateFrameRateStats(timestamp);

        // 自动降频：SLAM 帧率下降超过 20% 时跳帧
        if (shouldSkipFrame()) {
            ++skip_count_;
            return;
        }

        // 将 legkilo 点云转换为 pcl::PointXYZI
        auto cloud_xyzi = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
        cloud_xyzi->reserve(cloud_local->size());
        for (const auto& pt : cloud_local->points) {
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
            pcl::PointXYZI p;
            p.x = pt.x;
            p.y = pt.y;
            p.z = pt.z;
            p.intensity = pt.intensity;
            cloud_xyzi->push_back(p);
        }
        if (cloud_xyzi->empty()) return;
        cloud_xyzi->width = cloud_xyzi->size();
        cloud_xyzi->height = 1;
        cloud_xyzi->is_dense = true;

        // 提交到工作队列（非阻塞，如果队列已满则丢弃旧帧）
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (pending_frames_.size() >= 2) {
                pending_frames_.pop_front();  // 丢弃最旧的待处理帧
            }
            pending_frames_.push_back({cloud_xyzi, pose.cast<float>(), timestamp});
        }
        cv_.notify_one();
    }

    /**
     * @brief 回环修正通知：重置高程图并利用缓冲帧重建
     */
    void onLoopClosure() {
        std::lock_guard<std::mutex> lock(rebuild_mutex_);
        need_rebuild_ = true;
        LOG(INFO) << "[TerrainOnlineProcessor] 收到回环修正通知，将重建高程图";
    }

    /// 获取是否启用调试模式
    bool isDebugMode() const { return debug_mode_; }

    /// 设置调试模式
    void setDebugMode(bool enable) { debug_mode_ = enable; }

    /// 获取统计信息
    struct Stats {
        double last_process_time_ms = 0.0;
        size_t valid_cells = 0;
        size_t traversable_cells = 0;
        double traversable_area_m2 = 0.0;
        size_t total_frames = 0;
        size_t processed_frames = 0;
        size_t skipped_frames = 0;
    };

    Stats getStats() const {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        return stats_;
    }

private:
    /// 待处理帧
    struct PendingFrame {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloud;
        Eigen::Isometry3f pose;
        double timestamp;
    };

    void initComponents() {
        using namespace traversable_terrain;

        // FrameAccumulator
        FrameAccumulatorParams fap;
        fap.accumulate_frames = 3;  // 在线模式累积 3 帧
        fap.accumulate_voxel_size = static_cast<float>(config_.voxel_size);
        frame_accumulator_ = std::make_unique<FrameAccumulator>(fap);

        // 地面分割（Patchwork++）
        GroundSegmentationParams gsp;
        if (config_.ground_seg_method == "patchwork_pp") {
            gsp.method = GroundSegMethod::PATCHWORK_PP;
        } else if (config_.ground_seg_method == "ransac") {
            gsp.method = GroundSegMethod::RANSAC;
        } else {
            gsp.method = GroundSegMethod::PATCHWORK;
        }
        gsp.pw_num_rings = config_.pw_num_rings;
        gsp.pw_num_sectors = config_.pw_num_sectors;
        gsp.pw_max_range = static_cast<float>(config_.pw_max_range);
        gsp.pw_min_range = static_cast<float>(config_.pw_min_range);
        gsp.pw_uprightness_thresh = static_cast<float>(config_.pw_uprightness_thresh);
        gsp.pw_elevation_thresh = static_cast<float>(config_.pw_elevation_thresh);
        gsp.pw_flatness_thresh = static_cast<float>(config_.pw_flatness_thresh);
        gsp.pw_min_points_per_patch = config_.pw_min_points_per_patch;
        gsp.pp_sensor_height = config_.pp_sensor_height;
        gsp.pp_enable_RNR = config_.pp_enable_RNR;
        gsp.pp_enable_RVPF = config_.pp_enable_RVPF;
        gsp.pp_enable_TGR = config_.pp_enable_TGR;
        gsp.pp_max_range = config_.pp_max_range;
        gsp.pp_min_range = config_.pp_min_range;
        ground_segmentation_ = std::make_unique<GroundSegmentation>(gsp);

        // 高程图
        ElevationMapParams emp;
        emp.map_size = static_cast<float>(config_.elevation_map_size);
        emp.resolution = static_cast<float>(config_.elevation_map_resolution);
        emp.ema_alpha = static_cast<float>(config_.elevation_ema_alpha);
        emp.confidence_decay = static_cast<float>(config_.elevation_confidence_decay);
        emp.fill_hole_iterations = config_.fill_hole_iterations;
        emp.fill_hole_min_neighbors = config_.fill_hole_min_neighbors;
        emp.median_filter_kernel = config_.median_filter_kernel;
        emp.fill_max_height_diff = static_cast<float>(config_.fill_max_height_diff);
        elevation_map_ = std::make_unique<ElevationMap>(emp);

        // 可通行性分析
        TraversabilityParams tp;
        tp.max_slope_deg = static_cast<float>(config_.trav_max_slope_deg);
        tp.max_roughness = static_cast<float>(config_.trav_max_roughness);
        tp.max_step_height = static_cast<float>(config_.trav_max_step_height);
        tp.min_points_per_cell = config_.trav_min_points_per_cell;
        tp.enable_conditional = config_.trav_enable_conditional;
        tp.terrain_type = config_.terrain_type;
        // user_max_* 保持默认值 -1.0f，表示用户未显式指定阈值
        // 这样 traversability_analyzer 中的场景预设（outdoor/indoor）才能正确生效
        traversability_analyzer_ = std::make_unique<TraversabilityAnalyzer>(tp);

        // OccupancyGrid 投影
        OccupancyGridProjectorParams ogp;
        ogp.resolution = static_cast<float>(config_.elevation_map_resolution);
        ogp.frame_id = "map";
        occupancy_projector_ = std::make_unique<OccupancyGridProjector>(ogp);
    }

    /// 工作线程主循环
    void workerLoop() {
        LOG(INFO) << "[TerrainOnlineProcessor] 工作线程开始运行";

        while (running_) {
            PendingFrame frame;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                cv_.wait_for(lock, std::chrono::milliseconds(100), [this]() {
                    return !pending_frames_.empty() || !running_;
                });
                if (!running_) break;
                if (pending_frames_.empty()) continue;

                frame = std::move(pending_frames_.back());
                pending_frames_.clear();  // 只处理最新帧
            }

            // 检查是否需要重建高程图（回环修正后）
            {
                std::lock_guard<std::mutex> lock(rebuild_mutex_);
                if (need_rebuild_) {
                    rebuildElevationMap();
                    need_rebuild_ = false;
                }
            }

            // 执行处理并计时
            auto t_start = std::chrono::steady_clock::now();
            processFrameInternal(frame);
            auto t_end = std::chrono::steady_clock::now();

            double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

            // 更新统计
            {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                stats_.last_process_time_ms = elapsed_ms;
                stats_.processed_frames++;
            }

            // 超时警告
            if (elapsed_ms > 100.0) {
                LOG(WARNING) << "[TerrainOnlineProcessor] 单帧处理超时: "
                             << std::fixed << std::setprecision(1) << elapsed_ms << " ms";
            }

            // 定时日志（每 3 秒）
            auto now = std::chrono::steady_clock::now();
            double since_last_log = std::chrono::duration<double>(now - last_log_time_).count();
            if (since_last_log >= 3.0) {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                LOG(INFO) << "[TerrainOnlineProcessor] 性能摘要: "
                          << "处理耗时=" << std::fixed << std::setprecision(1) << stats_.last_process_time_ms << "ms"
                          << " 有效单元格=" << stats_.valid_cells
                          << " 可通行面积=" << std::fixed << std::setprecision(2) << stats_.traversable_area_m2 << "m²"
                          << " 已处理/跳过=" << stats_.processed_frames << "/" << stats_.skipped_frames;
                last_log_time_ = now;
            }
        }

        LOG(INFO) << "[TerrainOnlineProcessor] 工作线程退出";
    }

    /// 内部处理单帧
    void processFrameInternal(const PendingFrame& frame) {
        using namespace traversable_terrain;

        // 1. 添加到 FrameAccumulator
        frame_accumulator_->addFrame(frame.cloud, frame.pose, frame.timestamp);

        // 2. 在 body 坐标系下执行 Patchwork++ 地面分割
        //    直接使用当前帧的 body 坐标系点云，保证 CZM 极坐标假设成立
        auto seg_result = ground_segmentation_->segment(frame.cloud);
        if (!seg_result.ground || seg_result.ground->empty()) return;

        // 3. 将地面点变换到世界坐标系
        auto ground_world = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
        ground_world->reserve(seg_result.ground->size());
        const Eigen::Matrix3f rot = frame.pose.rotation().matrix();
        const Eigen::Vector3f trans = frame.pose.translation();

        for (const auto& pt : seg_result.ground->points) {
            Eigen::Vector3f p(pt.x, pt.y, pt.z);
            Eigen::Vector3f p_world = rot * p + trans;
            pcl::PointXYZI pt_world;
            pt_world.x = p_world.x();
            pt_world.y = p_world.y();
            pt_world.z = p_world.z();
            pt_world.intensity = pt.intensity;
            ground_world->push_back(pt_world);
        }
        ground_world->width = ground_world->size();
        ground_world->height = 1;
        ground_world->is_dense = true;

        // 4. 更新高程图（以机器人当前位置为中心）
        Eigen::Vector3f robot_pos = frame.pose.translation();
        elevation_map_->updateWithCloud(ground_world, robot_pos, frame.timestamp);

        // 5. 空洞填充
        elevation_map_->fillHoles();

        // 6. 可通行性分析
        auto trav_result = traversability_analyzer_->analyze(*elevation_map_);

        // 7. 投影为 OccupancyGrid
        auto occ_grid = occupancy_projector_->projectFromTraversability(trav_result);
        occ_grid.header.stamp.sec = static_cast<int32_t>(frame.timestamp);
        occ_grid.header.stamp.nanosec = static_cast<uint32_t>(
            (frame.timestamp - static_cast<int32_t>(frame.timestamp)) * 1e9);
        occ_grid.header.frame_id = "map";

        // 更新统计
        size_t count_trav = 0;
        for (const auto& cell : trav_result.cells) {
            if (cell.label == TraversabilityLabel::TRAVERSABLE ||
                cell.label == TraversabilityLabel::CONDITIONALLY_TRAVERSABLE) {
                ++count_trav;
            }
        }
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            stats_.valid_cells = elevation_map_->getValidCellCount();
            stats_.traversable_cells = count_trav;
            double cell_area = config_.elevation_map_resolution * config_.elevation_map_resolution;
            stats_.traversable_area_m2 = count_trav * cell_area;
        }

        // 8. 回调通知
        {
            std::lock_guard<std::mutex> lock(cb_mutex_);
            if (result_callback_) {
                result_callback_(occ_grid, ground_world, trav_result);
            }
        }
    }

    /// 重建高程图（回环修正后）
    void rebuildElevationMap() {
        using namespace traversable_terrain;

        LOG(INFO) << "[TerrainOnlineProcessor] 开始重建高程图...";

        // 清空高程图
        elevation_map_->reset();

        // 获取缓冲帧并重新处理
        auto buffered_frames = frame_accumulator_->getBufferedFrames();
        for (const auto& bf : buffered_frames) {
            if (!bf.cloud || bf.cloud->empty()) continue;

            // 重新执行地面分割
            auto seg_result = ground_segmentation_->segment(bf.cloud);
            if (!seg_result.ground || seg_result.ground->empty()) continue;

            // 变换到世界坐标系
            auto ground_world = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
            ground_world->reserve(seg_result.ground->size());
            const Eigen::Matrix3f rot = bf.pose.rotation().matrix();
            const Eigen::Vector3f trans = bf.pose.translation();

            for (const auto& pt : seg_result.ground->points) {
                Eigen::Vector3f p(pt.x, pt.y, pt.z);
                Eigen::Vector3f p_world = rot * p + trans;
                pcl::PointXYZI pt_world;
                pt_world.x = p_world.x();
                pt_world.y = p_world.y();
                pt_world.z = p_world.z();
                pt_world.intensity = pt.intensity;
                ground_world->push_back(pt_world);
            }
            ground_world->width = ground_world->size();
            ground_world->height = 1;
            ground_world->is_dense = true;

            // 更新高程图
            Eigen::Vector3f robot_pos = bf.pose.translation();
            elevation_map_->updateWithCloud(ground_world, robot_pos, bf.timestamp);
        }

        elevation_map_->fillHoles();
        LOG(INFO) << "[TerrainOnlineProcessor] 高程图重建完成: "
                  << "缓冲帧=" << buffered_frames.size()
                  << " 有效单元格=" << elevation_map_->getValidCellCount();
    }

    /// 更新帧率统计
    void updateFrameRateStats(double timestamp) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        stats_.total_frames++;

        if (stats_.total_frames <= 1) {
            baseline_frame_interval_ = 0.0;
            last_frame_time_ = timestamp;
            return;
        }

        double interval = timestamp - last_frame_time_;
        last_frame_time_ = timestamp;

        // 前 20 帧建立基线帧率
        if (stats_.total_frames <= 20) {
            frame_interval_sum_ += interval;
            baseline_frame_interval_ = frame_interval_sum_ / (stats_.total_frames - 1);
        } else {
            // EMA 更新当前帧间隔
            current_frame_interval_ = 0.9 * current_frame_interval_ + 0.1 * interval;
        }
    }

    /// 判断是否应该跳帧（SLAM 帧率下降超过 20%）
    bool shouldSkipFrame() {
        std::lock_guard<std::mutex> lock(stats_mutex_);

        if (stats_.total_frames <= 20 || baseline_frame_interval_ <= 0.0) {
            return false;  // 基线未建立，不跳帧
        }

        // 帧间隔增大超过 20% 意味着帧率下降超过 20%
        if (current_frame_interval_ > baseline_frame_interval_ * 1.2) {
            stats_.skipped_frames++;
            // 每跳 2 帧处理 1 帧
            return (stats_.total_frames % 3 != 0);
        }

        return false;
    }

    // 配置
    TerrainExtractConfig config_;
    bool debug_mode_ = false;

    // Pipeline 组件
    std::unique_ptr<traversable_terrain::FrameAccumulator> frame_accumulator_;
    std::unique_ptr<traversable_terrain::GroundSegmentation> ground_segmentation_;
    std::unique_ptr<traversable_terrain::ElevationMap> elevation_map_;
    std::unique_ptr<traversable_terrain::TraversabilityAnalyzer> traversability_analyzer_;
    std::unique_ptr<traversable_terrain::OccupancyGridProjector> occupancy_projector_;

    // 工作线程
    std::unique_ptr<std::thread> worker_thread_;
    std::atomic<bool> running_;
    std::condition_variable cv_;
    std::mutex queue_mutex_;
    std::deque<PendingFrame> pending_frames_;

    // 回环重建
    std::mutex rebuild_mutex_;
    bool need_rebuild_ = false;

    // 结果回调
    std::mutex cb_mutex_;
    ResultCallback result_callback_;

    // 帧率统计
    mutable std::mutex stats_mutex_;
    Stats stats_;
    double last_frame_time_ = 0.0;
    double baseline_frame_interval_ = 0.0;
    double current_frame_interval_ = 0.0;
    double frame_interval_sum_ = 0.0;
    size_t skip_count_ = 0;

    // 定时日志
    std::chrono::steady_clock::time_point last_log_time_ = std::chrono::steady_clock::now();
};

}  // namespace legkilo

#endif  // LEG_KILO_TERRAIN_ONLINE_PROCESSOR_HPP
