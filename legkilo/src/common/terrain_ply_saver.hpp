#ifndef LEG_KILO_TERRAIN_PLY_SAVER_HPP
#define LEG_KILO_TERRAIN_PLY_SAVER_HPP

#include <chrono>
#include <ctime>
#include <functional>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <glog/logging.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/impl/pcl_base.hpp>            // PCL_NO_PRECOMPILE: PCLBase 模板实现
#include <pcl/filters/impl/filter.hpp>      // PCL_NO_PRECOMPILE: Filter 模板实现
#include <pcl/filters/impl/voxel_grid.hpp>  // PCL_NO_PRECOMPILE: VoxelGrid 模板实现
#include <pcl/io/ply_io.h>
#include <pcl/kdtree/kdtree_flann.h>

#include "common/safe_voxel_grid.hpp"
#include <boost/filesystem.hpp>
#include <Eigen/Core>

#include "common/pcl_types.h"
#include "common/keyframe_outlier_filter.hpp"
#include "core/loop_closure/keyframe_manager.h"

// terrain_extractor 组件
#include "traversable_terrain_extractor/types.hpp"
#include "traversable_terrain_extractor/preprocessing.hpp"
#include "traversable_terrain_extractor/ground_segmentation.hpp"
#include "traversable_terrain_extractor/normal_estimator.hpp"
#include "traversable_terrain_extractor/feature_computer.hpp"
#include "traversable_terrain_extractor/terrain_classifier.hpp"
#include "traversable_terrain_extractor/elevation_grid.hpp"

// 新版 pipeline 组件
#include "traversable_terrain_extractor/elevation_map.hpp"
#include "traversable_terrain_extractor/traversability_analyzer.hpp"
#include "traversable_terrain_extractor/occupancy_grid_projector.hpp"

namespace legkilo {

namespace fs = boost::filesystem;

/**
 * @brief 地形提取配置参数
 *
 * 从 YAML 配置文件中读取，控制地形提取 pipeline 的行为。
 * 仅包含对离线全局点云处理有意义的参数子集。
 */
struct TerrainExtractConfig {
    bool enable = false;                ///< 是否启用地形提取
    std::string terrain_extract_mode = "offline";  ///< 模式: "online" / "offline" / "both"
    double voxel_size = 0.1;            ///< 预处理体素降采样分辨率 (m)
    bool enable_sor = true;             ///< 是否启用统计离群点移除
    int sor_mean_k = 10;                ///< SOR 邻域点数
    double sor_std_thresh = 1.0;        ///< SOR 标准差倍数

    // 地面分割
    std::string ground_seg_method = "patchwork";  ///< "patchwork" 或 "ransac"
    // Patchwork 参数
    int pw_num_rings = 4;
    int pw_num_sectors = 16;
    double pw_max_range = 200.0;
    double pw_min_range = 0.5;
    double pw_uprightness_thresh = 0.5;
    double pw_elevation_thresh = 0.5;
    double pw_flatness_thresh = 0.1;
    int pw_min_points_per_patch = 3;

    // 法向量估计
    double normal_search_radius = 0.5;
    int normal_omp_threads = 4;

    // 特征计算
    double grid_resolution = 0.5;
    int min_points_per_cell = 1;

    // 地形分类
    double ground_max_slope_deg = 40.0;
    double ground_max_roughness = 0.5;
    double ground_max_height_var = 0.4;
    double ground_max_curvature = 2.0;
    double max_traversable_slope_deg = 30.0;
    bool stairs_traversable = true;
    bool ramps_traversable = true;
    int min_observations = 1;

    // 保存选项
    bool save_traversable_only = true;  ///< 仅保存可通行点（默认 true）
    double save_voxel_size = 0.0;       ///< 保存前的体素降采样分辨率 (m)，0=禁用
    double terrain_ground_voxel_size = 0.05;  ///< 合并后地面点云降采样分辨率 (m)，0=禁用

    // ===== 新版 Pipeline 参数 =====
    bool use_new_pipeline = true;       ///< 是否使用新版 pipeline
    // Patchwork++ 参数
    double pp_sensor_height = 0.3;
    bool pp_enable_RNR = true;
    bool pp_enable_RVPF = true;
    bool pp_enable_TGR = true;
    double pp_max_range = 80.0;
    double pp_min_range = 0.5;
    // 高程图参数
    double elevation_map_size = 100.0;       ///< 离线处理用更大的地图
    double elevation_map_resolution = 0.1;
    double elevation_ema_alpha = 0.3;
    double elevation_confidence_decay = 0.95;
    // 可通行性参数
    double trav_max_slope_deg = 30.0;
    double trav_max_roughness = 0.05;
    double trav_max_step_height = 0.15;
    int trav_min_points_per_cell = 3;
    bool trav_enable_conditional = true;
    std::string terrain_type = "outdoor";  ///< 场景类型预设："indoor" / "outdoor"

    // ===== 地面点高度过滤参数（植被后处理）=====
    bool ground_height_filter_enable = true;     ///< 是否启用地面点统计高度过滤
    int ground_height_filter_k = 20;             ///< KdTree 邻域点数
    double ground_height_filter_std_mult = 2.0;  ///< 标准差倍数（mean ± N*stddev）

    // ===== 高程图后处理参数 =====
    int fill_hole_iterations = 3;        ///< 空洞填充迭代轮数
    int fill_hole_min_neighbors = 3;     ///< 空洞填充最少有效邻居数（8邻域中）
    int median_filter_kernel = 3;        ///< 中值滤波核大小（奇数）
    double fill_max_height_diff = 0.3;   ///< 填充单元格与邻域高程差阈值 (m)，超过则标记不可信
};

/**
 * @brief 地形 PLY 保存器
 *
 * 在程序退出（析构）时，基于关键帧最终位姿重建全局点云，
 * 然后通过 terrain_extractor 的处理 pipeline 提取地形，
 * 将可通行地形点云保存为独立的 PLY 文件。
 *
 * 设计原则：
 * - 不修改 legkilo 现有的 SLAM 处理逻辑
 * - 仅在析构时执行一次性离线处理
 * - 通过配置文件控制是否启用
 */
class TerrainPlySaver {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit TerrainPlySaver(const TerrainExtractConfig& config)
        : config_(config) {
        initOutputDir();
        initPipelineComponents();
        LOG(INFO) << "[TerrainPlySaver] 地形提取保存器已初始化"
                  << " (method=" << config_.ground_seg_method
                  << ", grid_res=" << config_.grid_resolution
                  << ", traversable_only=" << (config_.save_traversable_only ? "true" : "false") << ")";
    }

    ~TerrainPlySaver() {
        if (!extraction_done_ && get_all_keyframes_cb_) {
            LOG(WARNING) << "[TerrainPlySaver] 析构时发现地形提取未执行，正在执行...";
            extractAndSave();
        }
    }

    /**
     * @brief 显式执行离线地形提取（应在析构前由外部调用）
     *
     * 将地形提取从析构函数中移出，避免在 ROS2 关闭超时窗口内被 SIGKILL 强杀。
     * 调用后会设置标志位，析构函数不会重复执行。
     */
    void runExtraction(const std::unordered_set<size_t>* external_outlier_ids = nullptr) {
        if (extraction_done_) return;
        if (get_all_keyframes_cb_) {
            LOG(INFO) << "[TerrainPlySaver] 开始离线地形提取（请耐心等待）...";
            extractAndSave(external_outlier_ids);
        } else {
            LOG(WARNING) << "[TerrainPlySaver] 未设置关键帧回调，跳过地形提取";
        }
        extraction_done_ = true;
    }

    /**
     * @brief 设置关键帧回调函数，用于获取全量关键帧数据
     */
    void setKeyframeCallback(std::function<std::vector<Keyframe>()> cb) {
        get_all_keyframes_cb_ = std::move(cb);
    }

    /**
     * @brief 设置全局外参矩阵，仅在保存地形点云时施加变换
     * @param T 全局外参矩阵（4×4 齐次变换）
     */
    void setGlobalExtrinsic(const Eigen::Isometry3d& T) {
        global_extrinsic_ = T;
    }

    /**
     * @brief 设置异常帧过滤参数
     */
    void setOutlierFilterParams(bool enable, double dist_thresh) {
        outlier_filter_enable_ = enable;
        outlier_dist_thresh_ = dist_thresh;
    }

private:
    void initOutputDir() {
        const std::string base = std::string(ROOT_DIR) + "result/PLY/";
        try {
            if (!fs::exists(base)) { fs::create_directories(base); }
        } catch (const fs::filesystem_error& e) {
            LOG(ERROR) << "[TerrainPlySaver] 创建目录失败: " << e.what();
            return;
        }
        // 复用 PlySaver 的时间戳目录命名
        const auto now = std::chrono::system_clock::now();
        std::time_t t = std::chrono::system_clock::to_time_t(now);
        const std::tm* tm_ptr = std::localtime(&t);
        std::ostringstream oss;
        oss << std::put_time(tm_ptr, "%Y%m%d_%H%M%S");
        output_dir_ = (fs::path(base) / oss.str()).string();
        try {
            if (!fs::exists(output_dir_)) { fs::create_directories(output_dir_); }
        } catch (const fs::filesystem_error& e) {
            LOG(ERROR) << "[TerrainPlySaver] 创建目录失败: " << e.what();
        }
    }

    void initPipelineComponents() {
        using namespace traversable_terrain;

        // 预处理
        PreprocessingParams pp;
        pp.voxel_size = static_cast<float>(config_.voxel_size);
        pp.min_distance = 0.0f;  // 全局点云不需要距离过滤
        pp.max_distance = std::numeric_limits<float>::max();
        pp.z_offset_below = 100.0f;  // 全局点云不需要 Z 过滤
        pp.z_offset_above = 100.0f;
        pp.sor_mean_k = config_.sor_mean_k;
        pp.sor_std_thresh = static_cast<float>(config_.sor_std_thresh);
        pp.enable_sor = config_.enable_sor;
        pp.debug_mode = false;
        preprocessing_ = std::make_unique<Preprocessing>(pp);

        // 地面分割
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
        // Patchwork++ 参数
        gsp.pp_sensor_height = config_.pp_sensor_height;
        gsp.pp_enable_RNR = config_.pp_enable_RNR;
        gsp.pp_enable_RVPF = config_.pp_enable_RVPF;
        gsp.pp_enable_TGR = config_.pp_enable_TGR;
        gsp.pp_max_range = config_.pp_max_range;
        gsp.pp_min_range = config_.pp_min_range;
        ground_segmentation_ = std::make_unique<GroundSegmentation>(gsp);

        // 法向量估计
        NormalEstimatorParams nep;
        nep.search_radius = static_cast<float>(config_.normal_search_radius);
        nep.omp_num_threads = config_.normal_omp_threads;
        normal_estimator_ = std::make_unique<NormalEstimator>(nep);

        // 特征计算
        FeatureComputerParams fcp;
        fcp.grid_resolution = static_cast<float>(config_.grid_resolution);
        fcp.min_points_per_cell = config_.min_points_per_cell;
        fcp.debug_mode = false;
        feature_computer_ = std::make_unique<FeatureComputer>(fcp);

        // 地形分类
        TerrainClassifierParams tcp;
        tcp.ground_max_slope_deg = static_cast<float>(config_.ground_max_slope_deg);
        tcp.ground_max_roughness = static_cast<float>(config_.ground_max_roughness);
        tcp.ground_max_height_var = static_cast<float>(config_.ground_max_height_var);
        tcp.ground_max_curvature = static_cast<float>(config_.ground_max_curvature);
        tcp.max_traversable_slope_deg = static_cast<float>(config_.max_traversable_slope_deg);
        tcp.stairs_traversable = config_.stairs_traversable;
        tcp.ramps_traversable = config_.ramps_traversable;
        tcp.min_observations = config_.min_observations;
        tcp.debug_mode = false;
        terrain_classifier_ = std::make_unique<TerrainClassifier>(tcp);

        // 新版 pipeline 组件
        if (config_.use_new_pipeline) {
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

            TraversabilityParams tp;
            tp.max_slope_deg = static_cast<float>(config_.trav_max_slope_deg);
            tp.max_roughness = static_cast<float>(config_.trav_max_roughness);
            tp.max_step_height = static_cast<float>(config_.trav_max_step_height);
            tp.min_points_per_cell = config_.trav_min_points_per_cell;
            tp.enable_conditional = config_.trav_enable_conditional;
            tp.terrain_type = config_.terrain_type;
            // user_max_* 保持默认值 -1.0f，表示用户未显式指定阈值
            // 这样 traversability_analyzer 中的场景预设（outdoor/indoor）才能正确生效
            // 如果用户需要覆盖场景预设，应通过单独的配置项显式指定
            traversability_analyzer_ = std::make_unique<TraversabilityAnalyzer>(tp);

            occupancy_projector_ = std::make_unique<OccupancyGridProjector>();
        }
    }

    /**
     * @brief 核心处理流程：重建全局点云 → 地形提取 → 保存 PLY
     */
    void extractAndSave(const std::unordered_set<size_t>* external_outlier_ids = nullptr) {
        using namespace traversable_terrain;

        auto t_start = std::chrono::steady_clock::now();

        // 1. 获取关键帧并重建全局点云
        auto keyframes = get_all_keyframes_cb_();
        if (keyframes.empty()) {
            LOG(WARNING) << "[TerrainPlySaver] 关键帧回调返回空列表，跳过地形提取";
            return;
        }

        // 异常帧过滤：优先使用外部传入的结果，否则内部自行检测
        std::unordered_set<size_t> outlier_ids;
        if (external_outlier_ids) {
            outlier_ids = *external_outlier_ids;
        } else if (outlier_filter_enable_) {
            outlier_ids = detectOutlierKeyframes(keyframes, outlier_dist_thresh_);
        }

        // 重建全局点云（转换为 pcl::PointXYZI 格式供 terrain_extractor 使用）
        auto global_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
        size_t used_kf_count = 0;
        size_t raw_local_count = 0;  // 使用了原始点云的关键帧数

        for (const auto& kf : keyframes) {
            if (kf.is_invalid) continue;
            if (!outlier_ids.empty() && outlier_ids.count(kf.id)) continue;

            // 优先使用未降采样的原始点云（cloud_raw_local），获得更高密度的地形提取输入
            // 回退到降采样后的 cloud_local（0.2m 分辨率）
            const CloudPtr& cloud_to_use =
                (kf.cloud_raw_local && !kf.cloud_raw_local->empty()) ? kf.cloud_raw_local : kf.cloud_local;
            if (!cloud_to_use || cloud_to_use->empty()) continue;

            if (kf.cloud_raw_local && !kf.cloud_raw_local->empty()) ++raw_local_count;

            const Eigen::Isometry3d pose_ext = global_extrinsic_ * kf.pose;
            const Eigen::Matrix3d rot = pose_ext.rotation();
            const Eigen::Vector3d trans = pose_ext.translation();

            for (const auto& pt_in : cloud_to_use->points) {
                if (!std::isfinite(pt_in.x) || !std::isfinite(pt_in.y) || !std::isfinite(pt_in.z))
                    continue;

                Eigen::Vector3d p(pt_in.x, pt_in.y, pt_in.z);
                Eigen::Vector3d p_world = rot * p + trans;

                pcl::PointXYZI pt_out;
                pt_out.x = static_cast<float>(p_world.x());
                pt_out.y = static_cast<float>(p_world.y());
                pt_out.z = static_cast<float>(p_world.z());
                pt_out.intensity = pt_in.intensity;
                global_cloud->push_back(pt_out);
            }
            ++used_kf_count;
        }

        if (global_cloud->empty()) {
            LOG(WARNING) << "[TerrainPlySaver] 重建的全局点云为空，跳过地形提取";
            return;
        }

        global_cloud->width = global_cloud->size();
        global_cloud->height = 1;
        global_cloud->is_dense = true;

        LOG(INFO) << "[TerrainPlySaver] 全局点云重建完成: "
                  << used_kf_count << " 帧, " << global_cloud->size() << " 点"
                  << " (原始密度: " << raw_local_count << "/" << used_kf_count << " 帧)";

        // ===== 新版 Pipeline：逐帧分割 + ElevationMap + TraversabilityAnalyzer =====
        // 新版 pipeline 采用逐帧分割策略，不需要对全局点云做预处理降采样
        if (config_.use_new_pipeline && elevation_map_ && traversability_analyzer_) {
            extractAndSaveNewPipeline(keyframes, outlier_ids, global_cloud,
                                     used_kf_count, t_start);
            return;
        }

        // ===== 旧版 Pipeline =====
        // 2. 预处理（体素降采样 + SOR）—— 仅旧版 pipeline 需要
        auto filtered = preprocessing_->process(global_cloud, 0.0f);
        if (filtered->empty()) {
            LOG(WARNING) << "[TerrainPlySaver] 预处理后点云为空，跳过地形提取";
            return;
        }
        LOG(INFO) << "[TerrainPlySaver] 预处理完成: " << filtered->size() << " 点";

        // 3. 地面分割（旧版 pipeline 使用全局点云一次性分割）
        auto seg_result = ground_segmentation_->segment(filtered);
        LOG(INFO) << "[TerrainPlySaver] 地面分割完成: ground="
                  << (seg_result.ground ? seg_result.ground->size() : 0)
                  << " non_ground="
                  << (seg_result.non_ground ? seg_result.non_ground->size() : 0);

        // ===== 旧版 Pipeline（以下为原有代码）=====

        // 4. 法向量估计（对全部过滤后的点）
        Eigen::Vector3f sensor_pos(0.f, 0.f, 1000.f);  // 全局点云使用默认视点
        auto normals = normal_estimator_->estimate(filtered, sensor_pos);
        LOG(INFO) << "[TerrainPlySaver] 法向量估计完成: " << normals->size() << " 法向量";

        // 5. 按法向量方向分离可通行候选和墙面
        constexpr float wall_normal_z_thresh = 0.3f;
        auto traversable_candidates = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
        auto traversable_normals = std::make_shared<pcl::PointCloud<pcl::Normal>>();
        auto wall_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();

        for (size_t i = 0; i < filtered->size() && i < normals->size(); ++i) {
            const auto& pt = (*filtered)[i];
            const auto& n = (*normals)[i];
            float nz = std::isfinite(n.normal_z) ? n.normal_z : 0.0f;

            if (nz >= wall_normal_z_thresh) {
                traversable_candidates->push_back(pt);
                traversable_normals->push_back(n);
            } else {
                wall_cloud->push_back(pt);
            }
        }

        traversable_candidates->width = traversable_candidates->size();
        traversable_candidates->height = 1;
        traversable_candidates->is_dense = true;

        LOG(INFO) << "[TerrainPlySaver] 法向量分离: 可通行候选=" << traversable_candidates->size()
                  << " 墙面=" << wall_cloud->size();

        // 6. 特征计算
        ElevationGrid frame_grid(static_cast<float>(config_.grid_resolution));
        if (!traversable_candidates->empty()) {
            feature_computer_->compute(frame_grid, traversable_candidates, traversable_normals);
        }

        // 7. 地形分类
        terrain_classifier_->classify(frame_grid);

        // 8. 构建分类后的点云
        auto classified_cloud = std::make_shared<pcl::PointCloud<PointXYZITerrain>>();
        classified_cloud->reserve(filtered->size());

        // 可通行候选 → 按 elevation grid 分类
        for (size_t i = 0; i < traversable_candidates->size(); ++i) {
            const auto& pt = (*traversable_candidates)[i];
            auto cell_idx = frame_grid.worldToCell(pt.x, pt.y);
            const auto& cell = frame_grid.getCell(cell_idx);

            PointXYZITerrain out_pt;
            out_pt.x = pt.x;
            out_pt.y = pt.y;
            out_pt.z = pt.z;
            out_pt.intensity = pt.intensity;
            out_pt.slope = cell.mean_slope;
            out_pt.roughness = cell.roughness;
            out_pt.curvature = cell.curvature;
            out_pt.height_variance = cell.height_var;
            out_pt.terrain_class = static_cast<uint8_t>(cell.classification);
            out_pt.traversable = cell.traversable ? 1 : 0;
            classified_cloud->push_back(out_pt);
        }

        // 墙面 → NON_TRAVERSABLE
        for (const auto& pt : *wall_cloud) {
            PointXYZITerrain out_pt;
            out_pt.x = pt.x;
            out_pt.y = pt.y;
            out_pt.z = pt.z;
            out_pt.intensity = pt.intensity;
            out_pt.slope = 90.0f;
            out_pt.roughness = 0.0f;
            out_pt.curvature = 0.0f;
            out_pt.height_variance = 0.0f;
            out_pt.terrain_class = static_cast<uint8_t>(TerrainClass::NON_TRAVERSABLE);
            out_pt.traversable = 0;
            classified_cloud->push_back(out_pt);
        }

        classified_cloud->width = classified_cloud->size();
        classified_cloud->height = 1;
        classified_cloud->is_dense = true;

        // 9. 统计分类结果
        size_t count_ground = 0, count_stairs = 0, count_ramp = 0;
        size_t count_non_trav = 0, count_unknown = 0, count_traversable = 0;
        for (const auto& pt : classified_cloud->points) {
            switch (static_cast<TerrainClass>(pt.terrain_class)) {
                case TerrainClass::GROUND:          ++count_ground; break;
                case TerrainClass::STAIRS:          ++count_stairs; break;
                case TerrainClass::RAMP:            ++count_ramp; break;
                case TerrainClass::NON_TRAVERSABLE: ++count_non_trav; break;
                default:                            ++count_unknown; break;
            }
            if (pt.traversable) ++count_traversable;
        }

        LOG(INFO) << "[TerrainPlySaver] 地形分类完成:"
                  << "\n  GROUND=" << count_ground
                  << " STAIRS=" << count_stairs
                  << " RAMP=" << count_ramp
                  << "\n  NON_TRAVERSABLE=" << count_non_trav
                  << " UNKNOWN=" << count_unknown
                  << "\n  可通行总计=" << count_traversable;

        // 10. 筛选并保存
        pcl::PointCloud<PointXYZITerrain>::Ptr save_cloud;
        if (config_.save_traversable_only) {
            save_cloud = std::make_shared<pcl::PointCloud<PointXYZITerrain>>();
            for (const auto& pt : classified_cloud->points) {
                if (pt.traversable) {
                    save_cloud->push_back(pt);
                }
            }
            save_cloud->width = save_cloud->size();
            save_cloud->height = 1;
            save_cloud->is_dense = true;
        } else {
            save_cloud = classified_cloud;
        }

        if (save_cloud->empty()) {
            LOG(WARNING) << "[TerrainPlySaver] 无可保存的地形点云";
            return;
        }

        // 体素降采样（带溢出保护）
        if (config_.save_voxel_size > 0.0 && !save_cloud->empty()) {
            pcl::PointCloud<PointXYZITerrain> cloud_ds;
            safeVoxelGridFilter<PointXYZITerrain>(
                save_cloud, cloud_ds,
                static_cast<float>(config_.save_voxel_size), "TerrainPlySaver");
            save_cloud = std::make_shared<pcl::PointCloud<PointXYZITerrain>>(std::move(cloud_ds));
        }

        // 保存 PLY
        const std::string filename = config_.save_traversable_only
            ? "terrain_traversable.ply" : "terrain_classified.ply";
        const std::string filepath = (fs::path(output_dir_) / filename).string();
        const int ret = pcl::io::savePLYFileBinary(filepath, *save_cloud);

        auto t_end = std::chrono::steady_clock::now();
        double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();

        if (ret != 0) {
            LOG(WARNING) << "[TerrainPlySaver] 地形 PLY 保存失败: " << filepath;
        } else {
            LOG(INFO) << "\033[32m[TerrainPlySaver] 地形提取完成:\033[0m"
                      << "\n  关键帧数: " << used_kf_count
                      << "\n  全局点云: " << global_cloud->size() << " 点"
                      << "\n  过滤后: " << filtered->size() << " 点"
                      << "\n  分类后: " << classified_cloud->size() << " 点"
                      << "\n  保存点数: " << save_cloud->size() << " 点"
                      << "\n  处理耗时: " << std::fixed << std::setprecision(2) << elapsed_sec << " s"
                      << "\n  保存路径: " << filepath
                      << (isGlobalExtrinsicIdentity() ? "" : "\n  已施加全局外参变换");
        }
    }

private:
    TerrainExtractConfig config_;
    std::string output_dir_;
    bool extraction_done_ = false;  ///< 标记是否已执行过地形提取

    // 关键帧回调
    std::function<std::vector<Keyframe>()> get_all_keyframes_cb_;

    // 异常帧过滤参数
    bool outlier_filter_enable_ = false;
    double outlier_dist_thresh_ = 2.5;

    // 全局外参矩阵：仅在保存地形点云时施加，用于 Z 轴对齐
    Eigen::Isometry3d global_extrinsic_ = Eigen::Isometry3d::Identity();

    /// 判断全局外参是否为单位矩阵
    bool isGlobalExtrinsicIdentity() const {
        return global_extrinsic_.rotation().isIdentity(1e-9) &&
               global_extrinsic_.translation().isZero(1e-9);
    }

    // terrain_extractor pipeline 组件
    std::unique_ptr<traversable_terrain::Preprocessing> preprocessing_;
    std::unique_ptr<traversable_terrain::GroundSegmentation> ground_segmentation_;
    std::unique_ptr<traversable_terrain::NormalEstimator> normal_estimator_;
    std::unique_ptr<traversable_terrain::FeatureComputer> feature_computer_;
    std::unique_ptr<traversable_terrain::TerrainClassifier> terrain_classifier_;

    // 新版 pipeline 组件
    std::unique_ptr<traversable_terrain::ElevationMap> elevation_map_;
    std::unique_ptr<traversable_terrain::TraversabilityAnalyzer> traversability_analyzer_;
    std::unique_ptr<traversable_terrain::OccupancyGridProjector> occupancy_projector_;

    /**
     * @brief 统计高度过滤：移除地面点云中高度异常的离群点
     *
     * 对每个点搜索 K 近邻，计算局部高度均值和标准差，
     * 移除高度超出 mean ± N * stddev 的离群点（如被误分为地面的低矮植被点）。
     *
     * @param ground_cloud 输入地面点云
     * @return 过滤后的地面点云
     */
    pcl::PointCloud<pcl::PointXYZI>::Ptr filterGroundOutliersByHeight(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& ground_cloud) {

        const int k = config_.ground_height_filter_k;
        const double std_mult = config_.ground_height_filter_std_mult;

        // 构建 KdTree
        pcl::KdTreeFLANN<pcl::PointXYZI> kdtree;
        kdtree.setInputCloud(ground_cloud);

        auto filtered = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
        filtered->reserve(ground_cloud->size());

        std::vector<int> indices(k);
        std::vector<float> distances(k);

        for (size_t i = 0; i < ground_cloud->size(); ++i) {
            const auto& pt = ground_cloud->points[i];

            int found = kdtree.nearestKSearch(pt, k, indices, distances);
            if (found < 3) {
                // 邻域点太少，保留该点
                filtered->push_back(pt);
                continue;
            }

            // 计算邻域高度均值和标准差
            double sum_z = 0.0, sum_z2 = 0.0;
            for (int j = 0; j < found; ++j) {
                double z = ground_cloud->points[indices[j]].z;
                sum_z += z;
                sum_z2 += z * z;
            }
            double mean_z = sum_z / found;
            double var_z = sum_z2 / found - mean_z * mean_z;
            double stddev_z = std::sqrt(std::max(var_z, 0.0));

            // 判断当前点是否在 mean ± N * stddev 范围内
            double z = pt.z;
            if (z >= mean_z - std_mult * stddev_z && z <= mean_z + std_mult * stddev_z) {
                filtered->push_back(pt);
            }
        }

        filtered->width = filtered->size();
        filtered->height = 1;
        filtered->is_dense = true;
        return filtered;
    }

    /**
     * @brief 新版 Pipeline 处理流程：逐帧分割 + 合并 → ElevationMap → TraversabilityAnalyzer → 保存
     *
     * 离线处理策略（v2 - 逐帧分割）：
     * - 遍历每个关键帧，取出 body 坐标系局部点云直接送入 Patchwork++ 分割
     * - 将分割出的地面点通过关键帧位姿变换到世界坐标系，合并到全局地面点云
     * - 跳过 is_invalid 和 outlier 帧
     * - 合并后执行体素降采样去除重叠区域冗余点
     * - 自动计算 AABB 包围盒，将高程图大小设为刚好覆盖全部地面点
     * - 离线场景不使用滑动窗口和置信度衰减
     * - 降低 min_points_per_cell 为 1
     */
    void extractAndSaveNewPipeline(
        const std::vector<Keyframe>& keyframes,
        const std::unordered_set<size_t>& outlier_ids,
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& global_cloud,
        size_t used_kf_count,
        std::chrono::steady_clock::time_point t_start) {

        using namespace traversable_terrain;

        // ===== 1. 逐帧分割 + 合并全局地面点云 =====
        auto merged_ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();
        size_t total_frames = keyframes.size();
        size_t valid_frames = 0;
        size_t total_frame_ground_pts = 0;
        size_t raw_used_count = 0;  // 使用 cloud_raw_local 的帧数

        // 预计算有效帧数（排除 is_invalid 和 outlier_ids 后），用于日志输出
        size_t expected_valid_frames = 0;
        for (const auto& kf : keyframes) {
            if (kf.is_invalid) continue;
            if (!outlier_ids.empty() && outlier_ids.count(kf.id)) continue;
            ++expected_valid_frames;
        }

        LOG(INFO) << "[TerrainPlySaver] 开始逐帧地面分割 (" << expected_valid_frames
                  << "/" << total_frames << " 有效帧)...";

        for (const auto& kf : keyframes) {
            // 跳过无效帧和 outlier 帧
            if (kf.is_invalid) continue;
            if (!outlier_ids.empty() && outlier_ids.count(kf.id)) continue;

            // 优先使用未降采样的原始点云（body 坐标系）
            const CloudPtr& cloud_local =
                (kf.cloud_raw_local && !kf.cloud_raw_local->empty()) ? kf.cloud_raw_local : kf.cloud_local;
            if (!cloud_local || cloud_local->empty()) continue;

            // 统计使用原始点云的帧数
            bool using_raw = (kf.cloud_raw_local && !kf.cloud_raw_local->empty());
            if (using_raw) ++raw_used_count;

            // 首帧验证：对比 cloud_raw_local 和 cloud_local 的点数
            if (valid_frames == 0) {
                size_t raw_pts = (kf.cloud_raw_local && !kf.cloud_raw_local->empty()) ? kf.cloud_raw_local->size() : 0;
                size_t local_pts = kf.cloud_local ? kf.cloud_local->size() : 0;
                LOG(INFO) << "[TerrainPlySaver] 首帧点云密度验证: cloud_raw_local=" << raw_pts
                          << " cloud_local=" << local_pts
                          << " (使用" << (using_raw ? "原始" : "降采样") << "点云)";
                if (raw_pts > 0 && raw_pts == local_pts) {
                    LOG(WARNING) << "[TerrainPlySaver] cloud_raw_local 与 cloud_local 点数相同 ("
                                 << raw_pts << ")，数据流可能存在问题（cloud_raw_local 应未经降采样）";
                } else if (raw_pts > local_pts) {
                    LOG(INFO) << "[TerrainPlySaver] cloud_raw_local 密度更高 (比率: "
                              << std::fixed << std::setprecision(1)
                              << (local_pts > 0 ? static_cast<double>(raw_pts) / local_pts : 0.0) << "x)";
                }
            }

            // 将 legkilo 的 PointCloudType 转换为 pcl::PointXYZI（body 坐标系）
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
            if (cloud_xyzi->empty()) continue;
            cloud_xyzi->width = cloud_xyzi->size();
            cloud_xyzi->height = 1;
            cloud_xyzi->is_dense = true;

            // 在 body 坐标系下执行 Patchwork++ 地面分割
            // CZM 极坐标分区以传感器原点为中心，body 坐标系下假设成立
            auto seg_result = ground_segmentation_->segment(cloud_xyzi);

            if (!seg_result.ground || seg_result.ground->empty()) continue;

            // 将地面点通过关键帧位姿变换到世界坐标系
            const Eigen::Isometry3d pose_ext = global_extrinsic_ * kf.pose;
            const Eigen::Matrix3d rot = pose_ext.rotation();
            const Eigen::Vector3d trans = pose_ext.translation();

            for (const auto& pt : seg_result.ground->points) {
                Eigen::Vector3d p(pt.x, pt.y, pt.z);
                Eigen::Vector3d p_world = rot * p + trans;

                pcl::PointXYZI pt_world;
                pt_world.x = static_cast<float>(p_world.x());
                pt_world.y = static_cast<float>(p_world.y());
                pt_world.z = static_cast<float>(p_world.z());
                pt_world.intensity = pt.intensity;
                merged_ground->push_back(pt_world);
            }

            total_frame_ground_pts += seg_result.ground->size();
            ++valid_frames;
        }

        if (merged_ground->empty()) {
            LOG(WARNING) << "[TerrainPlySaver] 逐帧分割后无地面点，跳过地形提取";
            return;
        }

        merged_ground->width = merged_ground->size();
        merged_ground->height = 1;
        merged_ground->is_dense = true;

        double avg_ground_per_frame = valid_frames > 0
            ? static_cast<double>(total_frame_ground_pts) / valid_frames : 0.0;
        double ground_ratio = global_cloud->size() > 0
            ? 100.0 * merged_ground->size() / global_cloud->size() : 0.0;

        LOG(INFO) << "[TerrainPlySaver] 逐帧分割完成:"
                  << "\n  总帧数: " << total_frames
                  << "\n  有效帧数: " << valid_frames
                  << "\n  每帧平均地面点: " << std::fixed << std::setprecision(1) << avg_ground_per_frame
                  << "\n  合并前地面点总数: " << merged_ground->size()
                  << "\n  地面点占比: " << std::fixed << std::setprecision(1) << ground_ratio << "%";

        // 地面点统计高度过滤（移除被误分为地面的低矮植被点等离群点）
        if (config_.ground_height_filter_enable && merged_ground->size() > 10) {
            size_t before_filter = merged_ground->size();
            merged_ground = filterGroundOutliersByHeight(merged_ground);
            LOG(INFO) << "[TerrainPlySaver] 地面点高度过滤: " << before_filter
                      << " → " << merged_ground->size()
                      << " (移除 " << (before_filter - merged_ground->size()) << " 离群点)";
        }

        // 对合并后的全局地面点云执行体素降采样，去除重叠区域冗余点
        if (config_.terrain_ground_voxel_size > 0.0) {
            pcl::PointCloud<pcl::PointXYZI> ground_ds;
            safeVoxelGridFilter<pcl::PointXYZI>(
                merged_ground, ground_ds,
                static_cast<float>(config_.terrain_ground_voxel_size), "TerrainPlySaver-Ground");
            merged_ground = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>(std::move(ground_ds));
            LOG(INFO) << "[TerrainPlySaver] 地面点降采样后: " << merged_ground->size() << " 点"
                      << " (voxel=" << config_.terrain_ground_voxel_size << "m)";
        } else {
            LOG(INFO) << "[TerrainPlySaver] 跳过地面点降采样 (terrain_ground_voxel_size=0)";
        }

        // ===== 2. 用合并后的地面点更新高程图 =====
        {
            // 计算地面点云的 AABB 包围盒和质心
            float min_x = std::numeric_limits<float>::max();
            float max_x = std::numeric_limits<float>::lowest();
            float min_y = std::numeric_limits<float>::max();
            float max_y = std::numeric_limits<float>::lowest();
            float sum_z = 0.0f;
            Eigen::Vector3f center(0.0f, 0.0f, 0.0f);

            for (const auto& pt : merged_ground->points) {
                center.x() += pt.x;
                center.y() += pt.y;
                sum_z += pt.z;
                min_x = std::min(min_x, pt.x);
                max_x = std::max(max_x, pt.x);
                min_y = std::min(min_y, pt.y);
                max_y = std::max(max_y, pt.y);
            }
            center.x() /= merged_ground->size();
            center.y() /= merged_ground->size();
            center.z() = sum_z / merged_ground->size();

            // 离线处理：根据全局点云范围自动调整高程图大小
            float range_x = max_x - min_x;
            float range_y = max_y - min_y;
            float required_map_size = std::max(range_x, range_y) + 2.0f;  // 留 2m 余量

            // 重新初始化高程图，使其覆盖全部地面点
            ElevationMapParams emp;
            emp.map_size = required_map_size;
            emp.resolution = static_cast<float>(config_.elevation_map_resolution);
            emp.ema_alpha = 1.0f;  // 离线场景：完全信任观测值（无需 EMA 平滑）
            emp.confidence_decay = 1.0f;  // 离线场景：禁用置信度衰减
            emp.min_height = center.z() - 50.0f;  // 宽松的高度范围
            emp.max_height = center.z() + 50.0f;
            emp.fill_hole_iterations = config_.fill_hole_iterations;
            emp.fill_hole_min_neighbors = config_.fill_hole_min_neighbors;
            emp.median_filter_kernel = config_.median_filter_kernel;
            emp.fill_max_height_diff = static_cast<float>(config_.fill_max_height_diff);
            elevation_map_->setParams(emp);

            LOG(INFO) << "[TerrainPlySaver] 离线高程图参数: "
                      << "地面点范围=[" << min_x << "," << max_x << "]x["
                      << min_y << "," << max_y << "] "
                      << "地图大小=" << required_map_size << "m "
                      << "分辨率=" << emp.resolution << "m "
                      << "网格尺寸=" << elevation_map_->getGridSize();

            // 一次性投影所有地面点（timestamp=0 不触发置信度衰减）
            elevation_map_->updateWithCloud(merged_ground, center, 0.0);
        }

        size_t valid_cells_before_fill = elevation_map_->getValidCellCount();
        LOG(INFO) << "[TerrainPlySaver] 高程图更新完成: 有效单元格="
                  << valid_cells_before_fill;

        // ===== 2.5 高程图后处理：空洞填充 + 中值滤波 =====
        {
            size_t filled = elevation_map_->fillHoles();
            size_t valid_cells_after_fill = elevation_map_->getValidCellCount();
            LOG(INFO) << "[TerrainPlySaver] 空洞填充完成: 填充了 " << filled << " 个单元格"
                      << " (有效单元格: " << valid_cells_before_fill
                      << " → " << valid_cells_after_fill << ")";

            elevation_map_->medianFilter();
            LOG(INFO) << "[TerrainPlySaver] 中值滤波完成";
        }

        // ===== 3. 可通行性分析（离线场景降低 min_points_per_cell 要求）=====
        {
            auto tp = traversability_analyzer_->getParams();
            tp.min_points_per_cell = 1;
            traversability_analyzer_->setParams(tp);
        }
        auto trav_result = traversability_analyzer_->analyze(*elevation_map_);

        // 使用 TraversabilityResult 中的统计字段
        size_t count_trav = trav_result.count_traversable;
        size_t count_non_trav = trav_result.rejected_by_slope + trav_result.rejected_by_roughness + trav_result.rejected_by_step_height;
        size_t count_cond = trav_result.count_conditional;
        size_t count_unknown = trav_result.count_unknown;

        LOG(INFO) << "[TerrainPlySaver] 可通行性分析完成:"
                  << "\n  TRAVERSABLE=" << count_trav
                  << " NON_TRAVERSABLE=" << count_non_trav
                  << " CONDITIONAL=" << count_cond
                  << " UNKNOWN=" << count_unknown
                  << "\n  拒绝明细: 坡度=" << trav_result.rejected_by_slope
                  << " 粗糙度=" << trav_result.rejected_by_roughness
                  << " 台阶高度=" << trav_result.rejected_by_step_height;

        // ===== 4. 构建可通行区域点云（从合并后的地面点中筛选）=====
        auto trav_cloud = std::make_shared<pcl::PointCloud<PointXYZITerrain>>();
        for (const auto& pt : merged_ground->points) {
            int gx, gy;
            if (!elevation_map_->worldToGrid(pt.x, pt.y, gx, gy)) continue;

            if (gx < 0 || gx >= trav_result.grid_size || gy < 0 || gy >= trav_result.grid_size) continue;
            const auto& tcell = trav_result.cells[gy * trav_result.grid_size + gx];

            PointXYZITerrain out_pt;
            out_pt.x = pt.x;
            out_pt.y = pt.y;
            out_pt.z = pt.z;
            out_pt.intensity = pt.intensity;
            out_pt.slope = tcell.slope;
            out_pt.roughness = tcell.roughness;
            out_pt.curvature = 0.0f;
            out_pt.height_variance = 0.0f;

            switch (tcell.label) {
                case TraversabilityLabel::TRAVERSABLE:
                    out_pt.terrain_class = static_cast<uint8_t>(TerrainClass::GROUND);
                    out_pt.traversable = 1;
                    break;
                case TraversabilityLabel::CONDITIONALLY_TRAVERSABLE:
                    out_pt.terrain_class = static_cast<uint8_t>(TerrainClass::STAIRS);
                    out_pt.traversable = 1;
                    break;
                case TraversabilityLabel::NON_TRAVERSABLE:
                    out_pt.terrain_class = static_cast<uint8_t>(TerrainClass::NON_TRAVERSABLE);
                    out_pt.traversable = 0;
                    break;
                default:
                    out_pt.terrain_class = static_cast<uint8_t>(TerrainClass::UNKNOWN);
                    out_pt.traversable = 0;
                    break;
            }

            trav_cloud->push_back(out_pt);
        }

        trav_cloud->width = trav_cloud->size();
        trav_cloud->height = 1;
        trav_cloud->is_dense = true;

        // ===== 5. 筛选并保存 PLY（单一高密度版本）=====
        pcl::PointCloud<PointXYZITerrain>::Ptr save_cloud;
        if (config_.save_traversable_only) {
            save_cloud = std::make_shared<pcl::PointCloud<PointXYZITerrain>>();
            for (const auto& pt : trav_cloud->points) {
                if (pt.traversable) save_cloud->push_back(pt);
            }
            save_cloud->width = save_cloud->size();
            save_cloud->height = 1;
            save_cloud->is_dense = true;
        } else {
            save_cloud = trav_cloud;
        }

        // 如果用户指定了 save_voxel_size > 0，则在保存前降采样
        if (!save_cloud->empty() && config_.save_voxel_size > 0.0) {
            size_t before_ds = save_cloud->size();
            pcl::PointCloud<PointXYZITerrain> cloud_ds;
            safeVoxelGridFilter<PointXYZITerrain>(
                save_cloud, cloud_ds,
                static_cast<float>(config_.save_voxel_size), "TerrainPlySaver-Save");
            save_cloud = std::make_shared<pcl::PointCloud<PointXYZITerrain>>(std::move(cloud_ds));
            LOG(INFO) << "[TerrainPlySaver] 保存前降采样: " << before_ds
                      << " → " << save_cloud->size() << " 点"
                      << " (voxel=" << config_.save_voxel_size << "m)";
        }

        // 保存唯一的地形 PLY 文件
        if (!save_cloud->empty()) {
            const std::string ply_filename = config_.save_traversable_only
                ? "terrain_traversable.ply" : "terrain_classified.ply";
            const std::string ply_path = (fs::path(output_dir_) / ply_filename).string();
            pcl::io::savePLYFileBinary(ply_path, *save_cloud);
            LOG(INFO) << "[TerrainPlySaver] 地形 PLY 已保存: " << ply_path
                      << " (" << save_cloud->size() << " 点)";
        }

        // ===== 6. 保存全局 OccupancyGrid（PGM + YAML，兼容 nav2 map_server）=====
        if (occupancy_projector_) {
            OccupancyGridProjectorParams ogp;
            ogp.resolution = static_cast<float>(config_.elevation_map_resolution);
            ogp.frame_id = "map";
            occupancy_projector_->setParams(ogp);

            auto occ_grid = occupancy_projector_->projectFromTraversability(trav_result);

            const std::string pgm_path = (fs::path(output_dir_) / "terrain_map.pgm").string();
            const std::string yaml_path = (fs::path(output_dir_) / "terrain_map.yaml").string();

            // 写入 PGM 文件
            {
                std::ofstream pgm_file(pgm_path, std::ios::binary);
                if (pgm_file.is_open()) {
                    int w = occ_grid.info.width;
                    int h = occ_grid.info.height;
                    pgm_file << "P5\n" << w << " " << h << "\n255\n";
                    for (int y = h - 1; y >= 0; --y) {
                        for (int x = 0; x < w; ++x) {
                            int8_t val = occ_grid.data[y * w + x];
                            uint8_t pixel;
                            if (val == -1) pixel = 205;
                            else if (val == 0) pixel = 254;
                            else if (val == 100) pixel = 0;
                            else pixel = static_cast<uint8_t>(255 - val * 255 / 100);
                            pgm_file.write(reinterpret_cast<char*>(&pixel), 1);
                        }
                    }
                    pgm_file.close();
                }
            }

            // 写入 YAML 文件
            {
                std::ofstream yaml_file(yaml_path);
                if (yaml_file.is_open()) {
                    yaml_file << "image: terrain_map.pgm\n"
                              << "resolution: " << occ_grid.info.resolution << "\n"
                              << "origin: [" << occ_grid.info.origin.position.x << ", "
                              << occ_grid.info.origin.position.y << ", 0.0]\n"
                              << "negate: 0\n"
                              << "occupied_thresh: 0.65\n"
                              << "free_thresh: 0.196\n";
                    yaml_file.close();
                }
            }

            LOG(INFO) << "[TerrainPlySaver] OccupancyGrid 已保存: " << pgm_path
                      << " (" << occ_grid.info.width << "x" << occ_grid.info.height << ")";

            // 地图覆盖范围和面积统计
            {
                float origin_x = occ_grid.info.origin.position.x;
                float origin_y = occ_grid.info.origin.position.y;
                float map_w = occ_grid.info.width * occ_grid.info.resolution;
                float map_h = occ_grid.info.height * occ_grid.info.resolution;
                size_t free_cells = 0, occupied_cells = 0, unknown_occ_cells = 0;
                for (const auto& val : occ_grid.data) {
                    if (val == 0) ++free_cells;
                    else if (val == 100) ++occupied_cells;
                    else ++unknown_occ_cells;
                }
                double free_area = free_cells * occ_grid.info.resolution * occ_grid.info.resolution;
                double total_area = map_w * map_h;
                double free_pct = total_area > 0 ? 100.0 * free_area / total_area : 0.0;

                LOG(INFO) << "[TerrainPlySaver] OccupancyGrid 统计:"
                          << "\n  覆盖范围: x=[" << std::fixed << std::setprecision(1)
                          << origin_x << ", " << (origin_x + map_w) << "]"
                          << " y=[" << origin_y << ", " << (origin_y + map_h) << "]"
                          << "\n  分辨率: " << occ_grid.info.resolution << "m"
                          << "\n  总面积: " << std::fixed << std::setprecision(1) << total_area << " m²"
                          << "\n  可通行面积: " << std::fixed << std::setprecision(1) << free_area << " m²"
                          << " (" << std::fixed << std::setprecision(1) << free_pct << "%)"
                          << "\n  单元格: free=" << free_cells
                          << " occupied=" << occupied_cells
                          << " unknown=" << unknown_occ_cells;
            }
        }

        auto t_end = std::chrono::steady_clock::now();
        double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();

        // ===== 详细 Pipeline 统计报告 =====
        size_t total_cells = static_cast<size_t>(trav_result.grid_size) * trav_result.grid_size;
        size_t valid_cells_final = elevation_map_->getValidCellCount();
        double coverage_pct = total_cells > 0 ? 100.0 * valid_cells_final / total_cells : 0.0;
        double trav_pct = (count_trav + count_non_trav + count_cond) > 0
            ? 100.0 * count_trav / (count_trav + count_non_trav + count_cond) : 0.0;
        double ground_recall = global_cloud->size() > 0
            ? 100.0 * total_frame_ground_pts / global_cloud->size() : 0.0;

        LOG(INFO) << "\033[32m[TerrainPlySaver] 新版 Pipeline 地形提取完成（逐帧分割模式）:\033[0m"
                  << "\n  ====== 基本信息 ======"
                  << "\n  关键帧数: " << used_kf_count << " (有效: " << valid_frames << ")"
                  << "\n  全局点云: " << global_cloud->size() << " 点"
                  << "\n  处理耗时: " << std::fixed << std::setprecision(2) << elapsed_sec << " s"
                  << "\n  保存路径: " << output_dir_
                  << (isGlobalExtrinsicIdentity() ? "" : "\n  已施加全局外参变换")
                  << "\n  ====== 地面分割 ======"
                  << "\n  每帧平均原始点数: " << std::fixed << std::setprecision(0)
                  << (valid_frames > 0 ? static_cast<double>(global_cloud->size()) / valid_frames : 0.0)
                  << "\n  每帧平均地面点: " << std::fixed << std::setprecision(1) << avg_ground_per_frame
                  << "\n  使用原始点云帧数: " << raw_used_count << "/" << valid_frames
                  << " (" << std::fixed << std::setprecision(1)
                  << (valid_frames > 0 ? 100.0 * raw_used_count / valid_frames : 0.0) << "%)"
                  << "\n  地面分割召回率: " << std::fixed << std::setprecision(1) << ground_recall << "%"
                  << "\n  地面点（合并后）: " << merged_ground->size()
                  << " (" << std::fixed << std::setprecision(1) << ground_ratio << "%)"
                  << "\n  ====== 高程图 ======"
                  << "\n  总单元格: " << total_cells
                  << "\n  有效单元格(填充前): " << valid_cells_before_fill
                  << "\n  有效单元格(填充后): " << valid_cells_final
                  << "\n  覆盖率: " << std::fixed << std::setprecision(1) << coverage_pct << "%"
                  << "\n  ====== 可通行性 ======"
                  << "\n  可通行: " << count_trav
                  << " 不可通行: " << count_non_trav
                  << " 有条件: " << count_cond
                  << " 未知: " << count_unknown
                  << "\n  可通行占比(有效单元): " << std::fixed << std::setprecision(1) << trav_pct << "%"
                  << "\n  拒绝明细: 坡度=" << trav_result.rejected_by_slope
                  << " 粗糙度=" << trav_result.rejected_by_roughness
                  << " 台阶高度=" << trav_result.rejected_by_step_height;

        // 警告逻辑
        if (trav_pct < 10.0 && count_trav + count_non_trav + count_cond > 0) {
            LOG(WARNING) << "[TerrainPlySaver] 可通行区域占比低于 10% ("
                         << std::fixed << std::setprecision(1) << trav_pct
                         << "%)\uff0c建议检查参数: "
                         << "\n  - 尝试增大 max_roughness (当前被拒绝: " << trav_result.rejected_by_roughness << ")"
                         << "\n  - 尝试增大 max_step_height (当前被拒绝: " << trav_result.rejected_by_step_height << ")"
                         << "\n  - 尝试增大 max_slope_deg (当前被拒绝: " << trav_result.rejected_by_slope << ")";
        }
        if (ground_recall < 5.0 && valid_frames > 0) {
            LOG(WARNING) << "[TerrainPlySaver] 地面分割召回率低于 5% ("
                         << std::fixed << std::setprecision(1) << ground_recall
                         << "%)\uff0cPatchwork++ 参数可能不适配当前场景"
                         << "\n  - 检查 pp_sensor_height (当前: " << config_.pp_sensor_height << "m)"
                         << "\n  - 检查 pp_max_range (当前: " << config_.pp_max_range << "m)";
        }
    }
};

}  // namespace legkilo

#endif  // LEG_KILO_TERRAIN_PLY_SAVER_HPP
