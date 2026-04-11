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
#include <vector>

#include <glog/logging.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/impl/pcl_base.hpp>            // PCL_NO_PRECOMPILE: PCLBase 模板实现
#include <pcl/filters/impl/filter.hpp>      // PCL_NO_PRECOMPILE: Filter 模板实现
#include <pcl/filters/impl/voxel_grid.hpp>  // PCL_NO_PRECOMPILE: VoxelGrid 模板实现
#include <pcl/io/ply_io.h>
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
    double save_voxel_size = 0.1;       ///< 保存前的体素降采样分辨率 (m)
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
        if (get_all_keyframes_cb_) {
            extractAndSave();
        } else {
            LOG(WARNING) << "[TerrainPlySaver] 未设置关键帧回调，跳过地形提取";
        }
    }

    /**
     * @brief 设置关键帧回调函数，用于析构时获取全量关键帧数据
     */
    void setKeyframeCallback(std::function<std::vector<Keyframe>()> cb) {
        get_all_keyframes_cb_ = std::move(cb);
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
        gsp.method = (config_.ground_seg_method == "ransac")
            ? GroundSegMethod::RANSAC : GroundSegMethod::PATCHWORK;
        gsp.pw_num_rings = config_.pw_num_rings;
        gsp.pw_num_sectors = config_.pw_num_sectors;
        gsp.pw_max_range = static_cast<float>(config_.pw_max_range);
        gsp.pw_min_range = static_cast<float>(config_.pw_min_range);
        gsp.pw_uprightness_thresh = static_cast<float>(config_.pw_uprightness_thresh);
        gsp.pw_elevation_thresh = static_cast<float>(config_.pw_elevation_thresh);
        gsp.pw_flatness_thresh = static_cast<float>(config_.pw_flatness_thresh);
        gsp.pw_min_points_per_patch = config_.pw_min_points_per_patch;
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
    }

    /**
     * @brief 核心处理流程：重建全局点云 → 地形提取 → 保存 PLY
     */
    void extractAndSave() {
        using namespace traversable_terrain;

        auto t_start = std::chrono::steady_clock::now();

        // 1. 获取关键帧并重建全局点云
        auto keyframes = get_all_keyframes_cb_();
        if (keyframes.empty()) {
            LOG(WARNING) << "[TerrainPlySaver] 关键帧回调返回空列表，跳过地形提取";
            return;
        }

        // 异常帧过滤
        std::unordered_set<size_t> outlier_ids;
        if (outlier_filter_enable_) {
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

            const Eigen::Matrix3d rot = kf.pose.rotation();
            const Eigen::Vector3d trans = kf.pose.translation();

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

        // 2. 预处理（体素降采样 + SOR）
        auto filtered = preprocessing_->process(global_cloud, 0.0f);
        if (filtered->empty()) {
            LOG(WARNING) << "[TerrainPlySaver] 预处理后点云为空，跳过地形提取";
            return;
        }
        LOG(INFO) << "[TerrainPlySaver] 预处理完成: " << filtered->size() << " 点";

        // 3. 地面分割
        auto seg_result = ground_segmentation_->segment(filtered);
        LOG(INFO) << "[TerrainPlySaver] 地面分割完成: ground="
                  << (seg_result.ground ? seg_result.ground->size() : 0)
                  << " non_ground="
                  << (seg_result.non_ground ? seg_result.non_ground->size() : 0);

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

        // 体素降采样
        if (config_.save_voxel_size > 0.0) {
            pcl::PointCloud<PointXYZITerrain> cloud_ds;
            pcl::VoxelGrid<PointXYZITerrain> vg;
            vg.setLeafSize(static_cast<float>(config_.save_voxel_size),
                           static_cast<float>(config_.save_voxel_size),
                           static_cast<float>(config_.save_voxel_size));
            vg.setInputCloud(save_cloud);
            vg.filter(cloud_ds);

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
                      << "\n  保存路径: " << filepath;
        }
    }

private:
    TerrainExtractConfig config_;
    std::string output_dir_;

    // 关键帧回调
    std::function<std::vector<Keyframe>()> get_all_keyframes_cb_;

    // 异常帧过滤参数
    bool outlier_filter_enable_ = false;
    double outlier_dist_thresh_ = 2.5;

    // terrain_extractor pipeline 组件
    std::unique_ptr<traversable_terrain::Preprocessing> preprocessing_;
    std::unique_ptr<traversable_terrain::GroundSegmentation> ground_segmentation_;
    std::unique_ptr<traversable_terrain::NormalEstimator> normal_estimator_;
    std::unique_ptr<traversable_terrain::FeatureComputer> feature_computer_;
    std::unique_ptr<traversable_terrain::TerrainClassifier> terrain_classifier_;
};

}  // namespace legkilo

#endif  // LEG_KILO_TERRAIN_PLY_SAVER_HPP
