/**
 * @file test_boundary_frame_degradation.cc
 * @brief 回环边界帧优雅降级机制的单元测试
 *
 * 测试内容：
 * 1. Keyframe 结构体 is_invalid 字段默认值为 false
 * 2. KeyframeManager::markKeyframeInvalid() 正确标记无效帧
 * 3. is_invalid 标记的帧在保存时被跳过（与 outlier_filter 互补）
 * 4. LoopClosureConfig::boundary_fail_multiplier 默认值为 8.0
 * 5. boundary_fail_thresh 计算公式正确
 */

#include <gtest/gtest.h>
#include <glog/logging.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "common/keyframe_outlier_filter.hpp"
#include "core/loop_closure/keyframe_manager.h"
#include "core/loop_closure/loop_closure_handler.h"

namespace legkilo {
namespace test {

// ============================================================================
// 辅助函数
// ============================================================================

/// @brief 构造一个仅含平移的关键帧
static Keyframe makeKf(size_t id, double x, double y, double z, bool invalid = false) {
    Keyframe kf;
    kf.id = id;
    kf.timestamp = static_cast<double>(id) * 0.1;
    kf.pose = Eigen::Isometry3d::Identity();
    kf.pose.translation() = Eigen::Vector3d(x, y, z);
    kf.is_invalid = invalid;
    return kf;
}

/// @brief 创建一个简单的点云（用于 KeyframeManager::tryAddKeyframe）
static CloudPtr makeSimpleCloud(size_t n = 100) {
    auto cloud = std::make_shared<PointCloudType>();
    cloud->points.resize(n);
    for (size_t i = 0; i < n; ++i) {
        cloud->points[i].x = static_cast<float>(i) * 0.01f;
        cloud->points[i].y = 0.0f;
        cloud->points[i].z = 0.0f;
        cloud->points[i].intensity = 1.0f;
    }
    cloud->width = n;
    cloud->height = 1;
    cloud->is_dense = true;
    return cloud;
}

// ============================================================================
// 测试场景 1：Keyframe is_invalid 默认值
// ============================================================================
TEST(BoundaryFrameDegradation, KeyframeIsInvalidDefaultFalse) {
    Keyframe kf;
    EXPECT_FALSE(kf.is_invalid) << "Keyframe::is_invalid 默认值应为 false";
}

// ============================================================================
// 测试场景 2：KeyframeManager::markKeyframeInvalid() 正确标记
// ============================================================================
TEST(BoundaryFrameDegradation, MarkKeyframeInvalid) {
    KeyframeManagerConfig config;
    config.keyframe_dist_thresh = 0.5;
    config.keyframe_angle_thresh = 0.3;
    config.max_keyframes = 100;
    config.keyframe_cloud_voxel_size = 0.0;  // 不降采样

    KeyframeManager km(config);

    // 添加两个关键帧（间距足够大以通过准入）
    auto cloud = makeSimpleCloud();
    Eigen::Isometry3d pose1 = Eigen::Isometry3d::Identity();
    pose1.translation() = Eigen::Vector3d(0.0, 0.0, 0.0);
    auto id1 = km.tryAddKeyframe(0.0, pose1, cloud, cloud);
    ASSERT_TRUE(id1.has_value());

    Eigen::Isometry3d pose2 = Eigen::Isometry3d::Identity();
    pose2.translation() = Eigen::Vector3d(1.0, 0.0, 0.0);  // 距离 1.0m > 0.5m 阈值
    auto id2 = km.tryAddKeyframe(0.1, pose2, cloud, cloud);
    ASSERT_TRUE(id2.has_value());

    // 验证标记前 is_invalid 为 false
    auto kf_before = km.getKeyframe(id2.value());
    ASSERT_TRUE(kf_before.has_value());
    EXPECT_FALSE(kf_before->is_invalid);

    // 标记为无效
    bool result = km.markKeyframeInvalid(id2.value());
    EXPECT_TRUE(result) << "markKeyframeInvalid 应返回 true";

    // 验证标记后 is_invalid 为 true
    auto kf_after = km.getKeyframe(id2.value());
    ASSERT_TRUE(kf_after.has_value());
    EXPECT_TRUE(kf_after->is_invalid) << "标记后 is_invalid 应为 true";

    // 验证不存在的帧返回 false
    bool result_invalid = km.markKeyframeInvalid(9999);
    EXPECT_FALSE(result_invalid) << "不存在的帧应返回 false";
}

// ============================================================================
// 测试场景 3：is_invalid 帧与 outlier_filter 的互补关系
// ============================================================================
TEST(BoundaryFrameDegradation, InvalidAndOutlierFilterComplement) {
    // 构造一条直线轨迹，帧 5 是 outlier（位姿偏移），帧 3 是 is_invalid
    std::vector<Keyframe> keyframes;
    for (size_t i = 0; i < 10; ++i) {
        double x = i * 0.5;
        if (i == 5) x = 100.0;  // 帧 5 是 outlier
        keyframes.push_back(makeKf(i, x, 0.0, 0.0, /*invalid=*/(i == 3)));
    }

    // outlier_filter 应检测到帧 5
    const double thresh = 2.5;  // keyframe_dist_thresh(0.5) * 5.0
    auto outlier_ids = detectOutlierKeyframes(keyframes, thresh);
    EXPECT_TRUE(outlier_ids.count(5) > 0) << "帧 5 应被 outlier_filter 检测到";
    EXPECT_TRUE(outlier_ids.count(3) == 0) << "帧 3 不应被 outlier_filter 检测到（位姿正常）";

    // 模拟保存逻辑：is_invalid 和 outlier_filter 取并集
    size_t invalid_count = 0;
    size_t outlier_count = 0;
    size_t written_count = 0;
    for (const auto& kf : keyframes) {
        if (kf.is_invalid) {
            ++invalid_count;
            continue;
        }
        if (outlier_ids.count(kf.id)) {
            ++outlier_count;
            continue;
        }
        ++written_count;
    }

    EXPECT_EQ(invalid_count, 1u) << "应有 1 个 is_invalid 帧";
    EXPECT_EQ(outlier_count, 1u) << "应有 1 个 outlier 帧";
    EXPECT_EQ(written_count, 8u) << "应写入 8 帧";
}

// ============================================================================
// 测试场景 4：LoopClosureConfig boundary_fail_multiplier 默认值
// ============================================================================
TEST(BoundaryFrameDegradation, ConfigDefaultBoundaryFailMultiplier) {
    LoopClosureConfig config;
    EXPECT_DOUBLE_EQ(config.boundary_fail_multiplier, 8.0)
        << "boundary_fail_multiplier 默认值应为 8.0";
}

// ============================================================================
// 测试场景 5：boundary_fail_thresh 计算公式
// ============================================================================
TEST(BoundaryFrameDegradation, BoundaryFailThreshCalculation) {
    LoopClosureConfig config;
    config.keyframe_config.keyframe_dist_thresh = 0.5;
    config.boundary_fail_multiplier = 8.0;

    double boundary_fail_thresh = config.keyframe_config.keyframe_dist_thresh
                                * config.boundary_fail_multiplier;
    EXPECT_DOUBLE_EQ(boundary_fail_thresh, 4.0)
        << "boundary_fail_thresh 应为 keyframe_dist_thresh * boundary_fail_multiplier = 4.0";

    // 测试自定义倍数
    config.boundary_fail_multiplier = 10.0;
    boundary_fail_thresh = config.keyframe_config.keyframe_dist_thresh
                         * config.boundary_fail_multiplier;
    EXPECT_DOUBLE_EQ(boundary_fail_thresh, 5.0)
        << "自定义倍数 10.0 时 boundary_fail_thresh 应为 5.0";
}

// ============================================================================
// 测试场景 6：getAllKeyframes 保留 is_invalid 标记
// ============================================================================
TEST(BoundaryFrameDegradation, GetAllKeyframesPreservesInvalidFlag) {
    KeyframeManagerConfig config;
    config.keyframe_dist_thresh = 0.5;
    config.keyframe_angle_thresh = 0.3;
    config.max_keyframes = 100;
    config.keyframe_cloud_voxel_size = 0.0;

    KeyframeManager km(config);

    auto cloud = makeSimpleCloud();

    // 添加 3 个关键帧
    Eigen::Isometry3d pose1 = Eigen::Isometry3d::Identity();
    pose1.translation() = Eigen::Vector3d(0.0, 0.0, 0.0);
    auto id1 = km.tryAddKeyframe(0.0, pose1, cloud, cloud);
    ASSERT_TRUE(id1.has_value());

    Eigen::Isometry3d pose2 = Eigen::Isometry3d::Identity();
    pose2.translation() = Eigen::Vector3d(1.0, 0.0, 0.0);
    auto id2 = km.tryAddKeyframe(0.1, pose2, cloud, cloud);
    ASSERT_TRUE(id2.has_value());

    Eigen::Isometry3d pose3 = Eigen::Isometry3d::Identity();
    pose3.translation() = Eigen::Vector3d(2.0, 0.0, 0.0);
    auto id3 = km.tryAddKeyframe(0.2, pose3, cloud, cloud);
    ASSERT_TRUE(id3.has_value());

    // 标记帧 2 为无效
    km.markKeyframeInvalid(id2.value());

    // 获取所有关键帧，验证 is_invalid 标记被保留
    auto all_kfs = km.getAllKeyframes();
    ASSERT_EQ(all_kfs.size(), 3u);

    bool found_invalid = false;
    for (const auto& kf : all_kfs) {
        if (kf.id == id2.value()) {
            EXPECT_TRUE(kf.is_invalid) << "帧 " << id2.value() << " 的 is_invalid 应为 true";
            found_invalid = true;
        } else {
            EXPECT_FALSE(kf.is_invalid) << "帧 " << kf.id << " 的 is_invalid 应为 false";
        }
    }
    EXPECT_TRUE(found_invalid) << "应找到被标记为无效的帧";
}

}  // namespace test
}  // namespace legkilo

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
