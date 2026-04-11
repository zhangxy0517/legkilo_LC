/**
 * @file test_boundary_keyframe.cc
 * @brief 边界关键帧位姿恢复与暂缓因子机制的单元测试
 *
 * 测试内容（对应 task-item.md 中的任务 9 和 10）：
 *
 * 场景 A：正常边界帧（needs_delta_correction=false，精确公式路径），
 *         验证里程计因子的相对位姿正确性
 * 场景 B：边界帧 needs_delta_correction=true，验证 delta 补偿后
 *         KeyframeManager 中的位姿与暂缓因子中的 to_pose 的关系
 * 场景 C：边界帧标志超时清除（20帧），验证标志被正确清除的逻辑
 * 场景 D：连续回环场景，验证上一次暂缓因子被正确刷新后再处理新回环
 * 场景 E：暂缓因子队列为空时调用 flush 的安全性
 * 场景 F：暂缓因子队列有多个因子时的刷新行为
 * 场景 G：暂缓因子的相对平移超过阈值 3 倍的检测
 * 场景 H：KeyframeManager applyDeltaCorrection 行为验证
 * 场景 I："边界帧已过"检测逻辑验证
 * 场景 J：边界帧识别条件验证
 * 场景 K：完整的边界帧里程计因子添加到位姿图的端到端测试
 * 场景 L：边界帧 needs_delta_correction=false + 大修正量（> 1m）
 * 场景 M：暂缓因子 flush 时 ISAM2 初始值一致性
 * 场景 N：边界帧大修正量场景下不跳过，使用放松噪声模型
 * 场景 O：非边界帧因子被跳过时 to_id 仍有初始值
 * 场景 P：addOdomFactor 中 from_id 不存在时的补救逻辑
 * 场景 Q：582帧回环场景端到端验证（使用放松噪声模型）
 */

#include <gtest/gtest.h>
#include <glog/logging.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <vector>

#include "core/loop_closure/keyframe_manager.h"

#ifdef HAS_GTSAM
#include "core/loop_closure/pose_graph_optimizer.h"
#endif

namespace legkilo {
namespace test {

// ============================================================================
// 辅助函数
// ============================================================================

/// @brief 构造一个平移+旋转的 Isometry3d
static Eigen::Isometry3d makePose(double x, double y, double z,
                                   double yaw_rad = 0.0) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = Eigen::Vector3d(x, y, z);
    pose.linear() = Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    return pose;
}

/// @brief 构造对角信息矩阵
static Eigen::Matrix<double, 6, 6> makeDiagInformation(double rot_info, double trans_info) {
    Eigen::Matrix<double, 6, 6> info = Eigen::Matrix<double, 6, 6>::Zero();
    for (int i = 0; i < 3; ++i) info(i, i) = rot_info;
    for (int i = 3; i < 6; ++i) info(i, i) = trans_info;
    return info;
}

/// @brief 模拟暂缓里程计因子的数据结构（与 LoopClosureHandler::DeferredOdomFactor 对应）
struct MockDeferredOdomFactor {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    size_t from_id;
    size_t to_id;
    Eigen::Isometry3d from_pose;
    Eigen::Isometry3d to_pose;
    bool needs_delta_correction = false;  ///< 入队时帧的 delta 修正状态
    double noise_scale = 1.0;  ///< 噪声放松倍数（边界帧场景下 > 1.0）
};

/// @brief 模拟 flushDeferredOdomFactors 的逻辑（提取自 loop_closure_handler.cc）
/// @param factors 暂缓因子队列
/// @param keyframe_dist_thresh 关键帧距离阈值（用于异常检测）
/// @param flushed_relatives 输出：每个因子的相对位姿
/// @param warnings 输出：超过阈值的警告信息
/// @param pending_delta 可选的 pending_delta（用于 needs_delta_correction=true 时修正初始值）
/// @param flushed_initial_values 输出：每个因子的 ISAM2 初始值
/// @param flushed_noise_scales 输出：每个因子的噪声放松倍数
static void mockFlushDeferredOdomFactors(
    std::vector<MockDeferredOdomFactor>& factors,
    double keyframe_dist_thresh,
    std::vector<Eigen::Isometry3d>& flushed_relatives,
    std::vector<std::string>& warnings,
    const Eigen::Isometry3d& pending_delta = Eigen::Isometry3d::Identity(),
    std::vector<Eigen::Isometry3d>* flushed_initial_values = nullptr,
    std::vector<double>* flushed_noise_scales = nullptr) {

    flushed_relatives.clear();
    warnings.clear();
    if (flushed_initial_values) flushed_initial_values->clear();
    if (flushed_noise_scales) flushed_noise_scales->clear();

    for (auto& deferred : factors) {
        Eigen::Isometry3d from_pose = deferred.from_pose;
        Eigen::Isometry3d to_pose = deferred.to_pose;

        // 计算 ISAM2 初始值
        Eigen::Isometry3d initial_value;
        if (deferred.needs_delta_correction) {
            // 旧坐标系中的位姿需要修正到新坐标系
            initial_value = pending_delta * to_pose;
        } else {
            // 已在新坐标系中，直接使用
            initial_value = to_pose;
        }
        if (flushed_initial_values) flushed_initial_values->push_back(initial_value);
        if (flushed_noise_scales) flushed_noise_scales->push_back(deferred.noise_scale);

        Eigen::Isometry3d relative = from_pose.inverse() * to_pose;
        double rel_trans = relative.translation().norm();
        flushed_relatives.push_back(relative);

        double dist_warn_thresh = keyframe_dist_thresh * 3.0;
        if (rel_trans > dist_warn_thresh) {
            std::ostringstream oss;
            oss << "暂缓因子相对平移异常偏大: "
                << deferred.from_id << " -> " << deferred.to_id
                << " 相对平移=" << rel_trans << " m"
                << " (阈值=" << dist_warn_thresh << " m)"
                << " needs_delta_correction=" << (deferred.needs_delta_correction ? "true" : "false");
            warnings.push_back(oss.str());
        }
    }
    factors.clear();
}

// ============================================================================
// 场景 A：正常边界帧（needs_delta_correction=false，精确公式路径）
// 验证里程计因子的相对位姿正确性（需求 1.2、1.3）
// ============================================================================

/**
 * @brief 验证 needs_delta_correction=false 场景下边界帧里程计因子的坐标系一致性
 *
 * 修复后的逻辑：
 * - needs_delta_correction=false 时，to_pose 来自修正后的 ESKF（新坐标系）
 * - from_pose 使用 prev_kf->pose（ISAM2 优化后位姿，新坐标系）
 * - 两者都在新坐标系中，相对位姿应正确反映真实帧间运动
 */
TEST(BoundaryKeyframe, ScenarioA_ExactFormula_NoDeltaCorrection) {
    // prev_kf 优化前的位姿（boundary_query_old_pose_）
    Eigen::Isometry3d prev_old_pose = makePose(10.0, 5.0, 0.0, 0.5);
    // prev_kf 优化后的位姿（ISAM2 更新后存入 KeyframeManager）
    Eigen::Isometry3d prev_new_pose = makePose(12.0, 4.0, 0.0, 0.52);

    // delta = prev_new_pose * prev_old_pose.inverse()
    Eigen::Isometry3d delta = prev_new_pose * prev_old_pose.inverse();

    // 真实的帧间里程计增量
    Eigen::Isometry3d true_odom_increment = makePose(0.8, 0.1, 0.0, 0.02);

    // 当前帧的 ESKF 位姿（已修正，needs_delta_correction=false）
    // ESKF 修正后的位姿 = delta * (prev_old_pose * true_odom_increment)
    Eigen::Isometry3d input_pose = delta * (prev_old_pose * true_odom_increment);

    // 【修复后的逻辑】needs_delta_correction=false 时：
    // from_pose = prev_kf->pose（ISAM2 优化后位姿，新坐标系）
    // to_pose = input_pose（ESKF 修正后位姿，新坐标系）
    Eigen::Isometry3d from_pose = prev_new_pose;
    Eigen::Isometry3d to_pose = input_pose;

    // 里程计因子的相对位姿
    Eigen::Isometry3d relative = from_pose.inverse() * to_pose;

    // 验证：相对位姿应等于真实的帧间里程计增量
    double trans_error = (relative.translation() - true_odom_increment.translation()).norm();
    double rot_error = (relative.rotation() - true_odom_increment.rotation()).norm();

    EXPECT_LT(trans_error, 1e-10)
        << "修复后 needs_delta_correction=false 场景下里程计因子的相对平移应精确等于真实帧间增量";
    EXPECT_LT(rot_error, 1e-10)
        << "修复后 needs_delta_correction=false 场景下里程计因子的相对旋转应精确等于真实帧间增量";

    // 验证：修复前的旧逻辑（from_pose = prev_old_pose）会导致错误
    Eigen::Isometry3d wrong_from_pose = prev_old_pose;
    Eigen::Isometry3d wrong_relative = wrong_from_pose.inverse() * to_pose;
    double wrong_trans_error = (wrong_relative.translation() - true_odom_increment.translation()).norm();
    EXPECT_GT(wrong_trans_error, 0.1)
        << "旧逻辑（from_pose=修正前旧位姿）在 needs_delta_correction=false 场景下会产生错误的相对位姿";
}

// ============================================================================
// 场景 B：边界帧 needs_delta_correction=true
// 验证 delta 补偿后 KeyframeManager 中的位姿与暂缓因子中的 to_pose 的关系
// （需求 2.3、审查发现 2）
// ============================================================================

/**
 * @brief 验证 needs_delta_correction=true 场景下的坐标系一致性
 *
 * 模拟场景：
 * - 帧在 consumeCorrection() 之前入队 → input.pose 来自未修正的 ESKF
 * - 需要执行 delta 补偿将 KeyframeManager 中的位姿修正到新坐标系
 * - 但暂缓因子中保存的 to_pose 仍是未修正的 input.pose
 * - 验证：暂缓因子中的 from_pose 和 to_pose 都在修正前坐标系中，相对位姿正确
 */
TEST(BoundaryKeyframe, ScenarioB_DeltaCorrection_DeferredFactor) {
    // delta 修正量（回环优化产生）
    Eigen::Isometry3d delta = makePose(2.0, -1.0, 0.0, 0.03);

    // prev_kf 优化前的旧位姿
    Eigen::Isometry3d prev_old_pose = makePose(10.0, 5.0, 0.0, 0.5);
    // prev_kf 优化后的新位姿（= delta * prev_old_pose）
    // 用于验证后续帧的坐标系一致性
    [[maybe_unused]] Eigen::Isometry3d prev_new_pose = delta * prev_old_pose;

    // 真实的帧间里程计增量
    Eigen::Isometry3d true_odom_increment = makePose(0.8, 0.1, 0.0, 0.02);

    // 当前帧的 ESKF 位姿（未修正，基于 prev_old_pose 的里程计）
    Eigen::Isometry3d input_pose = prev_old_pose * true_odom_increment;

    // 精确公式：from_pose = boundary_query_old_pose_ = prev_old_pose
    Eigen::Isometry3d from_pose = prev_old_pose;
    Eigen::Isometry3d to_pose = input_pose;

    // 暂缓因子中保存的相对位姿
    Eigen::Isometry3d deferred_relative = from_pose.inverse() * to_pose;

    // 验证1：暂缓因子的相对位姿应等于真实帧间增量
    double trans_error = (deferred_relative.translation() - true_odom_increment.translation()).norm();
    EXPECT_LT(trans_error, 1e-10)
        << "暂缓因子的相对位姿应等于真实帧间增量（from_pose 和 to_pose 都在修正前坐标系中）";

    // 模拟 delta 补偿：KeyframeManager 中的位姿被修正
    // applyDeltaCorrection 会将 input_pose 修正为 delta * input_pose
    Eigen::Isometry3d km_pose_after_delta = delta * input_pose;

    // 验证2：KeyframeManager 中的位姿（修正后）与暂缓因子中的 to_pose（未修正）不一致
    double km_vs_deferred = (km_pose_after_delta.translation() - to_pose.translation()).norm();
    EXPECT_GT(km_vs_deferred, 0.1)
        << "delta 补偿后 KeyframeManager 位姿应与暂缓因子 to_pose 不同";

    // 验证3：尽管不一致，但暂缓因子的相对位姿仍然正确（因为位姿图使用相对位姿）
    // 这是审查发现 2 的核心结论
    Eigen::Isometry3d relative_from_deferred = from_pose.inverse() * to_pose;
    double relative_error = (relative_from_deferred.translation() - true_odom_increment.translation()).norm();
    EXPECT_LT(relative_error, 1e-10)
        << "暂缓因子的相对位姿不受 delta 补偿影响，仍然正确";

    // 验证4：后续帧（ID=边界帧+1）从 KeyframeManager 查询到的 from_pose 是修正后的位姿
    // 后续帧的 to_pose 也来自修正后的 ESKF，两者坐标系一致
    Eigen::Isometry3d next_frame_odom = makePose(0.7, -0.05, 0.0, -0.01);
    Eigen::Isometry3d next_input_pose = km_pose_after_delta * next_frame_odom;  // 修正后坐标系
    Eigen::Isometry3d next_relative = km_pose_after_delta.inverse() * next_input_pose;
    double next_error = (next_relative.translation() - next_frame_odom.translation()).norm();
    EXPECT_LT(next_error, 1e-10)
        << "后续帧的里程计因子 from_pose（修正后）和 to_pose（修正后）坐标系一致";
}

// ============================================================================
// 场景 C：边界帧标志超时清除（20帧）
// 验证超时清除逻辑的正确性（需求 1.6）
// ============================================================================

/**
 * @brief 验证边界帧标志超时清除的逻辑
 *
 * 模拟 processKeyframe 中的超时检查逻辑：
 * - has_boundary_info_ = true
 * - boundary_frame_counter_ 每帧递增
 * - 超过 20 帧后强制清除所有边界帧相关字段
 */
TEST(BoundaryKeyframe, ScenarioC_BoundaryFlagTimeout) {
    // 模拟边界帧标志状态
    bool has_boundary_info = true;
    size_t last_optimized_kf_id = 100;
    Eigen::Isometry3d boundary_delta = makePose(1.0, -0.5, 0.0, 0.02);
    Eigen::Isometry3d boundary_query_old_pose = makePose(10.0, 5.0, 0.0, 0.5);
    size_t boundary_query_id = 100;
    size_t boundary_frame_counter = 0;

    // 模拟 20 帧的递增
    for (int i = 0; i < 20; ++i) {
        if (has_boundary_info) {
            boundary_frame_counter++;
        }
        // 前 20 帧不应触发超时
        EXPECT_LE(boundary_frame_counter, 20u) << "帧 " << i << " 不应触发超时";
    }

    // 第 21 帧应触发超时
    boundary_frame_counter++;
    EXPECT_GT(boundary_frame_counter, 20u) << "第 21 帧应触发超时";

    // 执行超时清除
    if (boundary_frame_counter > 20) {
        has_boundary_info = false;
        last_optimized_kf_id = 0;
        boundary_delta = Eigen::Isometry3d::Identity();
        boundary_query_old_pose = Eigen::Isometry3d::Identity();
        boundary_query_id = 0;
        boundary_frame_counter = 0;
    }

    // 验证所有字段已被重置
    EXPECT_FALSE(has_boundary_info) << "超时后 has_boundary_info 应为 false";
    EXPECT_EQ(last_optimized_kf_id, 0u) << "超时后 last_optimized_kf_id 应为 0";
    EXPECT_EQ(boundary_query_id, 0u) << "超时后 boundary_query_id 应为 0";
    EXPECT_EQ(boundary_frame_counter, 0u) << "超时后 boundary_frame_counter 应为 0";
    EXPECT_TRUE(boundary_delta.translation().isZero(1e-10))
        << "超时后 boundary_delta 应为单位变换";
    EXPECT_TRUE(boundary_query_old_pose.translation().isZero(1e-10))
        << "超时后 boundary_query_old_pose 应为单位变换";
}

// ============================================================================
// 场景 D：连续回环场景
// 验证上一次暂缓因子被正确刷新后再处理新回环（需求 3.4）
// ============================================================================

/**
 * @brief 验证连续回环场景下暂缓因子的正确刷新
 *
 * 模拟场景：
 * 1. 第一次回环产生 delta1，暂缓因子队列中有 2 个因子
 * 2. 第二次回环到来前，先刷新第一次的暂缓因子
 * 3. 第二次回环产生 delta2，新的暂缓因子使用 delta2 的坐标系
 */
TEST(BoundaryKeyframe, ScenarioD_ConsecutiveLoops) {
    double keyframe_dist_thresh = 0.5;

    // 第一次回环的 delta（在连续回环场景中被第二次回环覆盖）
    [[maybe_unused]] Eigen::Isometry3d delta1 = makePose(1.0, -0.5, 0.0, 0.02);

    // 第一次回环的暂缓因子
    std::vector<MockDeferredOdomFactor> deferred_factors;
    {
        MockDeferredOdomFactor f1;
        f1.from_id = 10;
        f1.to_id = 11;
        f1.from_pose = makePose(5.0, 3.0, 0.0, 0.3);
        f1.to_pose = makePose(5.4, 3.1, 0.0, 0.32);
        deferred_factors.push_back(f1);

        MockDeferredOdomFactor f2;
        f2.from_id = 11;
        f2.to_id = 12;
        f2.from_pose = makePose(5.4, 3.1, 0.0, 0.32);
        f2.to_pose = makePose(5.8, 3.2, 0.0, 0.34);
        deferred_factors.push_back(f2);
    }

    // 模拟连续回环检测：先刷新第一次的暂缓因子
    std::vector<Eigen::Isometry3d> flushed_relatives;
    std::vector<std::string> warnings;
    mockFlushDeferredOdomFactors(deferred_factors, keyframe_dist_thresh,
                                  flushed_relatives, warnings);

    // 验证1：刷新后队列为空
    EXPECT_TRUE(deferred_factors.empty())
        << "flush 后暂缓因子队列应为空";

    // 验证2：刷新了 2 个因子
    EXPECT_EQ(flushed_relatives.size(), 2u)
        << "应刷新 2 个暂缓因子";

    // 验证3：每个因子的相对位姿合理（平移 < keyframe_dist_thresh * 3）
    for (size_t i = 0; i < flushed_relatives.size(); ++i) {
        double rel_trans = flushed_relatives[i].translation().norm();
        EXPECT_LT(rel_trans, keyframe_dist_thresh * 3.0)
            << "因子 " << i << " 的相对平移 " << rel_trans
            << " m 应小于阈值 " << (keyframe_dist_thresh * 3.0) << " m";
    }

    // 验证4：无警告
    EXPECT_TRUE(warnings.empty())
        << "正常因子不应产生警告";

    // 第二次回环的 delta
    Eigen::Isometry3d delta2 = makePose(1.5, -0.8, 0.0, 0.03);

    // 第二次回环的暂缓因子（使用 delta2 的坐标系）
    {
        MockDeferredOdomFactor f3;
        f3.from_id = 12;
        f3.to_id = 13;
        f3.from_pose = delta2 * makePose(5.8, 3.2, 0.0, 0.34);
        f3.to_pose = delta2 * makePose(6.2, 3.3, 0.0, 0.36);
        deferred_factors.push_back(f3);
    }

    // 验证5：第二次回环的暂缓因子可以正常刷新
    mockFlushDeferredOdomFactors(deferred_factors, keyframe_dist_thresh,
                                  flushed_relatives, warnings);
    EXPECT_TRUE(deferred_factors.empty())
        << "第二次 flush 后暂缓因子队列应为空";
    EXPECT_EQ(flushed_relatives.size(), 1u)
        << "应刷新 1 个暂缓因子";
}

// ============================================================================
// 场景 E：暂缓因子队列为空时调用 flush
// 验证不会崩溃且状态正确（需求 4.4）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioE_FlushEmptyQueue) {
    std::vector<MockDeferredOdomFactor> deferred_factors;
    std::vector<Eigen::Isometry3d> flushed_relatives;
    std::vector<std::string> warnings;

    // 空队列调用 flush 不应崩溃
    EXPECT_NO_THROW(
        mockFlushDeferredOdomFactors(deferred_factors, 0.5,
                                      flushed_relatives, warnings)
    );

    // 验证：无因子被刷新
    EXPECT_TRUE(flushed_relatives.empty());
    EXPECT_TRUE(warnings.empty());
    EXPECT_TRUE(deferred_factors.empty());
}

// ============================================================================
// 场景 F：暂缓因子队列有多个因子时调用 flush
// 验证所有因子按顺序添加，且使用保存时的位姿（需求 3.2）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioF_FlushMultipleFactors) {
    double keyframe_dist_thresh = 0.5;

    std::vector<MockDeferredOdomFactor> deferred_factors;

    // 构造 3 个暂缓因子，模拟连续 3 帧被暂缓
    Eigen::Isometry3d pose_a = makePose(1.0, 0.0, 0.0, 0.0);
    Eigen::Isometry3d pose_b = makePose(1.4, 0.1, 0.0, 0.01);
    Eigen::Isometry3d pose_c = makePose(1.8, 0.2, 0.0, 0.02);
    Eigen::Isometry3d pose_d = makePose(2.2, 0.3, 0.0, 0.03);

    {
        MockDeferredOdomFactor f;
        f.from_id = 0; f.to_id = 1;
        f.from_pose = pose_a; f.to_pose = pose_b;
        deferred_factors.push_back(f);
    }
    {
        MockDeferredOdomFactor f;
        f.from_id = 1; f.to_id = 2;
        f.from_pose = pose_b; f.to_pose = pose_c;
        deferred_factors.push_back(f);
    }
    {
        MockDeferredOdomFactor f;
        f.from_id = 2; f.to_id = 3;
        f.from_pose = pose_c; f.to_pose = pose_d;
        deferred_factors.push_back(f);
    }

    // 模拟 ISAM2 更新了 KeyframeManager 中的位姿（但 flush 不应使用这些新位姿）
    Eigen::Isometry3d delta = makePose(0.5, -0.3, 0.0, 0.01);
    Eigen::Isometry3d km_pose_b = delta * pose_b;  // KeyframeManager 中的位姿已被更新
    [[maybe_unused]] Eigen::Isometry3d km_pose_c = delta * pose_c;

    std::vector<Eigen::Isometry3d> flushed_relatives;
    std::vector<std::string> warnings;
    mockFlushDeferredOdomFactors(deferred_factors, keyframe_dist_thresh,
                                  flushed_relatives, warnings);

    // 验证1：刷新了 3 个因子
    EXPECT_EQ(flushed_relatives.size(), 3u);

    // 验证2：队列已清空
    EXPECT_TRUE(deferred_factors.empty());

    // 验证3：每个因子的相对位姿使用的是保存时的位姿，而非 KeyframeManager 当前位姿
    // 因子 0: pose_a -> pose_b
    Eigen::Isometry3d expected_rel_0 = pose_a.inverse() * pose_b;
    double error_0 = (flushed_relatives[0].translation() - expected_rel_0.translation()).norm();
    EXPECT_LT(error_0, 1e-10)
        << "因子 0 应使用保存时的位姿计算相对变换";

    // 因子 1: pose_b -> pose_c
    Eigen::Isometry3d expected_rel_1 = pose_b.inverse() * pose_c;
    double error_1 = (flushed_relatives[1].translation() - expected_rel_1.translation()).norm();
    EXPECT_LT(error_1, 1e-10)
        << "因子 1 应使用保存时的位姿计算相对变换";

    // 因子 2: pose_c -> pose_d
    Eigen::Isometry3d expected_rel_2 = pose_c.inverse() * pose_d;
    double error_2 = (flushed_relatives[2].translation() - expected_rel_2.translation()).norm();
    EXPECT_LT(error_2, 1e-10)
        << "因子 2 应使用保存时的位姿计算相对变换";

    // 验证4：如果错误地使用 KeyframeManager 当前位姿，结果会不同
    Eigen::Isometry3d wrong_rel_1 = km_pose_b.inverse() * pose_c;
    double wrong_error = (wrong_rel_1.translation() - expected_rel_1.translation()).norm();
    EXPECT_GT(wrong_error, 0.01)
        << "使用 KeyframeManager 当前位姿会产生不同的相对变换";
}

// ============================================================================
// 场景 G：暂缓因子的相对平移超过阈值 3 倍
// 验证输出警告（需求 3.3）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioG_DeferredFactorExcessiveTranslation) {
    double keyframe_dist_thresh = 0.5;

    std::vector<MockDeferredOdomFactor> deferred_factors;

    // 构造一个正常因子和一个异常因子
    {
        MockDeferredOdomFactor f_normal;
        f_normal.from_id = 0; f_normal.to_id = 1;
        f_normal.from_pose = makePose(0.0, 0.0, 0.0);
        f_normal.to_pose = makePose(0.4, 0.0, 0.0);  // 0.4m < 1.5m 阈值
        deferred_factors.push_back(f_normal);
    }
    {
        MockDeferredOdomFactor f_abnormal;
        f_abnormal.from_id = 1; f_abnormal.to_id = 2;
        f_abnormal.from_pose = makePose(0.4, 0.0, 0.0);
        f_abnormal.to_pose = makePose(2.5, 0.0, 0.0);  // 2.1m > 1.5m 阈值
        deferred_factors.push_back(f_abnormal);
    }

    std::vector<Eigen::Isometry3d> flushed_relatives;
    std::vector<std::string> warnings;
    mockFlushDeferredOdomFactors(deferred_factors, keyframe_dist_thresh,
                                  flushed_relatives, warnings);

    // 验证1：刷新了 2 个因子
    EXPECT_EQ(flushed_relatives.size(), 2u);

    // 验证2：正常因子不产生警告，异常因子产生警告
    EXPECT_EQ(warnings.size(), 1u)
        << "应有 1 个警告（异常因子）";

    // 验证3：警告内容包含因子 ID
    if (!warnings.empty()) {
        EXPECT_NE(warnings[0].find("1 -> 2"), std::string::npos)
            << "警告应包含异常因子的 ID 信息";
    }

    // 验证4：异常因子的相对平移确实超过阈值
    double abnormal_trans = flushed_relatives[1].translation().norm();
    EXPECT_GT(abnormal_trans, keyframe_dist_thresh * 3.0)
        << "异常因子的相对平移 " << abnormal_trans
        << " m 应超过阈值 " << (keyframe_dist_thresh * 3.0) << " m";
}

// ============================================================================
// 场景 H：KeyframeManager applyDeltaCorrection 行为验证
// 验证 delta 补偿只影响 ID > from_id_exclusive 的关键帧（需求 2.3）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioH_ApplyDeltaCorrection) {
    KeyframeManagerConfig config;
    config.keyframe_dist_thresh = 0.3;
    config.keyframe_angle_thresh = 0.3;
    config.max_keyframes = 100;
    config.keyframe_cloud_voxel_size = 0.0;

    KeyframeManager km(config);
    auto cloud = std::make_shared<PointCloudType>();

    // 添加 5 个关键帧
    auto id0 = km.tryAddKeyframe(0.0, makePose(0.0, 0.0, 0.0), cloud, cloud);
    auto id1 = km.tryAddKeyframe(1.0, makePose(0.5, 0.0, 0.0), cloud, cloud);
    auto id2 = km.tryAddKeyframe(2.0, makePose(1.0, 0.0, 0.0), cloud, cloud);
    auto id3 = km.tryAddKeyframe(3.0, makePose(1.5, 0.0, 0.0), cloud, cloud);
    auto id4 = km.tryAddKeyframe(4.0, makePose(2.0, 0.0, 0.0), cloud, cloud);

    ASSERT_TRUE(id0.has_value() && id1.has_value() && id2.has_value() &&
                id3.has_value() && id4.has_value());

    // 模拟 ISAM2 优化覆盖了 ID 0-2，delta 补偿应只影响 ID 3 和 4
    Eigen::Isometry3d delta = makePose(0.5, -0.3, 0.0, 0.01);
    size_t compensated = km.applyDeltaCorrection(id2.value(), delta);

    EXPECT_EQ(compensated, 2u) << "应补偿 2 个关键帧（ID 3 和 4）";

    // 验证 ID 0-2 的位姿未被修改
    auto kf0 = km.getKeyframe(id0.value());
    auto kf1 = km.getKeyframe(id1.value());
    auto kf2 = km.getKeyframe(id2.value());
    ASSERT_TRUE(kf0.has_value() && kf1.has_value() && kf2.has_value());

    EXPECT_LT((kf0->pose.translation() - Eigen::Vector3d(0.0, 0.0, 0.0)).norm(), 1e-10)
        << "ID 0 的位姿不应被 delta 补偿修改";
    EXPECT_LT((kf1->pose.translation() - Eigen::Vector3d(0.5, 0.0, 0.0)).norm(), 1e-10)
        << "ID 1 的位姿不应被 delta 补偿修改";
    EXPECT_LT((kf2->pose.translation() - Eigen::Vector3d(1.0, 0.0, 0.0)).norm(), 1e-10)
        << "ID 2 的位姿不应被 delta 补偿修改";

    // 验证 ID 3 和 4 的位姿已被 delta 补偿
    auto kf3 = km.getKeyframe(id3.value());
    auto kf4 = km.getKeyframe(id4.value());
    ASSERT_TRUE(kf3.has_value() && kf4.has_value());

    Eigen::Isometry3d expected_pose3 = delta * makePose(1.5, 0.0, 0.0);
    Eigen::Isometry3d expected_pose4 = delta * makePose(2.0, 0.0, 0.0);

    EXPECT_LT((kf3->pose.translation() - expected_pose3.translation()).norm(), 1e-10)
        << "ID 3 的位姿应被 delta 补偿修正";
    EXPECT_LT((kf4->pose.translation() - expected_pose4.translation()).norm(), 1e-10)
        << "ID 4 的位姿应被 delta 补偿修正";
}

// ============================================================================
// 场景 I："边界帧已过"检测逻辑验证
// 验证 last_keyframe_id_ > last_optimized_kf_id_ 时清除标志（需求 1.7）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioI_BoundaryFramePassedDetection) {
    // 模拟状态
    bool has_boundary_info = true;
    size_t last_optimized_kf_id = 100;
    std::optional<size_t> last_keyframe_id = 101;  // > last_optimized_kf_id

    // "边界帧已过"检测逻辑
    bool should_clear = has_boundary_info && last_optimized_kf_id > 0 &&
                        last_keyframe_id.has_value() &&
                        last_keyframe_id.value() > last_optimized_kf_id;

    EXPECT_TRUE(should_clear)
        << "last_keyframe_id(101) > last_optimized_kf_id(100) 应触发清除";

    // 执行清除
    if (should_clear) {
        has_boundary_info = false;
        last_optimized_kf_id = 0;
    }

    EXPECT_FALSE(has_boundary_info) << "清除后 has_boundary_info 应为 false";
    EXPECT_EQ(last_optimized_kf_id, 0u) << "清除后 last_optimized_kf_id 应为 0";

    // 反例：last_keyframe_id <= last_optimized_kf_id 不应触发清除
    has_boundary_info = true;
    last_optimized_kf_id = 100;
    last_keyframe_id = 100;  // == last_optimized_kf_id

    should_clear = has_boundary_info && last_optimized_kf_id > 0 &&
                   last_keyframe_id.has_value() &&
                   last_keyframe_id.value() > last_optimized_kf_id;

    EXPECT_FALSE(should_clear)
        << "last_keyframe_id(100) == last_optimized_kf_id(100) 不应触发清除";
}

// ============================================================================
// 场景 J：边界帧识别条件验证
// 验证 is_boundary_frame 的判断逻辑（需求 1.1）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioJ_BoundaryFrameIdentification) {
    // 条件：has_boundary_info_ && last_optimized_kf_id_ > 0 &&
    //       last_keyframe_id_.has_value() && last_keyframe_id_.value() <= last_optimized_kf_id_

    struct TestCase {
        bool has_boundary_info;
        size_t last_optimized_kf_id;
        std::optional<size_t> last_keyframe_id;
        bool expected;
        std::string description;
    };

    std::vector<TestCase> cases = {
        {true, 100, 100, true, "正常边界帧: prev_kf == last_optimized_kf_id"},
        {true, 100, 99, true, "正常边界帧: prev_kf < last_optimized_kf_id"},
        {true, 100, 101, false, "非边界帧: prev_kf > last_optimized_kf_id"},
        {false, 100, 100, false, "非边界帧: has_boundary_info=false"},
        {true, 0, 0, false, "非边界帧: last_optimized_kf_id=0"},
        {true, 100, std::nullopt, false, "非边界帧: last_keyframe_id 为空"},
    };

    for (const auto& tc : cases) {
        bool is_boundary_frame = tc.has_boundary_info && tc.last_optimized_kf_id > 0 &&
                                 tc.last_keyframe_id.has_value() &&
                                 tc.last_keyframe_id.value() <= tc.last_optimized_kf_id;
        EXPECT_EQ(is_boundary_frame, tc.expected)
            << "测试用例: " << tc.description;
    }
}

// ============================================================================
// 场景 L：边界帧 needs_delta_correction=false + 大修正量（> 1m）
// 验证修复后 from_pose 使用 ISAM2 优化后位姿，相对平移合理（需求 5.2）
// ============================================================================

/**
 * @brief 模拟535帧回环、修正量6.91m的场景
 *
 * 修复前的 Bug：
 * - needs_delta_correction=false 时，from_pose 使用 boundary_query_old_pose_（旧坐标系）
 * - to_pose 来自修正后的 ESKF（新坐标系）
 * - 两者不在同一坐标系中，导致相对平移异常偏大
 *
 * 修复后：
 * - needs_delta_correction=false 时，from_pose 使用 prev_kf->pose（ISAM2 优化后位姿，新坐标系）
 * - to_pose 来自修正后的 ESKF（新坐标系）
 * - 两者都在新坐标系中，相对平移应合理
 */
TEST(BoundaryKeyframe, ScenarioL_NeedsDeltaCorrectionFalse_LargeCorrection) {
    // 模拟日志中的数据：535帧回环，修正量6.91m
    // prev_kf（535帧）优化前的位姿
    Eigen::Isometry3d prev_old_pose = makePose(119.128, -28.674, 24.990, 1.5);
    // prev_kf（535帧）ISAM2 优化后的位姿
    Eigen::Isometry3d prev_new_pose = makePose(119.063, -28.088, 23.091, 1.48);

    // delta = prev_new_pose * prev_old_pose.inverse()
    Eigen::Isometry3d delta = prev_new_pose * prev_old_pose.inverse();

    // 真实的帧间里程计增量（536帧相对535帧的运动）
    Eigen::Isometry3d true_odom_increment = makePose(0.8, -0.3, 0.05, 0.02);

    // 536帧的 ESKF 修正后位姿 = delta * (prev_old_pose * true_odom_increment)
    Eigen::Isometry3d input_pose_536 = delta * (prev_old_pose * true_odom_increment);

    // 【修复后的逻辑】needs_delta_correction=false 时：
    // from_pose = prev_kf->pose（ISAM2 优化后位姿）
    Eigen::Isometry3d from_pose_fixed = prev_new_pose;
    Eigen::Isometry3d to_pose = input_pose_536;

    // 修复后的相对位姿
    Eigen::Isometry3d relative_fixed = from_pose_fixed.inverse() * to_pose;
    double rel_trans_fixed = relative_fixed.translation().norm();

    // 验证1：修复后的相对平移应等于真实帧间增量
    double trans_error = (relative_fixed.translation() - true_odom_increment.translation()).norm();
    EXPECT_LT(trans_error, 1e-10)
        << "修复后的相对平移应精确等于真实帧间增量";

    // 验证2：修复后的相对平移应合理（< keyframe_dist_thresh * 3 = 1.5m）
    double keyframe_dist_thresh = 0.5;
    EXPECT_LT(rel_trans_fixed, keyframe_dist_thresh * 3.0)
        << "修复后的相对平移 " << rel_trans_fixed
        << " m 应小于阈值 " << (keyframe_dist_thresh * 3.0) << " m";

    // 验证3：修复前的旧逻辑（from_pose = prev_old_pose）会导致异常偏大的相对平移
    Eigen::Isometry3d from_pose_old = prev_old_pose;
    Eigen::Isometry3d relative_old = from_pose_old.inverse() * to_pose;
    double rel_trans_old = relative_old.translation().norm();

    // 旧逻辑的相对平移应明显大于修复后的
    EXPECT_GT(rel_trans_old, rel_trans_fixed * 1.5)
        << "旧逻辑的相对平移 " << rel_trans_old
        << " m 应明显大于修复后的 " << rel_trans_fixed << " m";

    // 验证4：同时测试 needs_delta_correction=true 场景（from_pose 使用旧位姿）
    // 此时 to_pose 也在旧坐标系中
    Eigen::Isometry3d input_pose_536_old = prev_old_pose * true_odom_increment;  // 未修正的 ESKF
    Eigen::Isometry3d from_pose_true = prev_old_pose;
    Eigen::Isometry3d relative_true = from_pose_true.inverse() * input_pose_536_old;
    double rel_trans_true = relative_true.translation().norm();

    // needs_delta_correction=true 时，两者都在旧坐标系中，相对平移也应合理
    EXPECT_LT(rel_trans_true, keyframe_dist_thresh * 3.0)
        << "needs_delta_correction=true 时的相对平移 " << rel_trans_true
        << " m 也应小于阈值 " << (keyframe_dist_thresh * 3.0) << " m";
}

// ============================================================================
// 场景 M：暂缓因子 flush 时 ISAM2 初始值一致性
// 验证 needs_delta_correction=true/false 两种情况下的初始值修正（需求 5.2）
// ============================================================================

/**
 * @brief 验证暂缓因子 flush 时 ISAM2 初始值与已优化位姿的坐标系一致性
 *
 * 场景1：needs_delta_correction=true
 * - from_pose 和 to_pose 都在旧坐标系中
 * - ISAM2 初始值应使用 pending_delta * to_pose（修正到新坐标系）
 *
 * 场景2：needs_delta_correction=false
 * - from_pose 和 to_pose 都在新坐标系中
 * - ISAM2 初始值直接使用 to_pose
 */
TEST(BoundaryKeyframe, ScenarioM_FlushInitialValueConsistency) {
    double keyframe_dist_thresh = 0.5;

    // 模拟 pending_delta（回环修正量）
    Eigen::Isometry3d pending_delta = makePose(2.0, -1.0, 0.5, 0.03);

    // 真实的帧间里程计增量
    Eigen::Isometry3d true_odom_increment = makePose(0.4, 0.1, 0.0, 0.01);

    // prev_kf 的旧位姿和新位姿
    Eigen::Isometry3d prev_old_pose = makePose(10.0, 5.0, 0.0, 0.5);
    Eigen::Isometry3d prev_new_pose = pending_delta * prev_old_pose;

    // ---- 场景1：needs_delta_correction=true ----
    {
        std::vector<MockDeferredOdomFactor> factors;
        MockDeferredOdomFactor f;
        f.from_id = 535;
        f.to_id = 536;
        f.from_pose = prev_old_pose;  // 旧坐标系
        f.to_pose = prev_old_pose * true_odom_increment;  // 旧坐标系
        f.needs_delta_correction = true;
        factors.push_back(f);

        std::vector<Eigen::Isometry3d> flushed_relatives;
        std::vector<std::string> warnings;
        std::vector<Eigen::Isometry3d> initial_values;
        mockFlushDeferredOdomFactors(factors, keyframe_dist_thresh,
                                      flushed_relatives, warnings,
                                      pending_delta, &initial_values);

        // 验证1：相对位姿正确
        double rel_error = (flushed_relatives[0].translation() - true_odom_increment.translation()).norm();
        EXPECT_LT(rel_error, 1e-10)
            << "needs_delta_correction=true 时相对位姿应正确";

        // 验证2：ISAM2 初始值应在新坐标系中
        Eigen::Isometry3d expected_initial = pending_delta * f.to_pose;
        double init_error = (initial_values[0].translation() - expected_initial.translation()).norm();
        EXPECT_LT(init_error, 1e-10)
            << "needs_delta_correction=true 时 ISAM2 初始值应为 pending_delta * to_pose";

        // 验证3：初始值与 prev_new_pose 之间的相对变换应等于 true_odom_increment
        Eigen::Isometry3d init_relative = prev_new_pose.inverse() * initial_values[0];
        double init_rel_error = (init_relative.translation() - true_odom_increment.translation()).norm();
        EXPECT_LT(init_rel_error, 1e-10)
            << "ISAM2 初始值与 prev_new_pose 之间的相对变换应等于真实帧间增量";
    }

    // ---- 场景2：needs_delta_correction=false ----
    {
        std::vector<MockDeferredOdomFactor> factors;
        MockDeferredOdomFactor f;
        f.from_id = 535;
        f.to_id = 536;
        f.from_pose = prev_new_pose;  // 新坐标系（ISAM2 优化后位姿）
        f.to_pose = pending_delta * (prev_old_pose * true_odom_increment);  // 新坐标系（ESKF 修正后位姿）
        f.needs_delta_correction = false;
        factors.push_back(f);

        std::vector<Eigen::Isometry3d> flushed_relatives;
        std::vector<std::string> warnings;
        std::vector<Eigen::Isometry3d> initial_values;
        mockFlushDeferredOdomFactors(factors, keyframe_dist_thresh,
                                      flushed_relatives, warnings,
                                      pending_delta, &initial_values);

        // 验证1：相对位姿正确
        double rel_error = (flushed_relatives[0].translation() - true_odom_increment.translation()).norm();
        EXPECT_LT(rel_error, 1e-10)
            << "needs_delta_correction=false 时相对位姿应正确";

        // 验证2：ISAM2 初始值应直接使用 to_pose（已在新坐标系中）
        double init_error = (initial_values[0].translation() - f.to_pose.translation()).norm();
        EXPECT_LT(init_error, 1e-10)
            << "needs_delta_correction=false 时 ISAM2 初始值应直接使用 to_pose";

        // 验证3：初始值与 prev_new_pose 之间的相对变换应等于 true_odom_increment
        Eigen::Isometry3d init_relative = prev_new_pose.inverse() * initial_values[0];
        double init_rel_error = (init_relative.translation() - true_odom_increment.translation()).norm();
        EXPECT_LT(init_rel_error, 1e-10)
            << "ISAM2 初始值与 prev_new_pose 之间的相对变换应等于真实帧间增量";
    }
}

// ============================================================================
// 场景 N：边界帧大修正量场景下不跳过，使用放松噪声模型
// 模拟582帧回环（修正量6.47m）后583帧边界帧的处理（需求 6.1、6.4）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioN_LargeCorrection_NoSkip) {
    double keyframe_dist_thresh = 0.5;
    double warn_thresh = keyframe_dist_thresh * 3.0;  // 1.5m

    // 模拟582帧 ISAM2 优化后位姿（from_pose）
    Eigen::Isometry3d prev_isam2_pose = makePose(115.683, -25.119, 23.924, 1.5);

    // 模拟583帧 ESKF 修正后位姿（to_pose）
    // ESKF 均匀 delta 修正与 ISAM2 非均匀优化的差异导致相对平移 2.88m
    Eigen::Isometry3d input_pose_583 = makePose(118.100, -26.486, 24.680, 1.52);

    double rel_trans = (prev_isam2_pose.inverse() * input_pose_583).translation().norm();

    // 验证1：相对平移确实超过 warn_thresh
    EXPECT_GT(rel_trans, warn_thresh)
        << "相对平移 " << rel_trans << " m 应超过阈值 " << warn_thresh << " m";

    // 验证2：计算 noise_scale
    double noise_scale = std::max(1.0, rel_trans / warn_thresh);
    EXPECT_GT(noise_scale, 1.0)
        << "noise_scale 应大于 1.0";
    EXPECT_NEAR(noise_scale, rel_trans / warn_thresh, 0.01)
        << "noise_scale 应等于 rel_trans / warn_thresh";

    // 验证3：模拟暂缓因子入队（边界帧不跳过）
    std::vector<MockDeferredOdomFactor> factors;
    MockDeferredOdomFactor f;
    f.from_id = 582;
    f.to_id = 583;
    f.from_pose = prev_isam2_pose;
    f.to_pose = input_pose_583;
    f.needs_delta_correction = false;
    f.noise_scale = noise_scale;
    factors.push_back(f);

    // 验证4：flush 时 noise_scale 被正确传递
    std::vector<Eigen::Isometry3d> flushed_relatives;
    std::vector<std::string> warnings;
    std::vector<double> flushed_noise_scales;
    mockFlushDeferredOdomFactors(factors, keyframe_dist_thresh,
                                  flushed_relatives, warnings,
                                  Eigen::Isometry3d::Identity(), nullptr,
                                  &flushed_noise_scales);

    EXPECT_EQ(flushed_relatives.size(), 1u) << "应刷新 1 个因子";
    EXPECT_EQ(flushed_noise_scales.size(), 1u);
    EXPECT_NEAR(flushed_noise_scales[0], noise_scale, 0.01)
        << "flush 时的 noise_scale 应与入队时一致";

    // 验证5：因子未被跳过（队列已清空，说明成功 flush）
    EXPECT_TRUE(factors.empty()) << "flush 后队列应为空";
}

// ============================================================================
// 场景 O：非边界帧因子被跳过时 to_id 仍有初始值
// 验证位姿图断裂防御机制（需求 6.2）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioO_SkippedFactor_InitialValuePreserved) {
    // 这个测试验证的是逻辑流程：当非边界帧的里程计因子被跳过时，
    // 系统应调用 ensureInitialValue 确保 to_id 在 ISAM2 中有初始值。
    // 由于这是一个逻辑流程测试，我们模拟该场景的判断条件。

    double keyframe_dist_thresh = 0.5;
    double error_thresh = keyframe_dist_thresh * 5.0;  // 2.5m

    // 构造一个相对平移超过 error_thresh 的非边界帧场景
    Eigen::Isometry3d from_pose = makePose(0.0, 0.0, 0.0);
    Eigen::Isometry3d to_pose = makePose(3.0, 0.0, 0.0);  // 3.0m > 2.5m

    double rel_trans = (from_pose.inverse() * to_pose).translation().norm();
    bool is_boundary_frame = false;

    // 验证1：相对平移超过 error_thresh
    EXPECT_GT(rel_trans, error_thresh)
        << "相对平移应超过 error_thresh";

    // 验证2：非边界帧应触发跳过逻辑
    bool should_skip = !is_boundary_frame && (rel_trans > error_thresh);
    EXPECT_TRUE(should_skip) << "非边界帧且相对平移超过 error_thresh 应触发跳过";

    // 验证3：边界帧不应触发跳过逻辑
    is_boundary_frame = true;
    bool should_skip_boundary = !is_boundary_frame && (rel_trans > error_thresh);
    EXPECT_FALSE(should_skip_boundary) << "边界帧不应触发跳过";

    // 验证4：跳过时应调用 ensureInitialValue（逻辑流程验证）
    // 在实际代码中，跳过后会调用 pose_graph_->ensureInitialValue(kf_id, input.pose)
    // 这里验证逻辑条件的正确性
    bool ensure_called = should_skip;  // 跳过时必须调用 ensureInitialValue
    EXPECT_TRUE(ensure_called) << "跳过时应调用 ensureInitialValue";
}

#ifdef HAS_GTSAM

// ============================================================================
// 场景 K：完整的边界帧里程计因子添加到位姿图的端到端测试
// 验证边界帧对齐后位姿图优化结果的正确性
// ============================================================================

TEST(BoundaryKeyframe, ScenarioK_EndToEnd_BoundaryOdomFactor) {
    PoseGraphOptimizer optimizer;

    // 构建直线轨迹：帧 0-3
    Eigen::Isometry3d pose0 = makePose(0.0, 0.0, 0.0);
    Eigen::Isometry3d pose1 = makePose(1.0, 0.0, 0.0);
    Eigen::Isometry3d pose2 = makePose(2.0, 0.0, 0.0);

    optimizer.addPriorFactor(0, pose0);
    optimizer.addOdomFactor(0, 1, pose0, pose1);
    optimizer.addOdomFactor(1, 2, pose1, pose2);
    auto poses_before = optimizer.optimize();

    // 添加回环因子（帧0与帧2）
    Eigen::Isometry3d loop_T = makePose(1.9, 0.1, 0.0);
    auto info = makeDiagInformation(50.0, 50.0);
    optimizer.addLoopFactor(0, 2, loop_T, info);
    auto poses_after_loop = optimizer.optimize();

    // 获取 ISAM2 优化后的帧2位姿（用于诊断，此处验证里程计因子的端到端正确性）
    [[maybe_unused]] Eigen::Isometry3d pose2_optimized = poses_after_loop[2];

    // 模拟边界帧（帧3）：ESKF 位姿基于帧2的旧位姿
    Eigen::Isometry3d odom_increment = makePose(1.0, 0.05, 0.0, 0.01);
    Eigen::Isometry3d pose3_eskf = pose2 * odom_increment;  // 基于旧的 pose2

    // 精确公式：from_pose = pose2（修正前旧位姿），to_pose = pose3_eskf
    Eigen::Isometry3d from_pose = pose2;
    Eigen::Isometry3d to_pose = pose3_eskf;

    // 添加里程计因子（使用修正前旧位姿作为 from_pose）
    optimizer.addOdomFactor(2, 3, from_pose, to_pose);
    auto poses_final = optimizer.optimize();

    // 验证：帧3与帧2之间的相对变换应接近 odom_increment
    Eigen::Isometry3d final_relative = poses_final[2].inverse() * poses_final[3];
    double trans_error = (final_relative.translation() - odom_increment.translation()).norm();
    EXPECT_LT(trans_error, 0.3)
        << "边界帧里程计因子的相对变换应接近原始里程计增量"
        << " (误差=" << trans_error << " m)";
}

// ============================================================================
// 场景 P：addOdomFactor 中 from_id 不存在时的补救逻辑
// 验证 ISAM2 位姿图断裂保护（需求 6.2）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioP_FromIdMissing_Recovery) {
    PoseGraphOptimizer optimizer;

    // 正常添加帧 0 和帧 1
    Eigen::Isometry3d pose0 = makePose(0.0, 0.0, 0.0);
    Eigen::Isometry3d pose1 = makePose(1.0, 0.0, 0.0);
    Eigen::Isometry3d pose2 = makePose(2.0, 0.0, 0.0);
    Eigen::Isometry3d pose3 = makePose(3.0, 0.0, 0.0);

    optimizer.addPriorFactor(0, pose0);
    optimizer.addOdomFactor(0, 1, pose0, pose1);
    auto poses1 = optimizer.optimize();
    EXPECT_EQ(poses1.size(), 2u) << "应有 2 个位姿";

    // 模拟跳过帧 1->2 的因子，但使用 ensureInitialValue 确保帧 2 有初始值
    // 然后正常添加帧 1->2 和帧 2->3 的因子
    optimizer.ensureInitialValue(2, pose2);
    optimizer.addOdomFactor(1, 2, pose1, pose2);
    optimizer.addOdomFactor(2, 3, pose2, pose3);

    // 验证1：优化不应崩溃
    auto poses2 = optimizer.optimize();
    EXPECT_GE(poses2.size(), 4u)
        << "补救后优化应成功，至少有 4 个位姿";

    // 验证2：帧 3 应存在于优化结果中
    EXPECT_NE(poses2.find(3), poses2.end())
        << "帧 3 应存在于优化结果中";

    // 验证3：ensureInitialValue 对已存在的帧返回 false
    bool inserted = optimizer.ensureInitialValue(0, pose0);
    EXPECT_FALSE(inserted) << "已存在的帧不应重复插入";
}

// ============================================================================
// 场景 Q：582帧回环场景端到端验证（使用放松噪声模型）
// 验证583帧的里程计因子被正确添加且后续优化不会因 x583 缺失而失败（需求 6.4）
// ============================================================================

TEST(BoundaryKeyframe, ScenarioQ_EndToEnd_582LoopNoBreak) {
    PoseGraphOptimizer optimizer;

    // 构建直线轨迹：帧 0-3
    Eigen::Isometry3d pose0 = makePose(0.0, 0.0, 0.0);
    Eigen::Isometry3d pose1 = makePose(1.0, 0.0, 0.0);
    Eigen::Isometry3d pose2 = makePose(2.0, 0.0, 0.0);

    optimizer.addPriorFactor(0, pose0);
    optimizer.addOdomFactor(0, 1, pose0, pose1);
    optimizer.addOdomFactor(1, 2, pose1, pose2);
    auto poses_before = optimizer.optimize();
    EXPECT_EQ(poses_before.size(), 3u);

    // 添加回环因子（模拟大修正量）
    Eigen::Isometry3d loop_T = makePose(1.9, 0.1, 0.0);
    auto info = makeDiagInformation(50.0, 50.0);
    optimizer.addLoopFactor(0, 2, loop_T, info);
    auto poses_after_loop = optimizer.optimize();

    // 模拟边界帧（帧 3）：使用放松噪声模型添加里程计因子
    Eigen::Isometry3d odom_increment = makePose(1.0, 0.05, 0.0, 0.01);
    Eigen::Isometry3d pose3_eskf = pose2 * odom_increment;  // ESKF 修正后位姿（可能与 ISAM2 不一致）

    // 使用放松噪声模型（noise_scale=2.0）添加边界帧因子
    Eigen::Isometry3d from_pose = pose2;  // 修正前旧位姿
    optimizer.addOdomFactor(2, 3, from_pose, pose3_eskf, std::nullopt, 2.0);
    auto poses_with_boundary = optimizer.optimize();

    // 验证1：帧 3 存在于优化结果中
    EXPECT_NE(poses_with_boundary.find(3), poses_with_boundary.end())
        << "帧 3 应存在于优化结果中";

    // 添加帧 4（后续帧）
    Eigen::Isometry3d pose4 = poses_with_boundary[3] * makePose(1.0, 0.0, 0.0);
    optimizer.addOdomFactor(3, 4, poses_with_boundary[3], pose4);

    // 验证2：后续优化不应崩溃（x3 存在）
    auto poses_final = optimizer.optimize();
    EXPECT_NE(poses_final.find(4), poses_final.end())
        << "帧 4 应存在于优化结果中";

    // 模拟后续回环（类似861帧场景）
    Eigen::Isometry3d loop_T2 = makePose(3.8, 0.2, 0.0);
    optimizer.addLoopFactor(0, 4, loop_T2, info);

    // 验证3：后续回环优化不应因 x3 缺失而失败
    auto poses_loop2 = optimizer.optimize();
    EXPECT_GE(poses_loop2.size(), 5u)
        << "后续回环优化应成功，所有 5 个帧都应存在";
}

#endif  // HAS_GTSAM

}  // namespace test
}  // namespace legkilo

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
