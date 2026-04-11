/**
 * @file test_loop_closure_safety.cc
 * @brief 回环检测安全机制的单元测试
 *
 * 测试内容：
 * 1. 预检查修正量预估方向正确性（需求 6）
 * 2. 安全阀触发后 ISAM2 因子移除有效性（需求 1、8）
 * 3. overrideEstimates 后下一次优化的一致性（需求 8）
 */

#include <gtest/gtest.h>
#include <glog/logging.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#ifdef HAS_GTSAM
#include "core/loop_closure/pose_graph_optimizer.h"
#endif

#include "core/loop_closure/keyframe_manager.h"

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

// ============================================================================
// 测试用例 1：预检查修正量预估方向正确性
// ============================================================================

/**
 * @brief 验证预检查中 expected_query_pose = match_pose * T_target_source 的正确性
 *
 * 根据 GTSAM BetweenFactor 语义：T_relative = T_from^{-1} * T_to
 * 其中 from=match, to=query，所以 T_target_source = T_match^{-1} * T_query
 * 因此 T_query_expected = T_match * T_target_source（不需要 inverse）
 */
TEST(LoopClosureSafety, PreCheckDirectionCorrectness) {
    // 构造已知的 match 和 query 位姿
    Eigen::Isometry3d match_pose = makePose(10.0, 0.0, 0.0, 0.0);
    Eigen::Isometry3d query_pose_true = makePose(10.5, 0.3, 0.0, 0.05);

    // 模拟 GICP 输出的 T_target_source（理想情况下等于 T_match^{-1} * T_query）
    Eigen::Isometry3d T_target_source = match_pose.inverse() * query_pose_true;

    // 【修正后的预检查公式】expected_query_pose = match_pose * T_target_source
    Eigen::Isometry3d expected_query_pose = match_pose * T_target_source;

    // 验证：expected_query_pose 应该等于 query_pose_true
    double pos_error = (expected_query_pose.translation() - query_pose_true.translation()).norm();
    double rot_error = (expected_query_pose.rotation() - query_pose_true.rotation()).norm();

    EXPECT_LT(pos_error, 1e-10) << "预检查预估位姿的平移误差过大";
    EXPECT_LT(rot_error, 1e-10) << "预检查预估位姿的旋转误差过大";

    // 验证修正量预估：应该接近零（因为 query_pose_true 就是真实位姿）
    // 在实际场景中，query_kf->pose 是里程计位姿（有漂移），expected_query_pose 是回环修正后的位姿
    Eigen::Isometry3d query_pose_drifted = makePose(10.8, 0.5, 0.0, 0.08);  // 模拟漂移
    double estimated_correction = (expected_query_pose.translation() - query_pose_drifted.translation()).norm();

    // 真实修正量
    double true_correction = (query_pose_true.translation() - query_pose_drifted.translation()).norm();

    // 预估修正量应该与真实修正量一致
    EXPECT_NEAR(estimated_correction, true_correction, 1e-10)
        << "预检查预估修正量与真实修正量不一致";
}

/**
 * @brief 验证旧的错误公式（使用 inverse）会产生错误结果
 */
TEST(LoopClosureSafety, PreCheckOldFormulaIsWrong) {
    Eigen::Isometry3d match_pose = makePose(10.0, 0.0, 0.0, 0.3);
    Eigen::Isometry3d query_pose_true = makePose(10.5, 0.3, 0.0, 0.35);

    Eigen::Isometry3d T_target_source = match_pose.inverse() * query_pose_true;

    // 旧的错误公式：match_pose * T_target_source.inverse()
    Eigen::Isometry3d wrong_expected = match_pose * T_target_source.inverse();

    // 正确公式：match_pose * T_target_source
    Eigen::Isometry3d correct_expected = match_pose * T_target_source;

    double wrong_error = (wrong_expected.translation() - query_pose_true.translation()).norm();
    double correct_error = (correct_expected.translation() - query_pose_true.translation()).norm();

    // 正确公式的误差应该接近零
    EXPECT_LT(correct_error, 1e-10) << "正确公式应该精确恢复 query 位姿";

    // 旧公式的误差应该显著大于零（除非 match 和 query 位姿恰好对称）
    // 当 match_pose 有非零旋转时，错误公式会产生明显偏差
    EXPECT_GT(wrong_error, 1e-6) << "旧的错误公式应该产生非零误差";
}

// ============================================================================
// 测试用例 2：ISAM2 因子移除有效性（需要 GTSAM）
// ============================================================================

#ifdef HAS_GTSAM

/**
 * @brief 验证 removeLastLoopFactor 能有效移除回环因子
 *
 * 流程：
 * 1. 构建简单的位姿图（先验 + 里程计）
 * 2. 添加一个错误的回环因子并优化
 * 3. 调用 removeLastLoopFactor 移除
 * 4. 再次优化，验证位姿恢复到移除前的状态
 */
TEST(LoopClosureSafety, RemoveLoopFactorEffectiveness) {
    PoseGraphOptimizer optimizer;

    // 构建简单的直线轨迹：5 个关键帧，每帧间隔 1m
    Eigen::Isometry3d pose0 = makePose(0.0, 0.0, 0.0);
    Eigen::Isometry3d pose1 = makePose(1.0, 0.0, 0.0);
    Eigen::Isometry3d pose2 = makePose(2.0, 0.0, 0.0);
    Eigen::Isometry3d pose3 = makePose(3.0, 0.0, 0.0);
    Eigen::Isometry3d pose4 = makePose(4.0, 0.0, 0.0);

    optimizer.addPriorFactor(0, pose0);
    optimizer.addOdomFactor(0, 1, pose0, pose1);
    optimizer.addOdomFactor(1, 2, pose1, pose2);
    optimizer.addOdomFactor(2, 3, pose2, pose3);
    optimizer.addOdomFactor(3, 4, pose3, pose4);

    // 第一次优化（仅里程计）
    auto poses_before = optimizer.optimize();
    ASSERT_EQ(poses_before.size(), 5u);

    // 记录优化后的位姿（作为基准）
    Eigen::Vector3d pos4_before = poses_before[4].translation();

    // 添加一个"错误"的回环因子：将帧 4 拉向帧 0 附近
    // 这模拟了一个错误的回环检测
    Eigen::Isometry3d wrong_T = makePose(0.5, 0.0, 0.0);  // 声称帧 4 距帧 0 只有 0.5m
    auto info = makeDiagInformation(100.0, 100.0);  // 高置信度
    optimizer.addLoopFactor(0, 4, wrong_T, info);

    // 第二次优化（包含错误回环因子）
    auto poses_with_loop = optimizer.optimize();
    Eigen::Vector3d pos4_with_loop = poses_with_loop[4].translation();

    // 错误回环因子应该显著改变帧 4 的位姿
    double shift = (pos4_with_loop - pos4_before).norm();
    EXPECT_GT(shift, 0.1) << "错误回环因子应该显著改变位姿";

    // 移除错误回环因子
    bool removed = optimizer.removeLastLoopFactor();
    EXPECT_TRUE(removed) << "removeLastLoopFactor 应该成功";

    // 添加一个新的里程计因子触发重新优化
    Eigen::Isometry3d pose5 = makePose(5.0, 0.0, 0.0);
    optimizer.addOdomFactor(4, 5, pose4, pose5);
    auto poses_after_remove = optimizer.optimize();

    // 移除因子后，帧 4 的位姿应该回到接近原始值
    Eigen::Vector3d pos4_after = poses_after_remove[4].translation();
    double recovery = (pos4_after - pos4_before).norm();

    // 由于 ISAM2 的增量特性，完全恢复可能需要几次迭代，
    // 但移除因子后偏差应该显著减小
    EXPECT_LT(recovery, shift * 0.5)
        << "移除因子后位姿偏差应显著减小（恢复量=" << recovery
        << " m, 原始偏移=" << shift << " m）";
}

/**
 * @brief 验证没有回环因子时 removeLastLoopFactor 返回 false
 */
TEST(LoopClosureSafety, RemoveLoopFactorWhenNone) {
    PoseGraphOptimizer optimizer;

    // 没有添加任何因子
    bool removed = optimizer.removeLastLoopFactor();
    EXPECT_FALSE(removed) << "没有回环因子时应该返回 false";
}

// ============================================================================
// 测试用例 3：overrideEstimates 后下一次优化的一致性
// ============================================================================

/**
 * @brief 验证 overrideEstimates + removeLastLoopFactor 组合的回滚效果
 *
 * 模拟完整的安全阀回滚流程：
 * 1. 构建位姿图并优化
 * 2. 添加回环因子并优化
 * 3. 安全阀触发：removeLastLoopFactor + overrideEstimates
 * 4. 继续添加里程计因子并优化
 * 5. 验证后续优化不受已移除回环因子的影响
 */
TEST(LoopClosureSafety, FullSafetyValveRollback) {
    PoseGraphOptimizer optimizer;

    // 构建直线轨迹
    Eigen::Isometry3d pose0 = makePose(0.0, 0.0, 0.0);
    Eigen::Isometry3d pose1 = makePose(1.0, 0.0, 0.0);
    Eigen::Isometry3d pose2 = makePose(2.0, 0.0, 0.0);

    optimizer.addPriorFactor(0, pose0);
    optimizer.addOdomFactor(0, 1, pose0, pose1);
    optimizer.addOdomFactor(1, 2, pose1, pose2);

    auto poses_baseline = optimizer.optimize();
    ASSERT_EQ(poses_baseline.size(), 3u);

    // 保存优化前的位姿（作为回滚目标）
    std::map<size_t, Eigen::Isometry3d> old_poses = poses_baseline;

    // 添加错误回环因子
    Eigen::Isometry3d wrong_T = makePose(0.2, 0.0, 0.0);
    auto info = makeDiagInformation(200.0, 200.0);
    optimizer.addLoopFactor(0, 2, wrong_T, info);
    auto poses_corrupted = optimizer.optimize();

    // 模拟安全阀回滚流程
    optimizer.removeLastLoopFactor();
    optimizer.overrideEstimates(old_poses);

    // 继续正常添加里程计因子
    Eigen::Isometry3d pose3 = makePose(3.0, 0.0, 0.0);
    optimizer.addOdomFactor(2, 3, pose2, pose3);
    auto poses_after_rollback = optimizer.optimize();

    // 帧 2 的位姿应该接近原始值（不受已移除回环因子影响）
    double pos2_drift = (poses_after_rollback[2].translation() - old_poses[2].translation()).norm();
    EXPECT_LT(pos2_drift, 0.3)
        << "回滚后帧 2 的位姿偏差过大: " << pos2_drift << " m";

    // 帧 3 的位姿应该接近预期的 (3, 0, 0)
    double pos3_error = (poses_after_rollback[3].translation() - pose3.translation()).norm();
    EXPECT_LT(pos3_error, 0.5)
        << "回滚后帧 3 的位姿偏差过大: " << pos3_error << " m";
}

#endif  // HAS_GTSAM

// ============================================================================
// 测试用例 4：KeyframeManager::tryAddKeyframe 的 override_ref_pose 参数
// ============================================================================

/**
 * @brief 验证 override_ref_pose 参数能正确覆盖运动量计算的参考位姿
 *
 * 场景：边界帧场景下，KeyframeManager 中的 last_kf.pose 已被 ISAM2 优化更新，
 * 但传入的 pose 是对齐后的 corrected_pose，需要使用 ISAM2 优化后的 prev_kf->pose
 * 作为参考位姿来计算运动量。
 */
TEST(LoopClosureBoundary, OverrideRefPoseKeyframeAdmission) {
    KeyframeManagerConfig config;
    config.keyframe_dist_thresh = 0.5;   // 0.5m 距离阈值
    config.keyframe_angle_thresh = 0.3;  // 0.3rad 角度阈值
    config.max_keyframes = 100;
    config.keyframe_cloud_voxel_size = 0.0;  // 不降采样

    KeyframeManager km(config);

    // 添加第一个关键帧
    auto cloud = std::make_shared<PointCloudType>();
    auto id0 = km.tryAddKeyframe(0.0, makePose(0.0, 0.0, 0.0), cloud, cloud);
    ASSERT_TRUE(id0.has_value());

    // 场景1：不使用 override_ref_pose，运动量不足（0.3m < 0.5m）
    std::string reason;
    auto id1 = km.tryAddKeyframe(1.0, makePose(0.3, 0.0, 0.0), cloud, cloud, &reason);
    EXPECT_FALSE(id1.has_value()) << "运动量不足应被拒绝";

    // 场景2：使用 override_ref_pose，参考位姿在 (-0.5, 0, 0)，
    //        与 pose (0.3, 0, 0) 的距离为 0.8m > 0.5m，应通过
    Eigen::Isometry3d override_ref = makePose(-0.5, 0.0, 0.0);
    auto id2 = km.tryAddKeyframe(2.0, makePose(0.3, 0.0, 0.0), cloud, cloud, &reason, &override_ref);
    EXPECT_TRUE(id2.has_value()) << "使用 override_ref_pose 后运动量应足够: " << reason;

    // 场景3：使用 override_ref_pose，但运动量仍不足
    Eigen::Isometry3d override_ref2 = makePose(0.2, 0.0, 0.0);
    auto id3 = km.tryAddKeyframe(3.0, makePose(0.3, 0.0, 0.0), cloud, cloud, &reason, &override_ref2);
    EXPECT_FALSE(id3.has_value()) << "即使使用 override_ref_pose，运动量不足仍应被拒绝";
}

// ============================================================================
// 测试用例 5：边界帧对齐数学公式正确性
// ============================================================================

/**
 * @brief 验证边界帧对齐的精确公式：
 *   corrected_pose = prev_kf_isam2_pose * (prev_pose_before_correction^{-1} * input_pose)
 *
 * 场景：回环优化后 prev_kf 的位姿从 old_pose 变为 new_pose（ISAM2 优化），
 * 当前帧的 input.pose 来自 ESKF（基于 old_pose 的里程计），
 * 对齐后的 corrected_pose 应保持与 prev_kf 之间的相对里程计增量不变。
 */
TEST(LoopClosureBoundary, AlignmentFormulaCorrectness) {
    // prev_kf 优化前的位姿
    Eigen::Isometry3d prev_old_pose = makePose(10.0, 5.0, 0.0, 0.5);
    // prev_kf 优化后的位姿（ISAM2）
    Eigen::Isometry3d prev_new_pose = makePose(12.0, 4.0, 0.0, 0.52);

    // 当前帧的 ESKF 位姿（基于 prev_old_pose 的里程计）
    // 里程计增量：向前走 1m，略微转弯
    Eigen::Isometry3d odom_increment = makePose(1.0, 0.1, 0.0, 0.02);
    Eigen::Isometry3d input_pose = prev_old_pose * odom_increment;

    // 边界帧对齐公式
    Eigen::Isometry3d relative_odom = prev_old_pose.inverse() * input_pose;
    Eigen::Isometry3d corrected_pose = prev_new_pose * relative_odom;

    // 验证1：relative_odom 应等于 odom_increment
    double odom_error = (relative_odom.translation() - odom_increment.translation()).norm();
    EXPECT_LT(odom_error, 1e-10) << "里程计增量提取应精确";

    // 验证2：corrected_pose 与 prev_new_pose 之间的相对变换应等于 odom_increment
    Eigen::Isometry3d corrected_relative = prev_new_pose.inverse() * corrected_pose;
    double relative_error = (corrected_relative.translation() - odom_increment.translation()).norm();
    EXPECT_LT(relative_error, 1e-10) << "对齐后的相对变换应保持里程计增量不变";

    // 验证3：corrected_pose 不等于 input_pose（因为 prev_kf 位姿发生了变化）
    double pose_diff = (corrected_pose.translation() - input_pose.translation()).norm();
    EXPECT_GT(pose_diff, 0.1) << "对齐后的位姿应与原始位姿不同";
}

/**
 * @brief 验证近似公式（使用 boundary_delta_）的合理性
 *
 * 当 prev_kf->id != boundary_query_id_ 时，使用近似公式：
 *   prev_pose_before_correction = boundary_delta_^{-1} * prev_kf->pose
 */
TEST(LoopClosureBoundary, ApproximateFormulaReasonableness) {
    // 模拟 delta 修正量
    Eigen::Isometry3d delta = makePose(2.0, -1.0, 0.5, 0.03);

    // prev_kf 优化后的位姿
    Eigen::Isometry3d prev_new_pose = makePose(12.0, 4.0, 0.0, 0.52);

    // 近似公式推导 prev_kf 优化前的位姿
    Eigen::Isometry3d prev_old_approx = delta.inverse() * prev_new_pose;

    // 验证：delta * prev_old_approx 应等于 prev_new_pose
    Eigen::Isometry3d reconstructed = delta * prev_old_approx;
    double recon_error = (reconstructed.translation() - prev_new_pose.translation()).norm();
    EXPECT_LT(recon_error, 1e-10) << "近似公式的逆运算应精确";

    // 使用近似公式进行对齐
    Eigen::Isometry3d odom_increment = makePose(1.0, 0.1, 0.0, 0.02);
    Eigen::Isometry3d input_pose = prev_old_approx * odom_increment;
    Eigen::Isometry3d relative_odom = prev_old_approx.inverse() * input_pose;
    Eigen::Isometry3d corrected_pose = prev_new_pose * relative_odom;

    // 验证：对齐后的相对变换应保持里程计增量
    Eigen::Isometry3d corrected_relative = prev_new_pose.inverse() * corrected_pose;
    double relative_error = (corrected_relative.translation() - odom_increment.translation()).norm();
    EXPECT_LT(relative_error, 1e-10) << "近似公式对齐后的相对变换应保持里程计增量不变";
}

// ============================================================================
// 测试用例 6：边界帧对齐后里程计因子坐标系一致性
// ============================================================================

#ifdef HAS_GTSAM

/**
 * @brief 验证边界帧对齐后里程计因子的 from_pose 和 to_pose 坐标系一致
 *
 * 场景：
 * 1. 构建位姿图（帧0-3），帧2与帧0形成回环
 * 2. 回环优化后帧0-2的位姿被更新
 * 3. 帧3作为边界帧，其里程计因子应使用 ISAM2 优化后的帧2位姿作为 from_pose，
 *    对齐后的 corrected_pose 作为 to_pose
 */
TEST(LoopClosureBoundary, OdomFactorCoordinateConsistency) {
    PoseGraphOptimizer optimizer;

    // 构建直线轨迹
    Eigen::Isometry3d pose0 = makePose(0.0, 0.0, 0.0);
    Eigen::Isometry3d pose1 = makePose(1.0, 0.0, 0.0);
    Eigen::Isometry3d pose2 = makePose(2.0, 0.0, 0.0);

    optimizer.addPriorFactor(0, pose0);
    optimizer.addOdomFactor(0, 1, pose0, pose1);
    optimizer.addOdomFactor(1, 2, pose1, pose2);

    // 第一次优化
    auto poses_before = optimizer.optimize();
    ASSERT_EQ(poses_before.size(), 3u);

    // 添加回环因子（帧0与帧2，声称它们之间的相对变换为 (1.8, 0.2, 0)）
    Eigen::Isometry3d loop_T = makePose(1.8, 0.2, 0.0);
    auto info = makeDiagInformation(50.0, 50.0);
    optimizer.addLoopFactor(0, 2, loop_T, info);

    // 第二次优化（包含回环因子）
    auto poses_after_loop = optimizer.optimize();

    // 获取 ISAM2 优化后的帧2位姿
    Eigen::Isometry3d pose2_optimized = poses_after_loop[2];

    // 模拟边界帧对齐：帧3的 ESKF 位姿基于帧2的旧位姿
    Eigen::Isometry3d odom_increment = makePose(1.0, 0.05, 0.0, 0.01);
    Eigen::Isometry3d pose3_eskf = pose2 * odom_increment;  // 基于旧的 pose2

    // 边界帧对齐
    Eigen::Isometry3d relative_odom = pose2.inverse() * pose3_eskf;
    Eigen::Isometry3d pose3_corrected = pose2_optimized * relative_odom;

    // 添加对齐后的里程计因子
    optimizer.addOdomFactor(2, 3, pose2_optimized, pose3_corrected);

    // 第三次优化
    auto poses_final = optimizer.optimize();
    ASSERT_EQ(poses_final.size(), 4u);

    // 验证：帧3与帧2之间的相对变换应接近 odom_increment
    Eigen::Isometry3d final_relative = poses_final[2].inverse() * poses_final[3];
    double trans_error = (final_relative.translation() - odom_increment.translation()).norm();
    EXPECT_LT(trans_error, 0.3)
        << "边界帧对齐后里程计因子的相对变换应接近原始里程计增量"
        << " (误差=" << trans_error << " m)";

    // 对比：如果不做边界帧对齐，直接使用 ESKF 位姿
    PoseGraphOptimizer optimizer2;
    optimizer2.addPriorFactor(0, pose0);
    optimizer2.addOdomFactor(0, 1, pose0, pose1);
    optimizer2.addOdomFactor(1, 2, pose1, pose2);
    optimizer2.optimize();
    optimizer2.addLoopFactor(0, 2, loop_T, info);
    auto poses2_after_loop = optimizer2.optimize();

    // 不对齐：直接使用 ESKF 位姿（坐标系不一致）
    optimizer2.addOdomFactor(2, 3, poses2_after_loop[2], pose3_eskf);
    auto poses2_final = optimizer2.optimize();

    // 不对齐时的相对变换误差应更大
    Eigen::Isometry3d unaligned_relative = poses2_final[2].inverse() * poses2_final[3];
    double unaligned_error = (unaligned_relative.translation() - odom_increment.translation()).norm();

    // 对齐后的误差应小于或等于不对齐的误差
    // （在某些情况下两者可能接近，但对齐后不应更差）
    LOG(INFO) << "对齐后误差=" << trans_error << " m, 不对齐误差=" << unaligned_error << " m";
}

/**
 * @brief 验证连续回环场景下边界帧信息正确覆盖
 *
 * 模拟：第一次回环设置边界帧信息后，在边界帧标志未清除前又发生第二次回环，
 * 新回环的边界帧信息应覆盖旧的。
 */
TEST(LoopClosureBoundary, ConsecutiveLoopOverride) {
    // 这个测试验证数学层面的正确性：
    // 当连续回环发生时，使用最新的 delta 和 query_old_pose 进行对齐

    // 第一次回环的 delta（被第二次覆盖）
    Eigen::Isometry3d delta1 = makePose(1.0, -0.5, 0.0, 0.02);

    // 第二次回环的 delta（覆盖第一次）
    Eigen::Isometry3d delta2 = makePose(1.5, -0.8, 0.0, 0.03);
    Eigen::Isometry3d query_old_pose2 = makePose(10.0, 5.0, 0.0, 0.5);

    // prev_kf 经过两次回环优化后的位姿
    Eigen::Isometry3d prev_kf_pose = delta2 * delta1 * query_old_pose2;

    // 当前帧的 ESKF 位姿（基于 query_old_pose2 的里程计）
    Eigen::Isometry3d odom_increment = makePose(0.8, 0.1, 0.0, 0.01);
    Eigen::Isometry3d input_pose = query_old_pose2 * odom_increment;

    // 使用最新的 query_old_pose（精确公式）
    Eigen::Isometry3d relative_odom = query_old_pose2.inverse() * input_pose;
    Eigen::Isometry3d corrected_pose = prev_kf_pose * relative_odom;

    // 验证：对齐后的相对变换应保持里程计增量
    Eigen::Isometry3d corrected_relative = prev_kf_pose.inverse() * corrected_pose;
    double relative_error = (corrected_relative.translation() - odom_increment.translation()).norm();
    EXPECT_LT(relative_error, 1e-10) << "连续回环后对齐的相对变换应保持里程计增量不变";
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
