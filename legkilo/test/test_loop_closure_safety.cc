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

}  // namespace test
}  // namespace legkilo

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
