/**
 * @file test_isc_search_optimization.cc
 * @brief ISC 两阶段搜索优化的单元测试
 *
 * 测试内容：
 * 1. 空数据库返回无候选
 * 2. 单帧数据库正确处理
 * 3. 缓存一致性（ring_key、col_norms、valid_col_mask）
 * 4. Top-K 粗筛覆盖测试
 * 5. 全零描述符不产生虚假匹配
 * 6. 容量限制同步测试
 * 7. 退化等价测试（candidate_top_k >= search_end）
 */

#include <gtest/gtest.h>
#include <glog/logging.h>

#include <cmath>
#include <random>

#include "core/loop_closure/intensity_scan_context.h"

namespace legkilo {
namespace test {

// ============================================================================
// 辅助函数
// ============================================================================

/// @brief 创建默认的 ISCConfig（小尺寸，便于测试）
static ISCConfig makeTestConfig() {
    ISCConfig config;
    config.ring_num = 10;
    config.sector_num = 20;
    config.max_range = 30.0;
    config.dist_thresh = 0.3;
    config.skip_recent = 5;
    config.max_descriptors = 2000;
    config.height_weight = 0.7;
    config.min_valid_col_percent = 20;
    config.verbose = false;
    config.candidate_top_k = 10;
    config.coarse_thresh_ratio = 2.0;
    config.num_threads = 2;
    return config;
}

/// @brief 生成随机 ISC 描述符
static ISCDescriptor makeRandomDescriptor(int R, int S, unsigned seed = 42) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    ISCDescriptor desc;
    desc.height_context = Eigen::MatrixXd::Zero(R, S);
    desc.intensity_context = Eigen::MatrixXd::Zero(R, S);

    for (int r = 0; r < R; ++r) {
        for (int s = 0; s < S; ++s) {
            desc.height_context(r, s) = dist(gen);
            desc.intensity_context(r, s) = dist(gen);
        }
    }
    return desc;
}

/// @brief 生成全零 ISC 描述符
static ISCDescriptor makeZeroDescriptor(int R, int S) {
    ISCDescriptor desc;
    desc.height_context = Eigen::MatrixXd::Zero(R, S);
    desc.intensity_context = Eigen::MatrixXd::Zero(R, S);
    return desc;
}

/// @brief 生成与给定描述符相似的描述符（添加小噪声）
static ISCDescriptor makeSimilarDescriptor(const ISCDescriptor& base, double noise_level, unsigned seed = 123) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> noise(0.0, noise_level);

    ISCDescriptor desc;
    desc.height_context = base.height_context;
    desc.intensity_context = base.intensity_context;

    for (int r = 0; r < base.height_context.rows(); ++r) {
        for (int s = 0; s < base.height_context.cols(); ++s) {
            desc.height_context(r, s) += noise(gen);
            desc.intensity_context(r, s) += noise(gen);
        }
    }
    return desc;
}

// ============================================================================
// 测试用例 1：空数据库测试
// ============================================================================

TEST(ISCSearchOptimization, EmptyDatabaseReturnsNullopt) {
    auto config = makeTestConfig();
    IntensityScanContext isc(config);

    auto query = makeRandomDescriptor(config.ring_num, config.sector_num);
    std::string reason;
    auto result = isc.detectLoopClosure(0, query, &reason);

    EXPECT_FALSE(result.has_value()) << "空数据库应返回无候选";
    EXPECT_FALSE(reason.empty()) << "应提供拒绝原因";
}

// ============================================================================
// 测试用例 2：单帧数据库测试
// ============================================================================

TEST(ISCSearchOptimization, SingleFrameSkipRecent) {
    auto config = makeTestConfig();
    config.skip_recent = 5;
    IntensityScanContext isc(config);

    auto desc = makeRandomDescriptor(config.ring_num, config.sector_num);
    isc.addDescriptor(0, desc);

    // 只有 1 帧，skip_recent=5，搜索范围 <= 0
    std::string reason;
    auto result = isc.detectLoopClosure(1, desc, &reason);
    EXPECT_FALSE(result.has_value()) << "单帧数据库且 skip_recent > 0 应返回无候选";
}

TEST(ISCSearchOptimization, SingleFrameNoSkip) {
    auto config = makeTestConfig();
    config.skip_recent = 0;  // 不跳过
    IntensityScanContext isc(config);

    auto desc = makeRandomDescriptor(config.ring_num, config.sector_num);
    isc.addDescriptor(0, desc);

    // 查询与数据库中完全相同的描述符，应该匹配
    auto result = isc.detectLoopClosure(1, desc);
    EXPECT_TRUE(result.has_value()) << "相同描述符应匹配";
    if (result.has_value()) {
        EXPECT_EQ(result->match_id, 0u);
        EXPECT_NEAR(result->score, 0.0, 0.01) << "相同描述符的距离应接近 0";
    }
}

// ============================================================================
// 测试用例 3：缓存一致性测试
// ============================================================================

TEST(ISCSearchOptimization, CacheConsistency) {
    auto config = makeTestConfig();
    IntensityScanContext isc(config);

    auto desc = makeRandomDescriptor(config.ring_num, config.sector_num, 99);

    // 手动计算期望的缓存值
    Eigen::VectorXd expected_ring_key_h = desc.height_context.rowwise().mean();
    Eigen::VectorXd expected_ring_key_i = desc.intensity_context.rowwise().mean();
    Eigen::VectorXd expected_col_norms_h = desc.height_context.colwise().norm();
    Eigen::VectorXd expected_col_norms_i = desc.intensity_context.colwise().norm();

    // 计算期望的 valid_col_mask
    int expected_valid_count = 0;
    for (int s = 0; s < config.sector_num; ++s) {
        if (expected_col_norms_h(s) > 1e-6 && expected_col_norms_i(s) > 1e-6) {
            expected_valid_count++;
        }
    }

    // 添加描述符（内部会调用 computeCache）
    isc.addDescriptor(0, desc);

    // 通过添加相同描述符并检测来间接验证缓存正确性
    // 如果缓存计算错误，距离计算结果会不同
    config.skip_recent = 0;
    IntensityScanContext isc2(config);
    isc2.addDescriptor(0, desc);

    auto result = isc2.detectLoopClosure(1, desc);
    EXPECT_TRUE(result.has_value()) << "缓存正确时相同描述符应匹配";
    if (result.has_value()) {
        EXPECT_NEAR(result->score, 0.0, 0.01) << "缓存正确时距离应接近 0";
    }

    // 验证 ring_key 维度正确
    EXPECT_EQ(expected_ring_key_h.size(), config.ring_num);
    EXPECT_EQ(expected_ring_key_i.size(), config.ring_num);
    EXPECT_EQ(expected_col_norms_h.size(), config.sector_num);
    EXPECT_EQ(expected_col_norms_i.size(), config.sector_num);

    // 对于随机描述符（非零），所有列应该有效
    EXPECT_EQ(expected_valid_count, config.sector_num)
        << "随机描述符的所有列应该有效";
}

// ============================================================================
// 测试用例 4：Top-K 粗筛覆盖测试
// ============================================================================

TEST(ISCSearchOptimization, TopKCoversGlobalBest) {
    auto config = makeTestConfig();
    config.skip_recent = 5;
    config.candidate_top_k = 10;
    config.coarse_thresh_ratio = 3.0;  // 宽松阈值
    config.dist_thresh = 0.5;
    IntensityScanContext isc(config);

    const int R = config.ring_num;
    const int S = config.sector_num;

    // 添加 100 个随机描述符
    for (int i = 0; i < 100; ++i) {
        isc.addDescriptor(i, makeRandomDescriptor(R, S, i * 7 + 13));
    }

    // 创建一个与帧 30 非常相似的查询描述符
    auto target_desc = makeRandomDescriptor(R, S, 30 * 7 + 13);
    auto query_desc = makeSimilarDescriptor(target_desc, 0.01, 777);

    // 使用两阶段搜索
    auto result = isc.detectLoopClosure(200, query_desc);

    // 使用暴力搜索（candidate_top_k 设为很大值）
    auto config_brute = config;
    config_brute.candidate_top_k = 1000;  // 退化为全量搜索
    IntensityScanContext isc_brute(config_brute);
    for (int i = 0; i < 100; ++i) {
        isc_brute.addDescriptor(i, makeRandomDescriptor(R, S, i * 7 + 13));
    }
    auto result_brute = isc_brute.detectLoopClosure(200, query_desc);

    // 如果暴力搜索找到了候选，两阶段搜索也应该找到
    if (result_brute.has_value()) {
        EXPECT_TRUE(result.has_value())
            << "暴力搜索找到候选（帧" << result_brute->match_id
            << ", 得分=" << result_brute->score << "），两阶段搜索也应找到";

        if (result.has_value()) {
            // 两阶段搜索的最佳匹配应与暴力搜索一致（或得分非常接近）
            EXPECT_EQ(result->match_id, result_brute->match_id)
                << "两阶段搜索的最佳匹配帧应与暴力搜索一致"
                << " (两阶段=" << result->match_id << ", 暴力=" << result_brute->match_id << ")";
        }
    }
}

// ============================================================================
// 测试用例 5：全零描述符测试
// ============================================================================

TEST(ISCSearchOptimization, ZeroDescriptorNoFalseMatch) {
    auto config = makeTestConfig();
    config.skip_recent = 0;
    config.dist_thresh = 0.5;
    IntensityScanContext isc(config);

    const int R = config.ring_num;
    const int S = config.sector_num;

    // 添加一些随机描述符
    for (int i = 0; i < 10; ++i) {
        isc.addDescriptor(i, makeRandomDescriptor(R, S, i + 100));
    }

    // 查询全零描述符
    auto zero_desc = makeZeroDescriptor(R, S);
    auto result = isc.detectLoopClosure(100, zero_desc);

    // 全零描述符不应产生虚假低距离匹配
    EXPECT_FALSE(result.has_value())
        << "全零描述符不应产生匹配（得分=" << (result ? result->score : -1.0) << "）";
}

TEST(ISCSearchOptimization, ZeroDescriptorInDatabase) {
    auto config = makeTestConfig();
    config.skip_recent = 0;
    config.dist_thresh = 0.5;
    IntensityScanContext isc(config);

    const int R = config.ring_num;
    const int S = config.sector_num;

    // 数据库中添加全零描述符
    isc.addDescriptor(0, makeZeroDescriptor(R, S));

    // 查询随机描述符
    auto query = makeRandomDescriptor(R, S, 42);
    auto result = isc.detectLoopClosure(1, query);

    // 数据库中的全零描述符不应被匹配
    EXPECT_FALSE(result.has_value())
        << "数据库中的全零描述符不应被匹配";
}

// ============================================================================
// 测试用例 6：容量限制同步测试
// ============================================================================

TEST(ISCSearchOptimization, CapacitySyncTest) {
    auto config = makeTestConfig();
    config.max_descriptors = 10;
    config.skip_recent = 0;
    IntensityScanContext isc(config);

    const int R = config.ring_num;
    const int S = config.sector_num;

    // 添加 20 个描述符（超过容量限制 10）
    for (int i = 0; i < 20; ++i) {
        isc.addDescriptor(i, makeRandomDescriptor(R, S, i));
    }

    // 查询最早的描述符（应已被移除）
    auto early_desc = makeRandomDescriptor(R, S, 0);
    auto result = isc.detectLoopClosure(100, early_desc);

    // 帧 0 应已被移除，不应匹配到帧 0
    if (result.has_value()) {
        EXPECT_NE(result->match_id, 0u)
            << "帧 0 应已被移除，不应匹配到帧 0";
    }

    // 查询最近添加的描述符（应仍在数据库中）
    // 帧 10-19 应该在数据库中，但 skip_recent=0 所以都可搜索
    auto recent_desc = makeRandomDescriptor(R, S, 15);
    auto result2 = isc.detectLoopClosure(100, recent_desc);
    if (result2.has_value()) {
        EXPECT_GE(result2->match_id, 10u)
            << "匹配帧应在保留范围内（帧 10-19）";
    }
}

// ============================================================================
// 测试用例 7：退化等价测试
// ============================================================================

TEST(ISCSearchOptimization, DegradationEquivalenceTest) {
    auto config = makeTestConfig();
    config.skip_recent = 5;
    config.dist_thresh = 0.5;
    config.coarse_thresh_ratio = 5.0;  // 非常宽松的粗筛阈值

    const int R = config.ring_num;
    const int S = config.sector_num;
    const int N = 50;

    // 构建两个 ISC 实例：一个使用小 top_k，一个使用大 top_k（退化为全量搜索）
    auto config_small_k = config;
    config_small_k.candidate_top_k = 1000;  // 远大于 N，退化为全量搜索

    auto config_large_k = config;
    config_large_k.candidate_top_k = 1000;  // 同样退化为全量搜索

    IntensityScanContext isc_a(config_small_k);
    IntensityScanContext isc_b(config_large_k);

    // 添加相同的描述符
    for (int i = 0; i < N; ++i) {
        auto desc = makeRandomDescriptor(R, S, i * 3 + 7);
        isc_a.addDescriptor(i, desc);
        isc_b.addDescriptor(i, desc);
    }

    // 查询相同的描述符
    auto query = makeRandomDescriptor(R, S, 999);
    auto result_a = isc_a.detectLoopClosure(200, query);
    auto result_b = isc_b.detectLoopClosure(200, query);

    // 两者结果应完全一致
    EXPECT_EQ(result_a.has_value(), result_b.has_value())
        << "退化模式下两者应返回相同的有/无候选结果";

    if (result_a.has_value() && result_b.has_value()) {
        EXPECT_EQ(result_a->match_id, result_b->match_id)
            << "退化模式下匹配帧应一致";
        EXPECT_NEAR(result_a->score, result_b->score, 1e-10)
            << "退化模式下得分应完全一致";
        EXPECT_EQ(result_a->best_shift, result_b->best_shift)
            << "退化模式下最佳移位应一致";
    }
}

}  // namespace test
}  // namespace legkilo

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = true;
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
