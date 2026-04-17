# 回环检测模块设计文档

> **模块路径**: `legkilo/src/core/loop_closure/`
> **最后更新**: 2026-04-17

---

## 1. 总体架构

回环检测模块采用**异步后台线程**架构，与前端 ESKF 里程计解耦运行。前端通过线程安全队列推送关键帧数据，后台线程独立完成从场景描述、候选检索、几何验证到位姿图优化的完整流水线，最终将位姿修正量回传给前端消费。

### 1.1 模块组成

```
loop_closure/
├── loop_closure_handler.h/.cc   # 主控制器：组合所有子模块，管理后台线程和状态机
├── keyframe_manager.h/.cc       # 关键帧管理器：选帧、存储、位姿更新、滑动窗口
├── intensity_scan_context.h/.cc # ISC 场景描述符：生成、存储、两阶段回环候选检索
├── loop_gicp_verifier.h/.cc     # GICP 几何验证器：基于 small_gicp 的点云配准验证
└── pose_graph_optimizer.h/.cc   # 位姿图优化器：基于 GTSAM ISAM2 的增量位姿图优化
```

### 1.2 总体设计图

```mermaid
graph TB
    subgraph 前端线程
        ESKF[ESKF 里程计] -->|位姿 + 点云| PUSH[pushKeyframe]
        CONSUME[consumeCorrection] -->|delta_rot, delta_pos| ESKF
    end

    subgraph 回环后台线程
        PUSH -->|KeyframeInput 队列| LOOP_THREAD[loopDetectionThread]
        LOOP_THREAD --> FLUSH{has_pending_delta?<br/>correction consumed?}
        FLUSH -->|是| FLUSH_DEFERRED[flushDeferredOdomFactors]
        FLUSH --> PROCESS[processKeyframe]

        subgraph processKeyframe 流水线
            PROCESS --> S0[0. 边界帧状态管理]
            S0 --> S1[1. tryAddKeyframe<br/>关键帧准入]
            S1 -->|未通过| RETURN_EARLY[return]
            S1 -->|通过| S1_5[1.5 边界帧检测与诊断]
            S1_5 --> S2[2. 添加位姿图因子<br/>先验/里程计/暂缓]
            S2 --> S2_INVALID{is_invalid?}
            S2_INVALID -->|是| RETURN_INVALID[跳过 ISC 和回环<br/>return]
            S2_INVALID -->|否| S3[3. ISC 描述符生成<br/>多帧累积]
            S3 --> S3_5{冷却期?}
            S3_5 -->|是| RETURN_COOL[return]
            S3_5 -->|否| S4[4. ISC 回环候选检索]
            S4 -->|有候选| S5[5. 空间距离预筛选<br/>+ is_invalid 检查]
            S4 -->|无候选| S4_5[4.5 Proximity 邻近搜索]
            S4_5 -->|有候选| S5
            S5 --> VERIFY[executeLoopVerification]
        end

        subgraph executeLoopVerification
            VERIFY --> GICP[GICP 几何验证<br/>small_gicp<br/>双次配准 + 一致性校验<br/>+ yaw 偏差检查]
            GICP -->|失败| REJECT[拒绝]
            GICP -->|通过| PRECHECK[预检查修正量]
            PRECHECK -->|超阈值| REJECT
            PRECHECK -->|通过| ADD_LOOP[添加回环因子]
            ADD_LOOP --> OPTIMIZE[ISAM2 增量优化<br/>快照保存]
            OPTIMIZE --> SAFETY{正交化 + 行列式检查<br/>+ NaN/Inf 检查}
            SAFETY -->|异常| ROLLBACK[rollbackOptimization<br/>快照恢复回滚<br/>+ 回写旧位姿]
            SAFETY -->|通过| APPLY[回写优化位姿<br/>+ delta 补偿<br/>+ 设置边界帧信息]
            APPLY --> CORRECTION[生成 LoopCorrection<br/>供前端消费]
        end
    end

    CORRECTION -.->|correction_pending_| CONSUME

    subgraph 保存/可视化
        KFM_VIS[getAllKeyframePositions] -->|过滤 is_invalid| RVIZ[RViz 可视化]
        KFM_SAVE[getAllKeyframes] -->|过滤 is_invalid| PLY[PLY/轨迹保存]
    end

    style RETURN_INVALID fill:#f66,stroke:#333
    style ROLLBACK fill:#f96,stroke:#333
    style APPLY fill:#6f6,stroke:#333
    style CORRECTION fill:#6cf,stroke:#333
```

---

## 2. 子模块详细设计

### 2.1 LoopClosureHandler — 主控制器

**职责**: 组合所有子模块，管理后台线程生命周期，协调跨线程状态同步。

**关键数据结构**:

| 结构体 | 用途 |
|--------|------|
| `KeyframeInput` | 前端推送的帧数据，含 `needs_delta_correction` 快照标志 |
| `LoopCorrection` | 回环修正量（delta_rot, delta_pos），供前端 ESKF 消费 |
| `LoopEdge` / `LoopEdgeWithPose` | 回环边信息，用于可视化 |
| `DeferredOdomFactor` | 暂缓的里程计因子，含坐标系标记和噪声放松倍数 |

**线程模型**:

```
┌─────────────────────┐     ┌──────────────────────────────┐
│     前端线程         │     │       回环后台线程             │
│                     │     │                              │
│  pushKeyframe() ────┼──→──┤  loopDetectionThread()       │
│  (写入 input_queue_) │     │    ├─ flushDeferredOdomFactors│
│                     │     │    └─ processKeyframe()      │
│  consumeCorrection()│←──←─┤     └─ executeLoopVerification│
│  (读取 pending_     │     │                              │
│   correction_)      │     │                              │
└─────────────────────┘     └──────────────────────────────┘

锁策略:
  queue_mutex_      — 保护 input_queue_（std::mutex）
  correction_mutex_ — 保护 pending_correction_（std::mutex）
  edges_mutex_      — 保护 loop_edges_（std::mutex）
  correction_pending_ — 跨线程标志位（std::atomic<bool>）
  has_pending_delta_  — 仅回环线程读写，无需加锁
```

### 2.2 KeyframeManager — 关键帧管理器

**职责**: 根据运动量（平移 + 旋转）自动选择关键帧，管理关键帧生命周期。

**核心机制**:

- **选帧策略**: 与上一关键帧比较平移距离和旋转角度，超过阈值才选为关键帧
- **O(1) 查找**: 利用 ID 单调递增 + deque 连续存储，通过 `id - front().id` 直接定位
- **滑动窗口**: 超过 `max_keyframes` 时移除最早的关键帧
- **位姿更新**: `updateKeyframePose()` 同时重建 `cloud_world`（从 `cloud_local` + 新位姿）
- **无效帧标记**: `markKeyframeInvalid()` 标记边界帧补偿失败的帧，保存和可视化时跳过
- **Delta 补偿**: `applyDeltaCorrection()` 对未被优化覆盖的新帧执行左乘修正
- **邻近帧查询**: `getNearbyKeyframes()` 获取指定帧前后各 N 帧，供 GICP Dense 模式使用
- **邻近搜索**: `findNearestKeyframe()` 基于 ID 的跳过语义，与 ISC 通道一致

**数据结构**:

```cpp
struct Keyframe {
    size_t id;                    // 唯一 ID（单调递增）
    double timestamp;             // 时间戳
    Eigen::Isometry3d pose;       // 世界坐标系位姿
    CloudPtr cloud_world;         // 世界坐标系点云（可重建）
    CloudPtr cloud_local;         // IMU/body 局部坐标系点云（不变）
    CloudPtr cloud_raw_local;     // 未降采样原始点云（可选，地形提取用）
    bool is_invalid;              // 无效帧标记
};
```

### 2.3 IntensityScanContext (ISC) — 场景描述符

**职责**: 利用点云的几何高度和反射强度信息生成极坐标描述符，实现旋转不变的场景识别。

**算法流程**:

```
输入点云 (body 坐标系)
    │
    ▼
极坐标投影 (ring × sector)
    │
    ├─ 高度通道: 每个 bin 取最大 z 值 → 归一化到 [-1, 1]
    └─ 强度通道: 每个 bin 取平均 intensity → 归一化到 [0, 1]
    │
    ▼
ISCDescriptor { height_context, intensity_context }
    │
    ▼
预计算缓存 ISCDescriptorCache
    ├─ ring_key: 按行均值 → R 维紧凑特征（粗筛用）
    ├─ col_norms: 按列 L2 范数（精匹配加速用）
    └─ valid_col_mask: 有效列掩码
```

**两阶段检索**:

| 阶段 | 方法 | 复杂度 | 说明 |
|------|------|--------|------|
| 粗筛 | ring_key 余弦距离 | O(N×R) | OpenMP 并行，保留 Top-K 候选 |
| 精匹配 | 列移位余弦距离 | O(K×S²) | 遍历 S 种移位量，实现旋转不变性 |

**多帧累积**: 针对 Livox MID360 非重复扫描的稀疏性问题，将最近 `isc_accumulate_frames` 帧的点云变换到当前帧 body 坐标系下累积，提高描述符填充率。

**距离计算公式**:
```
distance = height_weight × cosine_dist(height) + (1 - height_weight) × cosine_dist(intensity)
```

**列移位距离计算**: `columnShiftDistance()` 同时考虑两个描述符各自的有效列掩码（`valid_mask1` 和 `valid_mask2`），正确处理两个描述符有效列不同的情况。

### 2.4 LoopGicpVerifier — GICP 几何验证器

**职责**: 对回环候选帧对进行精确的点云配准验证，过滤 ISC 误检。

**基于**: `small_gicp` 库（高性能 GICP 实现）

**验证流程**:

```
输入: target_cloud (历史帧/Dense多帧合并), source_cloud (当前帧), init_guess
    │
    ▼
预处理: voxel 降采样 + KD-Tree 构建 + 协方差估计
    │  （Dense 模式下 target 已预降采样，跳过内部降采样）
    │
    ▼
配准尝试1: 使用 ISC yaw + 里程计相对平移作为初始猜测
    │
    ▼
配准尝试2: 使用单位矩阵/仅平移猜测作为初始猜测（回退策略）
    │
    ▼
选择最优结果（优先 inliers 更多的，含骤降保护）
    │
    ▼
通过条件: converged
         && inliers >= min_inliers
         && fitness < fitness_thresh
         && overlap_ratio >= min_overlap_ratio
    │
    ▼
输出: T_target_source, information (Hessian), fitness_score,
      overlap_ratio, used_identity_guess
```

**Sparse-to-Dense 模式**: 当 `dense_enable=true` 时，合并候选帧前后 `dense_nearby_frames` 帧的点云为稠密 target，提高配准内点数，适配 Livox MID360 单帧稀疏的特性。

**关键参数** (当前配置):

| 参数 | 值 | 说明 |
|------|-----|------|
| `min_inliers` | 500 | 最小内点数 |
| `min_registration_points` | 300 | 尝试配准的最低有效点数（与 min_inliers 解耦） |
| `fitness_thresh` | 0.15 | fitness score 上限 |
| `max_corr_dist` | 0.3 m | 最大对应点距离 |
| `ds_resolution` | 0.2 m | 预处理降采样分辨率 |
| `min_overlap_ratio` | 0.4 | 最小重叠率（inliers / 降采样后 source 点数） |
| `dense_enable` | true | Sparse-to-Dense 模式开关 |
| `dense_nearby_frames` | 4 | Dense 模式候选帧前后各取的邻近帧数 |

### 2.5 PoseGraphOptimizer — 位姿图优化器

**职责**: 使用 GTSAM ISAM2 增量优化器维护位姿图，支持里程计因子和回环因子。

**因子类型**:

```
位姿图结构:

  x0 ──odom── x1 ──odom── x2 ──odom── ... ──odom── xN
  │                                                  │
  └──────────────── loop factor ─────────────────────┘
  │
  prior

因子类型:
  ● PriorFactor<Pose3>     — 第一帧先验约束
  ● BetweenFactor<Pose3>   — 里程计因子（相邻帧相对位姿）
  ● BetweenFactor<Pose3>   — 回环因子（GICP 相对变换 + 信息矩阵）
```

**持久化记录**:

| 数据结构 | 用途 |
|----------|------|
| `odom_factor_pairs_` | 已添加的里程计因子对 `(from_id, to_id)`，供重建时使用 |
| `accepted_loop_factors_` | 已接受的回环因子记录 `(from_id, to_id, T_from_to, information)`，供重建时使用 |

**安全机制**:

- **快照恢复**: `rollbackToSnapshot()` 使用优化前保存的精确快照重建 ISAM2，避免反算里程计因子的累积误差
  - 步骤 4 中包含**防御性断言**：通过 `dynamic_cast` 验证快照增量因子图的最后一个因子确实是 `BetweenFactor<Pose3>`（回环因子），验证失败时输出 WARNING 日志但不中断恢复流程
- **因子移除**: `removeLastLoopFactor()` 通过 ISAM2 的 `removeFactorIndices` 从贝叶斯树中移除被拒绝的回环因子
- **估计覆盖**: `overrideEstimates()` 在安全阀触发时将 ISAM2 内部估计回滚到优化前，支持 `force_rebuild` 参数触发 ISAM2 重建以同步线性化点
- **噪声放松**: 边界帧因子支持 `noise_scale` 倍数，降低不确定约束的影响力
- **信息矩阵异常回退**: `toNoiseModel()` 对 NaN/Inf、不可逆、非正定的信息矩阵使用可配置的 `fallback_noise_sigmas` 回退噪声模型
- **清除回环因子**: `clearLoopFactorsAndRebuild()` 清除所有历史回环因子并重建 ISAM2，用于历史回环因子累积导致全局异常时

**三级重建回退策略**:

```
optimize() 连续失败 N 次
    │
    ▼
rebuildISAM2() — 使用 current_estimates_ + odom_factor_pairs_ + accepted_loop_factors_ 全量重建
    │  ├─ 过滤孤立变量（无里程计因子连接的帧）
    │  └─ 保留历史回环因子约束
    │
    ├─ 成功 → 恢复正常
    │
    └─ 失败 ▼
minimalRebuildISAM2(100) — 仅使用最后 100 个里程计因子对构建短链因子图
    │  ├─ 截断 odom_factor_pairs_（仅保留最近部分）
    │  └─ 截断 accepted_loop_factors_（仅保留两端帧 ID 都在最近帧范围内的回环因子）
    │
    ├─ 成功 → 部分恢复
    └─ 失败 ▼
resetISAM2() — 创建全新空 ISAM2，仅保留最后一帧作为先验
    │  ├─ 清空 odom_factor_pairs_ 和 accepted_loop_factors_
    │  └─ 设置 is_reset_ 标志通知上层重置相关状态
    │
    ├─ 成功 → 历史数据丢失，从头开始
    └─ 失败 → 进入降级模式（仅添加因子不执行优化）
```

**ISAM2 快照机制**:

```cpp
struct ISAM2Snapshot {
    gtsam::Values current_estimates;          // 优化前的估计值深拷贝
    gtsam::NonlinearFactorGraph graph;        // 待注入的增量因子图深拷贝
    gtsam::Values initial_values;             // 待注入的初始值深拷贝
    size_t total_factor_count = 0;            // 全局因子计数器
    int64_t last_loop_factor_index = -1;      // 最近回环因子索引
    size_t accepted_loop_factors_size = 0;    // 回环因子列表大小（回滚时截断）
    size_t odom_factor_pairs_size = 0;        // 里程计因子对列表大小（回滚时截断）
    bool valid = false;                       // 快照有效性标志
};
```

快照仅在存在回环因子的 `optimize()` 调用前保存（`isam2_->update()` 之前），避免每帧拷贝开销。

---

## 3. 关键帧处理流水线 (processKeyframe)

```mermaid
flowchart TD
    START([帧入队]) --> S0[步骤0: 边界帧状态管理<br/>超时检查 / 过期清除]
    S0 --> S0_5[步骤0.5: 判断是否边界帧<br/>预计算 prev_pose_before_correction<br/>精确查找 boundary_old_poses_]
    S0_5 --> S0_6[步骤0.6: 更新多帧累积缓冲区]
    S0_6 --> S1[步骤1: tryAddKeyframe<br/>运动量准入检查]
    S1 -->|未通过| RET1([return])
    S1 -->|通过 → kf_id| S1_5[步骤1.5: 边界帧检测诊断<br/>clearBoundaryInfo]
    S1_5 --> S2_0[步骤2.0: Delta 补偿<br/>needs_delta_correction?]
    S2_0 --> S2[步骤2: 添加位姿图因子]
    S2 --> S2_CHECK{is_invalid?}
    S2_CHECK -->|是| RET_INV([跳过 ISC/回环<br/>return])
    S2_CHECK -->|否| S3[步骤3: ISC 描述符生成<br/>多帧累积 + 体素降采样]
    S3 --> S3_5{冷却期?}
    S3_5 -->|是| RET_COOL([addDescriptor<br/>return])
    S3_5 -->|否| S4[步骤4: ISC 候选检索]
    S4 -->|有候选| S5[步骤5: 去重 + is_invalid检查<br/>+ 空间距离预筛选]
    S4 -->|无候选| S4_5[步骤4.5: Proximity 邻近搜索]
    S4_5 --> S5
    S5 --> EXEC[executeLoopVerification]
```

---

## 4. 双通道回环候选检索

系统采用 **ISC 外观匹配 + Proximity 空间邻近** 双通道策略检索回环候选：

```
                    ┌─────────────────────┐
                    │   当前关键帧 (query)  │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │  ISC 两阶段检索      │
                    │  粗筛(ring_key) →    │
                    │  精匹配(列移位)      │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
              ┌─────┤  ISC 找到候选？      ├─────┐
              │ 是  └─────────────────────┘  否  │
              │                                   │
    ┌─────────▼─────────┐           ┌─────────────▼──────────┐
    │ ISC 候选验证流程    │           │ Proximity 邻近搜索      │
    │ ● 去重检查         │           │ ● findNearestKeyframe  │
    │ ● is_invalid 检查  │           │ ● 跳过 is_invalid 帧   │
    │ ● 空间距离预筛选    │           │ ● 空间距离预筛选        │
    └─────────┬─────────┘           └─────────────┬──────────┘
              │                                   │
              └──────────────┬────────────────────┘
                             │
                  ┌──────────▼──────────┐
                  │ executeLoopVerification │
                  │ (GICP + ISAM2 优化)    │
                  └────────────────────────┘
```

**ISC 通道**: 基于场景外观相似度，适用于轨迹重访场景（如回到起点）
**Proximity 通道**: 基于空间距离，适用于长程漂移修正（轨迹渐近但未完全重合）

---

## 5. GICP 几何验证与后检查流水线

### 5.1 GICP 双次配准策略

```
配准尝试1: ISC yaw + 里程计相对平移 作为初始猜测
    │
    ├─ 成功 → 记录 result1
    └─ 失败 → 记录 result1 (fail)
    │
    ▼
配准尝试2: 单位矩阵/仅平移猜测 作为初始猜测（回退策略）
    │
    ├─ 成功 → 记录 result2
    └─ 失败 → 记录 result2 (fail)
    │
    ▼
选择最优结果:
    ├─ 两次都成功 → 选 inliers 更多的（含骤降保护）
    ├─ 仅一次成功 → 选成功的那次
    └─ 两次都失败 → 验证失败
```

### 5.2 GICP 后检查链

GICP 配准通过后，在添加回环因子前执行以下检查：

| 检查 | 条件 | 说明 |
|------|------|------|
| **一致性校验** | `T_trans_norm / spatial_distance < consistency_ratio_thresh` 且 `spatial_distance > min_dist_for_consistency_check` | 防止 GICP 收敛到零平移局部最优 |
| **yaw 偏差检查** | `|gicp_yaw - init_guess_yaw| > max_yaw_deviation` | 防止 GICP 收敛到旋转方向错误的解 |
| **预检查修正量** | `estimated_correction > precheck_thresh`（`precheck_thresh = effective_max_correction_dist × 1.2`，若 `used_identity_guess` 则 `effective_max_correction_dist` 先乘以 0.5） | 防止明显错误的回环因子进入 ISAM2 |

---

## 6. 边界帧处理机制

### 6.1 问题背景

当回环优化成功后，ISAM2 更新了历史帧位姿，同时生成 delta 修正量供前端 ESKF 消费。在 delta 被消费之前的"窗口期"内，新入队的帧位姿来自未修正的 ESKF，与已优化的历史帧存在坐标系不一致。

```
时间线:
  ──────────────────────────────────────────────────────→
  │                    │              │              │
  回环优化完成         帧A入队         前端消费delta    帧B入队
  (delta生成)         (旧坐标系)      (ESKF修正)      (新坐标系)
  │                    │              │              │
  ├── 窗口期 ──────────┤              │              │
  │ needs_delta_correction=true       │              │
  │                                   │              │
  │                                   ├── 窗口期后 ──┤
  │                                   │ needs_delta_correction=false
```

### 6.2 三种坐标系场景

边界帧的里程计因子 `from_pose → to_pose` 必须在同一坐标系中计算：

| 场景 | 条件 | from_pose | to_pose | 说明 |
|------|------|-----------|---------|------|
| **A** | `needs_delta_correction=false` | `prev_kf->pose` (ISAM2优化后) | `input.pose` (ESKF修正后) | 两者均在新坐标系 |
| **B** | `needs_delta_correction=true` 且 `prev_kf==query_id` | `boundary_query_old_pose_` (优化前旧位姿) | `input.pose` (ESKF原始) | 两者均在旧坐标系，精确匹配 |
| **C** | `needs_delta_correction=true` 且 `prev_kf≠query_id` | 优先从 `boundary_old_poses_` 精确查找；回退到 `boundary_delta_⁻¹ × prev_kf->pose` (近似) | `input.pose` (ESKF原始) | 两者均在旧坐标系 |

**场景 C 精确查找机制**: `boundary_old_poses_` 存储 ISAM2 优化覆盖范围内所有帧在优化前的旧位姿 `(id -> old_pose)`。场景 C 优先从此映射中精确查找 `prev_kf` 的旧位姿，消除了 delta 均匀性假设带来的误差。仅当 `prev_kf` 不在优化覆盖范围内时，才回退到近似公式。

### 6.3 边界帧状态变量生命周期

```
executeLoopVerification() 成功:
  ├─ 设置 has_boundary_info_ = true
  ├─ 设置 last_optimized_kf_id_ = max_optimized_id
  ├─ 保存 boundary_delta_ = delta
  ├─ 保存 boundary_query_old_pose_ = latest_old_pose
  ├─ 保存 boundary_query_id_ = query_id
  ├─ 保存 boundary_old_poses_ = old_poses（所有被优化帧的旧位姿）
  └─ 重置 boundary_frame_counter_ = 0

processKeyframe() 边界帧成功处理:
  └─ clearBoundaryInfo() 清除所有上述变量

安全机制:
  ├─ 超时清除: boundary_frame_counter_ > 20 → 强制清除
  └─ 过期清除: last_keyframe_id_ > last_optimized_kf_id_ → 清除
```

### 6.4 异常帧处理

当边界帧补偿失败（相对平移超过 `boundary_fail_thresh`）时：

```
checkBoundaryCompensationFailure():
  ├─ 计算阈值: keyframe_dist_thresh × boundary_fail_multiplier
  ├─ 检测: rel_trans > boundary_fail_thresh ?
  │   ├─ 是 → markKeyframeInvalid(to_id)
  │   │       ensureInitialValue(to_id, to_pose)
  │   │       return true (跳过因子)
  │   └─ 否 → return false (正常)
  │
  └─ 调用路径:
      ├─ 暂缓路径 (processKeyframe, has_pending_delta_=true)
      ├─ 直接路径 (processKeyframe, has_pending_delta_=false)
      └─ flush 路径 (flushDeferredOdomFactors)
```

**异常帧的影响隔离**:

| 环节 | 处理方式 |
|------|---------| 
| ISC 描述符 | 不生成、不添加到数据库（早期 return） |
| 回环候选检索 | 不作为查询帧；匹配帧检查 `is_invalid` 后拒绝 |
| 邻近搜索 | `findNearestKeyframe()` 跳过 `is_invalid` 帧 |
| 里程计因子 | 跳过，`last_keyframe_id_` 不更新，后续帧自动跨帧连接 |
| 可视化 | `getAllKeyframePositions()` 过滤 `is_invalid` 帧 |
| 保存 | PLY/轨迹/地形保存时跳过 `is_invalid` 帧 |

---

## 7. 暂缓因子机制

### 7.1 设计动机

回环优化后，delta 修正量需要等待前端 ESKF 消费。在此期间新到达的帧的位姿可能处于旧坐标系或新坐标系（取决于 `needs_delta_correction`），直接添加里程计因子可能导致坐标系不一致。

### 7.2 暂缓与刷新流程

```
processKeyframe() 中:
  if has_pending_delta_:
      → 将里程计因子存入 deferred_odom_factors_（记录 from_pose, to_pose, needs_delta_correction）

loopDetectionThread() 主循环中:
  if has_pending_delta_ && !correction_pending_:
      → flushDeferredOdomFactors()
      → 清除 has_pending_delta_

flushDeferredOdomFactors() 中:
  for each deferred factor:
      if needs_delta_correction:
          initial_value = pending_delta_ × to_pose  (修正到新坐标系)
      else:
          initial_value = to_pose  (已在新坐标系)
      addOdomFactor(from_id, to_id, from_pose, to_pose, initial_value, noise_scale)
```

### 7.3 `needs_delta_correction` 快照机制

```
前端线程:                          回环线程:
  pushKeyframe()                    processKeyframe()
    │                                 │
    ├─ 读取 correction_pending_       ├─ 读取 input.needs_delta_correction
    │  (atomic snapshot)              │  (入队时的快照值)
    ├─ 存入 input.needs_delta_        │
    │  correction                     │
    │                                 │
    ▼                                 ▼
  消除了竞态窗口：快照值在入队时确定，不受后续 consumeCorrection() 影响
```

---

## 8. 安全阀与回滚机制

### 8.1 三级安全检查

```
executeLoopVerification():

  Level 1: 预检查（添加因子前）
    estimated_correction > precheck_thresh ?
    （precheck_thresh = effective_max_correction_dist × 1.2，
     若 used_identity_guess 则 effective_max_correction_dist 先乘以 0.5）
    → 直接拒绝，不添加因子到 ISAM2

  Level 2: 正交化 + 行列式安全阀（优化后）
    delta_rot 通过四元数归一化确保严格正交
    正交化后行列式偏离 1.0 超过 1e-6 ?
    → rollbackOptimization() 回滚 + 拒绝修正量

  Level 3: NaN/Inf 安全阀（优化后）
    !delta_rot.allFinite() || !delta_pos.allFinite() ?
    → rollbackOptimization() 回滚 + 拒绝修正量
```

**设计理由**: GICP 几何验证（inliers + fitness + overlap 三指标 + 双次配准 + 一致性校验 + yaw 偏差检查）已足够全面，优化后仅需正交化/行列式/NaN/Inf 检查作为数值安全的最后防线。

### 8.2 回滚操作

```
rollbackOptimization() — 安全阀回滚统一辅助方法:

  1. 尝试快照恢复: pose_graph_->rollbackToSnapshot()
     ├─ 成功 → 精确恢复到优化前状态（零累积误差）
     └─ 失败 → 回退到旧方案:
         ├─ removeLastLoopFactor() 从 ISAM2 移除回环因子
         ├─ overrideEstimates(old_poses, force_rebuild=true) 覆盖估计 + 重建 ISAM2
         └─ 检查 isReset() 标志，必要时重置回环计数器

  2. 回滚 KeyframeManager 位姿:
     for each (id, old_pose) in old_poses:
         keyframe_manager_->updateKeyframePose(id, old_pose)

  3. 设置 safety_valve_triggered_ = true（重启帧机制标志）
```

### 8.3 雪崩防护机制

安全阀触发回滚后，若队列积压导致大量帧被丢弃，后续帧与 `last_keyframe_id_` 指向的帧之间可能存在不可消除的系统性偏差，导致所有后续帧的里程计因子相对平移持续超过 `error_thresh`，形成**雪崩效应**（所有帧永久被标记为无效）。

系统提供两层防护机制：

```
非边界帧里程计因子异常检测:
  if odom_rel_trans > error_thresh:
      │
      ├─ 检查1: consecutive_skip_count_ >= max_consecutive_skip ?
      │   → 是: 强制接纳（放松噪声模型），重置计数器
      │
      ├─ 检查2: 跨帧跳过帧数 >= max_skip_frames ?
      │   → 是: 无条件强制接纳（放松噪声模型）
      │
      └─ 两者均否: 正常拒绝，递增 consecutive_skip_count_，标记无效帧

强制接纳时:
  noise_scale = max(1.0, odom_rel_trans / warn_thresh)
  → 使用放松噪声模型添加里程计因子，降低约束力但保持图连通性
```

### 8.4 重启帧机制

安全阀触发回滚后，若检测到队列积压丢帧（`kf_id - last_keyframe_id_ > 1`），系统将当前帧视为"重启帧"，为其添加先验因子（而非里程计因子），避免与远古帧建立不合理的跨帧约束。

```
processKeyframe() 中:
  if safety_valve_triggered_ == true:
      │
      ├─ kf_id - last_keyframe_id_ > 1 （存在丢帧）:
      │   → 添加先验因子 addPriorFactor(kf_id, input.pose)
      │   → 更新 last_keyframe_id_ = kf_id
      │   → 重置 safety_valve_triggered_ = false
      │   → 重置 consecutive_skip_count_ = 0
      │   → 跳过里程计因子逻辑，直接进入 ISC 描述符生成
      │
      └─ kf_id == last_keyframe_id_ + 1 （帧连续，无丢帧）:
          → 重置 safety_valve_triggered_ = false
          → 按正常流程处理里程计因子
```

**设计意图**: 先验因子为当前帧提供绝对位姿约束，使其成为位姿图中的新"锚点"，后续帧可以正常与其建立里程计因子，从而彻底打破雪崩循环。

---

## 9. 配置参数参考

### 9.1 关键帧管理

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `keyframe_dist_thresh` | 0.5 m | 关键帧平移距离阈值 |
| `keyframe_angle_thresh` | 0.3 rad | 关键帧旋转角度阈值 |
| `max_keyframes` | 10000 | 最大关键帧数量（滑动窗口） |
| `keyframe_cloud_voxel_size` | 0.2 m | 关键帧点云降采样分辨率 |

### 9.2 ISC 描述符

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `isc_ring_num` | 20 | 极坐标环数（MID360 适配） |
| `isc_sector_num` | 60 | 极坐标扇区数 |
| `isc_max_range` | 15.0 m | 最大距离 |
| `isc_dist_thresh` | 0.15 | 相似度阈值（越小越严格） |
| `loop_skip_recent` | 40 | 跳过最近帧数 |
| `isc_height_weight` | 0.7 | 高度通道权重 |
| `isc_min_valid_col_percent` | 30 | 有效列最低占比（%） |
| `isc_accumulate_frames` | 5 | 多帧累积帧数 |
| `isc_candidate_top_k` | 10 | 粗筛 Top-K 候选数 |
| `isc_coarse_thresh_ratio` | 2.0 | 粗筛宽松阈值倍率 |
| `isc_num_threads` | 4 | OpenMP 并行线程数 |

### 9.3 GICP 几何验证

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `loop_gicp_min_inliers` | 500 | 最小内点数 |
| `loop_gicp_min_registration_points` | 300 | 尝试配准的最低有效点数（与 min_inliers 解耦） |
| `loop_gicp_fitness_thresh` | 0.15 | fitness score 阈值 |
| `loop_gicp_max_corr_dist` | 0.3 m | 最大对应点距离 |
| `loop_gicp_min_overlap_ratio` | 0.4 | 最小重叠率阈值（inliers / 降采样后 source 点数） |
| `loop_gicp_max_iterations` | 30 | 最大迭代次数 |
| `loop_gicp_num_threads` | 4 | 线程数 |
| `loop_gicp_ds_resolution` | 0.2 m | 预处理降采样分辨率 |
| `loop_gicp_dense_enable` | true | Sparse-to-Dense 模式开关 |
| `loop_gicp_dense_nearby_frames` | 4 | Dense 模式候选帧前后各取的邻近帧数 |

### 9.4 GICP 后检查

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `consistency_ratio_thresh` | 0.3 | 一致性校验比率阈值（T_trans_norm / spatial_distance） |
| `min_dist_for_consistency_check` | 1.0 m | 帧间空间距离低于此值时跳过一致性校验 |
| `loop_max_yaw_deviation` | 40.0° | 配准结果与初始猜测的最大 yaw 偏差 |

### 9.5 位姿图优化与安全检查

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `loop_max_correction_dist` | 10.0 m | ISC 回环预检查阈值（预估修正量超过此值×1.2 时拒绝添加因子） |
| `loop_candidate_max_dist` | 15.0 m | 候选帧空间距离阈值 |
| `loop_cooldown_frames` | 20 | 连续回环冷却帧数 |
| `boundary_fail_multiplier` | 2.0 | 边界帧补偿失败阈值倍数（推荐 2.0~8.0） |
| `odom_error_multiplier` | 5.0 | 非边界帧严重异常阈值倍数（error_thresh = keyframe_dist_thresh × 此值，必须 > 1.0） |
| `max_consecutive_skip` | 2 | 连续跳过计数器触发强制接纳的阈值（达到此次数后强制接纳当前帧，防止雪崩） |
| `max_skip_frames` | 3 | 跨帧因子跳过帧数硬上限（超过此帧数无条件强制接纳，兜底保护） |
| `loop_pg_fallback_noise_sigmas` | [0.05, 0.05, 0.05, 0.1, 0.1, 0.1] | 信息矩阵异常时的回退噪声模型 sigma |

### 9.6 邻近轨迹回环 (Proximity)

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `proximity_loop_enable` | true | 邻近回环开关 |
| `proximity_search_radius` | 10.0 m | 邻近搜索半径 |
| `proximity_max_correction_dist` | 15.0 m | 邻近回环预检查阈值（比 ISC 宽松） |

---

## 10. 文件依赖关系

```mermaid
graph LR
    LCH[loop_closure_handler] --> KFM[keyframe_manager]
    LCH --> ISC[intensity_scan_context]
    LCH --> GICP[loop_gicp_verifier]
    LCH --> PGO[pose_graph_optimizer]

    KFM --> PCL[pcl_types.h]
    ISC --> PCL
    GICP --> PCL
    GICP --> SG[small_gicp]
    PGO --> GTSAM[gtsam::ISAM2]

    LCH --> TIMER[timer_utils.hpp]

    style LCH fill:#4af,stroke:#333,color:#fff
    style KFM fill:#6c6,stroke:#333
    style ISC fill:#f96,stroke:#333
    style GICP fill:#c6f,stroke:#333
    style PGO fill:#fc6,stroke:#333
```

**外部依赖**:
- **Eigen**: 线性代数、位姿变换
- **PCL**: 点云数据结构、体素降采样
- **small_gicp**: 高性能 GICP 点云配准
- **GTSAM**: ISAM2 增量位姿图优化（条件编译 `HAS_GTSAM`）
- **glog**: 日志系统
- **OpenMP**: ISC 粗筛阶段并行加速（可选）
