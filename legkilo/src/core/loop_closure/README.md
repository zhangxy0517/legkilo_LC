# 回环检测模块设计文档

> **模块路径**: `legkilo/src/core/loop_closure/`
> **最后更新**: 2026-04-10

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
            VERIFY --> GICP[GICP 几何验证<br/>small_gicp]
            GICP -->|失败| REJECT[拒绝]
            GICP -->|通过| PRECHECK[预检查修正量]
            PRECHECK -->|超阈值| REJECT
            PRECHECK -->|通过| ADD_LOOP[添加回环因子]
            ADD_LOOP --> OPTIMIZE[ISAM2 增量优化]
            OPTIMIZE --> SAFETY{安全阀检查<br/>max_correction}
            SAFETY -->|超阈值| ROLLBACK[回滚位姿 +<br/>移除因子 +<br/>覆盖 ISAM2 估计]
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

### 2.4 LoopGicpVerifier — GICP 几何验证器

**职责**: 对回环候选帧对进行精确的点云配准验证，过滤 ISC 误检。

**基于**: `small_gicp` 库（高性能 GICP 实现）

**验证流程**:

```
输入: target_cloud (历史帧), source_cloud (当前帧), init_guess
    │
    ▼
预处理: voxel 降采样 + KD-Tree 构建 + 协方差估计
    │
    ▼
配准尝试1: 使用 ISC yaw + 里程计相对平移作为初始猜测
    │
    ▼
配准尝试2: 使用单位矩阵作为初始猜测（回退策略）
    │
    ▼
选择最优结果（优先 inliers 更多的，含骤降保护）
    │
    ▼
通过条件: converged && inliers >= min_inliers && fitness < fitness_thresh
    │
    ▼
输出: T_target_source, information (Hessian), fitness_score
```

**关键参数** (当前配置):

| 参数 | 值 | 说明 |
|------|-----|------|
| `min_inliers` | 900 | 最小内点数（严格，确保高质量匹配） |
| `fitness_thresh` | 0.15 | fitness score 上限 |
| `max_corr_dist` | 0.1m | 最大对应点距离 |
| `ds_resolution` | 0.2m | 预处理降采样分辨率 |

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

**安全机制**:

- **因子移除**: `removeLastLoopFactor()` 通过 ISAM2 的 `removeFactorIndices` 从贝叶斯树中移除被拒绝的回环因子
- **估计覆盖**: `overrideEstimates()` 在安全阀触发时将 ISAM2 内部估计回滚到优化前
- **噪声放松**: 边界帧因子支持 `noise_scale` 倍数，降低不确定约束的影响力

---

## 3. 关键帧处理流水线 (processKeyframe)

```mermaid
flowchart TD
    START([帧入队]) --> S0[步骤0: 边界帧状态管理<br/>超时检查 / 过期清除]
    S0 --> S0_5[步骤0.5: 判断是否边界帧<br/>预计算 prev_pose_before_correction]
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

## 5. 边界帧处理机制

### 5.1 问题背景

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

### 5.2 三种坐标系场景

边界帧的里程计因子 `from_pose → to_pose` 必须在同一坐标系中计算：

| 场景 | 条件 | from_pose | to_pose | 说明 |
|------|------|-----------|---------|------|
| **A** | `needs_delta_correction=false` | `prev_kf->pose` (ISAM2优化后) | `input.pose` (ESKF修正后) | 两者均在新坐标系 |
| **B** | `needs_delta_correction=true` 且 `prev_kf==query_id` | `boundary_query_old_pose_` (优化前旧位姿) | `input.pose` (ESKF原始) | 两者均在旧坐标系，精确匹配 |
| **C** | `needs_delta_correction=true` 且 `prev_kf≠query_id` | `boundary_delta_⁻¹ × prev_kf->pose` (近似) | `input.pose` (ESKF原始) | 两者均在旧坐标系，delta 均匀性假设 |

### 5.3 边界帧状态变量生命周期

```
executeLoopVerification() 成功:
  ├─ 设置 has_boundary_info_ = true
  ├─ 设置 last_optimized_kf_id_ = max_optimized_id
  ├─ 保存 boundary_delta_ = delta
  ├─ 保存 boundary_query_old_pose_ = latest_old_pose
  ├─ 保存 boundary_query_id_ = query_id
  └─ 重置 boundary_frame_counter_ = 0

processKeyframe() 边界帧成功处理:
  └─ clearBoundaryInfo() 清除所有上述变量

安全机制:
  ├─ 超时清除: boundary_frame_counter_ > 20 → 强制清除
  └─ 过期清除: last_keyframe_id_ > last_optimized_kf_id_ → 清除
```

### 5.4 异常帧处理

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

## 6. 暂缓因子机制

### 6.1 设计动机

回环优化后，delta 修正量需要等待前端 ESKF 消费。在此期间新到达的帧的位姿可能处于旧坐标系或新坐标系（取决于 `needs_delta_correction`），直接添加里程计因子可能导致坐标系不一致。

### 6.2 暂缓与刷新流程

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

### 6.3 `needs_delta_correction` 快照机制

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

## 7. 安全阀与回滚机制

### 7.1 三级安全检查

```
executeLoopVerification():

  Level 1: 预检查（添加因子前）
    estimated_correction > max_correction_dist × 1.2 ?
    → 直接拒绝，不添加因子到 ISAM2

  Level 2: delta_pos 安全阀（优化后）
    delta_pos.norm() > max_correction_dist ?
    → 回滚位姿 + 移除因子 + 覆盖 ISAM2 估计

  Level 3: max_correction 安全阀（优化后）
    max_correction > max_correction_dist ?
    → 回滚位姿 + 移除因子 + 覆盖 ISAM2 估计
```

### 7.2 回滚操作

```
安全阀触发时的完整回滚流程:
  1. KeyframeManager: 用 old_poses 恢复所有被优化帧的位姿
  2. PoseGraphOptimizer: removeLastLoopFactor() 从 ISAM2 移除回环因子
  3. PoseGraphOptimizer: overrideEstimates(old_poses) 覆盖 ISAM2 内部估计
  → 系统状态完全恢复到优化前
```

---

## 8. 配置参数参考

### 8.1 关键帧管理

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `keyframe_dist_thresh` | 0.5 m | 关键帧平移距离阈值 |
| `keyframe_angle_thresh` | 0.3 rad | 关键帧旋转角度阈值 |
| `max_keyframes` | 10000 | 最大关键帧数量（滑动窗口） |
| `keyframe_cloud_voxel_size` | 0.2 m | 关键帧点云降采样分辨率 |

### 8.2 ISC 描述符

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `isc_ring_num` | 20 | 极坐标环数（MID360 适配） |
| `isc_sector_num` | 60 | 极坐标扇区数 |
| `isc_max_range` | 10.0 m | 最大距离 |
| `isc_dist_thresh` | 0.15 | 相似度阈值（越小越严格） |
| `loop_skip_recent` | 40 | 跳过最近帧数 |
| `isc_height_weight` | 0.7 | 高度通道权重 |
| `isc_accumulate_frames` | 5 | 多帧累积帧数 |
| `isc_candidate_top_k` | 10 | 粗筛 Top-K 候选数 |

### 8.3 GICP 几何验证

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `loop_gicp_min_inliers` | 900 | 最小内点数 |
| `loop_gicp_fitness_thresh` | 0.15 | fitness score 阈值 |
| `loop_gicp_max_corr_dist` | 0.1 m | 最大对应点距离 |
| `loop_gicp_ds_resolution` | 0.2 m | 预处理降采样分辨率 |

### 8.4 位姿图优化与安全阀

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `loop_max_correction_dist` | 2.5 m | ISC 回环修正量上限 |
| `loop_candidate_max_dist` | 5.0 m | 候选帧空间距离阈值 |
| `loop_cooldown_frames` | 20 | 连续回环冷却帧数 |
| `boundary_fail_multiplier` | 2.0 | 边界帧补偿失败阈值倍数（推荐 2.0~8.0） |

### 8.5 邻近轨迹回环 (Proximity)

| YAML 参数 | 默认值 | 说明 |
|-----------|--------|------|
| `proximity_loop_enable` | true | 邻近回环开关 |
| `proximity_search_radius` | 5.0 m | 邻近搜索半径 |
| `proximity_max_correction_dist` | 10.0 m | 邻近回环修正量上限（比 ISC 宽松） |

---

## 9. 文件依赖关系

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
