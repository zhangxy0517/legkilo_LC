# Traversable Terrain Extractor

可通行地形提取库，从 LiDAR 点云中提取可通行区域（地面、楼梯、坡道），构建可通行地图。集成于 **legkilo** SLAM 系统，作为后处理子系统提供离线/在线两种地形提取模式，输出可直接用于 **nav2** 导航的栅格地图和地形点云。

## 概述

### 核心能力

| 能力 | 说明 |
|------|------|
| **离线地形提取** | 程序退出时，基于关键帧最终优化位姿重建全局点云，执行完整的地形提取 pipeline |
| **在线地形提取** | SLAM 运行期间，实时处理每帧点云，发布 OccupancyGrid 和可视化话题 |
| **模式切换** | 通过 `terrain_extract_mode` 参数选择 `"online"` / `"offline"` / `"both"` |
| **异常帧排除** | 统一检测并排除回环优化后位姿异常偏移的关键帧 |

### 处理 Pipeline（新版，推荐）

```
关键帧点云 (cloud_raw_local, body 坐标系)
    │
    ▼
┌──────────────────────┐
│  逐帧地面分割          │  Patchwork++ (body 坐标系, CZM 同心区域模型)
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  坐标变换 + 合并       │  p_world = (global_extrinsic × kf.pose) × p_body
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  地面点后处理          │  统计高度过滤 → 安全体素降采样 (0.05m)
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  高程图构建            │  ElevationMap (2.5D, 自动尺寸)
│                      │  → 空洞填充 → 中值滤波
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  可通行性分析          │  坡度 / 粗糙度 / 台阶高度 判定
│                      │  场景预设: indoor / outdoor
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  输出                 │  terrain_traversable.ply (地形点云)
│                      │  terrain_map.pgm + .yaml (nav2 栅格地图)
└──────────────────────┘
```

---

## 系统架构

### 整体架构图

```mermaid
graph TB
    subgraph "legkilo SLAM 主节点 (RosInterface)"
        KILO["KILO<br/>SLAM 核心"]
        LCH["LoopClosureHandler<br/>回环检测与位姿图优化"]
        
        subgraph "保存器组 (析构时执行)"
            PS["PlySaver<br/>全局点云 PLY"]
            TPS["TerrainPlySaver<br/>离线地形提取"]
            TS["TrajectorySaver<br/>轨迹文件"]
        end
        
        TOP["TerrainOnlineProcessor<br/>在线地形提取"]
        KOF["KeyframeOutlierFilter<br/>异常帧检测"]
    end
    
    subgraph "traversable_terrain_extractor (本包)"
        GS["GroundSegmentation<br/>(Patchwork++)"]
        EM["ElevationMap<br/>(2.5D 高程图)"]
        TA["TraversabilityAnalyzer<br/>(坡度/粗糙度/台阶)"]
        OGP["OccupancyGridProjector<br/>(nav2 栅格地图)"]
    end
    
    KILO -->|关键帧| LCH
    LCH -->|优化后位姿| PS
    LCH -->|优化后位姿| TPS
    LCH -->|优化后位姿| TS
    KILO -->|每帧点云+位姿| TOP
    
    TPS --> GS
    TPS --> EM
    TPS --> TA
    TPS --> OGP
    
    TOP --> GS
    TOP --> EM
    TOP --> TA
    TOP --> OGP
    
    KOF -.->|shared_outlier_ids| PS
    KOF -.->|shared_outlier_ids| TPS
    KOF -.->|shared_outlier_ids| TS
```

### 关键文件

| 文件 | 所属 | 职责 |
|------|------|------|
| `terrain_ply_saver.hpp` | legkilo | 离线地形提取核心类 `TerrainPlySaver` |
| `terrain_online_processor.hpp` | legkilo | 在线地形提取处理器 `TerrainOnlineProcessor` |
| `ros_interface.cc` | legkilo | 系统入口，生命周期管理，析构时统一调度保存 |
| `safe_voxel_grid.hpp` | legkilo | 安全体素降采样，自动处理 PCL int32 索引溢出 |
| `keyframe_outlier_filter.hpp` | legkilo | 异常关键帧检测算法 |
| `ground_segmentation.hpp/.cpp` | 本包 | 地面分割（Patchwork++ / Patchwork / RANSAC） |
| `elevation_map.hpp/.cpp` | 本包 | 2.5D 高程图，EMA 平滑、空洞填充、中值滤波 |
| `traversability_analyzer.hpp/.cpp` | 本包 | 可通行性分析（坡度/粗糙度/台阶高度） |
| `occupancy_grid_projector.hpp/.cpp` | 本包 | 可通行性结果投影为 nav2 兼容 OccupancyGrid |
| `preprocessing.hpp/.cpp` | 本包 | 预处理（体素降采样 + SOR 离群点移除） |
| `types.hpp` | 本包 | `PointXYZITerrain` 自定义点类型、`TerrainClass` 枚举 |

---

## 地形分类

| 分类 | 枚举值 | OccupancyGrid | 颜色 (RViz) |
|------|--------|---------------|-------------|
| GROUND | 1 | 0 (free) | 🟢 绿色 |
| STAIRS | 2 | 50 | 🔵 蓝色 |
| RAMP | 3 | 25 | 🟡 黄色 |
| NON_TRAVERSABLE | 4 | 100 (occupied) | 🔴 红色 |
| UNKNOWN | 0 | -1 | ⚪ 灰色 |

### 可通行性标签

| 值 | 名称 | OccupancyGrid 映射 |
|----|------|---------------------|
| 0 | UNKNOWN | -1 (未知) |
| 1 | TRAVERSABLE | 0 (free) |
| 2 | NON_TRAVERSABLE | 100 (occupied) |
| 3 | CONDITIONALLY_TRAVERSABLE | 50 (中等代价) |

---

## 离线地形提取流程

### 触发时机

离线地形提取在 `RosInterface` 析构函数中触发：

```mermaid
sequenceDiagram
    participant RI as RosInterface::~RosInterface
    participant LCH as LoopClosureHandler
    participant KOF as KeyframeOutlierFilter
    participant PS as PlySaver
    participant TPS as TerrainPlySaver
    participant TS as TrajectorySaver

    Note over RI: ① 停止回环检测线程
    RI->>LCH: stop()
    
    Note over RI: ② join 数据接收线程
    
    Note over RI: ③ 停止在线地形提取处理器
    RI->>RI: terrain_online_processor_.reset()
    
    Note over RI: ④ 统一异常帧检测（仅一次）
    RI->>LCH: getAllKeyframes()
    LCH-->>RI: keyframes (深拷贝)
    RI->>KOF: detectOutlierKeyframes(keyframes, thresh)
    KOF-->>RI: shared_outlier_ids
    
    Note over RI: ⑤ 分发结果并执行保存
    RI->>PS: setExternalOutlierIds(shared_outlier_ids)
    RI->>PS: reset() → 使用外部 outlier_ids 重建
    
    RI->>TPS: runExtraction(&shared_outlier_ids)
    Note over TPS: 执行完整离线地形提取
    RI->>TPS: reset()
    
    RI->>TS: runRewrite(&shared_outlier_ids)
    RI->>TS: reset()
    
    Note over RI: ⑥ 销毁 LoopClosureHandler
    RI->>LCH: reset()
```

### 数据流

```mermaid
flowchart TD
    A["获取关键帧列表<br/>(getAllKeyframes)"] --> B["异常帧过滤<br/>(outlier_ids + is_invalid)"]
    B --> C["逐帧重建全局点云<br/>(cloud_raw_local 优先)"]
    
    C --> D["逐帧地面分割<br/>(Patchwork++ body坐标系)"]
    
    D --> E["地面点变换到世界坐标系<br/>(global_extrinsic × kf.pose)"]
    E --> F["合并全局地面点云"]
    
    F --> G["统计高度过滤<br/>(KdTree 邻域 mean±N*σ)"]
    G --> H["安全体素降采样<br/>(safeVoxelGridFilter 0.05m)"]
    
    H --> I["构建高程图<br/>(ElevationMap)"]
    I --> J["空洞填充"]
    J --> K["中值滤波"]
    
    K --> L["可通行性分析<br/>(TraversabilityAnalyzer)"]
    L --> M["筛选可通行点"]
    
    M --> N["保存 terrain_traversable.ply"]
    L --> O["投影 OccupancyGrid"]
    O --> P["保存 terrain_map.pgm + .yaml"]
    
    style A fill:#e1f5fe
    style D fill:#fff3e0
    style I fill:#e8f5e9
    style L fill:#fce4ec
    style N fill:#f3e5f5
    style P fill:#f3e5f5
```

### 各阶段说明

#### 全局点云重建

- **点云选择**：优先使用 `cloud_raw_local`（未降采样的原始 body 坐标系点云，约 10K 点/帧），回退到 `cloud_local`（0.2m 降采样后，约 3K 点/帧）
- **坐标变换**：`p_world = (global_extrinsic × kf.pose) × p_body`
- **排除规则**：跳过 `is_invalid=true` 的帧和 `outlier_ids` 中的帧

#### 逐帧地面分割

- **策略**：遍历每个关键帧，在 body 坐标系下执行 Patchwork++ 分割（CZM 假设传感器在原点）
- **地面点变换**：分割后的地面点通过关键帧位姿变换到世界坐标系，合并到全局地面点云
- **典型数据**：每帧约 2950 个地面点，地面分割召回率约 27.5%

#### 地面点后处理

1. **统计高度过滤**：K=20 近邻，移除超出 mean ± 2σ 的离群点（如被误分为地面的低矮植被）
2. **安全体素降采样**（0.05m）：当空间范围导致 PCL VoxelGrid int32 索引溢出时，自动切换为分块降采样模式

#### 高程图构建

1. **自动尺寸**：根据地面点 AABB 包围盒自动设置（+2m 余量）
2. **离线参数覆盖**：`ema_alpha=1.0`（完全信任观测值）、`confidence_decay=1.0`（禁用衰减）
3. **空洞填充**：多轮迭代，8 邻域有效邻居数 ≥ `fill_hole_min_neighbors` 时用邻域均值填充
4. **中值滤波**：平滑高程噪声

#### 可通行性分析

- **判定指标**：坡度（°）、粗糙度（m）、台阶高度（m）
- **场景预设**：`outdoor` 模式自动放宽阈值（slope≤35°, roughness≤0.15m, step≤0.25m）
- **离线特殊处理**：`min_points_per_cell=1`（降低观测要求）

---

## 在线地形提取流程

### 数据流

```mermaid
flowchart TD
    A["SLAM 主循环<br/>每帧输出 body 点云 + 位姿"] --> B["pushFrame()<br/>(异步队列)"]
    B --> C["workerLoop()<br/>(独立工作线程)"]
    
    C --> D["FrameAccumulator<br/>(多帧累积 + 体素降采样)"]
    D --> E["Patchwork++<br/>(body 坐标系地面分割)"]
    E --> F["地面点变换到世界坐标系"]
    F --> G["ElevationMap::updateWithCloud<br/>(增量更新高程图)"]
    G --> G2["ElevationMap::fillHoles<br/>(空洞填充)"]
    G2 --> H["TraversabilityAnalyzer::analyze"]
    H --> I["OccupancyGridProjector<br/>::projectFromTraversability"]
    I --> J["ResultCallback<br/>(发布 ROS2 话题)"]
    
    K["回环修正通知"] --> L["onLoopClosure()"]
    L --> M["rebuildElevationMap()<br/>(清空并重建高程图)"]
    
    style A fill:#e1f5fe
    style C fill:#fff3e0
    style J fill:#f3e5f5
```

### 在线 vs 离线对比

| 特性 | 在线模式 | 离线模式 |
|------|----------|----------|
| **触发时机** | SLAM 运行期间每帧触发 | 程序退出时一次性执行 |
| **点云来源** | 当前帧 body 坐标系点云 | 所有关键帧的 `cloud_raw_local` |
| **地面分割** | 单帧/多帧累积后分割 | 逐帧分割后合并 |
| **高程图** | 增量更新（EMA + 置信度衰减）+ fillHoles | 一次性投影（无 EMA）+ fillHoles + medianFilter |
| **地图大小** | 固定 20m（以机器人为中心） | 自动适配全局范围（可达 200m+） |
| **回环处理** | 收到通知后重建高程图 | 使用最终优化位姿，无需重建 |
| **输出** | ROS2 话题（OccupancyGrid + 调试点云） | PLY 文件 + PGM/YAML 文件 |
| **异常帧排除** | 无（实时处理） | 统一检测后排除 |

---

## 异常帧检测与排除

### 检测算法（KeyframeOutlierFilter）

对关键帧序列执行三跳距离检测：
- `dist_prev`：与前一帧的距离
- `dist_next`：与后一帧的距离
- `dist_skip`：前一帧到后一帧的距离（跳过当前帧）

当 `dist_prev > thresh && dist_next > thresh && dist_skip < thresh` 时，判定为异常帧。

### 统一检测流程

```mermaid
flowchart LR
    A["RosInterface 析构"] --> B["getAllKeyframes()"]
    B --> C["detectOutlierKeyframes()<br/>(仅执行一次)"]
    C --> D["shared_outlier_ids"]
    D --> E["PlySaver"]
    D --> F["TerrainPlySaver"]
    D --> G["TrajectorySaver"]
    
    style C fill:#ffcdd2
    style D fill:#ffcdd2
```

三个保存组件共享同一份 `outlier_ids`，确保全局点云、地形点云、轨迹文件中排除的异常帧完全一致。

---

## 安全体素降采样（safeVoxelGridFilter）

PCL `VoxelGrid` 内部使用 `int32_t` 索引，当点云空间范围过大且 leaf_size 较小时，三维格子数乘积超过 `INT32_MAX`，导致索引溢出。

解决策略：

```mermaid
flowchart TD
    A["输入点云 + leaf_size"] --> B{"检查是否溢出?"}
    B -->|不溢出| C["标准 VoxelGrid"]
    B -->|会溢出| D["分块降采样模式"]
    D --> E["确定最长轴 → 均匀分块"]
    E --> F["每块独立 VoxelGrid"]
    F --> G["合并结果 → 全局去重"]
```

---

## 依赖

- ROS2 (Humble / Iron / Jazzy)
- PCL (>= 1.12)
- Eigen3
- OpenMP
- legkilo SLAM 系统（提供关键帧、位姿、点云数据）

## 构建

本包作为 legkilo 工作空间的一部分构建：

```bash
cd ~/SLAM/legkilo-LC
colcon build --packages-select traversable_terrain_extractor legkilo
source install/setup.bash
```

单独构建本包：

```bash
colcon build --packages-select traversable_terrain_extractor
```

## 使用

### 启动（通过 legkilo）

```bash
# 默认启动（离线模式）
ros2 launch legkilo go2_mid360.launch.py

# 使用仿真时间（回放 rosbag）
ros2 launch legkilo go2_mid360.launch.py use_sim_time:=true
```

### 在线模式话题

| 话题 | 类型 | 说明 |
|------|------|------|
| `~/terrain/occupancy_grid` | `OccupancyGrid` | 2D 可通行性栅格地图 |
| `~/terrain/traversable_cloud` | `PointCloud2` | 可通行点云（调试） |
| `~/terrain/ground_cloud` | `PointCloud2` | 地面点云（调试） |

### 保存地图服务

```bash
# 保存所有格式
ros2 service call /terrain_extractor/save_map \
  traversable_terrain_extractor/srv/SaveTraversableMap \
  "{save_pcd: true, save_occupancy_grid: true, save_csv: true, traversable_only: false}"

# 仅保存可通行点
ros2 service call /terrain_extractor/save_map \
  traversable_terrain_extractor/srv/SaveTraversableMap \
  "{save_pcd: true, save_occupancy_grid: false, save_csv: false, traversable_only: true}"
```

---

## 配置参数

地形提取参数在 legkilo 的 YAML 配置文件中设置（如 `config/go2_mid360.yaml`）：

### 模式控制

```yaml
terrain_extract_enable: true           # 总开关
terrain_extract:
  terrain_extract_mode: "offline"      # "online" / "offline" / "both"
  use_new_pipeline: true               # true=新版(推荐), false=旧版
```

### 地面分割（Patchwork++）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ground_seg_method` | `patchwork_pp` | `patchwork_pp` / `patchwork` / `ransac` |
| `pp_sensor_height` | 0.3 | 传感器高度 (m)，Go2 约 0.3m |
| `pp_max_range` | 80.0 | 地面估计最大范围 (m) |
| `pp_min_range` | 0.5 | 地面估计最小范围 (m) |
| `pp_enable_RNR` | true | 反射噪声去除 |
| `pp_enable_RVPF` | true | 区域垂直平面拟合 |
| `pp_enable_TGR` | true | 时间地面恢复 |

### 高程图

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `elevation_map_size` | 20.0 | 在线模式地图边长 (m) |
| `elevation_map_resolution` | 0.1 | 网格分辨率 (m) |
| `elevation_ema_alpha` | 0.3 | EMA 平滑系数 |
| `elevation_confidence_decay` | 0.95 | 置信度衰减因子 |

### 可通行性分析

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `terrain_type` | `outdoor` | 场景预设：`indoor` / `outdoor` |
| `max_slope_deg` | 30.0 | 最大可通行坡度 (°) |
| `max_roughness` | 0.05 | 最大可通行粗糙度 (m) |
| `max_step_height` | 0.15 | 最大可通行台阶高度 (m) |
| `min_points_per_cell` | 3 | 最少观测点数 |
| `enable_conditional` | true | 启用有条件可通行标记 |

### 后处理

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ground_height_filter_enable` | true | 地面点统计高度过滤 |
| `ground_height_filter_k` | 20 | KdTree 邻域点数 |
| `ground_height_filter_std_mult` | 2.0 | 标准差倍数 |
| `terrain_ground_voxel_size` | 0.05 | 地面点降采样分辨率 (m) |
| `fill_hole_iterations` | 5 | 空洞填充迭代轮数 |
| `fill_hole_min_neighbors` | 2 | 最少有效邻居数 |
| `median_filter_kernel` | 5 | 中值滤波核大小 |
| `fill_max_height_diff` | 0.5 | 填充高程差阈值 (m) |

### 保存控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `save_traversable_only` | true | 仅保存可通行点 |
| `save_voxel_size` | 0.0 | 保存前降采样 (0=禁用，保存完整密度) |

---

## 输出产物

### 输出文件

| 文件 | 格式 | 内容 |
|------|------|------|
| `terrain_traversable.ply` | PLY Binary | 可通行区域地面点云（含 slope/roughness/terrain_class/traversable 字段） |
| `terrain_map.pgm` | PGM (P5) | 2D 栅格地图（254=free, 0=occupied, 205=unknown），兼容 nav2 |
| `terrain_map.yaml` | YAML | 地图元数据（分辨率、原点、阈值），兼容 nav2 |

### 输出目录结构

```
result/PLY/YYYYMMDD_HHMMSS/
├── full_scene.ply              # PlySaver: 全局点云
├── terrain_traversable.ply     # TerrainPlySaver: 可通行地形点云
├── terrain_map.pgm             # TerrainPlySaver: 2D 栅格地图
├── terrain_map.yaml            # TerrainPlySaver: 地图元数据
└── trajectory_*.txt            # TrajectorySaver: 轨迹文件
```

PGM+YAML 输出可直接被 `nav2_map_server` 加载：

```bash
ros2 run nav2_map_server map_server --ros-args \
  -p yaml_filename:=result/PLY/20260414_144114/terrain_map.yaml
```

### 典型运行数据

```
关键帧数: 583 (有效: 583)
全局点云: 6,235,638 点
逐帧分割: 每帧平均地面点 2,944.6 (召回率 27.5%)
地面点(合并后): 1,182,893 点
高程图: 1931×1931 网格, 有效单元格 523,821 (覆盖率 14.0%)
可通行性: TRAVERSABLE=381,940 NON_TRAVERSABLE=141,881 (可通行占比 72.9%)
地形 PLY: 966,474 点
OccupancyGrid: 1931×1931, 可通行面积 3,819.4 m²
处理耗时: 13.10 s
```

---

## 自定义点类型

### PointXYZITerrain

```cpp
struct EIGEN_ALIGN16 PointXYZITerrain {
    PCL_ADD_POINT4D;           // x, y, z, padding
    float intensity;           // 原始激光强度
    float slope;               // 坡度 (°)
    float roughness;           // 粗糙度 (m)
    float curvature;           // 曲率
    float height_variance;     // 高度方差
    uint8_t terrain_class;     // 地形分类 (TerrainClass 枚举)
    uint8_t traversable;       // 是否可通行 (0/1)
    PCL_MAKE_ALIGNED_OPERATOR_NEW
};
```

---

## 包结构

```
traversable_terrain_extractor/
├── CMakeLists.txt
├── package.xml
├── README.md
├── config/
│   └── terrain_params.yaml              # 独立运行时的参数文件
├── launch/
│   └── terrain_extractor.launch.py
├── srv/
│   └── SaveTraversableMap.srv           # 保存地图服务定义
├── include/traversable_terrain_extractor/
│   ├── types.hpp                        # PointXYZITerrain, TerrainClass, ElevationCell
│   ├── terrain_extractor_node.hpp       # 独立运行节点（含在线处理逻辑）
│   ├── preprocessing.hpp                # VoxelGrid, PassThrough, SOR
│   ├── ground_segmentation.hpp          # Patchwork++ / Patchwork / RANSAC
│   ├── normal_estimator.hpp             # OMP 并行法向量估计
│   ├── feature_computer.hpp             # 坡度、粗糙度、楼梯/坡道检测
│   ├── terrain_classifier.hpp           # 阈值分类器
│   ├── elevation_grid.hpp               # 稀疏高程网格（旧版）
│   ├── elevation_map.hpp                # 2.5D 高程图（新版，推荐）
│   ├── frame_accumulator.hpp            # 多帧点云累积器
│   ├── traversability_analyzer.hpp      # 可通行性分析器
│   ├── map_accumulator.hpp              # 增量体素地图
│   └── occupancy_grid_projector.hpp     # 3D → 2D 投影
└── src/
    ├── main.cpp
    ├── elevation_grid.cpp
    ├── elevation_map.cpp
    ├── feature_computer.cpp
    ├── frame_accumulator.cpp
    ├── ground_segmentation.cpp
    ├── map_accumulator.cpp
    ├── normal_estimator.cpp
    ├── occupancy_grid_projector.cpp
    ├── preprocessing.cpp
    ├── terrain_classifier.cpp
    ├── terrain_extractor_node.cpp
    └── traversability_analyzer.cpp
```

## Livox Mid-360 适配说明

- 非重复扫描模式 → 单帧稀疏，多帧累积是必要的
- legkilo 处理去畸变和配准，输出 map 坐标系下的干净点云
- 法向量估计使用较大搜索半径（0.5m）以补偿稀疏性
- Patchwork++ 传感器高度设为 0.3m（Go2 机器人）

## License

MIT
