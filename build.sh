#!/bin/bash
# ============================================================================
# legkilo_LC 顶层构建脚本
# 封装 colcon build 流程，自动检测平台并设置必要的环境变量
# 支持 macOS (Apple Silicon / Intel) 和 Linux (Ubuntu 22.04)
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }
step()  { echo -e "${CYAN}[STEP]${NC} $*"; }

# ============================================================================
# 解析命令行参数
# ============================================================================
CLEAN_BUILD=false
BUILD_PACKAGES=""
PARALLEL_WORKERS=""
CMAKE_BUILD_TYPE="Release"
COLCON_EXTRA_ARGS=""

show_help() {
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  --clean              清理 build/install/log 目录后重新构建"
    echo "  --packages PKG,...   仅构建指定的包（逗号分隔，如 legkilo,livox_ros_driver2）"
    echo "  --debug              使用 Debug 模式构建"
    echo "  --jobs N             并行构建的工作线程数"
    echo "  --help, -h           显示帮助信息"
    echo ""
    echo "示例:"
    echo "  $0                   构建所有包"
    echo "  $0 --clean           清理后重新构建"
    echo "  $0 --packages legkilo  仅构建 legkilo 包"
    echo "  $0 --debug --jobs 4  Debug 模式，4 线程构建"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean)
            CLEAN_BUILD=true
            shift
            ;;
        --packages)
            BUILD_PACKAGES="$2"
            shift 2
            ;;
        --debug)
            CMAKE_BUILD_TYPE="Debug"
            shift
            ;;
        --jobs)
            PARALLEL_WORKERS="$2"
            shift 2
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        *)
            warn "未知参数: $1"
            shift
            ;;
    esac
done

# ============================================================================
# 平台检测与环境配置
# ============================================================================
OS="$(uname -s)"
ARCH="$(uname -m)"
CMAKE_EXTRA_ARGS=""

step "检测平台环境..."

if [ "$OS" = "Darwin" ]; then
    info "平台: macOS ($ARCH)"

    # 检测 Homebrew 路径
    if [ "$ARCH" = "arm64" ]; then
        HOMEBREW_PREFIX="/opt/homebrew"
    else
        HOMEBREW_PREFIX="/usr/local"
    fi

    if [ ! -d "$HOMEBREW_PREFIX" ]; then
        error "未找到 Homebrew (${HOMEBREW_PREFIX})，请先安装 Homebrew: https://brew.sh"
    fi

    # 设置 CMAKE_PREFIX_PATH 以便 CMake 找到 Homebrew 安装的库
    export CMAKE_PREFIX_PATH="${HOMEBREW_PREFIX}:${CMAKE_PREFIX_PATH:-}"
    info "CMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}"

    # OpenMP 支持 (libomp)
    if [ -d "${HOMEBREW_PREFIX}/opt/libomp" ]; then
        info "检测到 Homebrew libomp，启用 OpenMP 支持"
        CMAKE_EXTRA_ARGS="${CMAKE_EXTRA_ARGS} -DOpenMP_ROOT=${HOMEBREW_PREFIX}/opt/libomp"
    else
        warn "未检测到 libomp，OpenMP 将被禁用（单线程模式）"
        warn "如需 OpenMP 支持，请运行: brew install libomp"
    fi

    # 默认并行数
    if [ -z "$PARALLEL_WORKERS" ]; then
        PARALLEL_WORKERS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
    fi

elif [ "$OS" = "Linux" ]; then
    info "平台: Linux ($ARCH)"

    # 默认并行数
    if [ -z "$PARALLEL_WORKERS" ]; then
        PARALLEL_WORKERS="$(nproc 2>/dev/null || echo 4)"
    fi
else
    error "不支持的操作系统: $OS"
fi

info "并行工作线程数: ${PARALLEL_WORKERS}"
info "CMake 构建类型: ${CMAKE_BUILD_TYPE}"

# ============================================================================
# 检查前置依赖
# ============================================================================
step "检查前置依赖..."

# 检查 ROS2 环境
if [ -z "$AMENT_PREFIX_PATH" ] && [ -z "$ROS_DISTRO" ]; then
    error "未检测到 ROS2 环境，请先 source ROS2 setup 脚本：\n  source /opt/ros/humble/setup.bash  (Ubuntu)\n  或 conda activate ros_env  (macOS Robostack)"
fi
info "ROS2 发行版: ${ROS_DISTRO:-unknown}"

# 检查 colcon
if ! command -v colcon &> /dev/null; then
    error "未找到 colcon，请先安装：\n  pip3 install colcon-common-extensions"
fi

# 检查 small_gicp 是否已安装
if ! cmake --find-package -DNAME=small_gicp -DCOMPILER_ID=GNU -DLANGUAGE=CXX -DMODE=EXIST &> /dev/null 2>&1; then
    warn "small_gicp 可能未安装，如果构建失败请先运行："
    warn "  bash scripts/install_small_gicp.sh"
fi

# ============================================================================
# 清理（可选）
# ============================================================================
if [ "$CLEAN_BUILD" = true ]; then
    step "清理构建产物..."
    rm -rf "${PROJECT_ROOT}/build" "${PROJECT_ROOT}/install" "${PROJECT_ROOT}/log"
    info "已清理 build/ install/ log/ 目录"
fi

# ============================================================================
# 构建
# ============================================================================
cd "$PROJECT_ROOT"

# 构建 colcon 命令参数
COLCON_CMD="colcon build"
COLCON_CMD="${COLCON_CMD} --symlink-install"
COLCON_CMD="${COLCON_CMD} --parallel-workers ${PARALLEL_WORKERS}"
COLCON_CMD="${COLCON_CMD} --cmake-args -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"

# 添加平台特定的 CMake 参数
if [ -n "$CMAKE_EXTRA_ARGS" ]; then
    COLCON_CMD="${COLCON_CMD} ${CMAKE_EXTRA_ARGS}"
fi

# 指定构建包
if [ -n "$BUILD_PACKAGES" ]; then
    # 将逗号分隔转为空格分隔
    PACKAGES_LIST=$(echo "$BUILD_PACKAGES" | tr ',' ' ')
    COLCON_CMD="${COLCON_CMD} --packages-select ${PACKAGES_LIST}"
    step "构建指定包: ${PACKAGES_LIST}"
else
    # 按依赖顺序构建所有包
    step "构建所有包（按依赖顺序：livox_ros_driver2 → legkilo）..."
fi

info "执行命令: ${COLCON_CMD}"
echo ""

eval ${COLCON_CMD}

# ============================================================================
# 构建完成
# ============================================================================
echo ""
info "🎉 构建完成！"
info ""
info "使用方法："
info "  1. source install/setup.bash"
info "  2. 运行 launch 文件："
info "     ros2 launch legkilo go2_mid360.launch.py    # MID360 雷达"
info "     ros2 launch legkilo go2_real.launch.py      # 实机运行"
info "     ros2 launch legkilo go2_sim.launch.py       # 仿真模式"
