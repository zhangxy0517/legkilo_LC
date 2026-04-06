#!/bin/bash
# ============================================================================
# small_gicp 构建安装脚本
# 用于将项目内置的 small_gicp 源码编译为系统库，使 find_package() 能正确找到
# 支持 macOS (Apple Silicon / Intel) 和 Linux (Ubuntu)
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ============================================================================
# 平台检测
# ============================================================================
OS="$(uname -s)"
ARCH="$(uname -m)"

BUILD_WITH_OPENMP="OFF"
CMAKE_EXTRA_ARGS=""
INSTALL_PREFIX="/usr/local"

if [ "$OS" = "Darwin" ]; then
    info "检测到 macOS ($ARCH)"
    # macOS 上默认关闭 OpenMP，避免 Apple Clang 兼容性问题
    BUILD_WITH_OPENMP="OFF"

    # 检查是否通过 Homebrew 安装了 libomp
    if [ "$ARCH" = "arm64" ]; then
        HOMEBREW_PREFIX="/opt/homebrew"
    else
        HOMEBREW_PREFIX="/usr/local"
    fi

    if [ -d "${HOMEBREW_PREFIX}/opt/libomp" ]; then
        info "检测到 Homebrew libomp，启用 OpenMP 支持"
        BUILD_WITH_OPENMP="ON"
        CMAKE_EXTRA_ARGS="${CMAKE_EXTRA_ARGS} -DOpenMP_ROOT=${HOMEBREW_PREFIX}/opt/libomp"
        CMAKE_EXTRA_ARGS="${CMAKE_EXTRA_ARGS} -DOpenMP_C_FLAGS=-Xpreprocessor -DOpenMP_C_FLAGS=-fopenmp"
        CMAKE_EXTRA_ARGS="${CMAKE_EXTRA_ARGS} -DOpenMP_CXX_FLAGS=-Xpreprocessor -DOpenMP_CXX_FLAGS=-fopenmp"
        CMAKE_EXTRA_ARGS="${CMAKE_EXTRA_ARGS} -DOpenMP_C_LIB_NAMES=omp -DOpenMP_CXX_LIB_NAMES=omp"
        CMAKE_EXTRA_ARGS="${CMAKE_EXTRA_ARGS} -DOpenMP_omp_LIBRARY=${HOMEBREW_PREFIX}/opt/libomp/lib/libomp.dylib"
    else
        warn "未检测到 libomp，small_gicp 将以单线程模式编译"
        warn "如需 OpenMP 支持，请运行: brew install libomp"
    fi
elif [ "$OS" = "Linux" ]; then
    info "检测到 Linux ($ARCH)"
    BUILD_WITH_OPENMP="ON"
else
    error "不支持的操作系统: $OS"
fi

# ============================================================================
# 解析命令行参数
# ============================================================================
CLEAN_BUILD=false
for arg in "$@"; do
    case "$arg" in
        --clean)
            CLEAN_BUILD=true
            ;;
        --no-openmp)
            BUILD_WITH_OPENMP="OFF"
            ;;
        --prefix=*)
            INSTALL_PREFIX="${arg#*=}"
            ;;
        --help|-h)
            echo "用法: $0 [选项]"
            echo "选项:"
            echo "  --clean        清理后重新构建"
            echo "  --no-openmp    强制禁用 OpenMP"
            echo "  --prefix=PATH  安装路径 (默认: /usr/local)"
            echo "  --help, -h     显示帮助信息"
            exit 0
            ;;
        *)
            warn "未知参数: $arg"
            ;;
    esac
done

# ============================================================================
# 检查依赖
# ============================================================================
info "检查依赖..."

# 检查 cmake
if ! command -v cmake &> /dev/null; then
    error "未找到 cmake，请先安装 cmake"
fi

# 检查 Eigen3
if ! cmake --find-package -DNAME=Eigen3 -DCOMPILER_ID=GNU -DLANGUAGE=CXX -DMODE=EXIST &> /dev/null; then
    warn "cmake --find-package 无法确认 Eigen3，将在构建时由 CMake 查找"
fi

# ============================================================================
# 生成临时 CMakeLists.txt
# ============================================================================
BUILD_DIR="${PROJECT_ROOT}/build_small_gicp"

if [ "$CLEAN_BUILD" = true ] && [ -d "$BUILD_DIR" ]; then
    info "清理旧的构建目录..."
    rm -rf "$BUILD_DIR"
fi

mkdir -p "$BUILD_DIR"

info "生成 CMakeLists.txt..."
cat > "${BUILD_DIR}/CMakeLists.txt" << 'CMAKE_EOF'
cmake_minimum_required(VERSION 3.16)
project(small_gicp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 选项
option(BUILD_WITH_OPENMP "Build with OpenMP support" OFF)

# 依赖
find_package(Eigen3 REQUIRED)

if(BUILD_WITH_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
  if(NOT OpenMP_CXX_FOUND)
    message(WARNING "OpenMP not found, building without OpenMP support")
    set(BUILD_WITH_OPENMP OFF)
  endif()
endif()

# 源文件（使用项目根目录下的源码）
set(SMALL_GICP_SOURCES
  ${SMALL_GICP_SOURCE_DIR}/registration/registration.cpp
  ${SMALL_GICP_SOURCE_DIR}/registration/registration_helper.cpp
)

# 创建库
add_library(small_gicp ${SMALL_GICP_SOURCES})
add_library(small_gicp::small_gicp ALIAS small_gicp)

target_include_directories(small_gicp
  PUBLIC
    $<BUILD_INTERFACE:${SMALL_GICP_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(small_gicp PUBLIC Eigen3::Eigen)

if(BUILD_WITH_OPENMP AND OpenMP_CXX_FOUND)
  target_link_libraries(small_gicp PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(small_gicp PUBLIC BUILD_WITH_OPENMP)
endif()

# 安装
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS small_gicp
  EXPORT small_gicp-targets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY ${SMALL_GICP_INCLUDE_DIR}/small_gicp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT small_gicp-targets
  FILE small_gicp-targets.cmake
  NAMESPACE small_gicp::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/small_gicp
)

configure_package_config_file(
  ${SMALL_GICP_CMAKE_DIR}/small_gicp-config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/small_gicp-config.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/small_gicp
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/small_gicp-config-version.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY AnyNewerVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/small_gicp-config.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/small_gicp-config-version.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/small_gicp
)

message(STATUS "small_gicp configuration:")
message(STATUS "  Version:       ${PROJECT_VERSION}")
message(STATUS "  OpenMP:        ${BUILD_WITH_OPENMP}")
message(STATUS "  Install prefix: ${CMAKE_INSTALL_PREFIX}")
CMAKE_EOF

# ============================================================================
# 构建和安装
# ============================================================================
info "开始构建 small_gicp..."
info "  源码目录: ${PROJECT_ROOT}/src/small_gicp"
info "  头文件目录: ${PROJECT_ROOT}/include"
info "  OpenMP: ${BUILD_WITH_OPENMP}"
info "  安装路径: ${INSTALL_PREFIX}"

cd "$BUILD_DIR"

cmake . \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
    -DBUILD_WITH_OPENMP="${BUILD_WITH_OPENMP}" \
    -DSMALL_GICP_SOURCE_DIR="${PROJECT_ROOT}/src/small_gicp" \
    -DSMALL_GICP_INCLUDE_DIR="${PROJECT_ROOT}/include" \
    -DSMALL_GICP_CMAKE_DIR="${PROJECT_ROOT}/cmake" \
    ${CMAKE_EXTRA_ARGS}

cmake --build . --config Release -j "$(nproc 2>/dev/null || sysctl -n hw.ncpu)"

info "构建完成，开始安装..."
info "安装可能需要 sudo 权限（安装到 ${INSTALL_PREFIX}）"

if [ -w "${INSTALL_PREFIX}" ]; then
    cmake --install . --config Release
else
    sudo cmake --install . --config Release
fi

info "small_gicp 安装完成！"
info "验证安装..."

# 验证安装
if [ -f "${INSTALL_PREFIX}/lib/cmake/small_gicp/small_gicp-config.cmake" ]; then
    info "✅ small_gicp-config.cmake 已安装"
else
    # 某些系统可能安装到 lib64
    if [ -f "${INSTALL_PREFIX}/lib64/cmake/small_gicp/small_gicp-config.cmake" ]; then
        info "✅ small_gicp-config.cmake 已安装 (lib64)"
    else
        warn "⚠️  未找到 small_gicp-config.cmake，find_package() 可能无法找到该库"
    fi
fi

info "清理构建目录..."
cd "$PROJECT_ROOT"
rm -rf "$BUILD_DIR"

info "🎉 small_gicp 安装完成！可通过 find_package(small_gicp REQUIRED) 使用"
