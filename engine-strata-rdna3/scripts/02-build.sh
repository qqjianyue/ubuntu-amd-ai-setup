#!/usr/bin/env bash
# 02-build.sh — 在远端自编译 Strata-rdna3：
#   * Qwen4 专属引擎 build-q4lite/strata（HIP / gfx1100）
#   * 视觉组件 CPU 版 bin/strata-vision（vision_mode=cpu 时；tools/vision 的 CMake 工程，用 llama.cpp 的 mtmd）
#
# 与 fork 自带 setup.py 的区别（关键）：
#   * setup.py 的 HIP 构建默认几何是 flash_next，构建目录 build-hip，**不含** -DSTRATA_GEOMETRY=q4_lite；
#     Qwen4 必须按 docs/rdna3/QWEN4.md 用 q4_lite 几何编到 build-q4lite。
#   * setup.py 的 ggml / rocWMMA 下载 URL 指向 github.com（远端直连不通），源码已由 01-fetch-src.sh 放到
#     <src_dir>/third_party/{llama.cpp,rocwmma}；rocWMMA 头文件路径显式传给 CMake。
#   * ROCm 只读复用上级项目装好的私有前缀（默认 ~/ubuntu-amd-ai-setup/rocm-10.2.0），不安装 TheRock wheels、不改它。
#   * 视觉组件的 HIP 版（-DSTRATA_VISION_HIP=ON）在本机 ROCm 10.2 / clang 24 编译 llama.cpp ggml-hip 的
#     fattn-mma-f16 模板时 clang 崩溃（2026-12-29 实测），所以当前只构 CPU 版 strata-vision（server 的 vision.gpu=false）。
#
# 只读使用 ROCm；构建产物全部写在 <src_dir>/build-q4lite、<src_dir>/build-vision 下，视觉组件复制到 $bin_dir。
# 幂等：按 <src_dir>/.strata-src-commit（01 写入）标记跳过已编好的部分；任一源文件比产物新也会重编。
# 用法：
#   bash scripts/02-build.sh            # 已编译且源码未变则跳过（引擎与视觉组件分别判断）
#   bash scripts/02-build.sh --rebuild  # 强制重新 configure + build 两者
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

FORCE=0
case "${1:-}" in
  '') ;;
  --rebuild) FORCE=1 ;;
  -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
  *) die "unknown option: $1" ;;
esac

log "building on $SSH_TARGET (force_rebuild=$FORCE, jobs=$BUILD_JOBS, vision_mode=${VISION_MODE:-off})"
remote_exec_extra "FORCE_REBUILD=$(shquote "$FORCE")" <<'REMOTE'
SRC="$(rp "$SRC_DIR")"
ROCM="$(rp "$ROCM_PREFIX")"
BUILD="$SRC/$BUILD_DIR"
LLAMA="$SRC/third_party/llama.cpp"
ROCWMMA="$SRC/third_party/rocwmma"
TARGET_BIN="$BUILD/strata"
VISION_MODE="${VISION_MODE:-off}"
VISION_BUILD="$SRC/${VISION_BUILD_DIR:-build-vision}"
VIS_BIN="$VISION_BUILD/bin/strata-vision"
BIN_DIR_ABS="$(rp "$BIN_DIR")"
VIS_TARGET="$BIN_DIR_ABS/strata-vision"
SRC_COMMIT="$(cat "$SRC/.strata-src-commit" 2>/dev/null || true)"
MARK="${SRC_COMMIT:-unknown}"
JOBS="${BUILD_JOBS:-8}"

say 'checking sources and ROCm prefix'
[ -f "$SRC/CMakeLists.txt" ] || die "Strata-rdna3 source missing at $SRC (run 01-fetch-src.sh first)"
[ -f "$SRC/include/strata/core/geometries/q4_lite.hpp" ] || die "this fork checkout has no q4_lite geometry (commit too old?)"
[ -f "$LLAMA/ggml/CMakeLists.txt" ] || die "llama.cpp missing at $LLAMA (run 01-fetch-src.sh)"
[ -f "$ROCWMMA/library/include/rocwmma/rocwmma.hpp" ] || die "rocWMMA missing at $ROCWMMA (run 01-fetch-src.sh)"
for f in bin/hipcc lib/llvm/bin/clang++ include/hip/hip_runtime.h lib/cmake/hip-lang/hip-lang-config.cmake; do
  [ -e "$ROCM/$f" ] || die "ROCm prefix $ROCM lacks $f (expected the parent project's ROCm; run 00-preflight.sh)"
done
ls "$ROCM"/lib/libhipblas.so* >/dev/null 2>&1 || die "ROCm prefix $ROCM has no libhipblas.so*"
if [ -f "$ROCM/include/rocm-core/rocm_version.h" ]; then
  VER_MAJOR="$(awk '/^#define ROCM_VERSION_MAJOR/ {print $3}' "$ROCM/include/rocm-core/rocm_version.h")"
  printf '  ROCm version major: %s (%s)\n' "${VER_MAJOR:-?}" "$ROCM"
  [ "${VER_MAJOR:-0}" -ge 7 ] || die "Strata needs ROCm >= 7 (found major ${VER_MAJOR:-?})"
fi
for c in cmake ninja g++ tar; do command -v "$c" >/dev/null 2>&1 || die "missing build tool: $c"; done

case "$VISION_MODE" in
  off|'') VISION_NEEDED=0 ;;
  cpu) VISION_NEEDED=1 ;;
  *) die "vision_mode=$VISION_MODE not supported (use cpu or off; strata-vision-hip fails to compile with ROCm 10.2 clang 24)" ;;
esac
if [ "$VISION_NEEDED" = 1 ]; then
  [ -f "$SRC/tools/vision/CMakeLists.txt" ] || die "missing $SRC/tools/vision/CMakeLists.txt (source too old?)"
fi

say 'checking host resources'
AVAIL_GIB="$(awk '/^MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo)"
printf '  MemAvailable: %s GiB, build_jobs=%s\n' "$AVAIL_GIB" "$JOBS"
if pgrep -f 'Avalon/build/bin/llama-server' >/dev/null 2>&1; then
  if awk -v a="$AVAIL_GIB" 'BEGIN { exit (a < 16) }'; then
    die "Avalon is running and only $AVAIL_GIB GiB RAM is available; compiling would likely trigger OOM. Stop Avalon manually first (these scripts never touch it)."
  fi
  printf '  NOTE: Avalon is running; build uses lots of RAM (jobs=%s). If it fails/OOMs, stop Avalon manually and rerun.\n' "$JOBS"
fi

# ---- 幂等判断：产物存在 + commit 标记匹配 + 没有比产物新的源文件 ----
engine_needs_build() {
  [ "${FORCE_REBUILD:-0}" = 1 ] && return 0
  [ -x "$TARGET_BIN" ] || return 0
  [ "$(cat "$BUILD/.strata-build-commit" 2>/dev/null || true)" = "$MARK" ] || return 0
  local newer=""
  newer="$(find "$SRC/CMakeLists.txt" "$SRC/cmake" "$SRC/src" "$SRC/include" \
                "$SRC/third_party/llama.cpp/ggml" -newer "$TARGET_BIN" -print -quit 2>/dev/null || true)"
  [ -z "$newer" ] || return 0
  return 1
}
vision_needs_build() {
  [ "${FORCE_REBUILD:-0}" = 1 ] && return 0
  [ -x "$VIS_TARGET" ] || return 0
  [ "$(cat "$VISION_BUILD/.strata-build-commit" 2>/dev/null || true)" = "$MARK" ] || return 0
  local newer=""
  newer="$(find "$SRC/tools/vision" "$LLAMA/tools/mtmd" "$LLAMA/ggml" -newer "$VIS_TARGET" -print -quit 2>/dev/null || true)"
  [ -z "$newer" ] || return 0
  return 1
}

NEED_ENGINE=0; NEED_VISION=0
engine_needs_build && NEED_ENGINE=1 || true
if [ "$VISION_NEEDED" = 1 ]; then
  vision_needs_build && NEED_VISION=1 || true
fi
if [ "$NEED_ENGINE" = 0 ] && [ "$NEED_VISION" = 0 ]; then
  say "already built and up to date:"
  printf '  engine: %s (%s)\n' "$TARGET_BIN" "$(stat -c '%s bytes, %y' "$TARGET_BIN")"
  [ "$VISION_NEEDED" = 1 ] && printf '  vision: %s (%s)\n' "$VIS_TARGET" "$(stat -c '%s bytes, %y' "$VIS_TARGET")"
  exit 0
fi
[ "$NEED_ENGINE" = 1 ] && say "engine build needed (commit=$MARK, force=$FORCE_REBUILD)"
[ "$NEED_VISION" = 1 ] && say "vision reader build needed (commit=$MARK, force=$FORCE_REBUILD)"

# ---- ROCm 环境（与 setup.py build_engine_hip 相同） ----
export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr
export ROCM_PATH="$ROCM" HIP_PATH="$ROCM"
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$ROCM/bin:$ROCM/llvm/bin:$PATH"
BITCODE=""
for d in "$ROCM/lib/llvm/amdgcn/bitcode" "$ROCM/amdgcn/bitcode"; do
  if [ -d "$d" ]; then BITCODE="$d"; break; fi
done
[ -n "$BITCODE" ] || die "ROCm bitcode directory not found under $ROCM (lib/llvm/amdgcn/bitcode or amdgcn/bitcode)"

# 构建目录可能来自另一个路径（例如从旧部署拷来的 build-q4lite）：CMake 缓存里记着旧源路径，
# 直接 configure 会报 "current CMakeCache.txt directory ... is different"。检测到就清空重建。
reset_moved_cache() {  # reset_moved_cache <build-dir> <expected-source-dir>
  local b="$1" want="$2" got=""
  [ -f "$b/CMakeCache.txt" ] || return 0
  got="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$b/CMakeCache.txt" | head -1)"
  if [ -n "$got" ] && [ "$got" != "$want" ]; then
    say "build dir $b was configured for $got; clearing stale cache and rebuilding from scratch"
    rm -rf "$b"
  fi
}

if [ "$NEED_ENGINE" = 1 ]; then
  reset_moved_cache "$BUILD" "$SRC"
  mkdir -p "$BUILD"
  say 'cmake configure engine (-DSTRATA_GEOMETRY=q4_lite)'
  cmake -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$(command -v ninja)" \
    -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_GEOMETRY="$GEOMETRY" \
    -DSTRATA_ENABLE_HIP=ON \
    -DSTRATA_ENABLE_CUDA=OFF \
    -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_PREFILL_MMQ=ON \
    -DSTRATA_Q6K_EXPERTS=ON \
    -DSTRATA_MMQ_KQUANTS=ON \
    -DSTRATA_NATIVE_EXPERTS=ON \
    -DCMAKE_HIP_ARCHITECTURES="$AMDGPU_TARGET" \
    -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM" \
    -DCMAKE_PREFIX_PATH="$ROCM" \
    -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM --rocm-device-lib-path=$BITCODE" \
    -DSTRATA_GGML_DIR="$LLAMA" \
    -DSTRATA_ROCWMMA_INCLUDE_DIR="$ROCWMMA/library/include"

  say "cmake build target strata (-j $JOBS)"
  # 与 setup.py 的 cmake_build 一致：失败重试一次（只补编剩余目标）
  if ! cmake --build "$BUILD" --target strata -j "$JOBS"; then
    say '(build stopped — retrying once)'
    cmake --build "$BUILD" --target strata -j "$JOBS"
  fi
  [ -x "$TARGET_BIN" ] || die "build finished but $TARGET_BIN not found"
  printf '%s' "$MARK" > "$BUILD/.strata-build-commit"
  say "engine built: $TARGET_BIN"
  stat -c '  size: %s bytes, mtime: %y' "$TARGET_BIN"
  printf '  BUILD_DIR=%s\n' "$BUILD"
else
  say "engine up to date: $TARGET_BIN"
fi

if [ "$VISION_NEEDED" = 1 ] && [ "$NEED_VISION" = 1 ]; then
  # CPU 阅读器：不链接 ROCm；llama.cpp 的 mtmd 来自 third_party/llama.cpp。
  # STRATA_PORTABLE=OFF（默认 vision_portable=0）= 本机原生指令集（与 2026-12-29 latest 构建一致）。
  PORTABLE_FLAG=OFF
  [ "${VISION_PORTABLE:-0}" = 1 ] && PORTABLE_FLAG=ON
  reset_moved_cache "$VISION_BUILD" "$SRC/tools/vision"
  mkdir -p "$VISION_BUILD" "$BIN_DIR_ABS"
  say "cmake configure strata-vision (CPU reader, STRATA_PORTABLE=$PORTABLE_FLAG)"
  cmake -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$(command -v ninja)" \
    -S "$SRC/tools/vision" -B "$VISION_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_PORTABLE="$PORTABLE_FLAG" \
    -DLLAMA_DIR="$LLAMA" \
    -DSTRATA_VISION_CUDA=OFF \
    -DSTRATA_VISION_HIP=OFF \
    -DSTRATA_VISION_SYCL=OFF

  say "cmake build target strata-vision (-j $JOBS)"
  if ! cmake --build "$VISION_BUILD" --target strata-vision -j "$JOBS"; then
    say '(build stopped — retrying once)'
    cmake --build "$VISION_BUILD" --target strata-vision -j "$JOBS"
  fi
  [ -x "$VIS_BIN" ] || die "vision build finished but $VIS_BIN not found"
  install -m 755 "$VIS_BIN" "$VIS_TARGET.tmp.$$"
  mv -f "$VIS_TARGET.tmp.$$" "$VIS_TARGET"
  printf '%s' "$MARK" > "$VISION_BUILD/.strata-build-commit"
  say "vision reader installed: $VIS_TARGET"
  stat -c '  size: %s bytes, mtime: %y' "$VIS_TARGET"
else
  [ "$VISION_NEEDED" = 1 ] && say "vision reader up to date: $VIS_TARGET"
fi

say 'step 02 done'
REMOTE
