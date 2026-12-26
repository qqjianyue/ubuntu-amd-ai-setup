#!/usr/bin/env bash
# 02-build.sh — 在远端自编译 Strata-rdna3 的 Qwen4 专属引擎：build-q4lite/strata（HIP / gfx1100）。
#
# 与 fork 自带 setup.py 的区别（关键）：
#   * setup.py 的 HIP 构建默认几何是 flash_next，构建目录 build-hip，**不含** -DSTRATA_GEOMETRY=q4_lite；
#     Qwen4 必须按 docs/rdna3/QWEN4.md 用 q4_lite 几何编到 build-q4lite。
#   * setup.py 的 ggml / rocWMMA 下载 URL 指向 github.com（远端直连不通），源码已由 01-fetch-src.sh 放到
#     <src_dir>/third_party/{llama.cpp,rocwmma}；rocWMMA 头文件路径显式传给 CMake。
#   * ROCm 只读复用上级项目装好的私有前缀（默认 ~/ubuntu-amd-ai-setup/rocm-10.2.0），不安装 TheRock wheels、不改它。
#
# 只读使用 ROCm；构建产物全部写在 <src_dir>/build-q4lite 下（属于 Strata-rdna3 自己的目录）。
# 用法：
#   bash scripts/02-build.sh            # 已编译且源码未变则跳过
#   bash scripts/02-build.sh --rebuild  # 强制重新 configure + build
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

FORCE=0
case "${1:-}" in
  '') ;;
  --rebuild) FORCE=1 ;;
  -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
  *) die "unknown option: $1" ;;
esac

log "building q4_lite HIP engine on $SSH_TARGET (force_rebuild=$FORCE, jobs=$BUILD_JOBS)"
remote_exec_extra "FORCE_REBUILD=$(shquote "$FORCE")" <<'REMOTE'
SRC="$(rp "$SRC_DIR")"
ROCM="$(rp "$ROCM_PREFIX")"
BUILD="$SRC/$BUILD_DIR"
LLAMA="$SRC/third_party/llama.cpp"
ROCWMMA="$SRC/third_party/rocwmma"
TARGET_BIN="$BUILD/strata"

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

say 'checking host resources'
AVAIL_GIB="$(awk '/^MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo)"
printf '  MemAvailable: %s GiB, build_jobs=%s\n' "$AVAIL_GIB" "$BUILD_JOBS"
if pgrep -f 'Avalon/build/bin/llama-server' >/dev/null 2>&1; then
  if awk -v a="$AVAIL_GIB" 'BEGIN { exit (a < 16) }'; then
    die "Avalon is running and only $AVAIL_GIB GiB RAM is available; compiling would likely trigger OOM. Stop Avalon manually first (these scripts never touch it)."
  fi
  printf '  NOTE: Avalon is running; build uses lots of RAM (jobs=%s). If it fails/OOMs, stop Avalon manually and rerun.\n' "$BUILD_JOBS"
fi

# ---- 幂等：二进制存在且源码不比它新则跳过 ----
NEWER=""
if [ -x "$TARGET_BIN" ]; then
  NEWER="$(find "$SRC/CMakeLists.txt" "$SRC/cmake" "$SRC/src" "$SRC/include" \
                "$SRC/third_party/llama.cpp/ggml" -newer "$TARGET_BIN" -print -quit 2>/dev/null || true)"
fi
if [ -x "$TARGET_BIN" ] && [ "${FORCE_REBUILD:-0}" != 1 ] && [ -z "$NEWER" ]; then
  say "engine already built and up to date: $TARGET_BIN ($(stat -c '%s bytes, %y' "$TARGET_BIN"))"
  exit 0
fi
if [ -x "$TARGET_BIN" ] && [ -z "$NEWER" ]; then
  say "--rebuild requested: reconfiguring and building again"
else
  say "compiling q4_lite HIP engine (10-20+ minutes on first run)"
fi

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

JOBS="${BUILD_JOBS:-8}"
mkdir -p "$BUILD"

say 'cmake configure (-DSTRATA_GEOMETRY=q4_lite)'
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
say "engine built: $TARGET_BIN"
stat -c '  size: %s bytes, mtime: %y' "$TARGET_BIN"
printf '  BUILD_DIR=%s\n' "$BUILD"
say 'step 02 done'
REMOTE
