#!/usr/bin/env bash
# 03-build-avalon.sh — 编译 Avalon 的 HIP 后端（gfx1100），不下载模型。
# 源码获取：优先使用源码 tarball 解包（跳过 git clone）；仅 tarball 完全不可得时
# 才回退到上游 install.sh 的 git clone（本机 git 智能 HTTP 极慢，会打 REPO_URL 镜像补丁）。
# 复用上游 install.sh（SKIP_MODEL=1），cmake 增量构建，幂等。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
log 'building Avalon llama-server (HIP backend)'
remote_exec <<'REMOTE'
ROCM="$(rp "$ROCM_PREFIX")"
[ -x "$ROCM/bin/amdclang++" ] || { printf 'ERROR: ROCm prefix missing, run 02 first\n' >&2; exit 1; }
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$ROCM/bin:$PATH"

AVALON="$(rp "$AVALON_DIR")"
CACHE="$(rp "$CACHE_DIR")"
UPSTREAM="$CACHE/avalon-install.sh"
PATCHED="$CACHE/avalon-install.patched.sh"
SRC_TAR="$CACHE/${AVALON_SRC_TARBALL:-avalon-src.tar.gz}"

# --- 1) 若 cache 里没有有效 tarball，尝试静态 HTTP 直连下载 -------------------
# 本机实测：github.com 的 git 智能 HTTP 300s 超时；gh-proxy.com 的 git pack ~1.6 KB/s；
# codeload/raw 静态 HTTP 约 46 KB/s。因此 tarball 是唯一可行的源码获取路径。
if [ ! -f "$SRC_TAR" ] || ! gzip -t "$SRC_TAR" 2>/dev/null; then
  rm -f "$SRC_TAR"
  if [ -n "${AVALON_SRC_URL:-}" ]; then
    say 'fetching Avalon source tarball via static HTTP (git clone is blocked/slow here)'
    curl -fL --retry 3 --retry-delay 3 --connect-timeout 15 --max-time 900 \
      -o "$SRC_TAR.part" "$AVALON_SRC_URL" || true
    if [ -f "$SRC_TAR.part" ] && gzip -t "$SRC_TAR.part" 2>/dev/null; then
      mv "$SRC_TAR.part" "$SRC_TAR"
      printf '  downloaded: %s (%s bytes)\n' "$SRC_TAR" "$(stat -c %s "$SRC_TAR")"
    else
      rm -f "$SRC_TAR.part"
      say 'WARN: source tarball download failed'
    fi
  fi
fi

# --- 2) tarball 路径：解包 + 从源码目录内运行 install.sh ----------------------
if [ -f "$SRC_TAR" ] && gzip -t "$SRC_TAR" 2>/dev/null; then
  say 'using Avalon source tarball (git clone skipped)'
  if [ "${AVALON_SRC_FORCE:-0}" = 1 ] || [ ! -f "$AVALON/ggml/src/ggml-cuda/moe-cache.cu" ]; then
    mkdir -p "$AVALON"
    tar xzf "$SRC_TAR" -C "$AVALON" --strip-components=1
    printf '  unpacked into %s\n' "$AVALON"
  else
    printf '  source already unpacked in %s\n' "$AVALON"
  fi
  # 关键：上游 install.sh 检测 script_dir/ggml/src/ggml-cuda/moe-cache.cu，
  # 命中即 "using the clone in $AVALON_DIR"，无需 REPO_URL 补丁、无需 .git。
  SCRIPT="$AVALON/install.sh"
  [ -f "$SCRIPT" ] || { printf 'ERROR: tarball missing install.sh\n' >&2; exit 1; }
  printf '  script: %s (upstream, unpatched)\n' "$SCRIPT"

# --- 3) 兜底：git clone（本机很慢，仅作最后手段） -----------------------------
else
  say 'WARN: falling back to git clone (slow on this host; prefetch the tarball instead)'
  say 'fetching upstream install.sh'
  MIRROR_OK=0
  if [ -n "${GIT_MIRROR_PREFIX:-}" ] && \
     curl -fsSL --retry 2 --retry-delay 2 --connect-timeout 15 -o "$UPSTREAM" "${GIT_MIRROR_PREFIX}${AVALON_INSTALL_SH}"; then
    MIRROR_OK=1
    printf '  source: mirror prefix %s\n' "$GIT_MIRROR_PREFIX"
  else
    [ -z "${GIT_MIRROR_PREFIX:-}" ] || say 'WARN: mirror prefix unreachable; falling back to direct GitHub'
    curl -fsSL --retry 5 --retry-delay 3 -o "$UPSTREAM" "$AVALON_INSTALL_SH"
    printf '  source: direct %s\n' "$AVALON_INSTALL_SH"
  fi
  cp "$UPSTREAM" "$PATCHED"

  # 注意：git ls-remote 只验证握手，不代表 git pack 能快速传输；这里只做可用性判断。
  MIRROR_REPO="${GIT_MIRROR_PREFIX:-}${AVALON_REPO}"
  if [ "${PATCH_REPO_URL:-1}" = 1 ] && [ "$MIRROR_OK" = 1 ] && \
     timeout 40 git ls-remote "$MIRROR_REPO" HEAD >/dev/null 2>&1; then
    # 唯一补丁：REPO_URL 换成镜像前缀。其余逻辑完全保留上游。
    sed -i "s#^REPO_URL=.*#REPO_URL=${GIT_MIRROR_PREFIX}${AVALON_REPO}#" "$PATCHED"
    grep -q "^REPO_URL=${GIT_MIRROR_PREFIX}${AVALON_REPO}$" "$PATCHED" || {
      printf 'ERROR: REPO_URL patch did not apply; review the patched script\n' >&2; exit 1; }
    say 'controlled patch applied: REPO_URL -> mirror prefix'
  else
    say 'upstream REPO_URL left as is (mirror unavailable for git, or patch_repo_url=0)'
  fi
  printf '  patch diff vs upstream:\n'
  diff -u "$UPSTREAM" "$PATCHED" | sed 's/^/  /' || true
  SCRIPT="$PATCHED"
fi

say 'running upstream install.sh with SKIP_MODEL=1 (10-30 min build)'
env \
  ROCM_PATH="$ROCM" \
  AVALON_MODEL="$AVALON_MODEL" \
  AVALON_DIR="$AVALON" \
  MODEL_DIR="$(rp "$MODEL_DIR")" \
  BIN_DIR="$(rp "$BIN_DIR")" \
  AMDGPU_TARGETS="$AMDGPU_TARGETS" \
  AVALON_DRAFT_VOCAB="$DRAFT_VOCAB" \
  JOBS="${BUILD_JOBS:-$(nproc)}" \
  SKIP_MODEL=1 \
  bash "$SCRIPT"

SERVER="$AVALON/build/bin/llama-server"
[ -x "$SERVER" ] || { printf 'ERROR: build produced no llama-server\n' >&2; exit 1; }
say "built: $SERVER"
"$SERVER" --version 2>/dev/null | head -2 | sed 's/^/  /' || true
say 'step 03 done'
REMOTE
