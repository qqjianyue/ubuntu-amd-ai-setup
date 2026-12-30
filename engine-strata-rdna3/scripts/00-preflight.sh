#!/usr/bin/env bash
# 00-preflight.sh — 只读检查，不修改本地或远端任何东西，也不动 Avallon 的任何文件/进程。
# 输出里不出现私密配置的值。审核阶段可反复运行。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf

log 'checking local configuration (read-only)'
[ -f "$PUB_CONF" ] || die "missing $PUB_CONF (parent project machine config)"
[ -f "$PRIVATE_CONF" ] || die "missing private config: $PRIVATE_CONF (values never read here)"
printf '  config files: OK (engine-strata-rdna3/config/strata.conf + parent ubuntu.conf + private conf present)\n'
eval_conf
# 目录指向校验（2026-12-26）：本机配置问题先于远端连通性报出来。
# local_cache_dir / backup_dir 指向别的机器的路径时立刻停，并明确告诉用户改哪一个键。
check_data_dirs "${RAW_LOCAL_CACHE_DIR:-}" "$(local_path "$LOCAL_CACHE_DIR")"
if ! ssh_ok; then die "ssh $SSH_TARGET failed — check ~/.ssh/config alias and key"; fi
printf '  ssh %s: OK\n' "$SSH_TARGET"

log 'local pre-download cache (workspace + backup root, read-only)'
BACKUP_ROOT="$(data_backup_root)"
printf '  workspace cache : %s\n' "$(local_path "$LOCAL_CACHE_DIR")"
printf '  backup root     : %s\n' "${BACKUP_ROOT:-<not set: config/data-backup.conf>}"
# 条目与 upload-downloads.sh 一致：rel|required|下载 URL|label（URL 仅在缺失时提示用）
CHECK_ENTRIES=(
  "model/$GGUF_SHARD1|1|$HF_ENDPOINT/$HF_REPO/resolve/main/$GGUF_REPO_PATH/$GGUF_SHARD1|Qwen4 UD-Q4_K_M shard 1"
  "model/$GGUF_SHARD2|1|$HF_ENDPOINT/$HF_REPO/resolve/main/$GGUF_REPO_PATH/$GGUF_SHARD2|Qwen4 UD-Q4_K_M shard 2"
  "dflash2/$DFLASH_MODEL|1|$HF_ENDPOINT/$DFLASH_REPO/resolve/main/$DFLASH_MODEL|DFlash2 model.safetensors"
  "dflash2/$DFLASH_CONFIG|1|$HF_ENDPOINT/$DFLASH_REPO/resolve/main/$DFLASH_CONFIG|DFlash2 config.json"
  "src/$STRATA_SRC_TAR|0|$STRATA_TARBALL_URL|Strata-rdna3 source tarball"
  "src/$LLAMA_SRC_TAR|0|$LLAMA_TARBALL_URL|llama.cpp source tarball"
  "src/$ROCWMMA_SRC_TAR|0|$ROCWMMA_TARBALL_URL|rocWMMA source tarball"
)
if [ -n "${VISION_MMPROJ:-}" ]; then
  CHECK_ENTRIES+=("model/$VISION_MMPROJ|1|$HF_ENDPOINT/${VISION_MMPROJ_REPO:-ggml-org/Qwen4-35B-A3B-GGUF}/resolve/main/$VISION_MMPROJ|Qwen4 vision projector (mmproj Q8_0)")
fi
n_ws=0; n_bk=0; n_miss=0
for e in "${CHECK_ENTRIES[@]}"; do
  IFS='|' read -r rel req url label <<< "$e"
  lf="$(resolve_local_cached "$rel" || true)"
  if [ -z "$lf" ]; then
    st='MISSING'; n_miss=$((n_miss + 1))
    printf '  [%-9s] %-52s %s\n' "$st" "$rel" "$label"
    printf '            download: %s\n' "$url"
    if [ "$req" = 1 ]; then
      printf '            (必需；缺失时 04-download-model.sh 会在远端从 hf-mirror 重下)\n'
    else
      printf '            (可选；缺失时 01-fetch-src.sh 会本地下载或远端兜底)\n'
    fi
  else
    bk_prefix="$(local_path "$BACKUP_ROOT")/"
    if [ -n "$BACKUP_ROOT" ] && [ "${lf#"$bk_prefix"}" != "$lf" ]; then
      st='backup'; n_bk=$((n_bk + 1))
    else
      st='workspace'; n_ws=$((n_ws + 1))
    fi
    printf '  [%-9s] %-52s %s\n' "$st" "$rel" "$label"
  fi
done
printf '  summary: workspace=%s backup=%s missing=%s\n' "$n_ws" "$n_bk" "$n_miss"

log 'remote read-only probe'
remote_exec <<'REMOTE'
ROCM="$(rp "$ROCM_PREFIX")"
DEPLOY="$(rp "$DEPLOY_ROOT")"
PORT_NUM="$PORT"

printf '== OS / kernel / CPU ==\n'
. /etc/os-release 2>/dev/null || true
printf '  %s %s, kernel %s, threads %s\n' "${NAME:-?}" "${VERSION_ID:-?}" "$(uname -r)" "$(nproc)"

printf '== GPU (read-only) ==\n'
for dev in /sys/class/drm/card*/device; do
  [ -e "$dev/vendor" ] || continue
  v="$(cat "$dev/vendor" 2>/dev/null || true)"
  [ "$v" = "0x1002" ] || continue
  name="$(cat "$dev/product_name" 2>/dev/null || cat "$dev/uevent" 2>/dev/null | sed -n 's/^PCI_ID=//p' || true)"
  total="$(cat "$dev/mem_info_vram_total" 2>/dev/null || echo 0)"
  used="$(cat "$dev/mem_info_vram_used" 2>/dev/null || echo 0)"
  printf '  %s  vram %s / %s MiB used\n' "${dev%/device}" "$((used / 1048576))" "$((total / 1048576))"
  awk -v u="$used" -v t="$total" 'BEGIN { printf "  vram free: %.1f GiB (need >= %s GiB free)\n", (t-u)/1073741824, ENVIRON["MIN_FREE_VRAM_GIB"] }'
done
if [ -x "$ROCM/bin/rocminfo" ]; then
  printf '  gfx targets: '; "$ROCM/bin/rocminfo" 2>/dev/null | grep -oE '\bgfx[0-9a-f]+\b' | sort -u | tr '\n' ' '; printf '\n'
else
  printf '  rocminfo: not found under %s\n' "$ROCM"
fi

printf '== ROCm prefix (reused read-only from parent project: %s) ==\n' "$ROCM"
if [ -d "$ROCM" ]; then
  for p in bin/hipcc lib/llvm/bin/clang++ include/hip/hip_runtime.h include/rocm-core/rocm_version.h lib/cmake/hip-lang/hip-lang-config.cmake; do
    if [ -e "$ROCM/$p" ]; then printf '  OK      %s\n' "$p"; else printf '  MISSING %s\n' "$p"; fi
  done
  ls "$ROCM"/lib/libhipblas.so* >/dev/null 2>&1 && printf '  OK      lib/libhipblas.so*\n' || printf '  MISSING lib/libhipblas.so*\n'
  if [ -f "$ROCM/include/rocm-core/rocm_version.h" ]; then
    printf '  rocm version: '; grep -E '^#define ROCM_VERSION_(MAJOR|MINOR|PATCH)' "$ROCM/include/rocm-core/rocm_version.h" | awk '{printf "%s ", $3} END {print ""}'
  fi
  for d in lib/llvm/amdgcn/bitcode amdgcn/bitcode; do [ -d "$ROCM/$d" ] && printf '  bitcode dir: %s\n' "$d"; done
else
  printf '  MISSING ROCm prefix %s\n' "$ROCM"
fi

printf '== toolchain ==\n'
for c in cmake ninja g++ gcc python3 git tar sha256sum curl openssl ss; do
  if command -v "$c" >/dev/null 2>&1; then printf '  %-10s %s\n' "$c" "$(command -v "$c")"; else printf '  %-10s MISSING\n' "$c"; fi
done
printf '  python: '; python3 --version 2>/dev/null || true
if python3 -m venv --help >/dev/null 2>&1; then printf '  python venv: OK\n'; else printf '  python venv: MISSING (python3-venv)\n'; fi

printf '== memory / disk ==\n'
free -h | awk 'NR==1 || /^Mem:/ {print "  " $0}'
echo "  min free RAM required by start.sh: ${MIN_FREE_RAM_GIB} GiB"
df -h "$HOME" 2>/dev/null | awk 'NR==2 {print "  home disk: " $4 " free of " $2}'
printf '  NOTE: model downloads (~36 GB) + pack/experts.bin (~20 GB) + trunk (~few GB) need ~90-120 GB free\n'

printf '== port / conflicting services (read-only) ==\n'
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ":${PORT_NUM} "; then
  printf '  port %s: IN USE\n' "$PORT_NUM"
else
  printf '  port %s: free\n' "$PORT_NUM"
fi
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ':8080 '; then
  printf '  port 8080: IN USE (parent Avalon service?)\n'
else
  printf '  port 8080: free\n'
fi
AV="$(pgrep -af 'Avalon/build/bin/llama-server' 2>/dev/null | cut -c1-160 || true)"
if [ -n "$AV" ]; then
  printf '  AVALON PROCESS RUNNING (do NOT touch from these scripts; stop it manually before starting Strata):\n'
  printf '    %s\n' "$AV"
else
  printf '  no Avalon llama-server process found\n'
fi
STRATA_PROC="$(pgrep -af "$DEPLOY/src/Strata-rdna3/serve/server.py" 2>/dev/null | cut -c1-160 || true)"
if [ -n "$STRATA_PROC" ]; then printf '  Strata server already running:\n    %s\n' "$STRATA_PROC"; else printf '  no Strata server running\n'; fi

printf '== local pre-seeded downloads (remote copy) ==\n'
DL="$(rp "$DOWNLOADS_DIR")"
if [ -d "$DL" ]; then
  find "$DL" -maxdepth 2 -type f -printf '  %10s  %p\n' 2>/dev/null | sort -k2 | head -20 || true
else
  printf '  %s not created yet (run upload-downloads.sh / 04-download-model.sh)\n' "$DL"
fi
printf '== done (no changes made) ==\n'
REMOTE
