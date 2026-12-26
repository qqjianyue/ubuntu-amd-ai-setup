#!/usr/bin/env bash
# 02-install-rocm.sh — 把 ROCm 10.2 SDK archive 解到私有前缀，不动系统包。
# 依据 Avalon README："ROCm 10.2 needs no root: AMD's archive unpacked anywhere ...
#   the Linux kernel's own amdgpu driver is enough."
# 幂等：前缀已完整则跳过；tarball 已缓存则不重复下载。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
log 'installing ROCm into private prefix (no system packages touched)'
remote_exec <<'REMOTE'
ROCM="$(rp "$ROCM_PREFIX")"
TARBALL="$(rp "$CACHE_DIR")/$ROCM_TARBALL"
if [ "${ROCM_TARBALL_BASE}" = local ]; then
  URL="$(rp "$ROCM_TARBALL_LOCAL")"
  [ -s "$URL" ] || { printf 'ERROR: local tarball not found\n' >&2; exit 1; }
  TARBALL="$URL"
else
  URL="$ROCM_TARBALL_BASE/$ROCM_TARBALL"
fi

# 完整性判定：install.sh 需要的三项 + .info/version
rocm_ok() {
  [ -x "$ROCM/bin/amdclang++" ] && [ -x "$ROCM/bin/rocminfo" ] && [ -x "$ROCM/lib/llvm/bin/clang++" ]
}
if rocm_ok; then
  say 'ROCm private prefix already complete'
  [ -f "$ROCM/.info/version" ] && printf '  version: %s\n' "$(cut -d- -f1 "$ROCM/.info/version")"
else
  # 避免残留半成品干扰解压，只在目录里没有有效内容时重建
  mkdir -p "$(rp "$CACHE_DIR")" "$ROCM"
  if [ -s "$TARBALL" ]; then
    say 'using cached tarball'
  else
    say "downloading ROCm archive (resumable): $ROCM_TARBALL"
    curl -fL --retry 5 --retry-delay 3 -C - -o "$TARBALL" "$URL" || {
      [ -s "$TARBALL" ] || { printf 'ERROR: download failed: %s\n' "$URL" >&2; exit 1; }
    }
  fi
  say 'unpacking into private prefix'
  tar -xf "$TARBALL" -C "$ROCM"
fi

rocm_ok || { printf 'ERROR: unexpected archive layout under %s (need bin/amdclang++, bin/rocminfo, lib/llvm/bin/clang++)\n' "$ROCM" >&2; exit 1; }
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
say 'rocminfo GPU targets'
GFX="$("$ROCM/bin/rocminfo" 2>/dev/null | grep -oE '\bgfx[0-9a-f]+\b' | sort -u | tr '\n' ' ')"
printf '  %s\n' "${GFX:-<none>}"
case " $GFX " in
  *" $AMDGPU_TARGETS "*) printf '  target %s found: OK\n' "$AMDGPU_TARGETS" ;;
  *) printf 'ERROR: %s not reported by rocminfo (check render group membership / kernel amdgpu)\n' "$AMDGPU_TARGETS" >&2; exit 1 ;;
esac
say 'step 02 done'
REMOTE
