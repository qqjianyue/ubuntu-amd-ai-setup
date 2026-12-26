#!/usr/bin/env bash
# 01-install-deps.sh — 编译依赖、GPU 设备组、内核内存参数。
# 用户确认：允许 apt install；"不动系统包"的边界仅指 ROCm 本体。
# 本脚本幂等，可重复运行。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
log 'installing build dependencies and preparing GPU access'
remote_exec_sudo <<'REMOTE'
say 'apt: build toolchain'
export DEBIAN_FRONTEND=noninteractive
APT_PKGS=(build-essential cmake git ninja-build python3-venv python3-pip libssl-dev libgomp1 pkg-config)
sudocmd apt-get update -qq
sudocmd apt-get install -y --no-install-recommends "${APT_PKGS[@]}"
if [ -n "${APT_MIRROR:-}" ]; then
  printf '  NOTE: apt_mirror=%s is set but apt sources are left untouched on purpose.\n' "$APT_MIRROR"
  printf '        Change /etc/apt/sources.list.d/ubuntu.sources manually if you want a faster apt.\n'
fi

say 'GPU device groups (render, video)'
# 组变更对下一次 ssh 会话生效；每次步骤都是新的 ssh 会话
if id -nG | tr ' ' '\n' | grep -qx render && id -nG | tr ' ' '\n' | grep -qx video; then
  printf '  already a member of render + video\n'
else
  sudocmd usermod -aG render,video "$(id -un)"
  printf '  added to render + video (effective in the next ssh session)\n'
fi

say 'kernel memory settings for Avalon (AVALON_TUNE=1 equivalent)'
if [ "${AVALON_TUNE:-1}" = 1 ]; then
  SYSCTL_FILE=/etc/sysctl.d/99-avalon-mem.conf
  # 前四项 = 上游 AVALON_TUNE=1；vm.swappiness=1 额外压低换出倾向，
  # 与 systemd 的 MemorySwapMax=0 一起保证专家页不被换到 SSD 后再重读。
  SYSCTLS='vm.compaction_proactiveness = 0
vm.watermark_boost_factor = 0
vm.watermark_scale_factor = 30
vm.compact_unevictable_allowed = 0
vm.swappiness = 1'
  printf '%s\n' "$SYSCTLS" | sudocmd tee "$SYSCTL_FILE" >/dev/null
  sudocmd sysctl -q -p "$SYSCTL_FILE"
  printf '  wrote %s\n' "$SYSCTL_FILE"
  # 上游 install.sh 会检查 ulimit -l 并警告；systemd 已有 LimitMEMLOCK=infinity，
  # 这里再补 PAM limits，便于手动跑 launcher 时也能锁住专家页。
  printf '%s - memlock unlimited\n' "$(id -un)" | \
    sudocmd tee /etc/security/limits.d/99-avalon-memlock.conf >/dev/null
  printf '  wrote /etc/security/limits.d/99-avalon-memlock.conf\n'
else
  printf '  skipped (avalon_tune=0)\n'
fi

say 'prepare deploy directories'
for d in "$DEPLOY_ROOT" "$AVALON_DIR" "$MODEL_DIR" "$BIN_DIR" "$ETC_DIR" "$ENV_DIR" "$CACHE_DIR" "$LOG_DIR"; do
  mkdir -p "$(rp "$d")"
done
printf '  directories ready under %s\n' "$(rp "$DEPLOY_ROOT")"
say 'step 01 done'
REMOTE
