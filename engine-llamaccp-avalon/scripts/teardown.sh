#!/usr/bin/env bash
# teardown.sh — 受限重建：停服务、移除 unit、删除私有前缀部署目录。
# 呼应文章"回滚只需要删一个文件夹"：ROCm/Avalon/模型全在 deploy_root 下。
# 不删除：apt 安装的编译依赖、用户组、SSH 配置、系统包。
# API key 会备份后原位恢复，重建后客户端无需换 key。
# 必须显式 --yes 才会执行删除。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf

if [ "${1:-}" != --yes ]; then
  printf 'This stops the service and removes the deploy directory.\n'
  printf '  deploy_root : %s (relative to remote home)\n' "$DEPLOY_ROOT"
  printf '  service     : %s.service\n' "$SERVICE_NAME"
  printf '  unit        : /etc/systemd/system/%s.service\n' "$SERVICE_NAME"
  printf '  sysctl      : /etc/sysctl.d/99-avalon-mem.conf\n'
  printf 'To proceed: bash scripts/teardown.sh --yes\n'
  printf 'Then rebuild: bash scripts/setup-all.sh\n'
  exit 0
fi

# 防止配置误写导致删到远端家目录本身或根分区
case "$DEPLOY_ROOT" in
  ''|.|..|/*|*..*) die "unsafe deploy_root in llm.conf: '$DEPLOY_ROOT'" ;;
esac

log "tearing down $SERVICE_NAME and $DEPLOY_ROOT"
remote_exec_sudo <<'REMOTE'
UNIT="/etc/systemd/system/${SERVICE_NAME}.service"
ROOT="$(rp "$DEPLOY_ROOT")"

say 'stopping / disabling service'
if systemctl list-unit-files 2>/dev/null | grep -q "^${SERVICE_NAME}\.service"; then
  sudocmd systemctl disable --now "${SERVICE_NAME}.service" || true
fi
if [ -f "$UNIT" ]; then sudocmd rm -f "$UNIT"; fi
sudocmd systemctl daemon-reload

say 'removing kernel memory settings'
SYSCTL=/etc/sysctl.d/99-avalon-mem.conf
if [ -f "$SYSCTL" ]; then sudocmd rm -f "$SYSCTL"; fi
MEMLOCK=/etc/security/limits.d/99-avalon-memlock.conf
if [ -f "$MEMLOCK" ]; then sudocmd rm -f "$MEMLOCK"; fi

# API key 生成一次后跨重建保留：客户端无需换 key。备份文件短暂存在于 /tmp，
# 权限 600，内容不打印、不进日志，删完目录立即移回原位。
KEY="$(rp "$SERVICE_APIKEY_FILE")"
BAK="/tmp/avalon-api-key.$(id -u).bak"
if [ -s "$KEY" ]; then
  cp -p "$KEY" "$BAK"; chmod 600 "$BAK"
  say 'API key backed up for reuse after rebuild (value never printed)'
else
  printf '  no existing API key to preserve\n'
fi

say 'removing deploy directory'
printf '  will remove: %s\n' "$ROOT"
[ -d "$ROOT" ] || { printf '  not present, nothing to do\n'; exit 0; }
rm -rf -- "$ROOT"
if [ -d "$ROOT" ]; then printf 'ERROR: removal failed\n' >&2; exit 1; fi
if [ -s "$BAK" ]; then
  mkdir -p "$(dirname "$KEY")"
  mv "$BAK" "$KEY"; chmod 600 "$KEY"
  say 'API key restored to its original path'
fi
printf '  removed. apt packages, groups and ssh config are kept.\n'
say 'teardown done'
REMOTE
