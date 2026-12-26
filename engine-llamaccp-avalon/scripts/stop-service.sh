#!/usr/bin/env bash
# stop-service.sh — 应急脚本：登录目标机并停止 Avalon 的 systemd 服务。
#
#   bash scripts/stop-service.sh            # 停止服务（默认）
#   bash scripts/stop-service.sh --status   # 只看状态，不做任何变更
#
# 登录信息来自 config/ubuntu.conf（server）与 config/secret/ubuntu-private.conf
# （user / password），只在运行时读取，绝不打印、绝不写入日志或命令行参数。
#   * SSH 优先用已有的密钥（~/.ssh/id_rsa）；密钥被拒时才回退密码登录。
#   * 远端 sudo 密码仅经 ssh stdin 传入，由远端 askpass helper 从环境变量读取。
#
# 退出码：0 = 已停止（或 --status 查询成功）；2 = 登录超时；3 = 停止后服务仍非 inactive。
set -euo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "$LIB_DIR/lib.sh"

# ---- 可选参数 ---------------------------------------------------------------
ACTION=stop
case "${1:-}" in
  "" ) ;;
  --status) ACTION=status ;;
  -h|--help) sed -n '2,13p' "${BASH_SOURCE[0]}"; exit 0 ;;
  *) die "unknown option: $1 (use --status or --help)" ;;
esac

# ---- 读取配置（只进变量，不打印） --------------------------------------------
server="${server:-}"
server="$(conf_get "$PUB_CONF" server || true)"
user="$(private_get user)"
password="$(private_get password)"
[ -n "$server" ]   || die "server missing in $PUB_CONF"
[ -n "$user" ]     || die "user missing in private config"
[ -n "$password" ] || die "password missing in private config"

SERVICE_NAME_CONF="$(conf_get "$LLM_CONF" service_name || true)"
SERVICE_NAME_CONF="${SERVICE_NAME_CONF:-avalon-server}"

TARGET="${user}@${server}"
KEY_FILE="$HOME/.ssh/id_rsa"

MAX_ATTEMPTS="${MAX_ATTEMPTS:-48}"      # 默认 48 次
RETRY_INTERVAL="${RETRY_INTERVAL:-5}"   # 每次间隔 5s（约 4 分钟）

SSH_BASE=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=12
          -o ServerAliveInterval=30 -o ServerAliveCountMax=60 -o LogLevel=ERROR)
KEY_OPTS=(-o BatchMode=yes -o PreferredAuthentications=publickey -o IdentitiesOnly=yes)
PW_OPTS=(-o PreferredAuthentications=password -o PubkeyAuthentication=no
         -o NumberOfPasswordPrompts=1 -o BatchMode=no)

# ---- 本地 askpass helper：密码只在环境变量里，不落盘、不打印 -------------------
ASKPASS="/tmp/stop-service-askpass-$$"
trap 'unlink "$ASKPASS" 2>/dev/null || true' EXIT
printf '#!/usr/bin/env bash\nprintf "%%s" "${_STOP_SERVICE_PW-}"\n' > "$ASKPASS"
chmod 700 "$ASKPASS"
export _STOP_SERVICE_PW="$password"
export SSH_ASKPASS="$ASKPASS"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY="${DISPLAY:-:0}"

ssh_key_probe() {
  [ -f "$KEY_FILE" ] || return 1
  ssh "${SSH_BASE[@]}" "${KEY_OPTS[@]}" -i "$KEY_FILE" "$TARGET" 'true' 2>/dev/null
}
ssh_pw_probe() {
  ssh "${SSH_BASE[@]}" "${PW_OPTS[@]}" "$TARGET" 'true' 2>/dev/null
}

# ---- 带重试的登录：目标机在重启风暴里时 sshd 会 reset / banner 超时 -----------
MODE=""
for ((i = 1; i <= MAX_ATTEMPTS; i++)); do
  if ssh_key_probe; then
    MODE=key; break
  fi
  # 只有当密钥认证明确被拒时，才回退密码登录（避免在主机异常时反复喂密码触发封禁）
  err="$(ssh "${SSH_BASE[@]}" "${KEY_OPTS[@]}" -i "$KEY_FILE" "$TARGET" 'true' 2>&1 >/dev/null || true)"
  if printf '%s' "$err" | grep -q 'Permission denied'; then
    if ssh_pw_probe; then MODE=password; break; fi
  fi
  log "attempt ${i}/${MAX_ATTEMPTS}: target SSH not accepting login yet; retrying in ${RETRY_INTERVAL}s"
  sleep "$RETRY_INTERVAL"
done
[ -n "$MODE" ] || die "could not log in to target after ${MAX_ATTEMPTS} attempts — host may be unresponsive; rerun later"
if [ "$MODE" = key ]; then
  log "logged in (key auth)"
  SSH_RUN=("${SSH_BASE[@]}" "${KEY_OPTS[@]}" -i "$KEY_FILE")
else
  log "logged in (password auth via askpass)"
  SSH_RUN=("${SSH_BASE[@]}" "${PW_OPTS[@]}")
fi

# ---- 远端脚本（经 ssh stdin 发送，sudo 密码只走 stdin） ----------------------
if [ "$ACTION" = status ]; then
  REMOTE_ACTION='say "status only (no change)"
systemctl show "${UNIT}" --no-pager -p ActiveState -p SubState -p MainPID -p NRestarts -p Result -p UnitFileState | sed "s/^/  /"
ps -eo pid,pcpu,pmem,args | grep -E "[l]lama-server" | cut -c1-160 | sed "s/^/  /" || printf "  no llama-server process\n"'
else
  REMOTE_ACTION='say "before stop"
printf "  is-active: %s\n" "$(systemctl is-active "${UNIT}" 2>/dev/null || true)"
systemctl show "${UNIT}" --no-pager -p ActiveState -p SubState -p MainPID -p NRestarts -p Result -p UnitFileState | sed "s/^/  /"

say "stopping ${UNIT} (systemd stop; waits up to TimeoutStopSec, default 60s)"
sudocmd systemctl stop "${UNIT}"
sudocmd systemctl reset-failed "${UNIT}" 2>/dev/null || true
sleep 2

ACTIVE="$(systemctl is-active "${UNIT}" 2>/dev/null || true)"
say "after stop"
printf "  is-active: %s\n" "${ACTIVE:-unknown}"
systemctl show "${UNIT}" --no-pager -p ActiveState -p SubState -p MainPID -p NRestarts -p Result -p UnitFileState | sed "s/^/  /"
if ps -eo pid,pcpu,pmem,args | grep -E "[l]lama-server" | grep -v grep >/dev/null 2>&1; then
  printf "  remaining llama-server process(es):\n"
  ps -eo pid,pcpu,pmem,args | grep -E "[l]lama-server" | cut -c1-160 | sed "s/^/    /"
else
  printf "  no llama-server process remains\n"
fi
free -h | sed -n 2p | sed "s/^/  /"
case "${ACTIVE}" in
  inactive|failed) say "service is stopped"; exit 0 ;;
  *) printf "ERROR: service is still %s\n" "${ACTIVE}" >&2; exit 3 ;;
esac'
fi

{
  # 仅当需要 sudo 时才注入密码（--status 不传）
  if [ "$ACTION" = stop ]; then
    printf 'export SUDO_PASSWORD=%s\n' "$(shquote "$password")"
  fi
  printf '%s\n' "$REMOTE_PRELUDE"
  printf 'UNIT=%s\n' "$(shquote "${SERVICE_NAME_CONF}.service")"
  printf '%s\n' "$REMOTE_ACTION"
} | ssh "${SSH_RUN[@]}" "$TARGET" 'bash -s'