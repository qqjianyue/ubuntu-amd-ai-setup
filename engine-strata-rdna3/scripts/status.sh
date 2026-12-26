#!/usr/bin/env bash
# status.sh — 只读查看远端 Strata 服务状态：profile / 进程 / /health / 端口 / 显存内存 / 日志尾部。
#
# 用法：bash scripts/status.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

ssh_ok || die "ssh $SSH_TARGET 不可达"
remote_exec <<'REMOTE'
DEPLOY="$(rp "$DEPLOY_ROOT")"
SRC="$(rp "$SRC_DIR")"
RUN="$(rp "$RUN_DIR")"
LOG="$(rp "$LOG_DIR")/strata-server.log"
EXE="$SRC/$BUILD_DIR/strata"

say "Strata status (port $PORT, profile: $(cat "$RUN/active-profile" 2>/dev/null || echo none))"
PID="$(cat "$RUN/server.pid" 2>/dev/null || true)"
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  printf '  server pid=%s running\n' "$PID"
else
  printf '  server: not running\n'
fi
printf '  process list:\n'
pgrep -af "$SRC/serve/server.py" 2>/dev/null | cut -c1-200 | sed 's/^/    /' || true
pgrep -af "$EXE" 2>/dev/null | cut -c1-200 | sed 's/^/    /' || true

printf '  /health: '
H="$(curl -s -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)"
printf '%s\n' "${H:-<no response>}"
printf '  /v1/models without key: HTTP %s (401 expected when api-key gate is on)\n' \
  "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null || echo 000)"
printf '  port %s listeners: %s\n' "$PORT" "$(ss -ltn 2>/dev/null | grep -c ":${PORT} " || true)"
VRAM_USED="$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1 || true)"
VRAM_TOTAL="$(cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null | sort -n | tail -1 || true)"
printf '  VRAM used / total: %s / %s MiB\n' "$(( ${VRAM_USED:-0} / 1048576 ))" "$(( ${VRAM_TOTAL:-0} / 1048576 ))"
free -h | sed -n 2p | sed 's/^/  /'
printf '  log tail (%s):\n' "$LOG"
tail -n 12 "$LOG" 2>/dev/null | cut -c1-200 | sed 's/^/    /' || printf '    (no log yet)\n'
REMOTE
