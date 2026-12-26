#!/usr/bin/env bash
# stop.sh — 停止本目录部署的 Strata 服务（server.py + 其引擎子进程）。
#
# 只匹配本部署自己的进程路径（$DEPLOY/src/Strata-rdna3/serve/server.py 与 build-q4lite/strata），
# 不会匹配或影响上级 Avallon 的 llama-server 或其它进程。
# 先对整个进程组发 SIGTERM（server.py 对 SIGTERM 走 Ctrl+C 优雅退出路径，会先 QUIT 引擎），
# 30s 不退再 SIGKILL；只匹配本部署进程。
#
# 用法：bash scripts/stop.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

ssh_ok || die "ssh $SSH_TARGET 不可达"
log "stopping Strata server on $SSH_TARGET"

remote_exec <<'REMOTE'
SRC="$(rp "$SRC_DIR")"
RUN="$(rp "$RUN_DIR")"
EXE="$SRC/$BUILD_DIR/strata"
PIDFILE="$RUN/server.pid"

is_ours() {
  [ -n "${1:-}" ] && [ -r "/proc/$1/cmdline" ] && tr '\0' ' ' < "/proc/$1/cmdline" | grep -Fq "$SRC/serve/server.py"
}

say 'stopping Strata server (if running)'
PIDS=""
if [ -f "$PIDFILE" ]; then
  p="$(cat "$PIDFILE" 2>/dev/null || true)"
  if is_ours "$p"; then PIDS="$p"; fi
fi
if [ -z "$PIDS" ]; then
  PIDS="$(pgrep -f "$SRC/serve/server.py" 2>/dev/null | tr '\n' ' ' || true)"
fi

if [ -z "${PIDS// /}" ]; then
  printf '  no Strata server running\n'
else
  for pid in $PIDS; do
    printf '  pid=%s -> SIGTERM process group\n' "$pid"
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  done
  i=0
  while [ "$i" -lt 30 ]; do
    alive=0
    for pid in $PIDS; do
      if kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    if [ "$alive" = 0 ]; then break; fi
    sleep 1
    i=$((i + 1))
  done
  for pid in $PIDS; do
    if kill -0 "$pid" 2>/dev/null; then
      printf '  pid=%s still alive after %ss -> SIGKILL process group\n' "$pid" "$i"
      kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
  done
  sleep 1
fi

# 安全兜底：只清理本部署 exe 路径残留的引擎子进程
LEFT="$(pgrep -f "$EXE" 2>/dev/null | tr '\n' ' ' || true)"
if [ -n "${LEFT// /}" ]; then
  printf '  leftover engine process(es): %s -> SIGTERM\n' "$LEFT"
  # shellcheck disable=SC2086
  kill -TERM $LEFT 2>/dev/null || true
  sleep 2
  LEFT="$(pgrep -f "$EXE" 2>/dev/null | tr '\n' ' ' || true)"
  if [ -n "${LEFT// /}" ]; then
    # shellcheck disable=SC2086
    kill -KILL $LEFT 2>/dev/null || true
  fi
fi
rm -f "$PIDFILE"

# core dump 收集器（本部署自己的 pidfile，只停自己的进程）
GCPIDFILE="$RUN/core-gc.pid"
if [ -f "$GCPIDFILE" ]; then
  g="$(cat "$GCPIDFILE" 2>/dev/null || true)"
  if [ -n "$g" ] && kill -0 "$g" 2>/dev/null; then
    printf '  core-gc pid=%s -> SIGTERM\n' "$g"
    kill -TERM "$g" 2>/dev/null || true
  fi
  rm -f "$GCPIDFILE"
fi

printf '  remaining Strata server process(es): %s\n' "$(pgrep -f "$SRC/serve/server.py" 2>/dev/null | tr '\n' ' ' || true)"
printf '  port %s listeners: %s\n' "$PORT" "$(ss -ltn 2>/dev/null | grep -c ":${PORT} " || true)"
VRAM_USED="$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1 || true)"
printf '  VRAM used: %s MiB\n' "$(( ${VRAM_USED:-0} / 1048576 ))"
free -h | sed -n 2p | sed 's/^/  /'
say 'stopped'
REMOTE
