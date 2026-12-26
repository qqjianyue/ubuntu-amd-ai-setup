#!/usr/bin/env bash
# scripts/restart-service.sh — 优雅停止当前 Avalon 实例，并用 setsid nohup 拉起新实例。
#
# 明确不做的事：不写 systemd unit、不 daemon-reload、不 enable、不 systemctl start
#   （本项目的 systemd 单元 avalon-server 被刻意钉死为 mask/inactive，服务一律 setsid nohup 托管）。
#
# 用法：
#   bash scripts/restart-service.sh          # 停旧 → 重新生成 wrapper → 拉起 → 等就绪 → 打印启动日志
#
# 说明：
#   * wrapper 由 scripts/start-once.sh --generate-only 重新生成（参数真源是 config/llm.conf）。
#   * 旧日志会备份成 <log>.bak.<时间戳>，新实例写进 <log>。
#   * 就绪判据：/health 返回 {"status":"ok"}（加载中会返回 503 / "Loading model"）。
set -euo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$LIB_DIR/.." && pwd)"
# shellcheck source=lib.sh
. "$LIB_DIR/lib.sh"

load_conf
eval_conf

log "重新生成启动 wrapper（参数真源：config/llm.conf）"
bash "$LIB_DIR/start-once.sh" --generate-only

log "停止旧实例并拉起新实例"
remote_exec <<'REMOTE'
say "stopping old instance (SIGINT)"
LOG="$HOME/$LOG_DIR/avalon-nohup.log"
ONCE="$HOME/$(dirname "$SERVICE_WRAPPER")/avalon-start-once.sh"

OLD="$(pgrep -f 'Avalon/build/bin/llama-server' | head -1 || true)"
if [ -n "$OLD" ]; then
  echo "  old pid=$OLD"
  kill -INT "$OLD" 2>/dev/null || true
  i=0
  while [ "$i" -lt 60 ]; do
    kill -0 "$OLD" 2>/dev/null || break
    sleep 1
    i=$((i + 1))
  done
  if kill -0 "$OLD" 2>/dev/null; then
    kill -9 "$OLD" 2>/dev/null || true
    echo "  SIGKILL"
  else
    echo "  优雅退出，用时 ${i}s"
  fi
else
  echo "  没有在跑的实例"
fi
sleep 2
echo "  残留进程数: $(pgrep -f 'Avalon/build/bin/llama-server' | wc -l)"
CARD_DEV="$(for d in /sys/class/drm/card*/device; do b="${d%/device}"; b="${b##*/}"; case "$b" in card*-*) continue ;; esac; printf '%s' "$d"; break; done)"
echo "  显存: $(cat "${CARD_DEV:-/sys/class/drm/card1/device}/mem_info_vram_used" 2>/dev/null || echo 0) B"
free -h | sed -n '1,3p' | sed 's/^/  /'

say "backing up log and starting new instance"
if [ -f "$LOG" ]; then
  cp "$LOG" "$LOG.bak.$(date +%Y%m%d-%H%M%S)" || true
fi
: > "$LOG"
START="$(date +%s)"
setsid nohup "$ONCE" >> "$LOG" 2>&1 < /dev/null &
echo "  launched, waiting for readiness..."

READY=0
for i in $(seq 1 900); do
  H="$(curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)"
  case "$H" in
    *'"status":"ok"'*) echo "  READY in $(( $(date +%s) - START ))s"; READY=1; break ;;
  esac
  if ! pgrep -f 'Avalon/build/bin/llama-server' > /dev/null; then
    echo "  进程在 ${i}s 后消失，启动失败"
    break
  fi
  sleep 1
done
[ "$READY" = 1 ] || { echo "  NOT READY"; }

say "startup log"
cat "$LOG" || true

say "process"
pgrep -a -f 'Avalon/build/bin/llama-server' | cut -c1-320 || true
REMOTE

log "完成；占用明细用 scripts/collect-usage.sh 采集"
