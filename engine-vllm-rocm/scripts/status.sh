#!/usr/bin/env bash
# status.sh — vLLM 服务状态 / 健康检查 / 资源占用
set -uo pipefail
V="$HOME/ubuntu-amd-ai-setup/engine-vllm-rocm"
PIDFILE="$V/run/vllm.pid"

if [ -f "$PIDFILE" ]; then
  PID="$(cat "$PIDFILE")"
  if kill -0 "$PID" 2>/dev/null; then
    echo "pid: $PID ($(ps -p "$PID" -o etime= | tr -d ' ') elapsed)"
  else
    echo "pid: $PID (gone)"
  fi
else
  echo "pid: (no pid file)"
fi

echo -n "health: "
curl -s -m 5 -o /dev/null -w 'http=%{http_code}\n' http://127.0.0.1:8082/health || echo 'unreachable'
if [ -s "$V/etc/api-key" ]; then
  echo -n "models: "
  curl -s -m 8 -H "Authorization: Bearer $(cat "$V/etc/api-key")" http://127.0.0.1:8082/v1/models \
    | python3 -c "import sys,json; print([m['id'] for m in json.load(sys.stdin).get('data',[])])" 2>/dev/null || echo '?'
fi
echo "vram_used_gib: $(awk '{printf "%.1f", $1/1024/1024/1024}' /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null)"
free -g | awk 'NR==2{printf "mem: used=%sGi avail=%sGi\n",$3,$7}'
echo '--- log tail ---'
tail -5 "$V/logs/serve.log"
