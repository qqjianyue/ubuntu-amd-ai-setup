#!/usr/bin/env bash
# stop.sh — 停止 ~/ubuntu-amd-ai-setup/engine-vllm-rocm 的 vLLM 服务（只按 run/vllm.pid，不做全局 pkill）
set -uo pipefail
V="$HOME/ubuntu-amd-ai-setup/engine-vllm-rocm"
PIDFILE="$V/run/vllm.pid"

if [ ! -f "$PIDFILE" ]; then
  echo "not running (no pid file)"
  exit 0
fi
PID="$(cat "$PIDFILE")"
if ! kill -0 "$PID" 2>/dev/null; then
  echo "not running (pid $PID gone)"
  rm -f "$PIDFILE"
  exit 0
fi

echo "stopping pid=$PID ..."
kill -TERM "$PID" 2>/dev/null || true
for _ in $(seq 1 60); do
  if ! kill -0 "$PID" 2>/dev/null; then
    rm -f "$PIDFILE"
    echo "stopped"
    exit 0
  fi
  sleep 1
done
echo "still alive after 60s, SIGKILL"
kill -KILL "$PID" 2>/dev/null || true
sleep 1
rm -f "$PIDFILE"
echo "killed"
