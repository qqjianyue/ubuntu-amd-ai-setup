#!/usr/bin/env bash
# start.sh — 用 setsid nohup 在远端拉起 Strata OpenAI 兼容服务（server.py --engine strata），并等到模型加载完成。
#
#   bash scripts/start.sh            # 默认 profile 取配置的 run_profile（strata.conf 为 dflash2）
#   bash scripts/start.sh nospec     # 无投机基线（--spec 2），覆盖配置里的 run_profile
#   STRATA_CONF_PROFILE=prod-dflash2-128k bash scripts/start.sh    # 使用 config/profiles/ 下固化的配置
#
# 行为：
#   * 启动前只读检查：本服务是否已在跑 / Avalon 是否在跑 / 端口占用 / 空闲显存 / 可用内存；
#     任一不满足直接拒绝并说明原因，**绝不**去停 Avalon 或改动它的任何文件（需要你手动停）。
#   * 日志 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/logs/strata-server.log（旧日志备份为 .bak.<时间戳>）；pid 写 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/run/server.pid。
#   * 就绪判据：/health 返回 200 且 "loaded": true（加载 35B+20GB 专家缓存需要几分钟）。
#   * 不写 systemd unit，不 sudo。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

# 默认运行档取配置的 run_profile（strata.conf 与各 config/profiles/*.conf 都定义；缺省回退 dflash2），
# 命令行参数可显式覆盖：bash scripts/start.sh nospec
PROFILE="${1:-${RUN_PROFILE:-dflash2}}"
case "$PROFILE" in
  dflash2|nospec) ;;
  -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
  *) die "unknown profile: $1 (use dflash2 or nospec)" ;;
esac

ssh_ok || die "ssh $SSH_TARGET 不可达"
log "starting Strata server on $SSH_TARGET (profile=$PROFILE, port=$PORT, config=${LLM_CONF#"$ROOT"/})"

remote_exec_extra "PROFILE=$(shquote "$PROFILE")" <<'REMOTE'
DEPLOY="$(rp "$DEPLOY_ROOT")"
SRC="$(rp "$SRC_DIR")"
BIN="$(rp "$BIN_DIR")"
LOG_DIR_ABS="$(rp "$LOG_DIR")"
RUN="$(rp "$RUN_DIR")"
EXE="$SRC/$BUILD_DIR/strata"
WRAPPER="$BIN/strata-serve.sh"
CFG="$RUN/qwen4-q4km-$PROFILE.json"
PIDFILE="$RUN/server.pid"
LOG="$LOG_DIR_ABS/strata-server.log"

say "checking prerequisites (profile=$PROFILE)"
[ -x "$WRAPPER" ] || die "missing wrapper $WRAPPER (run 05 => 06-install-service.sh)"
[ -s "$CFG" ] || die "missing run config $CFG (run 06-install-service.sh)"
[ -x "$EXE" ] || die "missing engine $EXE (run 02-build.sh)"
[ -x "$DEPLOY/.venv/bin/python" ] || die "missing venv $DEPLOY/.venv (run 03-setup-python.sh)"
mkdir -p "$LOG_DIR_ABS" "$RUN"

say 'checking conflicts (read-only; these scripts never stop Avalon)'
if pgrep -f "$SRC/serve/server.py" >/dev/null 2>&1; then
  die "a Strata server is already running (pid $(pgrep -f "$SRC/serve/server.py" | tr '\n' ' ')); run scripts/stop.sh first"
fi
if pgrep -f 'Avalon/build/bin/llama-server' >/dev/null 2>&1; then
  die "Avalon service is running (llama-server). It holds ~50 GB VRAM and most of the RAM; stop it manually first (these scripts do not touch Avalon), then rerun start.sh."
fi
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  die "port $PORT is already in use on the remote host"
fi

# 共享启动前资源闸门（三引擎单一真源：仓库根 scripts/resource-gate.sh，由 lib.sh 注入本远端流）。
# 阈值来自 strata.conf 的 min_free_vram_gib / min_free_ram_gib（load_conf 导出为环境变量）。
resource_gate "$MIN_FREE_VRAM_GIB" "$MIN_FREE_RAM_GIB" \
  || die "resource gate failed: not enough free VRAM/RAM (see above). Avalon or another GPU/memory process may still be holding it — stop it manually and rerun (these scripts never stop Avalon). PLE table (--ple-io ram) needs ~12 GB RAM."

say 'starting (setsid nohup)'
if [ -f "$LOG" ]; then cp -f "$LOG" "$LOG.bak.$(date +%Y%m%d-%H%M%S)" || true; fi
: > "$LOG"
setsid nohup "$WRAPPER" "$PROFILE" >> "$LOG" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$PIDFILE"
printf '%s\n' "$PROFILE" > "$RUN/active-profile"
printf '  pid=%s, profile=%s, log=%s\n' "$PID" "$PROFILE" "$LOG"

# core dump 收集器（常驻）：内核把引擎 core 经 apport 写到 /var/lib/apport/coredump，
# 这里把它收进 core_dir 并只保留最近 core_keep 个（崩溃频繁时防止撑爆磁盘）。
GC="$BIN/core-gc.sh"
GCLOG="$LOG_DIR_ABS/core-gc.log"
if [ -x "$GC" ]; then
  setsid nohup "$GC" loop >> "$GCLOG" 2>&1 < /dev/null &
  printf '%s\n' "$!" > "$RUN/core-gc.pid"
  printf '  core-gc pid=%s, log=%s\n' "$!" "$GCLOG"
else
  printf '  core-gc.sh missing (re-run 06-install-service.sh); wrapper still has core dump enabled\n'
fi

say 'waiting for /health ... "loaded": true (loading can take minutes)'
START="$(date +%s)"
LIMIT="${SERVICE_START_TIMEOUT:-1800}"
READY=0
while :; do
  NOW="$(date +%s)"; ELAPSED=$((NOW - START))
  if ! kill -0 "$PID" 2>/dev/null; then
    printf '  process exited after %ss\n' "$ELAPSED"
    break
  fi
  H="$(curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)"
  if printf '%s' "$H" | grep -Eq '"loaded"[[:space:]]*:[[:space:]]*true'; then READY=1; break; fi
  if [ "$ELAPSED" -ge "$LIMIT" ]; then break; fi
  if [ $((ELAPSED % 15)) -lt 2 ] 2>/dev/null; then
    printf '  %ss: %s\n' "$ELAPSED" "${H:-no response yet}"
  fi
  sleep 2
done
if [ "$READY" != 1 ]; then
  printf 'ERROR: server did not become ready within %ss\n' "$LIMIT" >&2
  printf '  health: %s\n' "${H:-<none>}" >&2
  printf '  --- log tail (%s) ---\n' "$LOG" >&2
  tail -n 50 "$LOG" >&2 || true
  die "start failed"
fi
printf '  READY in %ss\n' "$(( $(date +%s) - START ))"
say 'health'
printf '  %s\n' "$H"
say 'engine log highlights'
grep -Ei 'DFlash2 drafter|profile .*ranked pairs|expert cache|ready: http|Error|failed|OOM|out of memory' "$LOG" | tail -n 20 | sed 's/^/  /' || true
say 'done — stop with scripts/stop.sh, benchmark with scripts/bench-stream.sh'
REMOTE
