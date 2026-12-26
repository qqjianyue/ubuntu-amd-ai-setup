#!/usr/bin/env bash
# scripts/collect-usage.sh — 采集当前线上 Avalon 服务的占用明细（不重启、不改配置）。
#
# 采集口径与 BASELINE.md 的 A~E 各档完全一致：
#   * 启动参数与进程状态
#   * 服务端自己的 [mem] 记账（host avail / model dense-experts / gpu free / kv / pool）
#   * 显存：sysfs 三项 + 进程独占 VRAM（drm-resident-vram）
#   * 内存：free -h、/proc/<pid>/status、smaps_rollup、smaps 按映射聚合
#   * /slots（槽位与每槽上下文）
#   * 启动日志（头 60 行 + 尾 20 行）
#
# 用法：
#   bash scripts/collect-usage.sh
set -euo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$LIB_DIR/.." && pwd)"
# shellcheck source=lib.sh
. "$LIB_DIR/lib.sh"

load_conf
eval_conf

log "采集远端占用明细"
remote_exec <<'REMOTE'
PID="$(pgrep -f 'Avalon/build/bin/llama-server' | head -1 || true)"
if [ -z "$PID" ]; then
  echo "ERROR: 没有找到运行中的 llama-server 进程" >&2
  exit 1
fi
LOG="$(ls -t "$HOME/$LOG_DIR"/*.log 2>/dev/null | head -1 || true)"
KEY_FILE="$HOME/$SERVICE_APIKEY_FILE"

echo "===== 进程 / 启动参数 ====="
ps -o pid,etimes,rss,args --no-headers -p "$PID" | cut -c1-400
echo

echo "===== 服务端 [mem] 记账（触发一个小请求后取最新） ====="
if [ -s "$KEY_FILE" ]; then
  KEY="$(cat "$KEY_FILE")"
  curl -s -m 120 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d '{"prompt":[9707,11,1879],"n_predict":16,"cache_prompt":false,"temperature":0,"seed":1}' \
    "http://127.0.0.1:$PORT/completion" > /dev/null || true
  sleep 2
fi
if [ -n "$LOG" ]; then
  grep -a '\[mem\]' "$LOG" | tail -2 || true
fi
echo

echo "===== 显存（sysfs 全卡） ====="
CARD_DEV="$(for d in /sys/class/drm/card*/device; do b="${d%/device}"; b="${b##*/}"; case "$b" in card*-*) continue ;; esac; printf '%s' "$d"; break; done)"
[ -n "$CARD_DEV" ] || CARD_DEV="/sys/class/drm/card1/device"
for f in mem_info_vram_used mem_info_vram_total mem_info_gtt_used; do
  v="$(cat "$CARD_DEV/$f" 2>/dev/null || echo 0)"
  printf '%-22s %14s B = %7.2f GiB\n' "$f" "$v" "$(echo "$v" | awk '{print $1/1073741824}')"
done
echo "----- 进程独占 VRAM -----"
for fd in "/proc/$PID"/fd/*; do
  tgt="$(readlink "$fd" 2>/dev/null || true)"
  case "$tgt" in
    */renderD128) grep -E 'drm-total-vram|drm-shared-vram|drm-resident-vram' "/proc/$PID/fdinfo/${fd##*/}" || true ;;
  esac
done
echo

echo "===== 内存：系统级 ====="
free -h
echo "----- 进程 status -----"
grep -E 'VmRSS|VmSwap|VmSize|VmPeak|RssAnon|RssFile|RssShmem|Mlocked|Threads' "/proc/$PID/status" || true
echo "----- smaps_rollup -----"
grep -E '^(Rss|Pss|Private_Clean|Private_Dirty|Shared_Clean|Shared_Dirty|Anonymous|Locked|Swap):' "/proc/$PID/smaps_rollup" || true
echo

echo "----- smaps 按映射聚合（GiB） -----"
python3 - "$PID" <<'PY'
import sys, re, collections
pid = sys.argv[1]
groups = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
cur = None
for line in open(f"/proc/{pid}/smaps"):
    m = re.match(r'^([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ \S+ \S+\s*(.*)$', line)
    if m:
        lo, hi = int(m.group(1), 16), int(m.group(2), 16)
        path = m.group(4).strip() or "[anon]"
        size = (hi - lo) // 1024
        if path.startswith("/"):
            key = "FILE " + path.split("/")[-1][:26]
        elif path == "[anon]":
            key = "[anon] 匿名"
        else:
            key = path[:30]
        cur = groups[key]
        cur[0] += size
        continue
    m2 = re.match(r'^(Rss|Pss|Locked|Swap):\s+(\d+) kB', line)
    if m2 and cur is not None:
        cur[{'Rss': 1, 'Pss': 2, 'Locked': 3, 'Swap': 4}[m2.group(1)]] += int(m2.group(2))
print(f"{'mapping':40s} {'size':>9s} {'rss':>9s} {'locked':>9s} {'swap':>9s}")
for k, (sz, rss, pss, lck, swp) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"{k:40s} {sz/1048576:9.2f} {rss/1048576:9.2f} {lck/1048576:9.2f} {swp/1048576:9.2f}")
PY
echo

echo "===== slots ====="
if [ -s "$KEY_FILE" ]; then
  curl -s -m 20 -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/slots" \
    | python3 -c "import sys,json;d=json.load(sys.stdin);print('slots:',len(d));[print('  slot',s['id'],'n_ctx',s['n_ctx'],'spec',s.get('speculative')) for s in d]" \
    || echo "  /slots 取不到"
fi
echo

echo "===== 启动日志（头 60 行） ====="
if [ -n "$LOG" ]; then
  head -60 "$LOG"
  echo "----- 尾 20 行 -----"
  tail -20 "$LOG"
fi
REMOTE

log "采集完成"
