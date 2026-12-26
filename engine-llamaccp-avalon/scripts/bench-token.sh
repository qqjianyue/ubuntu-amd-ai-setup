#!/usr/bin/env bash
# scripts/bench-token.sh — 对本项目已部署的 Avalon llama-server 测 prefill/decode token 性能。
#
# 测的是"没有 KV 缓存"的两项：
#   * prefill：~256K token 冷预填（cache_prompt=false + 每次不同随机前缀，cache_n 断言为 0）
#   * decode ：预填满 256K 之后的出字速度（同时给出含/不含投机解码命中两个口径）
#
# 用法：
#   bash scripts/bench-token.sh                      # 默认 256000 token × 3 轮
#   bash scripts/bench-token.sh --tokens 131072      # 换上下文长度
#   bash scripts/bench-token.sh --runs 5 --npredict 512
#   bash scripts/bench-token.sh --quick              # 16K 小样，先验证链路
#
# 轮次构成（固定 3 轮 + 1 个几秒的短对照，不区分 fast / 正常模式）：
#   run1/run2/run3  256K 冷预填 + decode，每轮换一套随机 token（seed 不同）→ 主体统计
#   ctl-2k          2048 token 短上下文对照 → 分离"每步固定成本" vs "随上下文增长的成本"
#
# 结果：远端 /tmp/bench-results.jsonl（每行一条 JSON），并打印汇总表 + 服务端日志切片。

set -euo pipefail
LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$LIB_DIR/.." && pwd)"
# shellcheck source=lib.sh
. "$LIB_DIR/lib.sh"

TOKENS=256000
RUNS=3
NPREDICT=256
MODE=full

while [ $# -gt 0 ]; do
  case "$1" in
    --tokens)   TOKENS="$2"; shift 2 ;;
    --runs)     RUNS="$2"; shift 2 ;;
    --npredict) NPREDICT="$2"; shift 2 ;;
    --quick)    MODE=quick; TOKENS=16384; RUNS=1; shift ;;
    -h|--help)  sed -n '2,22p' "$0"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

load_conf
eval_conf

REMOTE_PY=/tmp/avalon-bench-token.py
REMOTE_OUT=/tmp/bench-results.jsonl
APIKEY_REL="$SERVICE_APIKEY_FILE"

log "检查远端连通性"
ssh_ok || die "ssh $SSH_TARGET 不可达"

REMOTE_HOME="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'echo $HOME')"
[ -n "$REMOTE_HOME" ] || die "无法获取远端家目录"

log "上传基准脚本到远端 $REMOTE_PY"
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "cat > $REMOTE_PY" < "$LIB_DIR/bench-token.py"

log "定位服务端日志并记录行数（用于截取本次测试区间）"
LOG_FILE="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
  "ls -t $REMOTE_HOME/$LOG_DIR/*.log 2>/dev/null | head -1")"
if [ -z "$LOG_FILE" ]; then
  die "找不到服务端日志（$REMOTE_HOME/$LOG_DIR/*.log）"
fi
LOG_LINES_BEFORE="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "wc -l < '$LOG_FILE' | tr -d ' '")"
log "  日志：$LOG_FILE（测试前 $LOG_LINES_BEFORE 行）"

log "开始测试：tokens=$TOKENS runs=$RUNS n_predict=$NPREDICT mode=$MODE"
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
  "BENCH_URL='http://127.0.0.1:$PORT/' \
   BENCH_API_KEY_FILE='$APIKEY_REL' \
   BENCH_PROMPT_TOKENS='$TOKENS' \
   BENCH_RUNS='$RUNS' \
   BENCH_NPREDICT='$NPREDICT' \
   BENCH_MODE='$MODE' \
   BENCH_OUT='$REMOTE_OUT' \
   python3 $REMOTE_PY"

log "服务端日志切片（本次测试区间）"
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
  "tail -n +$((LOG_LINES_BEFORE + 1)) '$LOG_FILE' 2>/dev/null | \
   grep -Ei 'prompt eval time|eval time =|draft acceptance|graphs reused|\[mem\]|retrying with n_ubatch|cudaMalloc|sched_reserve' || true"

log "结果文件：远端 $REMOTE_OUT"
