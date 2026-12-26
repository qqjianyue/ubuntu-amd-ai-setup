#!/usr/bin/env bash
# scripts/bench-multi.sh — 多流（多智能体并发）prefill/decode token 基准。
#
# 模拟 N 个智能体同时打到同一个 llama-server（默认 3 路 = 1 主 agent + 2 子 agent）：
# 每路流占用一个服务端 slot，测每路 prefill/decode 与批聚合吞吐，并与单流基准对照。
# 单流版本见 scripts/bench-token.sh；口径与结论记录见 BASELINE.md / benchmarks/。
#
# 用法：
#   bash scripts/bench-multi.sh                     # 默认 3 路统一规格 x16K prompt x512 tok x3 轮
#   bash scripts/bench-multi.sh --agents            # 1 主 + 2 子画像：主 16K/512，子 8K/2048
#   bash scripts/bench-multi.sh --tokens 65536      # 改每路 prompt 大小（统一规格模式）
#   bash scripts/bench-multi.sh --roles "main:32768:512,sub1:16384:2048,sub2:16384:2048"
#   bash scripts/bench-multi.sh --shared            # 共享前缀模式（观察 prompt cache 命中）
#   bash scripts/bench-multi.sh --runs 5 --npredict 1024
#
# 前提：服务端 slot 数 >= 流数（当前 llm.conf parallel_slots=3）。服务若按旧配置启动，
# 先重跑 start-once.sh / restart-service.sh。脚本运行前会读 /props total_slots 校验，不足会拒绝运行。
#
# 结果：远端 /tmp/bench-multi-results.jsonl（每路流一行 + 每轮一行批汇总），
#       本地打印汇总表 + 服务端日志切片。私密约定：API key 只在远端由脚本读取，绝不打印。

set -euo pipefail
LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$LIB_DIR/.." && pwd)"
# shellcheck source=lib.sh
. "$LIB_DIR/lib.sh"

STREAMS=3
TOKENS=16384
NPREDICT=512
RUNS=3
ROLES=""
SHARED=0
SHARED_TOKENS=8192
SUFFIX_TOKENS=1024

while [ $# -gt 0 ]; do
  case "$1" in
    --streams)       STREAMS="$2"; shift 2 ;;
    --tokens)        TOKENS="$2"; shift 2 ;;
    --npredict)      NPREDICT="$2"; shift 2 ;;
    --runs)          RUNS="$2"; shift 2 ;;
    --roles)         ROLES="$2"; shift 2 ;;
    --agents)        ROLES="main:16384:512,sub1:8192:2048,sub2:8192:2048"; shift ;;
    --shared)        SHARED=1; shift ;;
    --shared-tokens) SHARED_TOKENS="$2"; shift 2 ;;
    --suffix)        SUFFIX_TOKENS="$2"; shift 2 ;;
    -h|--help)       awk 'NR==1{next} /^set -euo pipefail$/{exit} {print}' "$0"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

load_conf
eval_conf

REMOTE_PY=/tmp/avalon-bench-multi.py
REMOTE_OUT=/tmp/bench-multi-results.jsonl
APIKEY_REL="$SERVICE_APIKEY_FILE"

log "检查远端连通性"
ssh_ok || die "ssh $SSH_TARGET 不可达"

REMOTE_HOME="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'echo $HOME')"
[ -n "$REMOTE_HOME" ] || die "无法获取远端家目录"

log "上传多流基准脚本到远端 $REMOTE_PY"
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "cat > $REMOTE_PY" < "$LIB_DIR/bench-multi.py"

log "定位服务端日志并记录行数（用于截取本次测试区间）"
LOG_FILE="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
  "ls -t $REMOTE_HOME/$LOG_DIR/*.log 2>/dev/null | head -1")"
if [ -z "$LOG_FILE" ]; then
  die "找不到服务端日志（$REMOTE_HOME/$LOG_DIR/*.log）"
fi
LOG_LINES_BEFORE="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "wc -l < '$LOG_FILE' | tr -d ' '")"
log "  日志：$LOG_FILE（测试前 $LOG_LINES_BEFORE 行）"

log "开始测试：规格=${ROLES:-统一 x$STREAMS 路 x${TOKENS}tok} runs=$RUNS shared=$SHARED"
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
  "BENCH_URL='http://127.0.0.1:$PORT/' \
   BENCH_API_KEY_FILE='$APIKEY_REL' \
   BENCH_STREAMS='$STREAMS' \
   BENCH_PROMPT_TOKENS='$TOKENS' \
   BENCH_NPREDICT='$NPREDICT' \
   BENCH_RUNS='$RUNS' \
   BENCH_ROLES='$ROLES' \
   BENCH_SHARED='$SHARED' \
   BENCH_SHARED_TOKENS='$SHARED_TOKENS' \
   BENCH_SUFFIX_TOKENS='$SUFFIX_TOKENS' \
   BENCH_OUT='$REMOTE_OUT' \
   python3 $REMOTE_PY"

log "服务端日志切片（本次测试区间）"
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
  "tail -n +$((LOG_LINES_BEFORE + 1)) '$LOG_FILE' 2>/dev/null | \
   grep -Ei 'prompt eval time|eval time =|draft acceptance|graphs reused|\[mem\]|retrying with n_ubatch|cudaMalloc|sched_reserve' || true"

log "结果文件：远端 $REMOTE_OUT"