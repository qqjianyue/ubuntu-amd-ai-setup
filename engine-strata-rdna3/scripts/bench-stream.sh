#!/usr/bin/env bash
# bench-stream.sh — 对已启动的 Strata 服务测单流 prefill / decode 性能（无缓存），并取回结果。
#
# 套件（--suite）：
#   audit（默认）  精确 4K/16K/32K token 合成负载（3 暗号检索），默认每档 3 轮；
#   ref440257      复刻 ModelScope 440257 口径：english_tech / code_hip / chinese_reasoning 三类
#                  256-token 短文本 + 三档 NIAH（约 3,090 / 12,298 / 24,574 tokens，校验串
#                  RDNA3-W7900D-<CTX> 埋在文档中段），默认每项 2 轮。
# 通用：max_tokens=256，thinking off，temperature 0，每条请求断言精确输入 token 数、输出 256、
#       cache_n == 0（服务端已用 --conversation-cache-mib 0 --prompt-cache 0 启动）。
#
# 用法：
#   bash scripts/bench-stream.sh                          # audit 套件：4K/16K/32K × 3 轮
#   bash scripts/bench-stream.sh --suite ref440257        # 440257 同款负载 × 2 轮
#   bash scripts/bench-stream.sh --tag dflash2            # 结果目录名 / summary 标签
#   bash scripts/bench-stream.sh --lengths 4096,16384     # 自定义 audit 长度
#   bash scripts/bench-stream.sh --repeats 5 --npredict 512
#   bash scripts/bench-stream.sh --quick                  # 冒烟：audit=4K×1；ref440257=全部任务×1 轮
#
# 结果：
#   远端 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/results/<tag>/（summary.json、results.jsonl、每条请求 json）
#   本地 engine-strata-rdna3/benchmarks/results/<tag>/（scp 取回，失败时只警告，结果仍在远端）
#
# 注意：bench 针对当前正在跑的服务（dflash2 或 nospec 由 start.sh 决定）。
#       要对照两套配置：stop.sh → start.sh dflash2 → bench-stream.sh --tag dflash2
#                       → stop.sh → start.sh nospec → bench-stream.sh --tag nospec
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

TAG=""
SUITE="audit"
LENGTHS="$BENCH_LENGTHS"
REPEATS="$BENCH_REPEATS"
REPEATS_SET=0
LENGTHS_SET=0
NPREDICT="$BENCH_NPREDICT"
QUICK=0

while [ $# -gt 0 ]; do
  case "$1" in
    --tag)      TAG="$2"; shift 2 ;;
    --suite)    SUITE="$2"; shift 2 ;;
    --lengths)  LENGTHS="$2"; LENGTHS_SET=1; shift 2 ;;
    --repeats)  REPEATS="$2"; REPEATS_SET=1; shift 2 ;;
    --npredict) NPREDICT="$2"; shift 2 ;;
    --quick)    QUICK=1; shift ;;
    -h|--help)  sed -n '2,26p' "$0"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

case "$SUITE" in
  audit|default)          SUITE=audit ;;
  440257|ref440257)       SUITE=ref440257 ;;
  *) die "--suite expects audit or ref440257 (got: $SUITE)" ;;
esac
if [ "$QUICK" = 1 ]; then
  if [ "$SUITE" = "ref440257" ]; then
    REPEATS=1
  else
    LENGTHS=4096
    REPEATS=1
  fi
fi
if [ "$SUITE" = "ref440257" ]; then
  [ "$LENGTHS_SET" = 0 ] || die "--lengths only applies to --suite audit (ref440257 uses fixed NIAH 3090,12298,24574)"
  if [ "$REPEATS_SET" = 0 ] && [ "$QUICK" = 0 ]; then REPEATS=2; fi
fi

case "$LENGTHS" in ''|*[!0-9,]*) die "--lengths expects comma-separated integers, got: $LENGTHS" ;; esac
case "$REPEATS" in ''|*[!0-9]*) die "--repeats expects an integer" ;; esac
case "$NPREDICT" in ''|*[!0-9]*) die "--npredict expects an integer" ;; esac
if [ -z "$TAG" ]; then
  if [ "$SUITE" = "ref440257" ]; then TAG="ref440257-$(date +%Y%m%d-%H%M%S)"; else TAG="stream-$(date +%Y%m%d-%H%M%S)"; fi
fi
[ "$QUICK" = 1 ] && log "quick mode: suite=$SUITE lengths=$LENGTHS repeats=$REPEATS npredict=$NPREDICT"

ssh_ok || die "ssh $SSH_TARGET 不可达"
REMOTE_HOME="$(remote_home)"
[ -n "$REMOTE_HOME" ] || die "无法获取远端家目录"
RDEPLOY="$REMOTE_HOME/$DEPLOY_ROOT"
RSRC="$REMOTE_HOME/$SRC_DIR"
RRUN="$REMOTE_HOME/$RUN_DIR"
RPY="$RDEPLOY/.venv/bin/python"
RSCRIPTS="$RDEPLOY/scripts"
RKEY="$REMOTE_HOME/$API_KEY_FILE"
REXE="$RSRC/$BUILD_DIR/strata"

log 'checking service on remote (must be loaded)'
HEALTH="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "curl -s -m 5 'http://127.0.0.1:$PORT/health' || true")"
if ! printf '%s' "$HEALTH" | grep -Eq '"loaded"[[:space:]]*:[[:space:]]*true'; then
  printf '  /health: %s\n' "${HEALTH:-<no response>}" >&2
  die "service on port $PORT is not loaded; run scripts/start.sh first (check scripts/status.sh)"
fi
printf '  %s\n' "$HEALTH"

PROFILE="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "cat '$RRUN/active-profile' 2>/dev/null || echo dflash2")"
PROFILE="$(printf '%s' "$PROFILE" | tr -d '\r\n ')"
[ -n "$PROFILE" ] || PROFILE=dflash2
RCFG="$RRUN/qwen4-q4km-$PROFILE.json"
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "test -s '$RCFG'" || die "missing run config on remote: $RCFG"
log "active profile: $PROFILE  (tokenizer/model_name come from $RCFG)"

REMOTE_OUT="$RDEPLOY/results/$TAG"
log "uploading bench-stream.py to remote $RSCRIPTS/"
remote_mkdir "$RSCRIPTS"
scp -q "${SSH_OPTS[@]}" "$LIB_DIR/bench-stream.py" "$SSH_TARGET:$RSCRIPTS/bench-stream.py" < /dev/null

log "running benchmark: suite=$SUITE tag=$TAG lengths=$LENGTHS repeats=$REPEATS npredict=$NPREDICT port=$PORT"
set +e
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
  "STRATA_SRC='$RSRC' STRATA_CFG='$RCFG' BENCH_URL='http://127.0.0.1:$PORT' BENCH_API_KEY_FILE='$RKEY' \
   BENCH_SUITE='$SUITE' BENCH_LENGTHS='$LENGTHS' BENCH_REPEATS='$REPEATS' BENCH_NPREDICT='$NPREDICT' \
   BENCH_OUT='$REMOTE_OUT' BENCH_TAG='$TAG' '$RPY' '$RSCRIPTS/bench-stream.py'"
RC=$?
set -e

LOCAL_OUT="$ROOT/benchmarks/results/$TAG"
OUT_REL="$DEPLOY_ROOT/results/$TAG"
mkdir -p "$(dirname "$LOCAL_OUT")"
rm -rf "$LOCAL_OUT"
mkdir -p "$LOCAL_OUT"
if scp -q -r "${SSH_OPTS[@]}" "$SSH_TARGET:$OUT_REL/." "$LOCAL_OUT/" < /dev/null; then
  log "results fetched -> benchmarks/results/$TAG/summary.json"
else
  log "WARNING: could not fetch results to local; they remain on remote at ~/$OUT_REL"
fi

if [ "$RC" = 0 ]; then
  log "benchmark passed (tag=$TAG)"
else
  log "benchmark FAILED (exit $RC, tag=$TAG) — see summary.json / failed list"
fi
exit "$RC"
