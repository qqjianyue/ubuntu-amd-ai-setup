#!/usr/bin/env bash
# scripts/start-once.sh — 按当前 config/llm.conf 重新生成启动文件，并前台单次启动一次。
#
# 用途：降级调参测试。本机改完 llm.conf 后跑本脚本，它
#   1) 重新生成 env / API key / wrapper（与 05 同一套参数构造逻辑），
#   2) 生成一个自包含的 avalon-start-once.sh（内嵌共享启动前资源闸门，阈值取 llm.conf 的
#      min_free_vram_gib / min_free_ram_gib；单一真源为仓库根 scripts/resource-gate.sh，
#      restart-service.sh 经同一生成脚本自动带上闸门），
#   3) 前台 ssh -t 启动一次，日志直接打到终端，Ctrl-C 立即停止。
# 明确不做的事：不写 systemd unit、不 daemon-reload、不 enable、不 systemctl start，
#   因此不会开机自启，也不会触发 Restart=on-failure 重启风暴。
#
# 私密约定：API key / sudo 密码经 ssh stdin 注入远端，绝不打印。
#
# 用法：
#   bash scripts/start-once.sh                 # 生成 + 前台单次启动（Ctrl-C 停止）
#   bash scripts/start-once.sh --generate-only # 只重新生成文件，不启动
# 手工重复启动（不再生成）可直接：
#   ssh -t ubuntu '$HOME/ubuntu-amd-ai-setup/engine-llamaccp-avalon/bin/avalon-start-once.sh'
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf

MODE=launch
case "${1:-}" in
  ''|--launch) ;;
  --generate-only) MODE=generate ;;
  -h|--help) printf 'usage: start-once.sh [--generate-only]\n'; exit 0 ;;
  *) die "unknown arg: $1" ;;
esac

log "regenerating env / api-key / wrapper from config/llm.conf (no systemd changes)"
out="$(remote_exec_secrets <<'REMOTE'
ROCM="$(rp "$ROCM_PREFIX")"
MD="$(rp "$MODEL_DIR")"
SERVER="$(rp "$AVALON_DIR")/build/bin/llama-server"
WRAPPER="$(rp "$SERVICE_WRAPPER")"
ENVFILE="$(rp "$SERVICE_ENV_FILE")"
APIKEY="$(rp "$SERVICE_APIKEY_FILE")"
ONCE="$(dirname "$WRAPPER")/avalon-start-once.sh"

say 'checking prerequisites'
[ -x "$SERVER" ] || { printf 'ERROR: no llama-server\n' >&2; exit 1; }
[ -s "$MD/$MAIN_GGUF" ] || { printf 'ERROR: no model shards\n' >&2; exit 1; }
[ "${MMPROJ_ENABLED:-1}" != 1 ] || { [ -s "$MD/$MMPROJ" ] || { printf 'ERROR: no mmproj\n' >&2; exit 1; }; }
[ -s "$MD/$MTP_GGUF" ] || { printf 'ERROR: no MTP draft head\n' >&2; exit 1; }
mkdir -p "$(dirname "$WRAPPER")" "$(dirname "$ENVFILE")" "$(dirname "$APIKEY")"

say 'environment file'
{
  printf 'ROCM_PATH=%s\n' "$ROCM"
  # 除 ROCm 库（含 llvm/lib）外还包含 Avalon 自身 build/bin（见 05-install-service.sh 同处说明）
  printf 'LD_LIBRARY_PATH=%s/lib:%s/lib/llvm/lib:%s\n' "$ROCM" "$ROCM" "$(dirname "$SERVER")"
  printf 'GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=%s\n' "$MOE_CACHE_MIN_EXPERT_KB"
} > "$ENVFILE"
chmod 600 "$ENVFILE"

say 'API key file (value never printed)'
USE_APIKEY=1
case "$API_KEY_SOURCE" in
  none) USE_APIKEY=0; printf '  api-key gate disabled\n' ;;
  private)
    [ -n "${SERVICE_API_KEY:-}" ] || { printf 'ERROR: api_key missing in private config\n' >&2; exit 1; }
    printf '%s\n' "$SERVICE_API_KEY" > "$APIKEY"; chmod 600 "$APIKEY"; printf '  source: private config\n' ;;
  generate|*)
    if [ -s "$APIKEY" ]; then printf '  source: existing key reused\n'
    else openssl rand -hex 32 > "$APIKEY"; printf '  source: generated (new key, clients must update)\n'; fi
    chmod 600 "$APIKEY" ;;
esac

say 'building launch arguments from config/llm.conf'
ARGS=( -m "$MAIN_GGUF" )
# ctx_size=auto → 不传 -c，交给上游 --fit on（默认开）按显存预算自动决定 n_ctx。
[ "$CTX_SIZE" = auto ] || ARGS+=( -c "$CTX_SIZE" )
ARGS+=(
  -b "$BATCH_SIZE" -ub "$UBATCH" -fa "$FLASH_ATTN"
  -ctk "$CACHE_TYPE_K" -ctv "$CACHE_TYPE_V"
)
# spec_type=none → 完全关闭投机解码：不传 -md / --spec-type / 草稿微批 / 草稿词表。
# （基准 E：测不含投机的真实 decode 速度；也避免 MTP 草稿模型与草稿 KV 占用显存/内存。）
if [ "$SPEC_TYPE" != none ]; then
  ARGS+=(
    -ctkd "$CACHE_TYPE_K_DRAFT" -ctvd "$CACHE_TYPE_V_DRAFT"
    -md "$MTP_GGUF"
    --spec-type "$SPEC_TYPE"
    --spec-draft-n-max "$SPEC_DRAFT_N_MAX"
    --spec-draft-p-min "$SPEC_DRAFT_P_MIN"
  )
  # 草稿微批：0 = 不传（沿用上游默认，即跟随目标 -ub）。>0 传 -ubd。
  [ "${UBATCH_DRAFT:-0}" = 0 ] || ARGS+=( -ubd "$UBATCH_DRAFT" )
fi
# parallel_slots=auto → 不传 --parallel，由 server 的 -np auto 决定（4 slots + kv_unified）。
[ "$PARALLEL_SLOTS" = auto ] || ARGS+=( --parallel "$PARALLEL_SLOTS" )
# fit=off → 不让上游 fit 改写未指定的参数（显存布局改由 -ngl 手工指定）。
if [ "${FIT:-on}" = off ]; then ARGS+=( --fit off ); fi
# ngl=auto → 不传 --n-gpu-layers（上游默认 auto）；也接受 all / 数字。
if [ "${NGL:-auto}" != auto ]; then ARGS+=( --n-gpu-layers "$NGL" ); fi
# cache_ram：RAM prompt cache 上限 MiB（0 = 禁用，-1 = 不限）。留空则不传。
if [ -n "${CACHE_RAM:-}" ]; then ARGS+=( --cache-ram "$CACHE_RAM" ); fi
# cache_idle_slots：1 → --cache-idle-slots（新任务到来时把空闲槽的 KV 存进 prompt cache）；
#   0 → --no-cache-idle-slots；留空 → 不传（上游默认开启）。
#   上游语义："default: enabled, requires cache-ram" —— cache_ram=0 时会被上游自动关掉，
#   所以这里只是把默认值显式化，缓存是否真的生效仍取决于 cache_ram > 0。
if [ -n "${CACHE_IDLE_SLOTS:-}" ]; then
  case "$CACHE_IDLE_SLOTS" in
    1|on|true)   ARGS+=( --cache-idle-slots ) ;;
    0|off|false) ARGS+=( --no-cache-idle-slots ) ;;
    *) printf 'ERROR: invalid cache_idle_slots=%s (expected 0/1)\n' "$CACHE_IDLE_SLOTS" >&2; exit 1 ;;
  esac
fi
# cache_reuse：>0 → --cache-reuse N（从缓存复用匹配 chunk 的最小长度，走 KV shifting；
#   上游默认 0 = 不启用，且"requires prompt caching to be enabled"）。留空/0 → 不传。
if [ -n "${CACHE_REUSE:-}" ] && [ "${CACHE_REUSE}" != 0 ]; then ARGS+=( --cache-reuse "$CACHE_REUSE" ); fi
# ctx_checkpoints：每槽最多几个 SWA 上下文检查点（0 = 不建）。
if [ "${CTX_CHECKPOINTS:-0}" != 0 ]; then ARGS+=( --ctx-checkpoints "$CTX_CHECKPOINTS" ); fi
# kv_unified：1 → -kvu（所有序列共用单一 KV 池；llama-kv-cache 的 n_stream = unified ? 1 : n_seq_max
#   → n_stream 回到 1，单序列 ubatch 才能进 kpool_pos_mode），0 → -no-kvu，留空/未设 → 不传
#   （上游默认：n_parallel<0 即 auto 时才开；显式 --parallel N 时默认关）。
if [ -n "${KV_UNIFIED:-}" ]; then
  case "$KV_UNIFIED" in
    1|on|true)  ARGS+=( --kv-unified ) ;;
    0|off|false) ARGS+=( --no-kv-unified ) ;;
    *) printf 'ERROR: invalid kv_unified=%s (expected 0/1)\n' "$KV_UNIFIED" >&2; exit 1 ;;
  esac
fi
ARGS+=( --host "$HOST" --port "$PORT" )
if [ "$USE_APIKEY" = 1 ]; then ARGS+=(--api-key-file "$APIKEY"); fi
if [ "${JINJA:-1}" = 1 ]; then ARGS+=(--jinja); fi
# 多模态投影器：mmproj_enabled=0 → 完全禁用 --mmproj（用户指定取消配置）。
if [ "${MMPROJ_ENABLED:-1}" = 1 ]; then
  if [ "${MMPROJ_OFFLOAD_CPU:-1}" = 1 ]; then
    ARGS+=(--mmproj "$MMPROJ" --no-mmproj-offload)
  else
    ARGS+=(--mmproj "$MMPROJ")
  fi
fi
if [ "${REASONING:-0}" = 1 ]; then ARGS+=(--reasoning); fi
if [ "${LANGFIX:-0}" = 1 ]; then
  [ -s "$MD/$LANGFIX_FILE" ] || { printf 'ERROR: langfix=1 but LoRA file missing\n' >&2; exit 1; }
  ARGS+=(--lora "$LANGFIX_FILE")
fi
if [ "$SPEC_TYPE" != none ] && [ "$DRAFT_VOCAB" != none ]; then
  VOCAB="$(rp "$AVALON_DIR")/data/draft-vocab/${DRAFT_VOCAB}.bin"
  [ -f "$VOCAB" ] || { printf 'ERROR: draft vocab not found: %s\n' "$VOCAB" >&2; exit 1; }
  ARGS+=(--spec-draft-vocab "$VOCAB")
fi

say 'generating wrapper'
{
  printf '#!/usr/bin/env bash\n'
  printf '# Generated by scripts/start-once.sh from config/llm.conf.\n'
  printf 'set -euo pipefail\n'
  printf 'cd %q\n' "$MD"
  printf 'exec %q' "$SERVER"
  for a in "${ARGS[@]}"; do printf ' \\\n  %q' "$a"; done
  printf ' \\\n  "$@"\n'
} > "$WRAPPER"
chmod 755 "$WRAPPER"

say 'generating one-shot launcher'
# 共享启动前资源闸门：把 lib.sh 注入的闸门整份源码（RESOURCE_GATE_SRC）原样嵌入生成的启动脚本
# （单一真源：仓库根 scripts/resource-gate.sh，避免函数名枚举遗漏）。阈值在生成时从 llm.conf
# 快照（min_free_vram_gib / min_free_ram_gib）。start-once.sh 前台启动与 restart-service.sh
# 后台启动都经本脚本，闸门在每次实际启动前执行。
[ -n "${RESOURCE_GATE_SRC:-}" ] || { printf 'ERROR: RESOURCE_GATE_SRC not injected (lib.sh should inject scripts/resource-gate.sh)\n' >&2; exit 1; }
{
  printf '#!/usr/bin/env bash\n'
  printf '# Generated by scripts/start-once.sh; sources env, runs the shared resource gate, then execs the wrapper.\n'
  printf 'set -euo pipefail\n'
  printf 'set -a; . %q; set +a\n' "$ENVFILE"
  printf '# --- resource gate (generated from scripts/resource-gate.sh; single source of truth) ---\n'
  printf 'RESOURCE_GATE_LIB_ONLY=1\n'
  printf '%s\n' "$RESOURCE_GATE_SRC"
  printf 'resource_gate %q %q || { printf "ERROR: resource gate failed; refusing to start Avalon (see above)\\n" >&2; exit 1; }\n' \
    "$MIN_FREE_VRAM_GIB" "$MIN_FREE_RAM_GIB"
  printf 'exec %q\n' "$WRAPPER"
} > "$ONCE"
chmod 755 "$ONCE"

printf '  effective arguments:\n  '; printf '%q ' "${ARGS[@]}"; printf '\n'
printf 'START_ONCE_READY once=%s\n' "$ONCE"
REMOTE
)" || die "failed to regenerate launch files"
printf '%s\n' "$out"
[[ "$out" == *START_ONCE_READY* ]] || die "generation did not confirm"

# 启动文件生成成功即视为一次（重新）部署：按 (ctx_size, parallel_slots) 指纹同步到对应基线 overlay。
log 'syncing baseline overlay limits.max_streams with llm.conf fingerprint'
sync_eval_config

[ "$MODE" = generate ] && { log "generate-only done"; exit 0; }

ONCE_REL="$(dirname "$(conf_get "$LLM_CONF" service_wrapper)")/avalon-start-once.sh"
log "single foreground start on ${SSH_TARGET}; Ctrl-C stops it; logs go to this terminal"
log "repeat without regenerating: ssh -t ${SSH_TARGET} '\$HOME/${ONCE_REL}'"
exec ssh -t "${SSH_OPTS[@]}" "$SSH_TARGET" "\$HOME/${ONCE_REL}"
