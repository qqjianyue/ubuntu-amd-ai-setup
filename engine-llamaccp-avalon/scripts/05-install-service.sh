#!/usr/bin/env bash
# 05-install-service.sh — 生成启动 wrapper / systemd unit / env / api-key 并启用服务。
# 全部参数来自 config/llm.conf：改配置后重跑本脚本即可，无需改脚本。
# systemd 是推荐方案：journald 日志、开机自启、崩溃重启、GPU 设备权限与资源限制都能声明。
# 私密值（sudo 密码、API key）只经 ssh stdin 传入，绝不打印、绝不写进日志。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
log 'generating systemd service from config'
remote_exec_secrets <<'REMOTE'
ROCM="$(rp "$ROCM_PREFIX")"
MD="$(rp "$MODEL_DIR")"
SERVER="$(rp "$AVALON_DIR")/build/bin/llama-server"
WRAPPER="$(rp "$SERVICE_WRAPPER")"
ENVFILE="$(rp "$SERVICE_ENV_FILE")"
APIKEY="$(rp "$SERVICE_APIKEY_FILE")"
UNIT="/etc/systemd/system/${SERVICE_NAME}.service"

say 'checking prerequisites'
[ -x "$SERVER" ] || { printf 'ERROR: no llama-server, run 03 first\n' >&2; exit 1; }
[ -s "$MD/$MAIN_GGUF" ] || { printf 'ERROR: no model shards, run 04 first\n' >&2; exit 1; }
[ "${MMPROJ_ENABLED:-1}" != 1 ] || { [ -s "$MD/$MMPROJ" ] || { printf 'ERROR: no mmproj, run 04 first\n' >&2; exit 1; }; }
[ -s "$MD/$MTP_GGUF" ] || { printf 'ERROR: no MTP draft head, run 04 first\n' >&2; exit 1; }
mkdir -p "$(dirname "$WRAPPER")" "$(dirname "$ENVFILE")" "$(dirname "$APIKEY")"

say 'environment file (systemd EnvironmentFile: literal values, no shell expansion)'
{
  printf 'ROCM_PATH=%s\n' "$ROCM"
  # 除 ROCm 库（含 llvm/lib 里的 libomp）外还包含 Avalon 自身 build/bin：
  # 目录迁移后二进制里的 RUNPATH 可能仍指向旧路径，LD_LIBRARY_PATH 优先于 RUNPATH，
  # 保证 libllama*/libggml*/libomp 都能从新部署目录加载。
  printf 'LD_LIBRARY_PATH=%s/lib:%s/lib/llvm/lib:%s\n' "$ROCM" "$ROCM" "$(dirname "$SERVER")"
  printf 'GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=%s\n' "$MOE_CACHE_MIN_EXPERT_KB"
} > "$ENVFILE"
chmod 600 "$ENVFILE"
printf '  wrote %s\n' "$ENVFILE"

say 'API key file (value never printed)'
USE_APIKEY=1
case "$API_KEY_SOURCE" in
  none)
    USE_APIKEY=0
    printf '  api-key gate disabled (api_key_source=none)\n' ;;
  private)
    [ -n "${SERVICE_API_KEY:-}" ] || { printf 'ERROR: api_key missing in private config\n' >&2; exit 1; }
    printf '%s\n' "$SERVICE_API_KEY" > "$APIKEY"
    chmod 600 "$APIKEY"
    printf '  source: private config\n' ;;
  generate|*)
    # 生成一次即可：重跑本步骤（改配置、重建服务）一律复用已有 key，避免客户端失效。
    if [ -s "$APIKEY" ]; then
      printf '  source: existing key file reused (generated once, not regenerated)\n'
    else
      openssl rand -hex 32 > "$APIKEY"
      printf '  source: generated with openssl rand -hex 32\n'
    fi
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
# kv_unified：1 → -kvu（单 KV 池跨序列共享，n_stream 回到 1，单序列 ubatch 才进 kpool_pos_mode），
#   0 → -no-kvu，留空/未设 → 不传（上游默认：只有 n_parallel=auto 时才开）。
if [ -n "${KV_UNIFIED:-}" ]; then
  case "$KV_UNIFIED" in
    1|on|true)   ARGS+=( --kv-unified ) ;;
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
  printf '# Generated by scripts/05-install-service.sh from config/llm.conf.\n'
  printf '# Do not edit by hand: change the config and rerun the script.\n'
  printf 'set -euo pipefail\n'
  printf 'cd %q\n' "$MD"
  printf 'exec %q' "$SERVER"
  for a in "${ARGS[@]}"; do printf ' \\\n  %q' "$a"; done
  printf ' \\\n  "$@"\n'
} > "$WRAPPER"
chmod 755 "$WRAPPER"
printf '  wrote %s\n' "$WRAPPER"
printf '  effective arguments:\n'
printf '  '; printf '%q ' "${ARGS[@]}"; printf '\n'

say 'generating systemd unit'
{
  printf '[Unit]\n'
  printf 'Description=Avalon %s (ROCm private prefix)\n' "$AVALON_MODEL"
  printf 'After=network-online.target\n'
  printf 'Wants=network-online.target\n'
  # 防止加载失败时 systemd 每 5s 无限重启、反复吃满 60 GiB 内存导致 sshd 无法 fork。
  printf 'StartLimitIntervalSec=600\n'
  printf 'StartLimitBurst=3\n'
  printf '\n[Service]\n'
  printf 'Type=exec\n'
  printf 'User=%s\n' "$(id -un)"
  printf 'Group=%s\n' "$(id -gn)"
  printf 'WorkingDirectory=%s\n' "$MD"
  printf 'EnvironmentFile=%s\n' "$ENVFILE"
  printf 'ExecStart=%s\n' "$WRAPPER"
  printf 'Restart=on-failure\n'
  printf 'RestartSec=5s\n'
  printf 'TimeoutStartSec=infinity\n'
  printf 'TimeoutStopSec=60s\n'
  printf 'KillSignal=SIGINT\n'
  printf 'LimitMEMLOCK=infinity\n'
  printf 'MemorySwapMax=0\n'
  printf 'LimitNOFILE=65536\n'
  printf 'NoNewPrivileges=true\n'
  printf 'StandardOutput=journal\n'
  printf 'StandardError=journal\n'
  printf '\n[Install]\n'
  printf 'WantedBy=multi-user.target\n'
} | sudocmd tee "$UNIT" >/dev/null
sudocmd chmod 644 "$UNIT"
printf '  wrote %s\n' "$UNIT"

if [ "${FIREWALL_OPEN:-0}" = 1 ] && command -v ufw >/dev/null 2>&1; then
  say 'firewall'
  sudocmd ufw allow from "$ALLOW_SUBNET" to any port "$PORT" proto tcp
else
  printf '  NOTE: firewall_open=0 — if ufw is active, allow %s/tcp from your LAN manually\n' "$PORT"
fi

say 'enabling and starting the service'
sudocmd systemctl daemon-reload
sudocmd systemctl enable --now "${SERVICE_NAME}.service"

say 'waiting for /health (first load fills the expert cache, can take minutes)'
ready=0
for i in $(seq 1 72); do
  # 必须加 --max-time：服务在听但加载卡住时 curl 会无限等待，导致本循环永不退出。
  if curl -fsS --connect-timeout 3 --max-time 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then ready=1; break; fi
  sleep 5
done
if [ "$ready" = 1 ]; then
  printf '  /health: OK\n'
else
  printf 'ERROR: /health did not become ready\n' >&2
  sudocmd systemctl --no-pager status "${SERVICE_NAME}.service" 2>&1 | head -20 | sed 's/^/  /' || true
  printf '  journal tail:\n' >&2
  sudocmd journalctl -u "${SERVICE_NAME}.service" --no-pager -n 40 2>&1 | tail -40 | sed 's/^/  /' || true
  printf '  inspect: journalctl -u %s -n 80 --no-pager\n' "$SERVICE_NAME" >&2
  exit 1
fi
code="$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/v1/models")"
if [ "$USE_APIKEY" = 1 ]; then
  printf '  /v1/models without key -> HTTP %s (401 expected, key file in use)\n' "$code"
else
  printf '  /v1/models -> HTTP %s (gate disabled)\n' "$code"
fi
sudocmd systemctl --no-pager status "${SERVICE_NAME}.service" | head -12 || true
say 'step 05 done'
REMOTE

# 部署成功后按 llm.conf 的 (ctx_size, parallel_slots) 指纹选中基线 overlay（config/baselines/<name>.json），
# 保证后续 eval concurrency 套件按当前 slot 数校验/实测。
log 'syncing baseline overlay limits.max_streams with llm.conf fingerprint'
sync_eval_config
