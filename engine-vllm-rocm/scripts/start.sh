#!/usr/bin/env bash
# start.sh — 启动 ~/ubuntu-amd-ai-setup/engine-vllm-rocm 的 vLLM ROCm 服务（8082）
#
# 2026-12-22 新增 --enable-prompt-tokens-details：
#   vLLM 的**引擎侧**前缀缓存（APC）默认就是开的（cache_config_info 里
#   enable_prefix_caching="True"，实测 hit rate 95.3%），但**响应里不写**
#   usage.prompt_tokens_details.cached_tokens —— 那是另一个独立开关
#   enable_prompt_tokens_details（默认 False，见 vllm/entrypoints/common/cli_args.py:157）。
#   MiniMax Code 读的正是 rawUsage.prompt_tokens_details?.cached_tokens
#   （app.asar 里 parseUsage / parseChunkUsage），字段缺失 → 客户端显示缓存命中 0。
#   开启后 usage 里会带上 prompt_tokens_details.cached_tokens（块对齐，见 README §3.2）。
#
# 2026-12-26 新增内存侧 prompt cache（8 GiB 锁页主机内存）：
#   --kv-offloading-size 8 --kv-offloading-backend native
#   → OffloadingConnector 把被显存驱逐的 KV 块留在宿主 RAM，命中时搬回，不必重算。
#   配套：显式 --enable-prefix-caching（V1 默认已开，写出来固化）——offloading 是前缀缓存的扩展层，
#   前缀缓存关掉它就没有哈希可挂；另有 --enable-prompt-tokens-details 负责把命中上报给客户端。
#   代价：8 GiB 是预分配、不可回收，所以下面的内存闸门必须同步抬到 32 GiB。
set -euo pipefail
V="$HOME/ubuntu-amd-ai-setup/engine-vllm-rocm"

if [ -f "$V/run/vllm.pid" ]; then
  OLD="$(cat "$V/run/vllm.pid")"
  if kill -0 "$OLD" 2>/dev/null; then
    echo "already running pid=$OLD"
    exit 0
  fi
fi

# 启动前资源闸门（三引擎共享逻辑；单一真源：仓库根 scripts/resource-gate.sh）。
# 本脚本在远端主机本机运行、读不到仓库配置，所以阈值硬编码为 config/engine-vllm-rocm.conf
# 的预留值（min_free_vram_gib=44 / min_free_ram_gib=32）；改动该配置时须同步此处。
# 内存阈值 2026-12-26 由 24 抬到 32：8 GiB KV offload 缓冲在启动后才分配，闸门必须先扣掉。
# 闸门文件随 start.sh 一起从仓库根 scripts/ 部署到本 bin/ 目录；找不到则拒绝启动（fail-closed）。
GATE_SH="$(cd "$(dirname "$0")" && pwd)/resource-gate.sh"
if [ ! -f "$GATE_SH" ]; then
  echo "ERROR: resource gate file not found: $GATE_SH" >&2
  echo "       部署时请把仓库根 scripts/resource-gate.sh 与 start.sh 一起复制到本目录，再重试。" >&2
  exit 1
fi
# shellcheck source=/dev/null
RESOURCE_GATE_LIB_ONLY=1 . "$GATE_SH"
# 内存侧 KV 前缀缓存（8 GiB 锁页缓冲）在启动时才分配，闸门必须先扣掉这部分：
# 显存要求不变（44 GiB），内存 24 -> 32 GiB。
resource_gate 44 32 || {
  echo "ERROR: resource gate failed: not enough free VRAM/RAM (see above); refusing to start vLLM." >&2
  echo "       本服务需要几乎整块 GPU；请先手动停掉 Avalon/Strata 或其它占用显存/内存的进程。" >&2
  exit 1
}

mkdir -p "$V/logs" "$V/run" "$V/cache/triton" "$V/cache/inductor" "$V/cache/huggingface"
if [ ! -s "$V/etc/api-key" ]; then
  openssl rand -hex 24 > "$V/etc/api-key"
  chmod 600 "$V/etc/api-key"
fi

export HIP_VISIBLE_DEVICES=0
export PYTORCH_ROCM_ARCH=gfx1100
export VLLM_ROCM_USE_AITER=0
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export TRITON_CACHE_DIR="$V/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$V/cache/inductor"
export XDG_CACHE_HOME="$V/cache"
export HF_HOME="$V/cache/huggingface"
# Python.h 头文件（Triton HIP driver 编译 hip_utils.c 用；取自 libpython3.14-dev deb，
# 解包在私有目录，不动系统）
export CPATH="$V/cache/pydev/usr/include/python3.14:$V/cache/pydev/usr/include"

cd "$V"
KEY="$(cat "$V/etc/api-key")"
setsid nohup "$V/venv/bin/vllm" serve "$V/models/qwen4_awq_w4a16" \
  --host 0.0.0.0 --port 8082 --served-model-name qwen4-35b-a3b \
  --api-key "$KEY" \
  --trust-remote-code \
  --chat-template "$V/models/qwen4_awq_w4a16/tokenizer-compat/chat_template.jinja" \
  --max-model-len 307200 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype auto \
  --engram-config '{"cpu_offload": true}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --enable-prompt-tokens-details \
  --enable-prefix-caching \
  --kv-offloading-size 8 \
  --kv-offloading-backend native \
  --disable-log-requests > "$V/logs/serve.log" 2>&1 < /dev/null &
echo $! > "$V/run/vllm.pid"
echo "started pid=$(cat "$V/run/vllm.pid") log=$V/logs/serve.log"
