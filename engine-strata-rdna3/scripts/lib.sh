#!/usr/bin/env bash
# scripts/lib.sh — Strata-rdna3 本地编排公共库（被本目录 00~06 / setup-all / start / bench 脚本 source）。
#
# 独立性：本文件是独立实现，**不 source** 上级项目的 scripts/lib.sh。
# 只读复用上级项目的机器连接信息（绝不修改）：
#   * ../config/ubuntu.conf                 -> server=...
#   * ../config/secret/ubuntu-private.conf  -> user / password / api_key（只在运行时读取，绝不 echo/打印）
# 本目录所有新文件都在 engine-strata-rdna3/ 之下，不触碰上级项目其它任何文件。
#
# 私密约定：
#   * private_get 只把值交给调用方用于传输（ssh stdin），不得 echo、不得写日志。
#   * 需要私密值时才用 remote_exec_secrets（只注入 SERVICE_API_KEY 等变量）。
#   * 用户名/家目录不出现在配置里：远端脚本用 $HOME 展开。
#   * 所有配置通过 CONF_EXPORTS 以 export 形式注入远端 bash -s，键名 = strata.conf 键名大写。
#   * 本目录的远端路径全部在 $HOME 下，不需要 sudo / systemd。

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$LIB_DIR/.." && pwd)"                       # .../engine-strata-rdna3
PARENT_ROOT="$(cd "$ROOT/.." && pwd)"                  # 上级 ubuntu-amd-ai-setup（只读）
PUB_CONF="${PUB_CONF:-$PARENT_ROOT/config/ubuntu.conf}"
PRIVATE_CONF="${PRIVATE_CONF:-$PARENT_ROOT/config/secret/ubuntu-private.conf}"
# 配置入口：
#   * 默认 config/strata.conf（现场共享配置）。
#   * 设置 STRATA_CONF_PROFILE=<名字> 时改用 config/profiles/<名字>.conf
#     （按使用目标固化的完整配置快照，见 config/profiles/ 与 README）；名字可带或不带 .conf 后缀。
if [ -n "${STRATA_CONF_PROFILE:-}" ]; then
  LLM_CONF="$ROOT/config/profiles/${STRATA_CONF_PROFILE%.conf}.conf"
else
  LLM_CONF="${LLM_CONF:-$ROOT/config/strata.conf}"
fi
SSH_TARGET="${SSH_TARGET:-ubuntu}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=60)
# 本地 repo 覆盖：环境变量优先于 config/strata.conf 里的 strata_local_repo / strata_local_ref。
# 在 source lib.sh 时记下，load_conf 里追加到 CONF_EXPORTS 末尾把配置值覆盖掉。
INPUT_STRATA_LOCAL_REPO="${STRATA_LOCAL_REPO:-}"
INPUT_STRATA_LOCAL_REF="${STRATA_LOCAL_REF:-}"

log() { printf '[%s] %s\n' "${0##*/}" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# 共享启动前资源闸门（三引擎单一真源：仓库根 scripts/resource-gate.sh）。
# 由下面的 _remote_exec / remote_exec_extra 注入每个远端 bash -s 流（只定义函数不执行），
# start.sh 在远端调用 resource_gate；阈值来自 strata.conf 的 min_free_vram_gib / min_free_ram_gib。
RESOURCE_GATE_SH="$PARENT_ROOT/scripts/resource-gate.sh"
[ -f "$RESOURCE_GATE_SH" ] || die "missing shared resource gate: $RESOURCE_GATE_SH"

# 读取 key=value，不用 eval，不打印值。去 CR / 首尾空白，忽略空行与注释。
conf_get() {
  local file="$1" key="$2" line value
  [ -f "$file" ] || return 1
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    case "$line" in ''|'#'*) continue ;; esac
    if [[ "$line" == "$key="* ]]; then
      value="${line#*=}"
      value="${value#"${value%%[![:space:]]*}"}"
      value="${value%"${value##*[![:space:]]}"}"
      printf '%s' "$value"
      return 0
    fi
  done < "$file"
  return 1
}

# 私密配置读取：调用方只应把结果用于传输，不得 echo。
private_get() { conf_get "$PRIVATE_CONF" "$1" || true; }

shquote() { printf '%q' "${1-}"; }

# 必填键（值为空即报错，避免静默生成错误命令）
REQUIRED_KEYS=(
  hf_endpoint git_mirror_prefix pypi_index local_cache_dir
  deploy_root rocm_prefix src_dir downloads_dir model_dir run_dir bin_dir etc_dir log_dir
  strata_commit strata_src_tar strata_tarball_url
  llama_commit llama_src_tar llama_tarball_url
  rocwmma_commit rocwmma_src_tar rocwmma_tarball_url
  amdgpu_target geometry build_dir build_jobs
  hf_repo gguf_repo_path gguf_shard1 gguf_shard2 gguf_shard1_sha256 gguf_shard2_sha256
  dflash_repo dflash_model dflash_config dflash_model_sha256 dflash_config_size
  trunk_name pack_name profile_name dflash_pack draft_vocab qwen4_layers qwen4_experts vocab_size_expect
  host port api_key_source api_key_file model_name arch run_profile
  max_context prefill_chunk vram_reserve_mib kv_type ple_io expert_cache engine_silence_s
  conversation_cache_mib conversation_cache_slots prompt_cache
  min_free_vram_gib min_free_ram_gib service_start_timeout
  bench_lengths bench_repeats bench_npredict
  core_dump_limit core_dir core_keep
)

CONF_EXPORTS=
load_conf() {
  [ -f "$LLM_CONF" ] || die "missing $LLM_CONF"
  [ -f "$PUB_CONF" ] || die "missing $PUB_CONF (reuse of parent config/ubuntu.conf)"
  local k v line value
  for k in "${REQUIRED_KEYS[@]}"; do
    v="$(conf_get "$LLM_CONF" "$k" || true)"
    [ -n "$v" ] || die "missing or empty '$k' in $LLM_CONF"
  done
  local out=
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    case "$line" in ''|'#'*) continue ;; esac
    k="${line%%=*}"; value="${line#*=}"
    k="${k//-/_}"
    [[ "$k" =~ ^[a-zA-Z_][a-zA-Z0-9_]*$ ]] || continue
    out+="export ${k^^}=$(shquote "$value")"$'\n'
  done < "$LLM_CONF"
  # 环境变量 STRATA_LOCAL_REPO / STRATA_LOCAL_REF 覆盖配置文件里的同名键（追加在后面，eval 时生效）
  if [ -n "$INPUT_STRATA_LOCAL_REPO" ]; then
    out+="export STRATA_LOCAL_REPO=$(shquote "$INPUT_STRATA_LOCAL_REPO")"$'\n'
  fi
  if [ -n "$INPUT_STRATA_LOCAL_REF" ]; then
    out+="export STRATA_LOCAL_REF=$(shquote "$INPUT_STRATA_LOCAL_REF")"$'\n'
  fi
  CONF_EXPORTS="$out"
}

# 本地脚本需要以变量形式读配置时调用（值已由 shquote 转义，eval 安全）。
# eval 之后把配置里的相对路径就地解析成绝对路径，供本地脚本直接使用；
# 只改本地变量，CONF_EXPORTS 里仍是配置原值（远端按 $HOME 解释那些键）。
eval_conf() { load_conf; eval "$CONF_EXPORTS"; resolve_local_paths; }

# RAW_LOCAL_CACHE_DIR 保留配置原值：目录指向校验要靠它区分
# 「绝对路径且不存在 = 抄错了」与「相对路径且不存在 = 还没下载」。
resolve_local_paths() {
  RAW_LOCAL_CACHE_DIR="${LOCAL_CACHE_DIR:-}"
  if [ -n "${LOCAL_CACHE_DIR:-}" ]; then
    LOCAL_CACHE_DIR="$(local_path "$LOCAL_CACHE_DIR")"
  fi
}

# 注入到每个远端脚本开头的公共前导（远端全部在 $HOME 下，无需 sudo）。
read -r -d '' REMOTE_PRELUDE <<'PRELUDE' || true
set -euo pipefail
# 相对家目录的路径 -> 绝对路径；绝对路径原样返回
rp() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$HOME" "$1" ;; esac; }
say() { printf '==> %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
# 已校验标记：<file>.ok 里写着期望的 sha256/标识，命中则跳过重复的全量校验
ok_marked() {  # ok_marked <file> <marker-suffix> <expected>
  local f="$1" m="$1$2" want="$3"
  [ -s "$f" ] && [ -f "$m" ] && [ "$(cat "$m" 2>/dev/null)" = "$want" ]
}
mark_ok() { printf '%s' "$3" > "$1$2"; }
PRELUDE

secret_preamble() {
  local k
  k="$(private_get api_key || true)"
  [ -n "$k" ] || return 0
  printf 'export SERVICE_API_KEY=%s\n' "$(shquote "$k")"
}

_remote_exec() {
  local mode="${1:-0}"
  {
    printf '%s' "$CONF_EXPORTS"
    case "$mode" in
      2) secret_preamble ;;
    esac
    printf '%s\n' "$REMOTE_PRELUDE"
    # 注入共享资源闸门（只定义函数；RESOURCE_GATE_LIB_ONLY=1 防止远端流误触发自动执行）。
    # 前后补换行：防止闸门文件末尾无换行时与相邻行粘连。
    printf 'RESOURCE_GATE_LIB_ONLY=1\n'
    cat "$RESOURCE_GATE_SH"
    printf '\n'
    cat
  } | ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'bash -s'
}

remote_exec() { _remote_exec 0; }
remote_exec_secrets() { _remote_exec 2; }

# 额外注入若干本地变量（已 shquote 的赋值语句）到远端脚本开头，例如：
#   remote_exec_extra "PROFILE=$(shquote dflash2)" <<'REMOTE' ... REMOTE
remote_exec_extra() {
  local extra="$1"
  {
    printf '%s' "$CONF_EXPORTS"
    printf '%s\n' "$extra"
    printf '%s\n' "$REMOTE_PRELUDE"
    # 注入共享资源闸门（只定义函数；RESOURCE_GATE_LIB_ONLY=1 防止远端流误触发自动执行）。
    # 前后补换行：防止闸门文件末尾无换行时与相邻行粘连。
    printf 'RESOURCE_GATE_LIB_ONLY=1\n'
    cat "$RESOURCE_GATE_SH"
    printf '\n'
    cat
  } | ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'bash -s'
}

# 从文件读取远端脚本主体
remote_exec_file() {
  local f="$1" mode="${2:-0}"
  [ -f "$f" ] || die "no such script: $f"
  _remote_exec "$mode" < "$f"
}

ssh_ok() { ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'true' 2>/dev/null; }

# 大文件备份根目录（与 engine-llamaccp-avalon / engine-vllm-rocm 共享：上级项目 config/data-backup.conf，
# 环境变量 UBUNTU_AI_DATA_BACKUP 优先）。2026-12-22 起工作区磁盘空间吃紧，
# 大文件备份在独立磁盘，目录结构与仓库根一致（<backup>/engine-strata-rdna3/{data,src,downloads}）。
#
# 读取顺序（2026-12-26 起：环境变量 > 本机私有 > 仓库默认）：
#   1. 环境变量 UBUNTU_AI_DATA_BACKUP=<目录>
#   2. 本机私有配置 config/data-backup.local.conf（不入库，放本机真实盘符）
#   3. 仓库默认配置 config/data-backup.conf（入库，默认留空 = 只用工作区）
# 相对路径按仓库根解析；绝对路径原样返回。三处都没有时返回空串
# （resolve_local_cached 退回"只查工作区"的旧行为）。
data_backup_root() {
  local root=''
  if [ -n "${UBUNTU_AI_DATA_BACKUP:-}" ]; then
    root="${UBUNTU_AI_DATA_BACKUP%/}"
  else
    root="$(conf_get "$PARENT_ROOT/config/data-backup.local.conf" backup_dir 2>/dev/null || true)"
    [ -n "$root" ] || root="$(conf_get "$PARENT_ROOT/config/data-backup.conf" backup_dir 2>/dev/null || true)"
  fi
  root="${root%/}"
  [ -n "$root" ] || return 0
  case "$root" in
    /*|[A-Za-z]:*) ;;
    *) root="$PARENT_ROOT/$root" ;;
  esac
  printf '%s' "$root"
}

# ---------------------------------------------------------------------------
# 大文件目录指向校验（2026-12-26 新增）
#
# 背景：local_cache_dir / backup_dir 曾经写死本机绝对路径，换机器后目录不存在，
# 脚本只会报"文件找不到"，看不出根因是路径抄错了。这里改成 fail-fast：
# 目录指向不对时立刻停，并明确告诉用户改哪一个键、怎么改。
#
# 规则：
#   * 绝对路径且不存在 → 报错退出（一定是抄来的 / 换机器就失效的路径）；
#   * 相对路径且不存在 → 放行（那是"还没下载 / 还没建目录"的正常状态）；
#   * backup_dir 为空     → 合法（只用工作区）。
# ---------------------------------------------------------------------------
check_local_cache_dir() {
  local raw="${1-}" resolved="${2-}"
  [ -n "$raw" ] || return 0
  [ -n "$resolved" ] && [ -d "$resolved" ] && return 0
  case "$raw" in
    /*|[A-Za-z]:*) ;;   # 绝对路径：不存在 = 指向不对
    *) return 0 ;;      # 相对路径：不存在 = 还没下载，正常
  esac
  printf 'ERROR: local_cache_dir 指向的目录不存在: %s\n' "$resolved" >&2
  printf '       这是别的机器上的本地路径，换机器后不会自动跟着走。\n' >&2
  printf '       请改成当前机器上真实存在的目录：\n' >&2
  printf '         1) 改 %s 的 local_cache_dir=...\n' "$LLM_CONF" >&2
  printf '            （相对路径按本引擎根解析，默认 downloads 即可）\n' >&2
  printf '         2) 或把大文件直接放进该目录后重跑\n' >&2
  exit 1
}

check_backup_dir() {
  local dir="${1-}"
  [ -n "$dir" ] || return 0
  [ -d "$dir" ] && return 0
  printf 'ERROR: backup_dir 指向的目录不存在: %s\n' "$dir" >&2
  printf '       这是别的机器上的本地路径，换机器后不会自动跟着走。\n' >&2
  printf '       请改成当前机器上真实存在的目录，三选一：\n' >&2
  printf '         1) export UBUNTU_AI_DATA_BACKUP=%s\n' "'<本机的大文件备份根目录>'" >&2
  printf '         2) 改 %s 的 backup_dir=...\n' "$PARENT_ROOT/config/data-backup.local.conf" >&2
  printf '         3) 改 %s 的 backup_dir=  （置空 = 只用工作区，不查备份盘）\n' "$PARENT_ROOT/config/data-backup.local.conf" >&2
  exit 1
}

# 两个大文件目录一起校验（local_cache_dir + backup_dir）。
check_data_dirs() {
  local raw="${1-}" resolved="${2-}"
  check_local_cache_dir "$raw" "$resolved"
  check_backup_dir "$(data_backup_root)"
}

# 远端家目录（用于 scp 的绝对路径）
remote_home() { ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'printf %s "$HOME"'; }

# 确保远端目录存在
remote_mkdir() {
  local d
  for d in "$@"; do
    ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "mkdir -p $(shquote "$d")"
  done
}

# 本地路径按 engine-strata-rdna3 根目录解析（支持绝对路径）
local_path() {
  case "${1-}" in
    '') printf '%s' ''; return 0 ;;
    /*) printf '%s' "$1" ;;
    [A-Za-z]:*) printf '%s' "$1" ;;
    *) printf '%s/%s' "$ROOT" "$1" ;;
  esac
}

# 本地文件是否存在且大小/校验值匹配（用于 upload-downloads）
file_size() { wc -c < "$1" | tr -d ' '; }

# 查找本地预下载文件。rel 是 downloads/ 下的相对路径（如 model/<shard>.gguf、src/<tar>.tar.gz），
# 依次尝试：
#   工作区：$LOCAL_CACHE_DIR/<rel> → $ROOT/data/<basename> → $ROOT/src/<basename> → $ROOT/<rel>
#   备份盘：<backup>/engine-strata-rdna3/<rel> → <backup>/engine-strata-rdna3/data/<basename>
#           → <backup>/engine-strata-rdna3/src/<basename>
# 前四个让迅雷预先下到 data/ 或 src/ 的文件无需移动也能被 upload-downloads.sh /
# 01-fetch-src.sh 找到；后三个让已迁到备份盘的大文件（见 config/data-backup.conf）
# 无需拷回工作区也能直接用。
# 找到则打印路径并返回 0，否则返回 1。调用前需已 eval_conf。
resolve_local_cached() {
  local rel="$1" base="${1##*/}" cand root
  local -a cands=(
    "$(local_path "$LOCAL_CACHE_DIR")/$rel"
    "$ROOT/data/$base"
    "$ROOT/src/$base"
    "$ROOT/$rel"
  )
  root="$(data_backup_root)"
  if [ -n "$root" ]; then
    root="$(local_path "$root")"
    cands+=(
      "$root/engine-strata-rdna3/$rel" "$root/engine-strata-rdna3/data/$base" "$root/engine-strata-rdna3/src/$base"
    )
  fi
  for cand in "${cands[@]}"; do
    if [ -f "$cand" ]; then printf '%s' "$cand"; return 0; fi
  done
  return 1
}
