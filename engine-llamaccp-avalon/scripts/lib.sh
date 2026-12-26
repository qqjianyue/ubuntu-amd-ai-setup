#!/usr/bin/env bash
# scripts/lib.sh — 本地编排公共库（被各 NN-*.sh 与 setup-all.sh source）。
#
# 私密约定：
#   * config/secret/ubuntu-private.conf 只由本库的函数在运行时读取；值绝不 echo/打印，
#     也绝不写进日志或本对话。
#   * 需要 sudo 密码时，密码只作为 ssh stdin 的一部分传给远端（不落盘、不打印）。
#   * 用户名/家目录不在配置里出现：远端脚本用 $HOME / $(id -un) 展开。
#   * 所有配置通过 CONF_EXPORTS 以 export 形式注入远端 bash -s，键名 = llm.conf 键名大写。

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$LIB_DIR/.." && pwd)"               # .../engine-llamaccp-avalon（本框架根：llm.conf 快照、benchmarks、data 都在这里）
PROJ_ROOT="$(cd "$ROOT/.." && pwd)"             # 上级 ubuntu-amd-ai-setup（三框架共享的机器连接配置，只读）
# 机器连接信息（server / user / password / api_key）是 Avalon（engine-llamaccp-avalon）、engine-strata-rdna3、engine-vllm-rocm
# 共享的，固定放项目根 config/（Strata 的 lib.sh 也经 PARENT_ROOT 读同一处）；
# Avalon 专属的 llm.conf 及基准快照在本框架 engine-llamaccp-avalon/config/ 下。
PUB_CONF="$PROJ_ROOT/config/ubuntu.conf"
# 可用环境变量覆盖（调参对照时指向某份基准快照，例如
#   LLM_CONF=config/llm.conf.baseline-I-20261225-kvu.conf bash scripts/start-once.sh --generate-only
# ），默认仍是活配置 config/llm.conf。基准快照与 baselines/<name>.json 的 llm_conf 指纹一一对应。
LLM_CONF="${LLM_CONF:-$ROOT/config/llm.conf}"
# 相对路径按本框架根解析（LLM_CONF=config/llm.conf.baseline-X.conf 这种写法无需先 cd）
case "$LLM_CONF" in
  /*) ;;
  *) [ -f "$LLM_CONF" ] || LLM_CONF="$ROOT/$LLM_CONF" ;;
esac
PRIVATE_CONF="$PROJ_ROOT/config/secret/ubuntu-private.conf"
SSH_TARGET="${SSH_TARGET:-ubuntu}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=60)

log() { printf '[%s] %s\n' "${0##*/}" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# 共享启动前资源闸门（三引擎单一真源：仓库根 scripts/resource-gate.sh）。
# 由下面的 _remote_exec 读入本地变量后以单行 %q 转义注入每个远端 bash -s 流
# （注意：bash 不会把流中的 VAR<<DELIM 解析为 heredoc 赋值，只会把它当命令名，故必须用 %q）；
# start-once.sh 生成 avalon-start-once.sh 时把整份源码原样嵌入，使闸门在每次实际启动前
# （含 restart-service.sh 路径）执行。阈值来自 llm.conf 的 min_free_vram_gib / min_free_ram_gib。
RESOURCE_GATE_SH="$PROJ_ROOT/scripts/resource-gate.sh"
[ -f "$RESOURCE_GATE_SH" ] || die "missing shared resource gate: $RESOURCE_GATE_SH"
# 读入闸门整份源码（$(cat) 会去掉末尾换行；start-once.sh 嵌入时用 printf '%s\n' 补回）。
RESOURCE_GATE_SRC="$(cat "$RESOURCE_GATE_SH")"
[ -n "$RESOURCE_GATE_SRC" ] || die "empty resource gate: $RESOURCE_GATE_SH"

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

# 本地路径按本框架根解析（支持绝对路径；与 engine-strata-rdna3/scripts/lib.sh 的 local_path 同一写法）。
# 配置里写相对路径（local_cache_dir 默认 data）即可随仓库搬到任何机器，不用改绝对路径。
local_path() {
  case "${1-}" in
    '') printf '%s' ''; return 0 ;;
    /*) printf '%s' "$1" ;;
    [A-Za-z]:*) printf '%s' "$1" ;;
    *) printf '%s/%s' "$ROOT" "$1" ;;
  esac
}

# 必填键（值为空即报错，避免静默生成错误命令）
REQUIRED_KEYS=(
  hf_endpoint rocm_tarball_base rocm_tarball rocm_version
  local_cache_dir prefetch_upload
  deploy_root rocm_prefix avalon_dir model_dir bin_dir etc_dir env_dir cache_dir log_dir
  avalon_repo avalon_install_sh avalon_model amdgpu_targets
  hf_repo main_gguf mtp_gguf mmproj_repo mmproj
  ctx_size batch_size ubatch ubatch_draft cache_type_k cache_type_v cache_type_k_draft cache_type_v_draft
  spec_type spec_draft_n_max spec_draft_p_min parallel_slots draft_vocab
  mmproj_enabled moe_cache_min_expert_kb host port api_key_source
  fit ngl cache_ram ctx_checkpoints
  min_free_vram_gib min_free_ram_gib
  service_name service_wrapper service_env_file service_apikey_file
)

CONF_EXPORTS=
load_conf() {
  [ -f "$LLM_CONF" ] || die "missing $LLM_CONF"
  [ -f "$PUB_CONF" ] || die "missing $PUB_CONF"
  local k v out= line value
  for k in "${REQUIRED_KEYS[@]}"; do
    v="$(conf_get "$LLM_CONF" "$k" || true)"
    [ -n "$v" ] || die "missing or empty '$k' in $LLM_CONF"
  done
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
  CONF_EXPORTS="$out"
}

# 本地脚本（prefetch.sh / upload-cache.sh）需要以变量形式读配置时调用。
# CONF_EXPORTS 由本库用 shquote(%q) 生成，不含未转义内容，eval 是安全的。
eval_conf() { load_conf; eval "$CONF_EXPORTS"; resolve_local_paths; }

# 把配置里的相对路径就地解析成绝对路径，供本地脚本直接使用。
# 只改本地变量；CONF_EXPORTS 里仍是配置原值（远端按 $HOME 解释那些键）。
# RAW_LOCAL_CACHE_DIR 保留配置原值：目录指向校验要靠它区分
# 「绝对路径且不存在 = 抄错了」与「相对路径且不存在 = 还没下载」。
resolve_local_paths() {
  RAW_LOCAL_CACHE_DIR="${LOCAL_CACHE_DIR:-}"
  if [ -n "${LOCAL_CACHE_DIR:-}" ]; then
    LOCAL_CACHE_DIR="$(local_path "$LOCAL_CACHE_DIR")"
  fi
}

# 注入到每个远端脚本开头的公共前导。
read -r -d '' REMOTE_PRELUDE <<'PRELUDE' || true
set -euo pipefail
# 相对家目录的路径 -> 绝对路径；绝对路径原样返回
rp() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$HOME" "$1" ;; esac; }
say() { printf '==> %s\n' "$*"; }
# sudo：优先免密；否则用 SUDO_ASKPASS helper 读环境变量里的密码。
# 关键：不用 sudo -S，因为它会占用 stdin，导致 "printf ... | sudocmd tee file"
# 把密码写进目标文件。askpass 方案让 stdin 完全透传给被执行的命令。
SUDO_MODE=denied
if sudo -n true 2>/dev/null; then
  SUDO_MODE=nopass
elif [ -n "${SUDO_PASSWORD:-}" ]; then
  ASKPASS_HELPER="$(mktemp /tmp/avalon-askpass-XXXXXX)"
  chmod 700 "$ASKPASS_HELPER"
  printf '#!/usr/bin/env bash\nprintf "%%s" "${SUDO_PASSWORD}"\n' > "$ASKPASS_HELPER"
  export SUDO_ASKPASS="$ASKPASS_HELPER"
  trap 'rm -f "$ASKPASS_HELPER" 2>/dev/null || true' EXIT
  SUDO_MODE=askpass
fi
sudocmd() {
  case "$SUDO_MODE" in
    nopass)  sudo "$@" ;;
    askpass) sudo -A "$@" ;;
    *) printf 'ERROR: sudo needs a password but none was supplied from the private config\n' >&2; return 1 ;;
  esac
}
PRELUDE

# 私密值前导（只在需要的步骤调用；值只走 ssh stdin，绝不打印）
sudo_preamble() {
  local pw
  pw="$(private_get password)"
  [ -n "$pw" ] || return 0
  printf 'export SUDO_PASSWORD=%s\n' "$(shquote "$pw")"
}
secret_preamble() {
  sudo_preamble
  local k
  k="$(private_get api_key)"
  [ -n "$k" ] || return 0
  printf 'export SERVICE_API_KEY=%s\n' "$(shquote "$k")"
}

_remote_exec() {
  local mode="${1:-0}"
  {
    printf '%s' "$CONF_EXPORTS"
    case "$mode" in
      1) sudo_preamble ;;
      2) secret_preamble ;;
    esac
    printf '%s\n' "$REMOTE_PRELUDE"
    # 注入共享资源闸门源码为变量：单行 %q 转义（远端 bash 解析为普通赋值，不执行任何内容）。
    # start-once.sh 生成启动脚本时把整份源码原样嵌入（单一真源，避免函数名枚举遗漏）。
    printf 'RESOURCE_GATE_SRC=%q\n' "$RESOURCE_GATE_SRC"
    cat
  } | ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'bash -s'
}

# 用法： remote_exec <<'REMOTE' ... REMOTE   （脚本主体用引号 heredoc，避免本地展开）
remote_exec() { _remote_exec 0; }
remote_exec_sudo() { _remote_exec 1; }
remote_exec_secrets() { _remote_exec 2; }

# 从文件读取远端脚本主体
remote_exec_file() {
  local f="$1" with_sudo="${2:-0}"
  [ -f "$f" ] || die "no such script: $f"
  _remote_exec "$with_sudo" < "$f"
}

ssh_ok() { ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'true' 2>/dev/null; }

# 把 config/llm.conf 的 (ctx_size, parallel_slots) 对齐到 config/baselines/<name>.json：
# 按指纹选中唯一匹配的基线 overlay，只改其 limits.max_streams，并把 baselines/active 指向它。
# 部署/重新生成启动文件（05-install-service.sh / start-once.sh / restart-service.sh）后调用；
# parallel_slots=auto 或指纹无唯一匹配时脚本告警/报错，不改写任何文件。
sync_eval_config() {
  local py="" cand
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys' >/dev/null 2>&1; then
      py="$cand"
      break
    fi
  done
  [ -n "$py" ] || die "sync_eval_config: no usable python3/python found"
  "$py" "$LIB_DIR/sync-eval-config.py" --conf "$LLM_CONF" --baselines-dir "$ROOT/config/baselines" \
    || die "sync_eval_config failed"
}

# ---------------------------------------------------------------------------
# 大文件备份根目录（2026-12-22 起：工作区所在磁盘空间吃紧，大文件迁出工作区）
# 模型权重 / wheel / 源码 tarball 等大文件备份在独立磁盘，目录结构与本仓库根一致。
#
# 读取顺序（2026-12-26 起：环境变量 > 本机私有 > 仓库默认）：
#   1. 环境变量 UBUNTU_AI_DATA_BACKUP=<目录>
#   2. 本机私有配置 config/data-backup.local.conf（不入库，放本机真实盘符）
#   3. 仓库默认配置 config/data-backup.conf（入库，默认留空 = 只用工作区）
# 相对路径按仓库根解析；绝对路径原样返回。三处都没有时返回空串
# （脚本退回"只查工作区"的旧行为并提示重新下载）。
data_backup_root() {
  local root=''
  if [ -n "${UBUNTU_AI_DATA_BACKUP:-}" ]; then
    root="${UBUNTU_AI_DATA_BACKUP%/}"
  else
    root="$(conf_get "$PROJ_ROOT/config/data-backup.local.conf" backup_dir 2>/dev/null || true)"
    [ -n "$root" ] || root="$(conf_get "$PROJ_ROOT/config/data-backup.conf" backup_dir 2>/dev/null || true)"
  fi
  root="${root%/}"
  [ -n "$root" ] || return 0
  case "$root" in
    /*|[A-Za-z]:*) ;;
    *) root="$PROJ_ROOT/$root" ;;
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
  printf '            （相对路径按本框架根解析，默认 data 即可）\n' >&2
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
  printf '         2) 改 %s 的 backup_dir=...\n' "$PROJ_ROOT/config/data-backup.local.conf" >&2
  printf '         3) 改 %s 的 backup_dir=  （置空 = 只用工作区，不查备份盘）\n' "$PROJ_ROOT/config/data-backup.local.conf" >&2
  exit 1
}

# 两个大文件目录一起校验（local_cache_dir + backup_dir）。
# raw_local_cache_dir 为空时不做 local_cache_dir 校验（该键是必填键，正常不会空）。
check_data_dirs() {
  local raw="${1-}" resolved="${2-}"
  check_local_cache_dir "$raw" "$resolved"
  check_backup_dir "$(data_backup_root)"
}

# 按文件名解析预下载的大文件：先查工作区 local_cache_dir，再查备份根下的 engine-llamaccp-avalon/data/。
# 找到则打印完整路径并返回 0；都找不到返回 1（调用方应提示用户下载或恢复备份）。
# 需在 eval_conf 之后调用（依赖 LOCAL_CACHE_DIR）。
resolve_cached_file() {
  local name="$1" root cache
  cache="$(local_path "${LOCAL_CACHE_DIR:-}")"
  if [ -n "$cache" ] && [ -f "$cache/$name" ]; then
    printf '%s' "$cache/$name"; return 0
  fi
  root="$(data_backup_root)"
  local cand
  if [ -n "$root" ]; then
    cand="$root/engine-llamaccp-avalon/data/$name"
    if [ -f "$cand" ]; then printf '%s' "$cand"; return 0; fi
  fi
  return 1
}
