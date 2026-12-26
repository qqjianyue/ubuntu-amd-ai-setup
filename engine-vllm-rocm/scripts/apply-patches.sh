#!/usr/bin/env bash
# scripts/apply-patches.sh — 本地运行：把 vLLM 补丁（0001–0005）上传到远端并逐个应用。
#
#   bash engine-vllm-rocm/scripts/apply-patches.sh              # 上传 + 应用
#   bash engine-vllm-rocm/scripts/apply-patches.sh --check      # 只检查本地补丁文件是否齐全（不连远端）
#   bash engine-vllm-rocm/scripts/apply-patches.sh --dry-run    # 只打印将要执行的动作（不连远端）
#
# 为什么要有这个脚本（2026-12-26）：
#   README §4 Step 3 原来是"手写 scp 清单 + 手写 apply 循环"，两边靠人肉对齐。
#   结果手写 scp 清单漏了 patches/0005-reasoning-content-compat.patch，
#   而 apply 循环又要应用它 —— git apply --check 因文件不存在直接失败，
#   `&&` 短路把那次迭代静默跳过：补丁没打上，却没有任何报错，
#   直到线上出现 reasoning_content 相关症状才查得出来。
#   本脚本把三件事都变成硬失败：
#     1) 本地补丁文件不齐 → 列出缺哪几个，退出码非 0；
#     2) 远端没收到全部补丁 → 列出缺哪几个，退出码非 0；
#     3) 补丁打不上 → 打印 git/patch 的原始报错，退出码非 0。
#
# 远端布局（与 README §4 一致）：
#   补丁落点：~/ubuntu-amd-ai-setup/engine-vllm-rocm/patches/
#   作用位置：远端 venv 里的 vllm 包（site-packages），即 VLLM_ROOT/..
#              （补丁里的路径前缀是 a/vllm/...，所以必须在 site-packages 下应用）
#
# 目标机与密钥（与 Avalon/Strata 的 lib.sh 同一约定）：
#   SSH_TARGET          环境变量优先；否则 config/secret/ubuntu-private.conf 的 user
#                       + config/ubuntu.conf 的 server 拼成 user@server；
#                       两者都没有时退到 server，再没有就用 ubuntu。
#   UBUNTU_AI_SSH_KEY   私钥路径，默认 ~/.ssh/id_rsa（存在才带 -i）。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"          # .../engine-vllm-rocm
REPO_ROOT="$(cd "$ENGINE_ROOT/.." && pwd)"            # .../ubuntu-amd-ai-setup（仓库根）
PATCH_DIR="$ENGINE_ROOT/patches"
REMOTE_ENGINE_DIR='ubuntu-amd-ai-setup/engine-vllm-rocm'   # 相对 $HOME

# 补丁清单（单一真源）：0001–0005 逐个列出，按顺序应用。
PATCHES=(
  0001-ple-nvfp4-rocm.patch
  0002-qwen4moe-alias.patch
  0003-qwen4moe-config-alias.patch
  0004-openai-reasoning-effort.patch
  0005-reasoning-content-compat.patch
)

MODE="${1:-apply}"
case "$MODE" in
  --check)   MODE=check ;;
  --dry-run) MODE=dry-run ;;
  apply|'')  MODE=apply ;;
  *) printf 'usage: %s [--check|--dry-run]\n' "${0##*/}" >&2; exit 2 ;;
esac

log()  { printf '[%s] %s\n' "${0##*/}" "$*"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# 读 key=value（与 Avalon/Strata 的 lib.sh conf_get 同一写法）：去 CR、去首尾空白、
# 忽略空行与注释，不打印值。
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

# --- 目标机与密钥 ------------------------------------------------------------
SERVER="$(conf_get "$REPO_ROOT/config/ubuntu.conf" server || true)"
SSH_USER="$(conf_get "$REPO_ROOT/config/secret/ubuntu-private.conf" user || true)"
if [ -n "${SSH_TARGET:-}" ]; then
  TARGET="$SSH_TARGET"
elif [ -n "$SSH_USER" ] && [ -n "$SERVER" ]; then
  TARGET="$SSH_USER@$SERVER"
elif [ -n "$SERVER" ]; then
  TARGET="$SERVER"
else
  TARGET="ubuntu"
fi
SSH_KEY="${UBUNTU_AI_SSH_KEY:-$HOME/.ssh/id_rsa}"
SSH_ID=()
SCP_ID=()
if [ -f "$SSH_KEY" ]; then
  SSH_ID=(-i "$SSH_KEY")
  SCP_ID=(-i "$SSH_KEY")
fi
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=60)

# --- 第 1 关：本地补丁必须齐全 -------------------------------------------------
missing_local=()
for p in "${PATCHES[@]}"; do
  [ -f "$PATCH_DIR/$p" ] || missing_local+=("$p")
done
if [ "${#missing_local[@]}" -gt 0 ]; then
  printf 'ERROR: 本地补丁文件不全，缺 %s 个：\n' "${#missing_local[@]}" >&2
  for p in "${missing_local[@]}"; do printf '         - %s\n' "$p" >&2; done
  printf '       期望目录：%s\n' "$PATCH_DIR" >&2
  printf '       补丁是仓库内容，缺失说明仓库不完整或被误删；请先补齐再应用。\n' >&2
  exit 1
fi
log "本地补丁齐全（${#PATCHES[@]} 个）: $PATCH_DIR"

if [ "$MODE" = check ]; then
  for p in "${PATCHES[@]}"; do printf '  OK  %s\n' "$p"; done
  log 'check 通过'
  exit 0
fi

if [ "$MODE" = dry-run ]; then
  log "dry-run：目标机 $TARGET"
  log "dry-run：将上传 ${#PATCHES[@]} 个补丁到 ~/$REMOTE_ENGINE_DIR/patches/"
  for p in "${PATCHES[@]}"; do printf '  upload  %s\n' "$p"; done
  log 'dry-run：将逐个在远端 site-packages 下应用（缺失/失败即报错退出）'
  exit 0
fi

# --- 第 2 关：上传到远端 ------------------------------------------------------
log "上传补丁到 $TARGET:~/$REMOTE_ENGINE_DIR/patches/"
ssh "${SSH_OPTS[@]}" "${SSH_ID[@]}" "$TARGET" "mkdir -p ~/$REMOTE_ENGINE_DIR/patches"
for p in "${PATCHES[@]}"; do
  scp -q "${SCP_ID[@]}" "$PATCH_DIR/$p" "$TARGET:~/$REMOTE_ENGINE_DIR/patches/$p" < /dev/null
  log "  uploaded  $p"
done

# --- 第 3 关：远端必须真的收到了全部补丁（这一步就是原来漏掉的那一关）--------
missing_remote="$(ssh "${SSH_OPTS[@]}" "${SSH_ID[@]}" "$TARGET" \
  "cd ~/$REMOTE_ENGINE_DIR/patches && for p in ${PATCHES[*]}; do [ -f \"\$p\" ] || echo \"\$p\"; done")" \
  || die "ssh $TARGET 失败：连不上远端，或远端没有 ~/ubuntu-amd-ai-setup/engine-vllm-rocm/ 目录"
if [ -n "$missing_remote" ]; then
  printf 'ERROR: 远端缺少补丁文件：\n' >&2
  printf '%s\n' "$missing_remote" | sed 's/^/         - /' >&2
  printf '       远端目录：~/%s/patches/\n' "$REMOTE_ENGINE_DIR" >&2
  printf '       不要跳过这一步：补丁没到位时，apply 会静默失败（历史故障原因）。\n' >&2
  exit 1
fi
log '远端补丁齐全'

# --- 第 4 关：逐个应用（缺失/失败/已应用都要有明确结论）----------------------
log "在远端 venv 的 site-packages 下应用补丁"
rc=0
ssh "${SSH_OPTS[@]}" "${SSH_ID[@]}" "$TARGET" bash -s -- "${PATCHES[@]}" <<'REMOTE' || rc=$?
set -uo pipefail
ROOT="$HOME/ubuntu-amd-ai-setup/engine-vllm-rocm"
PATCH_DIR="$ROOT/patches"
PY="$ROOT/venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "ERROR: 远端 venv python 不存在: $PY" >&2
  echo "       先按 README §4 Step 1 建好 venv，再应用补丁。" >&2
  exit 1
fi
VLLM_ROOT="$("$PY" -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')"
cd "$VLLM_ROOT/.." || { echo "ERROR: cd $VLLM_ROOT/.. 失败" >&2; exit 1; }
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  APPLYER=git
else
  APPLYER=patch
fi
echo "  vllm root : $VLLM_ROOT (applier: $APPLYER)"
FAILED=0
for p in "$@"; do
  f="$PATCH_DIR/$p"
  if [ ! -f "$f" ]; then
    echo "  MISSING   $p" >&2
    FAILED=1
    continue
  fi
  ERR="$(mktemp)"
  if [ "$APPLYER" = git ]; then
    if git apply --check "$f" 2>"$ERR"; then
      git apply "$f" && echo "  APPLIED   $p" || { echo "  FAILED    $p" >&2; FAILED=1; }
    elif git apply --check --reverse "$f" 2>/dev/null; then
      echo "  SKIPPED   $p (已经打过)"
    else
      echo "  FAILED    $p" >&2
      sed 's/^/            /' "$ERR" >&2
      FAILED=1
    fi
  else
    if patch -p1 --dry-run --forward < "$f" >"$ERR" 2>&1; then
      patch -p1 --forward < "$f" >/dev/null && echo "  APPLIED   $p" || { echo "  FAILED    $p" >&2; FAILED=1; }
    elif patch -p1 --dry-run --reverse < "$f" >/dev/null 2>&1; then
      echo "  SKIPPED   $p (已经打过)"
    else
      echo "  FAILED    $p" >&2
      sed 's/^/            /' "$ERR" >&2
      FAILED=1
    fi
  fi
  rm -f "$ERR"
done
exit "$FAILED"
REMOTE
if [ "$rc" -ne 0 ]; then
  die "补丁应用失败（见上）。请先修掉失败项再重跑本脚本（已打过补丁的会自动跳过）。"
fi
log '全部补丁已应用'
