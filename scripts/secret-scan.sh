#!/usr/bin/env bash
# scripts/secret-scan.sh — ubuntu-amd-ai-setup 全树密钥扫描（Linux / 目标机侧入口）。
#
# 与 scripts/secret-scan.ps1 行为对齐：同一条规则文件（仓库根 .gitleaks.toml）、同一个
# gitleaks 版本、同一套报告格式，只是换成本机能跑的下载与校验方式。两侧结果应当一致，
# 若不一致，先查版本号与 .gitleaks.toml 是否同一份。
#
# 做三件事：
#   1. 密钥扫描：gitleaks dir 整棵树，命中即失败；报告在 reports/secrets/（值已打码）。
#   2. .gitignore 闸门：config/secret/ubuntu-private.conf 必须仍在忽略列表里。
#   3. 私密配置状态：只报 user/password/api_key 是"已填/占位/空/缺失"，绝不打印值。
#
# 用法：
#   bash scripts/secret-scan.sh                 # 扫描并检查，0 通过 / 1 有问题 / 2 运行失败
#   bash scripts/secret-scan.sh --no-fail       # 只报告，不以 1 退出
#   bash scripts/secret-scan.sh --root /path    # 指定扫描根（默认本脚本上级目录）
#   bash scripts/secret-scan.sh --install-hook  # 给树内每个 git 仓库装 pre-commit 钩子
#
# 钩子只查"将要提交的暂存内容"，因此极快；全树/全历史仍由本脚本负责。

set -euo pipefail

GITLEAKS_VERSION="8.28.0"
# 官方 gitleaks_8.28.0_checksums.txt；换版本必须换这两行。
SHA_LINUX_X64="a65b5253807a68ac0cafa4414031fd740aeb55f54fb7e55f386acb52e6a840eb"
SHA_LINUX_ARM64="eff65261156100e5d94a6b3dec313d532fddfe19ae1590bf7a2b4f2699128356"
MAX_TARGET_MB=10

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
NO_FAIL=0
INSTALL_HOOK=0
GITLEAKS_BIN=""

log() { printf '[secret-scan] %s\n' "$*"; }
ok() { printf '  [通过] %s\n' "$*"; }
bad() { printf '  [失败] %s\n' "$*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="$(cd "$2" && pwd)"; shift 2 ;;
    --gitleaks) GITLEAKS_BIN="$2"; shift 2 ;;
    --no-fail) NO_FAIL=1; shift ;;
    --install-hook) INSTALL_HOOK=1; shift ;;
    -h|--help) sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) log "未知参数: $1"; exit 2 ;;
  esac
done

CONFIG="$ROOT/.gitleaks.toml"
PRIVATE_CONF="$ROOT/config/secret/ubuntu-private.conf"
REPORT_DIR="$ROOT/reports/secrets"
# 二进制缓存在用户目录而不是仓库里：它不能随同步跑到远端，也不该被扫、被提交。
CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/gitleaks/$GITLEAKS_VERSION"

[ -f "$CONFIG" ] || { bad "缺少规则文件: $CONFIG"; exit 2; }

# 本脚本面向 Linux（目标机 / WSL）。Git Bash 的 uname 也是 x86_64，会下错平台的二进制，
# 所以先按内核名挡掉，避免出现 "Exec format error" 这种看不出原因的失败。
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) bad "这是 Git Bash/MSYS 环境：Windows 侧请用 scripts\\secret-scan.ps1"; exit 2 ;;
esac

case "$(uname -m)" in
  x86_64|amd64) ARCH="linux_x64"; SHA="$SHA_LINUX_X64" ;;
  aarch64|arm64) ARCH="linux_arm64"; SHA="$SHA_LINUX_ARM64" ;;
  *) bad "不支持的架构 $(uname -m)：手工下载 gitleaks 后用 --gitleaks 指定路径"; exit 2 ;;
esac

ensure_gitleaks() {
  [ -n "$GITLEAKS_BIN" ] && { [ -x "$GITLEAKS_BIN" ] || { bad "指定的 gitleaks 不可执行: $GITLEAKS_BIN"; exit 2; }; return; }
  local bin="$CACHE_DIR/gitleaks"
  if [ -x "$bin" ]; then GITLEAKS_BIN="$bin"; return; fi
  mkdir -p "$CACHE_DIR"
  local tgz="$CACHE_DIR/gitleaks_${GITLEAKS_VERSION}_${ARCH}.tar.gz"
  local url="https://github.com/gitleaks/gitleaks/releases/download/v${GITLEAKS_VERSION}/gitleaks_${GITLEAKS_VERSION}_${ARCH}.tar.gz"
  log "下载 gitleaks $GITLEAKS_VERSION ($ARCH) ..."
  if command -v curl >/dev/null 2>&1; then curl -sSfL -o "$tgz" "$url"; else wget -qO "$tgz" "$url"; fi
  local actual; actual="$(sha256sum "$tgz" | awk '{print $1}')"
  if [ "$actual" != "$SHA" ]; then
    rm -f "$tgz"
    bad "gitleaks 压缩包校验失败（期望 $SHA，实际 $actual），已删除，不执行未校验的二进制"
    exit 2
  fi
  tar -xzf "$tgz" -C "$CACHE_DIR" gitleaks
  rm -f "$tgz"
  chmod +x "$bin"
  GITLEAKS_BIN="$bin"
}

# --- 私密配置状态：只给状态，不给值 -----------------------------------------
kv_state() {   # $1 = 键名；输出 set / placeholder / empty / missing
  local key="$1" line value
  [ -f "$PRIVATE_CONF" ] || { printf 'missing'; return; }
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    case "$line" in ''|'#'*) continue ;; esac
    case "$line" in
      "$key="*)
        value="${line#*=}"
        value="${value#"${value%%[![:space:]]*}"}"
        value="${value%"${value##*[![:space:]]}"}"
        if [ -z "$value" ]; then printf 'empty'
        elif [ "${value,,}" = "dummy"* ]; then printf 'placeholder'
        else printf 'set'; fi
        return ;;
    esac
  done < "$PRIVATE_CONF"
  printf 'missing'
}

# --- pre-commit 钩子 ---------------------------------------------------------
install_hooks() {
  ensure_gitleaks
  local hook_body repos=0 installed=0 dir
  # 钩子自己解析 gitleaks 位置：先 PATH，再本脚本的缓存目录。
  hook_body="#!/bin/sh
# 由 scripts/secret-scan.sh --install-hook 生成，勿手改；重新运行该命令即可覆盖。
# 只查本次提交的暂存内容，全树/全历史请跑 scripts/secret-scan.sh。
GITLEAKS=\"\"
for c in \"\$(command -v gitleaks 2>/dev/null)\" \"$CACHE_DIR/gitleaks\"; do
  [ -n \"\$c\" ] && [ -x \"\$c\" ] && GITLEAKS=\"\$c\" && break
done
if [ -z \"\$GITLEAKS\" ]; then
  echo 'pre-commit: 未找到 gitleaks，跳过密钥检查；先跑一次 scripts/secret-scan.sh' >&2
  exit 0
fi
exec \"\$GITLEAKS\" git --pre-commit --staged --config \"$CONFIG\" --redact --no-banner"
  for dir in "$ROOT" "$ROOT"/*/; do
    [ -d "$dir/.git" ] || continue
    repos=$((repos + 1))
    local hook="$dir/.git/hooks/pre-commit"
    if [ -f "$hook" ] && ! grep -q 'secret-scan.sh --install-hook' "$hook"; then
      bad "$(basename "$dir"): 已有自定义 pre-commit 钩子，未覆盖（请手工合并）"
      continue
    fi
    printf '%s\n' "$hook_body" > "$hook"
    chmod +x "$hook"
    ok "$(basename "$dir"): 已安装 pre-commit 钩子"
    installed=$((installed + 1))
  done
  log "git 仓库 $repos 个，安装 $installed 个"
  [ "$repos" -gt 0 ] || bad "树内未发现 git 仓库（Windows 侧工作副本通常如此；钩子装在目标机的仓库里更有意义）"
}

if [ "$INSTALL_HOOK" -eq 1 ]; then
  install_hooks
  exit 0
fi

# --- 1. 扫描 -----------------------------------------------------------------
log "密钥扫描（gitleaks $GITLEAKS_VERSION）"
ensure_gitleaks
mkdir -p "$REPORT_DIR"
REPORT="$REPORT_DIR/gitleaks-$(date +%Y%m%d-%H%M%S).json"

# 必须 cd 到根目录再用相对路径：allowlist 里写的是 config/... 这种相对路径。
cd "$ROOT"
set +e
"$GITLEAKS_BIN" dir . \
  --config .gitleaks.toml \
  --redact \
  --no-banner \
  --max-target-megabytes "$MAX_TARGET_MB" \
  --report-format json \
  --report-path "$REPORT"
scan_rc=$?
set -e
case "$scan_rc" in
  0|1) ;;
  *) bad "gitleaks 运行失败（退出码 $scan_rc），未完成扫描"; exit 2 ;;
esac

findings=0
if [ -s "$REPORT" ]; then
  if command -v python3 >/dev/null 2>&1; then
    findings="$(python3 - "$REPORT" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(len(data))
for f in data:
    print(f"{f['File']}:{f['StartLine']}  {f['RuleID']}", file=sys.stderr)
PY
)"
  else
    findings="$(grep -c '"RuleID"' "$REPORT" || true)"
  fi
fi

if [ "$findings" = "0" ]; then
  ok "未发现密钥"
else
  bad "发现 $findings 处疑似密钥（值已打码）；报告: $REPORT"
fi

# --- 2. .gitignore 闸门 ------------------------------------------------------
log ".gitignore 闸门"
ignore_ok=1
if grep -q 'config/secret/ubuntu-private.conf' "$ROOT/.gitignore" 2>/dev/null; then
  ok "config/secret/ubuntu-private.conf 仍在 .gitignore 中"
else
  bad "config/secret/ubuntu-private.conf 不在 .gitignore 中——私密配置可能被提交或随同步带到远端"
  ignore_ok=0
fi

# --- 3. 私密配置状态 ---------------------------------------------------------
log "私密配置状态（不打印值）"
store_ok=1
if [ ! -f "$PRIVATE_CONF" ]; then
  bad "config/secret/ubuntu-private.conf 不存在（首次部署前用 -sample 复制一份）"
  store_ok=0
else
  for key in user password api_key; do
    case "$(kv_state "$key")" in
      set) ok "$key: 已填" ;;
      placeholder) printf '  [状态] %s: 仍是占位值\n' "$key" ;;
      empty) printf '  [状态] %s: 空\n' "$key" ;;
      *) printf '  [状态] %s: 缺失\n' "$key" ;;
    esac
  done
  log "user/password 必须为已填才能登录；api_key 为空是允许的（远端 05-install-service.sh 首次生成）。"
fi

log "结果"
if [ "$findings" = "0" ] && [ "$ignore_ok" -eq 1 ] && [ "$store_ok" -eq 1 ]; then
  printf '  全部检查通过\n'
  exit 0
fi
if [ "$NO_FAIL" -eq 1 ]; then
  printf '  存在问题（--no-fail：不以此退出）\n'
  exit 0
fi
exit 1
