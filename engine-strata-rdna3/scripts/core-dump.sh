#!/usr/bin/env bash
# core-dump.sh — core dump 取证工具（不依赖 gdb；远端没装 gdb 也能定位崩溃点）。
#
#   bash scripts/core-dump.sh status            # core 现状：core_pattern / 引擎 RLIMIT_CORE / 已收集的 core / 崩溃记录
#   bash scripts/core-dump.sh collect           # 从 apport 收集引擎 core 到 core_dir（= core-gc.sh once）
#   bash scripts/core-dump.sh prune             # 只保留最近 core_keep 个
#   bash scripts/core-dump.sh gc                # collect + prune
#   bash scripts/core-dump.sh analyze           # 分析最近一个 core
#   bash scripts/core-dump.sh analyze <文件名>  # 分析指定 core
#
# 原理：内核的 core_pattern 指向 apport（管道），引擎段错误时 apport 把 core 写到
# /var/lib/apport/coredump/（属主就是本用户，0400 但可读）；core-gc.sh 负责收集到
# ~/ubuntu-amd-ai-setup/engine-strata-rdna3/cores/ 并按 core_keep 清理。分析用 scripts/analyze-core.py
# （自研 ELF core 解析器：寄存器 + NT_FILE 映射 + 栈扫描回溯 + addr2line 符号化）。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

CMD="${1:-status}"
TARGET="${2:-}"

usage() { sed -n '2,18p' "$0"; exit 1; }

case "$CMD" in
  status|collect|prune|gc|analyze) ;;
  -h|--help) usage ;;
  *) usage ;;
esac

ssh_ok || die "ssh $SSH_TARGET 不可达"

# 把解析器同步到远端（core-dump.sh analyze 用）
sync_analyzer() {
  local src="$ROOT/scripts/analyze-core.py" rh
  [ -f "$src" ] || die "missing $src"
  rh="$(remote_home)"
  [ -n "$rh" ] || die "无法获取远端家目录"
  ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "mkdir -p $(shquote "$rh/$DEPLOY_ROOT/scripts")" </dev/null
  scp -q "${SSH_OPTS[@]}" "$src" "$SSH_TARGET:$rh/$DEPLOY_ROOT/scripts/analyze-core.py" < /dev/null
  ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "chmod +x $rh/$DEPLOY_ROOT/scripts/analyze-core.py" </dev/null
}

case "$CMD" in
  status)
    remote_exec <<'REMOTE'
CORES="$(rp "$CORE_DIR")"
SRC="$(rp "$SRC_DIR")"
EXE="$SRC/$BUILD_DIR/strata"

say 'kernel core settings'
printf '  core_pattern      : %s\n' "$(cat /proc/sys/kernel/core_pattern 2>/dev/null || echo '<unreadable>')"
printf '  core_uses_pid     : %s\n' "$(cat /proc/sys/kernel/core_uses_pid 2>/dev/null || echo '?')"
printf '  apport coredump   : %s\n' '/var/lib/apport/coredump'
printf '  project core dir  : %s\n' "$CORES"
printf '  core_keep         : %s\n' "$CORE_KEEP"

say 'engine process'
EPID="$(pgrep -f "$BUILD_DIR/strata --serve" 2>/dev/null | head -1 || true)"
if [ -n "$EPID" ]; then
  printf '  engine pid        : %s\n' "$EPID"
  printf '  RLIMIT_CORE       : %s\n' "$(grep -i 'Max core file size' "/proc/$EPID/limits" 2>/dev/null | awk '{print "soft="$5" hard="$6" unit="$7}')"
else
  printf '  engine            : not running\n'
fi
printf '  wrapper ulimit    : %s\n' "$(grep -h 'ulimit -c' "$(rp "$BIN_DIR")/strata-serve.sh" 2>/dev/null | head -1 | sed 's/^ *//')"

say 'collected cores (project dir)'
if [ -d "$CORES" ]; then
  ls -la --time-style=long-iso "$CORES"/*.core 2>/dev/null | sed 's/^/  /' || printf '  (none)\n'
  printf '  total: %s\n' "$(du -sh "$CORES" 2>/dev/null | cut -f1)"
else
  printf '  (dir missing)\n'
fi

say 'cores waiting in apport (not collected yet)'
ls -1 /var/lib/apport/coredump/core.*strata* 2>/dev/null | sed 's/^/  /' || printf '  (none)\n'

say 'kernel segfault records (last 24h)'
journalctl -k --since '-24 hours' --no-pager 2>/dev/null | grep -i 'segfault' | tail -10 | sed 's/^/  /' || printf '  (none visible)\n'
REMOTE
    ;;

  collect|prune|gc)
    remote_exec <<'REMOTE'
GC="$(rp "$BIN_DIR")/core-gc.sh"
[ -x "$GC" ] || die "missing $GC (re-run 06-install-service.sh)"
bash "$GC" once
REMOTE
    ;;

  analyze)
    sync_analyzer
    remote_exec_extra "TARGET=$(shquote "$TARGET")" <<'REMOTE'
CORES="$(rp "$CORE_DIR")"
SRC="$(rp "$SRC_DIR")"
EXE="$SRC/$BUILD_DIR/strata"
AN="$(rp "$DEPLOY_ROOT")/scripts/analyze-core.py"
[ -x "$EXE" ] || die "engine missing: $EXE"

if [ -n "${TARGET:-}" ]; then
  CORE="$CORES/$TARGET"
  [ -f "$CORE" ] || CORE="$TARGET"
else
  CORE="$(ls -1t "$CORES"/strata-core.*.core 2>/dev/null | head -1 || true)"
fi
[ -n "$CORE" ] && [ -f "$CORE" ] || die "no core file found (run: bash scripts/core-dump.sh collect)"

say "analyzing $CORE"
printf '  engine binary: %s\n' "$EXE"
python3 "$AN" --core "$CORE" --exe "$EXE" --stack-scan 262144
REMOTE
    ;;
esac
