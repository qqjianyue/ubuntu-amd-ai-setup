#!/usr/bin/env bash
# scripts/test-bench-token.sh — bench-token.sh / bench-token.py 的本地单元测试。
#
# **不联网、不连远端**：用假的 ssh（只回显远端命令）与假的 HTTP 层来验证
#   * bench-token.sh 的参数解析与它给远端 python 传的环境变量契约；
#   * bench-token.py 实际发出的轮次序列（见 test-bench-token.py）。
#
# 用法：
#   bash scripts/test-bench-token.sh
#
# 退出码：0 = 全部通过，1 = 有断言失败。

set -uo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$LIB_DIR/.." && pwd)"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

FAILED=0
check() {  # check <条件结果 0/1> <说明>
  if [ "$1" = 0 ]; then
    printf '  PASS  %s\n' "$2"
  else
    printf '  FAIL  %s\n' "$2"
    FAILED=$((FAILED + 1))
  fi
}

# ---------------------------------------------------------------------------
# 假 ssh：只回显远端命令，不建立任何连接
# ---------------------------------------------------------------------------
STUB_BIN="$TMP/bin"
mkdir -p "$STUB_BIN"
cat > "$STUB_BIN/ssh" <<'STUB'
#!/usr/bin/env bash
for a in "$@"; do
  case "$a" in
    *"echo \$HOME"*)  echo "/home/fake"; exit 0 ;;
    *"ls -t"*)        echo "/home/fake/ubuntu-amd-ai-setup/engine-llamaccp-avalon/logs/avalon-nohup.log"; exit 0 ;;
    *"wc -l"*)        echo "0"; exit 0 ;;
    *"cat >"*)        cat > /dev/null; exit 0 ;;
    *BENCH_URL=*)     printf '%s\n' "$a"; exit 0 ;;
  esac
done
cat > /dev/null < /dev/null
exit 0
STUB
chmod +x "$STUB_BIN/ssh"

# 用假 ssh 跑一次 bench-token.sh，把 stdout 抓下来
run_bench() {  # run_bench <额外参数...>
  PATH="$STUB_BIN:$PATH" bash "$LIB_DIR/bench-token.sh" "$@" 2>"$TMP/stderr.txt"
}

echo "== bench-token.sh 本地单元测试（假 ssh，不联网） =="

out="$(run_bench)"; rc=$?
check "$([ $rc -eq 0 ] && echo 0 || echo 1)" "默认参数执行成功（退出码 $rc）"

echo "$out" | grep -q "BENCH_RUNS='3'"           ; check $? "默认 3 轮（BENCH_RUNS=3）"
echo "$out" | grep -q "BENCH_MODE='full'"        ; check $? "默认 mode=full"
echo "$out" | grep -q "BENCH_PROMPT_TOKENS='256000'"; check $? "默认 256000 token"
echo "$out" | grep -q "BENCH_NPREDICT='256'"     ; check $? "默认 n_predict=256"

out="$(run_bench --runs 5)"
echo "$out" | grep -q "BENCH_RUNS='5'"           ; check $? "--runs 5 → BENCH_RUNS=5"

out="$(run_bench --tokens 131072)"
echo "$out" | grep -q "BENCH_PROMPT_TOKENS='131072'"; check $? "--tokens 131072 透传正确"

out="$(run_bench --npredict 512)"
echo "$out" | grep -q "BENCH_NPREDICT='512'"     ; check $? "--npredict 512 透传正确"

out="$(run_bench --quick)"
echo "$out" | grep -q "BENCH_MODE='quick'"          ; check $? "--quick → mode=quick"
echo "$out" | grep -q "BENCH_PROMPT_TOKENS='16384'" ; check $? "--quick → 16384 token"
echo "$out" | grep -q "BENCH_RUNS='1'"              ; check $? "--quick → 1 轮"

out="$(run_bench --fast)"; rc=$?
check "$([ $rc -ne 0 ] && echo 0 || echo 1)" "--fast 已被移除（应报错退出，实际退出码 $rc）"
grep -q "unknown option" "$TMP/stderr.txt"    ; check $? "--fast 报 unknown option"

out="$(run_bench --bogus)"; rc=$?
check "$([ $rc -ne 0 ] && echo 0 || echo 1)" "未知参数报错退出（实际退出码 $rc）"

# ---------------------------------------------------------------------------
# python 侧单元测试
# ---------------------------------------------------------------------------
echo
echo "== bench-token.py 本地单元测试（假 HTTP，不联网） =="

PY=""
for cand in "python3" "py -3" "python"; do
  # shellcheck disable=SC2086
  if $cand -c "import sys; sys.exit(0)" >/dev/null 2>&1; then
    PY="$cand"
    break
  fi
done

if [ -z "$PY" ]; then
  printf '  SKIP  本机找不到可用的 python 解释器，跳过 py 侧测试\n'
else
  # shellcheck disable=SC2086
  if $PY "$LIB_DIR/test-bench-token.py"; then
    check 0 "test-bench-token.py 全部通过"
  else
    check 1 "test-bench-token.py 有失败项"
  fi
fi

echo
if [ "$FAILED" -eq 0 ]; then
  echo "ALL PASS"
  exit 0
fi
echo "FAILED: $FAILED 项断言未通过"
exit 1
