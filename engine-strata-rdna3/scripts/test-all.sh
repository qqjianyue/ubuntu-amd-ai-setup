#!/usr/bin/env bash
# test-all.sh — 本地静态检查 + 单测（完全不连接远端、不触碰任何服务）。
#
#   bash scripts/test-all.sh
#
# 检查项：
#   1) 所有 scripts/*.sh 的 bash 语法（bash -n）
#   2) scripts/test-tools.py：conf/模板占位符/gen_profile.py/gen_draft_vocab.py 单测
#   3) scripts/test-bench-stream.py：bench-stream.py 的假服务端到端单测（prompt 精确 token、
#      cache_n 断言、检索校验、summary 统计、异常退出码）
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
fail=0

echo "== bash -n =="
for f in scripts/*.sh; do
  if bash -n "$f"; then
    echo "  OK   $f"
  else
    echo "  FAIL $f"
    fail=1
  fi
done

echo "== test-tools.py =="
"$PY" scripts/test-tools.py || fail=1

echo "== test-bench-stream.py =="
"$PY" scripts/test-bench-stream.py || fail=1

if [ "$fail" = 0 ]; then
  echo "ALL LOCAL TESTS PASSED"
else
  echo "SOME LOCAL TESTS FAILED"
fi
exit "$fail"
