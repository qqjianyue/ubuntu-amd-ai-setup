#!/usr/bin/env bash
# 03-setup-python.sh — 在远端 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/.venv 建立 Python 环境（serve/ 与 tools/ 所需依赖）。
#
# 依赖来自 fork 的 requirements.txt：numpy / jinja2 / regex / pyyaml / tqdm / requests / pillow / psutil。
# 只写 Strata-rdna3 自己的 .venv，不碰系统 Python，也不碰上级项目的 .download-venv。
# 先按 pin 安装；若该 Python 版本没有对应 pin 的 wheel（例如 numpy pin 不支持 3.14），自动退回不 pin 的安装。
#
# 用法：bash scripts/03-setup-python.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

log "setting up .venv on $SSH_TARGET (pip index: $PYPI_INDEX)"
remote_exec <<'REMOTE'
DEPLOY="$(rp "$DEPLOY_ROOT")"
SRC="$(rp "$SRC_DIR")"
VENV="$DEPLOY/.venv"
[ -f "$SRC/requirements.txt" ] || die "missing $SRC/requirements.txt (run 01-fetch-src.sh first)"
mkdir -p "$DEPLOY"

if [ ! -x "$VENV/bin/python" ]; then
  say "creating venv: $VENV"
  python3 -m venv "$VENV"
else
  printf '  venv present: %s\n' "$VENV"
fi

if "$VENV/bin/python" -c 'import numpy, jinja2, regex, yaml' >/dev/null 2>&1; then
  say 'required packages already importable'
else
  say "installing pinned requirements.txt from $PYPI_INDEX"
  if ! "$VENV/bin/pip" install --disable-pip-version-check -q --no-input -i "$PYPI_INDEX" -r "$SRC/requirements.txt"; then
    say 'pinned install failed — retrying with unpinned packages (newer wheel for this Python)'
    "$VENV/bin/pip" install --disable-pip-version-check -q --no-input -i "$PYPI_INDEX" \
      numpy jinja2 regex pyyaml tqdm requests pillow psutil
  fi
fi

"$VENV/bin/python" - <<'PY'
import sys
import numpy, jinja2, regex, yaml
print("  python %s | numpy %s | jinja2 %s | regex %s | pyyaml %s" % (
    sys.version.split()[0], numpy.__version__, jinja2.__version__, regex.__version__, yaml.__version__))
PY
say 'step 03 done'
REMOTE
