#!/usr/bin/env bash
# Extend the root logical volume on the remote Ubuntu host to use all free
# space in the volume group.
#
# Credentials are read from config/secret/ubuntu-private.conf at runtime.
# No credential value is ever echoed, logged, or written to disk by this
# script. Only generic status messages are printed.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # .../engine-llamaccp-avalon
PROJ_ROOT="$(cd "$ROOT/.." && pwd)"                              # 上级 ubuntu-amd-ai-setup
PUB_CONF="$PROJ_ROOT/config/ubuntu.conf"
PRIVATE_CONF="$PROJ_ROOT/config/secret/ubuntu-private.conf"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[ -f "$PUB_CONF" ]     || die "missing public config"
[ -f "$PRIVATE_CONF" ] || die "missing private config"

# Read a key=value line without eval and without printing the value.
conf_get() {
  local file="$1" key="$2" line value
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

server="$(conf_get "$PUB_CONF" server || true)"
user="$(conf_get "$PRIVATE_CONF" user || true)"
password="$(conf_get "$PRIVATE_CONF" password || true)"

[ -n "$server" ]   || die "server is empty"
[ -n "$user" ]     || die "user is empty"
[ -n "$password" ] || die "password is empty"

# Sanity check the target device node without sudo. No values are printed.
ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new \
    "$user@$server" 'test -e /dev/ubuntu-vg/ubuntu-lv' \
    >/dev/null 2>&1 || die "target LV not found on remote host"

# Feed the password to remote sudo -S over stdin from a shell builtin.
# It never appears in argv, stdout, stderr, or a file.
REMOTE_CMD='sudo -S -p "" lvextend -r -l +100%FREE /dev/ubuntu-vg/ubuntu-lv'

if printf '%s\n' "$password" | \
   ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new \
       "$user@$server" "$REMOTE_CMD" >/dev/null 2>&1; then
  printf 'SUCCESS: root LV extended to fill the volume group\n'
else
  rc=$?
  printf 'FAILED: lvextend exited with status %s\n' "$rc" >&2
  exit "$rc"
fi
