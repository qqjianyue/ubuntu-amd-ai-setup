#!/usr/bin/env bash
# Set up passwordless SSH from this machine to the Ubuntu host.
#
# Credentials are read from config/secret/ubuntu-private.conf at runtime.
# This script NEVER prints credential values (no set -x, no echo of secrets).
# The password is only passed to ssh through a temporary askpass helper that
# reads it from an environment variable; it is never written to disk.
#
# Optional overrides (defaults keep the original "ubuntu" behaviour):
#   SSH_HOST_ALIAS  alias to install/configure          (default: ubuntu)
#   SSH_SERVER      target host                         (default: $PUB_CONF server)
#   SSH_USER        target login user                   (default: $PRIVATE_CONF user)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # .../engine-llamaccp-avalon
PROJ_ROOT="$(cd "$ROOT/.." && pwd)"                              # 上级 ubuntu-amd-ai-setup
PUB_CONF="$PROJ_ROOT/config/ubuntu.conf"
PRIVATE_CONF="$PROJ_ROOT/config/secret/ubuntu-private.conf"
SSH_DIR="$HOME/.ssh"
SSH_CFG="$SSH_DIR/config"
KEY="$SSH_DIR/id_rsa"
HOST_ALIAS="${SSH_HOST_ALIAS:-ubuntu}"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[ -f "$PUB_CONF" ]     || die "missing public config: $PUB_CONF"
[ -f "$PRIVATE_CONF" ] || die "missing private config: $PRIVATE_CONF"

# Read a key=value line without eval and without printing the value.
# Strips CR, leading/trailing whitespace, and ignores blank/comment lines.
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

# Explicit overrides win over the config files (used for secondary hosts).
if [ -n "${SSH_SERVER:-}" ]; then server="$SSH_SERVER"; fi
if [ -n "${SSH_USER:-}" ];   then user="$SSH_USER"; fi

[ -n "$server" ]   || die "'server' is empty in $PUB_CONF"
[ -n "$user" ]     || die "'user' is empty in $PRIVATE_CONF — fill in the private config first"
[ -n "$password" ] || die "'password' is empty in $PRIVATE_CONF — fill in the private config first"

# --- ensure a local key pair exists ------------------------------------------------
command -v ssh-keygen >/dev/null || die "ssh-keygen not found"
mkdir -p "$SSH_DIR"
chmod 700 "$SSH_DIR"
if [ ! -f "$KEY.pub" ]; then
  ssh-keygen -t rsa -b 4096 -N '' -f "$KEY" -C "ubuntu-amd-ai-setup" >/dev/null
  printf 'Generated local SSH key pair.\n'
fi
PUBKEY="$(cat "$KEY.pub")"

# --- askpass helper (password lives only in an env var, never on disk) -------------
# Use a plain /tmp path: on Git Bash, mktemp returns a Windows-style path
# (C:\...) that the local safe-delete guard rejects on cleanup.
ASKPASS="/tmp/setup-ssh-askpass-$$"
trap 'unlink "$ASKPASS" 2>/dev/null || true' EXIT
printf '#!/usr/bin/env bash\nprintf "%%s" "${_SETUP_SSH_PW-}"\n' > "$ASKPASS"
chmod 700 "$ASKPASS"

export _SETUP_SSH_PW="$password"
export SSH_ASKPASS="$ASKPASS"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY="${DISPLAY:-:0}"

SSH_OPTS=(
  -o StrictHostKeyChecking=accept-new
  -o ConnectTimeout=10
  -o NumberOfPasswordPrompts=1
  -o PreferredAuthentications=password
  -o PubkeyAuthentication=no
)

# --- install the public key on the remote host ------------------------------------
printf 'Installing public key on remote host...\n'
REMOTE_CMD='umask 077; mkdir -p ~/.ssh; chmod 700 ~/.ssh; newkey=$(cat); touch ~/.ssh/authorized_keys; grep -qF -- "$newkey" ~/.ssh/authorized_keys 2>/dev/null || printf "%s\n" "$newkey" >> ~/.ssh/authorized_keys; chmod 600 ~/.ssh/authorized_keys'
if ! printf '%s\n' "$PUBKEY" | ssh "${SSH_OPTS[@]}" "$user@$server" "$REMOTE_CMD"; then
  die "could not install public key (authentication failed or password auth disabled)"
fi

# --- add a convenient Host alias ---------------------------------------------------
if [ -f "$SSH_CFG" ] && grep -qE "^Host ${HOST_ALIAS}([[:space:]]|$)" "$SSH_CFG"; then
  printf 'Host alias "%s" already exists in %s; leaving unchanged.\n' "$HOST_ALIAS" "$SSH_CFG"
else
  {
    printf '\nHost %s\n' "$HOST_ALIAS"
    printf '    HostName %s\n' "$server"
    printf '    User %s\n' "$user"
    printf '    IdentityFile ~/.ssh/id_rsa\n'
    printf '    IdentitiesOnly yes\n'
  } >> "$SSH_CFG"
  chmod 600 "$SSH_CFG"
  printf 'Added Host alias "%s" to %s.\n' "$HOST_ALIAS" "$SSH_CFG"
fi

# --- verify passwordless login -----------------------------------------------------
printf 'Verifying passwordless login...\n'
if ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 "$HOST_ALIAS" 'true'; then
  printf 'SUCCESS: "ssh %s" now works without a password.\n' "$HOST_ALIAS"
else
  die "key-based login verification failed"
fi
