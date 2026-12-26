#!/usr/bin/env bash
# 00-preflight.sh — 只读检查，不修改本地或远端任何东西。
# 审核阶段可反复运行；输出里不出现私密配置的值。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf

log 'checking local configuration'
[ -f "$PRIVATE_CONF" ] || die "missing private config: $PRIVATE_CONF (values are never read here)"
printf '  config files: OK (llm.conf / ubuntu.conf / private conf present)\n'
# 目录指向校验（2026-12-26）：本机配置问题先于远端连通性报出来。
# local_cache_dir / backup_dir 指向别的机器的路径时立刻停，并明确告诉用户改哪一个键。
RAW_LOCAL_CACHE_DIR="$(conf_get "$LLM_CONF" local_cache_dir || true)"
LOCAL_CACHE_DIR=""
[ -n "$RAW_LOCAL_CACHE_DIR" ] && LOCAL_CACHE_DIR="$(local_path "$RAW_LOCAL_CACHE_DIR")"
check_data_dirs "$RAW_LOCAL_CACHE_DIR" "$LOCAL_CACHE_DIR"
if ! ssh_ok; then die "ssh $SSH_TARGET failed — run scripts/setup-ssh.sh first"; fi
printf '  ssh %s: OK\n' "$SSH_TARGET"

log 'local pre-download cache (workspace + backup root, read-only)'
BACKUP_ROOT="$(data_backup_root)"
printf '  workspace cache : %s\n' "${LOCAL_CACHE_DIR:-<empty in llm.conf>}"
printf '  backup root     : %s\n' "${BACKUP_ROOT:-<not set: config/data-backup.conf>}"
MANIFEST_LOCAL="$ROOT/config/prefetch-manifest.txt"
if [ -f "$MANIFEST_LOCAL" ]; then
  n_ws=0; n_bk=0; n_miss=0
  while IFS=$'\t' read -r target repo sha size url rel localname; do
    [ -n "$target" ] || continue
    localname="${localname%$'\r'}"
    if [ -n "$LOCAL_CACHE_DIR" ] && [ -f "$LOCAL_CACHE_DIR/$localname" ]; then
      st='workspace'; n_ws=$((n_ws + 1))
    elif [ -n "$BACKUP_ROOT" ] && [ -f "$BACKUP_ROOT/engine-llamaccp-avalon/data/$localname" ]; then
      st='backup'; n_bk=$((n_bk + 1))
    else
      st='MISSING'; n_miss=$((n_miss + 1))
      printf '    missing: %s\n' "$localname"
      printf '      download: %s\n' "$url"
    fi
    printf '  [%-9s] %s\n' "$st" "$localname"
  done < "$MANIFEST_LOCAL"
  printf '  summary: workspace=%s backup=%s missing=%s\n' "$n_ws" "$n_bk" "$n_miss"
  if [ "$n_miss" -gt 0 ]; then
    printf '  NOTE: missing files are not fatal — 04-download-model.sh re-downloads them on the remote;\n'
    printf '        or pre-download locally (URLs above): bash scripts/prefetch.sh\n'
  fi
else
  printf '  no prefetch manifest yet (build it: bash scripts/prefetch.sh)\n'
fi

log 'remote read-only probe'
remote_exec <<'REMOTE'
printf '== OS / kernel ==\n'
. /etc/os-release 2>/dev/null || true
printf '  %s %s, kernel %s\n' "${NAME:-?}" "${VERSION_ID:-?}" "$(uname -r)"
printf '  CPU threads: %s\n' "$(nproc)"

printf '== GPU / devices ==\n'
if command -v lspci >/dev/null 2>&1; then
  lspci 2>/dev/null | grep -iE 'vga|3d|display' | sed 's/^/  /' || printf '  no VGA device found\n'
else
  printf '  lspci unavailable\n'
fi
if [ -e /dev/kfd ] && [ -d /dev/dri ]; then printf '  /dev/kfd + /dev/dri: present\n'; else printf '  /dev/kfd or /dev/dri: MISSING\n'; fi
if id -nG | tr ' ' '\n' | grep -qx render && id -nG | tr ' ' '\n' | grep -qx video; then
  printf '  render/video groups: OK\n'
else
  printf '  render/video groups: NOT a member (01-install-deps.sh will fix)\n'
fi
if [ -n "${ROCM_PREFIX:-}" ] && [ -x "$(rp "$ROCM_PREFIX")/bin/rocminfo" ]; then
  printf '  ROCm prefix: present (%s)\n' "$(rp "$ROCM_PREFIX")"
  "$(rp "$ROCM_PREFIX")/bin/rocminfo" 2>/dev/null | grep -oE '\bgfx[0-9a-f]+\b' | sort -u | sed 's/^/  gfx: /' || true
else
  printf '  ROCm prefix: not installed yet\n'
fi

printf '== memory / disk ==\n'
free -h | awk 'NR==1 || /^Mem:/ {print "  " $0}'
printf '  swap: '; free -h | awk '/^Swap:/ {print $2 " total, " $3 " used"}'
df -h "$(rp "$DEPLOY_ROOT")" 2>/dev/null | awk 'NR==2 {print "  disk on deploy root: " $4 " free of " $2}' || df -h / | awk 'NR==2 {print "  disk /: " $4 " free of " $2}'
printf '  NOTE: Avalon qwen4 warns below 56 GiB RAM (what does not fit is re-read from disk); model+SDK need ~44 GiB disk\n'
if [ "$CTX_SIZE" = auto ] || [ "$PARALLEL_SLOTS" = auto ]; then
  printf '  NOTE: config ctx_size=%s, parallel_slots=%s -> decided by upstream --fit on / defaults (no -c/--parallel passed)\n' \
    "$CTX_SIZE" "$PARALLEL_SLOTS"
else
  printf '  NOTE: config ctx_size=%s (native 1024K), parallel_slots=%s -> ~%s per slot\n' \
    "$CTX_SIZE" "$PARALLEL_SLOTS" "$(( CTX_SIZE / PARALLEL_SLOTS ))"
fi

printf '== toolchain ==\n'
for c in python3 cmake gcc g++ git ninja curl wget openssl; do
  if command -v "$c" >/dev/null 2>&1; then printf '  %s: %s\n' "$c" "$(command -v "$c")"; else printf '  %s: MISSING\n' "$c"; fi
done
printf '  python: '; python3 --version 2>/dev/null || true

printf '== service prerequisites ==\n'
if sudo -n true 2>/dev/null; then printf '  sudo -n: OK\n'; else printf '  sudo -n: NOT available (askpass helper from private conf will be used by sudo -A)\n'; fi
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
  printf '  port %s: IN USE\n' "$PORT"
else
  printf '  port %s: free\n' "$PORT"
fi
if command -v ufw >/dev/null 2>&1; then
  st="$(ufw status 2>/dev/null | head -1)"; printf '  ufw: %s\n' "${st:-unknown}"
fi
printf '== done (no changes made) ==\n'
REMOTE
