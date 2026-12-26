#!/usr/bin/env bash
# scripts/upload-cache.sh — 本地运行，把 prefetch.sh 下好的文件传到远端。
#
#   bash scripts/upload-cache.sh
#
# 约定：远端路径一律用"相对家目录"，scp/ssh 的远端相对路径默认基于 $HOME，
# 因此脚本不需要知道远端用户名，也不会把用户名带进日志。
# 幂等：远端文件字节数与本地相同即跳过；中断留下的 .part 支持从断点续传。
# 只传输字节，不做内容校验——04-download-model.sh 会用 LFS SHA-256 做权威校验。
# 本地来源：先查 local_cache_dir，再查大文件备份根 <backup_dir>/engine-llamaccp-avalon/data/
# （见 lib.sh 的 resolve_cached_file；备份根由 config/data-backup.conf 指定）。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
eval_conf

MANIFEST="$ROOT/config/prefetch-manifest.txt"
if [ ! -f "$MANIFEST" ]; then
  log 'no prefetch manifest — skipping upload (run scripts/prefetch.sh first)'
  exit 0
fi
# 大文件备份根（config/data-backup.local.conf / config/data-backup.conf / 环境变量
# UBUNTU_AI_DATA_BACKUP）：工作区 local_cache_dir 里没有的文件，
# 自动回退到 <backup_dir>/engine-llamaccp-avalon/data/ 找。
BACKUP_ROOT="$(data_backup_root)"
# 目录指向校验（2026-12-26）：backup_dir 指向别的机器的路径时立刻停并告诉用户改哪里。
check_data_dirs "${RAW_LOCAL_CACHE_DIR:-}" "$LOCAL_CACHE_DIR"
if [ ! -d "$LOCAL_CACHE_DIR" ] && [ -z "$BACKUP_ROOT" ]; then
  printf 'ERROR: 找不到任何本地大文件来源，无法上传\n' >&2
  printf '       local_cache_dir : %s（不存在）\n' "$LOCAL_CACHE_DIR" >&2
  printf '       backup_dir      : <未配置>\n' >&2
  printf '       请任选一种：\n' >&2
  printf '         1) 先跑 bash scripts/prefetch.sh 把大文件下到 %s\n' "$LOCAL_CACHE_DIR" >&2
  printf '         2) 或 export UBUNTU_AI_DATA_BACKUP=%s\n' "'<本机的大文件备份根目录>'" >&2
  printf '         3) 或改 %s 的 local_cache_dir 指向已有大文件的目录\n' "$LLM_CONF" >&2
  exit 1
fi
ssh_ok || die "ssh $SSH_TARGET failed — run scripts/setup-ssh.sh first"

log 'preparing remote directories'
declare -a RDIRS=()
while IFS=$'\t' read -r target repo sha size url rel localname; do
  [ -n "$target" ] || continue
  localname="${localname%$'\r'}"; rel="${rel%$'\r'}"
  case "$target" in
    model) RDIRS+=("$(dirname "$MODEL_DIR/$rel")") ;;
    cache) RDIRS+=("$CACHE_DIR") ;;
  esac
done < "$MANIFEST"
printf '%s\n' "${RDIRS[@]}" | sort -u | \
  ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'while IFS= read -r d; do [ -n "$d" ] && mkdir -p "$d"; done'

remote_size() {
  ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "stat -c %s '$1' 2>/dev/null || printf 0"
}
human() { awk -v b="$1" 'BEGIN { printf "%.2f GB", b/1e9 }'; }

uploaded=0; skipped=0; absent=0
log 'uploading pre-downloaded files'
# 关键：用 fd 3 读清单。循环体内会调用 ssh/scp，它们会消耗 fd 0 上的 stdin；
# 若直接 `done < "$MANIFEST"`，ssh 会吃掉后续行，导致只处理第一行（曾发生过）。
exec 3< "$MANIFEST"
while IFS=$'\t' read -r target repo sha size url rel localname <&3; do
  [ -n "$target" ] || continue
  localname="${localname%$'\r'}"; rel="${rel%$'\r'}"
  lf="$(resolve_cached_file "$localname" || true)"
  if [ -z "$lf" ]; then
    printf '  SKIP (not found locally)       %s\n' "$localname"
    printf '        -> 工作区与备份目录都没有：请重新下载，或把备份文件放到 %s\n' \
      "${BACKUP_ROOT:-<config/data-backup.conf 指定的备份根>}/engine-llamaccp-avalon/data/"
    absent=$((absent + 1)); continue
  fi
  if [ "$target" = model ]; then rr="$MODEL_DIR/$rel"; else rr="$CACHE_DIR/$localname"; fi
  lsize="$(stat -c %s "$lf")"
  rsize="$(remote_size "$rr")"
  if [ "$rsize" = "$lsize" ]; then
    printf '  SKIP (remote complete)         %-70s %s\n' "$localname" "$(human "$lsize")"
    skipped=$((skipped + 1)); continue
  fi

  part="$rr.part"
  psize="$(remote_size "$part")"
  printf '  UPLOAD                         %-70s %s\n' "$localname" "$(human "$lsize")"
  if [ "$psize" -gt 0 ] && [ "$psize" -lt "$lsize" ]; then
    printf '    resuming from existing .part (%s bytes)\n' "$psize"
    tail -c "+$((psize + 1))" "$lf" | ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "cat >> '$part'"
  else
    scp -q "$lf" "${SSH_TARGET}:${part}" < /dev/null
  fi
  csize="$(remote_size "$part")"
  [ "$csize" = "$lsize" ] || die "size mismatch after transfer: $part ($csize vs $lsize)"
  ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "mv '$part' '$rr'"
  printf '  DONE                           %s\n' "$localname"
  uploaded=$((uploaded + 1))
done
exec 3<&-

# --- 可选的 Avalon 源码 tarball：用迅雷/aria2 多线程下好后放到 local_cache_dir ---
# 03-build-avalon.sh 会优先用它解包，跳过本机极慢的 git clone。
src_name="${AVALON_SRC_TARBALL:-avalon-src.tar.gz}"
src_local="$(resolve_cached_file "$src_name" || true)"
if [ -n "$src_local" ]; then
  src_remote="$CACHE_DIR/$src_name"
  lsize="$(stat -c %s "$src_local")"
  rsize="$(remote_size "$src_remote")"
  if [ "$rsize" = "$lsize" ]; then
    printf '  SKIP (remote complete)         %-70s %s\n' "$src_name" "$(human "$lsize")"
    skipped=$((skipped + 1))
  else
    part="$src_remote.part"
    printf '  UPLOAD                         %-70s %s\n' "$src_name" "$(human "$lsize")"
    scp -q "$src_local" "${SSH_TARGET}:${part}" < /dev/null
    csize="$(remote_size "$part")"
    [ "$csize" = "$lsize" ] || die "size mismatch after transfer: $part ($csize vs $lsize)"
    ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "mv '$part' '$src_remote'"
    printf '  DONE                           %s\n' "$src_name"
    uploaded=$((uploaded + 1))
  fi
fi
printf '== upload summary: uploaded=%s skipped=%s not-downloaded=%s ==\n' "$uploaded" "$skipped" "$absent"
