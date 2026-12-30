#!/usr/bin/env bash
# upload-downloads.sh — 把本地预下载的文件上传到远端 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/downloads/。
#
# 本地来源：先查 downloads/<rel>，找不到再查 data/<文件名>、src/<文件名>（迅雷预先下到这些目录也能直接用，
#           见 lib.sh 的 resolve_local_cached）；大文件若已迁到备份盘（config/data-backup.conf），
#           还会自动查 <backup>/engine-strata-rdna3/{,data/,src/}，无需拷回工作区。
#           上传后的远端布局固定为 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/downloads/<rel>。
#
# 幂等：远端文件大小与本地一致就跳过；上传先写 <name>.part 再 mv，避免半截文件被当成已完成。
# 校验：模型/DFlash2 文件在本地上传前按 config/strata.conf 里的 sha256 校验（只做一次，结果写
#       <file>.sha256ok 标记；要强制重验删除该标记即可）。
# 缺失：本地没有的必需文件不报错退出（04-download-model.sh 会尝试远端从 hf-mirror 下载）；
#       本地有但 sha 不符才报错。
#
# 用法：bash scripts/upload-downloads.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

LOCAL_DL="$(local_path "$LOCAL_CACHE_DIR")"
ssh_ok || die "ssh $SSH_TARGET 不可达"
REMOTE_HOME="$(remote_home)"
[ -n "$REMOTE_HOME" ] || die "无法获取远端家目录"
REMOTE_DL="$REMOTE_HOME/$DOWNLOADS_DIR"
BACKUP_ROOT="$(data_backup_root)"
# 目录指向校验（2026-12-26）：local_cache_dir / backup_dir 指向别的机器的路径时立刻停，
# 并明确告诉用户改哪一个键（单个文件缺失仍按原逻辑容忍，由 04-download-model.sh 远端重下）。
check_data_dirs "${RAW_LOCAL_CACHE_DIR:-}" "$LOCAL_DL"
log "local : $LOCAL_DL (fallback: $ROOT/data, $ROOT/src${BACKUP_ROOT:+, $BACKUP_ROOT/engine-strata-rdna3})"
log "remote: $REMOTE_DL"

remote_size() { ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "if [ -f $(shquote "$1") ]; then wc -c < $(shquote "$1"); else echo 0; fi" | tr -d ' '; }

verify_local_sha() {  # verify_local_sha <file> <want-sha> <label>
  local f="$1" want="$2" label="$3" got marker
  marker="$f.sha256ok"
  if [ -f "$marker" ] && [ "$(cat "$marker" 2>/dev/null)" = "$want" ] && [ "$marker" -nt "$f" ]; then
    return 0
  fi
  printf '  sha256 %s ... ' "$label"
  got="$(sha256sum "$f" | cut -d' ' -f1)"
  if [ "$got" != "$want" ]; then
    printf 'MISMATCH\n'
    printf 'ERROR: %s sha256 mismatch\n  got : %s\n  want: %s\n' "$f" "$got" "$want" >&2
    return 1
  fi
  printf '%s' "$want" > "$marker"
  printf 'OK\n'
  return 0
}

# 条目格式：<本地相对 downloads/ 的路径>|<sha256 或空>|<精确大小或空>|<required:1/0>|<label>
ENTRIES=(
  "model/$GGUF_SHARD1|$GGUF_SHARD1_SHA256|23664328800|1|Qwen4 UD-Q4_K_M shard 1"
  "model/$GGUF_SHARD2|$GGUF_SHARD2_SHA256|11520258240|1|Qwen4 UD-Q4_K_M shard 2"
  "dflash2/$DFLASH_MODEL|$DFLASH_MODEL_SHA256|790326352|1|DFlash2 model.safetensors"
  "dflash2/$DFLASH_CONFIG||$DFLASH_CONFIG_SIZE|1|DFlash2 config.json"
  "src/$STRATA_SRC_TAR|||0|Strata-rdna3 source tarball"
  "src/$LLAMA_SRC_TAR|||0|llama.cpp source tarball"
  "src/$ROCWMMA_SRC_TAR|||0|rocWMMA source tarball"
)
if [ -n "${VISION_MMPROJ:-}" ]; then
  ENTRIES+=("model/$VISION_MMPROJ|${VISION_MMPROJ_SHA256:-}|${VISION_MMPROJ_SIZE:-}|1|Qwen4 vision projector (mmproj Q8_0)")
fi

up=0; skip=0; miss_req=0; miss_opt=0
for e in "${ENTRIES[@]}"; do
  IFS='|' read -r rel sha size required label <<< "$e"
  lf="$(resolve_local_cached "$rel" || true)"
  rf="$REMOTE_DL/$rel"
  if [ -z "$lf" ]; then
    if [ "$required" = 1 ]; then
      printf '  MISSING(local)  %-52s %s (04 will try remote mirror)\n' "$rel" "$label"
      miss_req=$((miss_req + 1))
    else
      printf '  MISSING(local)  %-52s %s (optional; 01 can fetch it)\n' "$rel" "$label"
      miss_opt=$((miss_opt + 1))
    fi
    continue
  fi
  lsize="$(file_size "$lf")"
  if [ -n "$size" ] && [ "$lsize" != "$size" ]; then
    printf 'ERROR: %s size %s != expected %s\n' "$lf" "$lsize" "$size" >&2
    exit 1
  fi
  if [ -n "$sha" ]; then
    verify_local_sha "$lf" "$sha" "$label" || exit 1
  fi
  rsize="$(remote_size "$rf")"
  if [ "$rsize" = "$lsize" ]; then
    printf '  SKIP(remote ok) %-52s %s bytes\n' "$rel" "$lsize"
    skip=$((skip + 1))
    continue
  fi
  log "uploading $rel ($lsize bytes) ..."
  remote_mkdir "$(dirname "$rf")"
  scp -q "${SSH_OPTS[@]}" "$lf" "$SSH_TARGET:$rf.part" < /dev/null
  ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "mv -f $(shquote "$rf.part") $(shquote "$rf")"
  rsize="$(remote_size "$rf")"
  [ "$rsize" = "$lsize" ] || die "remote size mismatch after upload: $rel ($rsize != $lsize)"
  printf '  UPLOADED        %-52s %s bytes\n' "$rel" "$lsize"
  up=$((up + 1))
done

log "done: uploaded=$up skipped=$skip missing_required=$miss_req missing_optional=$miss_opt"
[ "$miss_req" = 0 ] || log "NOTE: $miss_req required file(s) not in local downloads/ — run 04-download-model.sh to fetch them from hf-mirror on the remote"
