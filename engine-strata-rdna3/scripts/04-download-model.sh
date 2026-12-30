#!/usr/bin/env bash
# 04-download-model.sh — 确保远端有 4 个模型文件（UD-Q4_K_M 两片 + DFlash2 的 safetensors/config）。
#
# 来源顺序：
#   1) 本地预下载（迅雷等）放在 engine-strata-rdna3/downloads/{model,dflash2}/：upload-downloads.sh 先校验 sha256 再 scp；
#      如果本地缺文件，它会跳过（不报错），由下面第 2 步兜底。
#   2) 远端直接从 hf-mirror 下载到 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/downloads/ 对应位置（curl -L，可重跑续传）。
# 远端最终按 config/strata.conf 的 sha256 / 大小逐个校验，通过后写 <file>.sha256ok 标记（下次跳过重复校验）。
#
# 用法：bash scripts/04-download-model.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

ssh_ok || die "ssh $SSH_TARGET 不可达"

# 视觉投影器条目（旧 profile 没有 vision_mmproj 键时跳过）
VISION_MMPROJ_ENTRY=""
if [ -n "${VISION_MMPROJ:-}" ]; then
  VISION_MMPROJ_ENTRY="model/$VISION_MMPROJ|${VISION_MMPROJ_REPO:-}|$VISION_MMPROJ|${VISION_MMPROJ_SHA256:-}|${VISION_MMPROJ_SIZE:-}|Qwen4 vision projector (mmproj Q8_0)"
fi

log 'step 1/2: upload local pre-seeded downloads if any (idempotent)'
bash "$LIB_DIR/upload-downloads.sh" || die "upload-downloads.sh failed"

log 'step 2/2: verify on remote and fetch anything missing from hf-mirror'
remote_exec_extra "VISION_MMPROJ_ENTRY=$(shquote "$VISION_MMPROJ_ENTRY")" <<'REMOTE'
DL="$(rp "$DOWNLOADS_DIR")"
mkdir -p "$DL/model" "$DL/dflash2"

check_file() {  # check_file <path> <sha-or-empty> <size-or-empty> <label>
  local f="$1" sha="$2" size="$3" label="$4" sig got_size got
  sig="${sha:+sha:$sha}"; [ -n "$sig" ] || sig="size:$size"
  if ok_marked "$f" ".sha256ok" "$sig"; then
    printf '  OK(verified)  %-62s %s\n' "$label" "$(du -h "$f" | cut -f1)"
    return 0
  fi
  [ -s "$f" ] || return 1
  if [ -n "$size" ]; then
    got_size="$(wc -c < "$f" | tr -d ' ')"
    if [ "$got_size" != "$size" ]; then
      printf '  BAD size      %-62s %s != %s\n' "$label" "$got_size" "$size" >&2
      return 2
    fi
  fi
  if [ -n "$sha" ]; then
    printf '  verifying sha256 %s ... ' "$label"
    got="$(sha256sum "$f" | cut -d' ' -f1)"
    if [ "$got" != "$sha" ]; then
      printf 'MISMATCH\n' >&2
      return 2
    fi
    printf 'OK\n'
  fi
  mark_ok "$f" ".sha256ok" "$sig"
  printf '  OK(verified)  %-62s %s\n' "$label" "$(du -h "$f" | cut -f1)"
  return 0
}

fetch_file() {  # fetch_file <url> <dest> <label>
  local url="$1" dest="$2" label="$3"
  say "downloading $label from mirror (resumable)"
  printf '  %s\n' "$url"
  if [ -s "$dest.part" ]; then
    curl -fL --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$dest.part" "$url" || {
      printf '  resume failed; restarting from zero\n'
      rm -f "$dest.part"
      curl -fL --retry 5 --retry-delay 5 --connect-timeout 30 -o "$dest.part" "$url"
    }
  else
    curl -fL --retry 5 --retry-delay 5 --connect-timeout 30 -o "$dest.part" "$url"
  fi
  mv -f "$dest.part" "$dest"
}

# name | url relative to mirror | sha256 | exact size | label
FILES=(
  "model/$GGUF_SHARD1|$HF_REPO|$GGUF_REPO_PATH/$GGUF_SHARD1|$GGUF_SHARD1_SHA256|23664328800|Qwen4 UD-Q4_K_M shard 1"
  "model/$GGUF_SHARD2|$HF_REPO|$GGUF_REPO_PATH/$GGUF_SHARD2|$GGUF_SHARD2_SHA256|11520258240|Qwen4 UD-Q4_K_M shard 2"
  "dflash2/$DFLASH_MODEL|$DFLASH_REPO|$DFLASH_MODEL|$DFLASH_MODEL_SHA256|790326352|DFlash2 model.safetensors"
  "dflash2/$DFLASH_CONFIG|$DFLASH_REPO|$DFLASH_CONFIG||$DFLASH_CONFIG_SIZE|DFlash2 config.json"
)
[ -n "${VISION_MMPROJ_ENTRY:-}" ] && FILES+=("$VISION_MMPROJ_ENTRY")

for e in "${FILES[@]}"; do
  IFS='|' read -r rel repo path sha size label <<< "$e"
  f="$DL/$rel"
  if check_file "$f" "$sha" "$size" "$label" >/dev/null 2>&1; then
    check_file "$f" "$sha" "$size" "$label"
    continue
  fi
  # 缺失或校验失败（大小/sha 不符）：删掉坏文件后从镜像重下
  if [ -e "$f" ]; then
    printf '  removing invalid existing file: %s\n' "$f"
    rm -f "$f" "$f.sha256ok"
  fi
  url="$HF_ENDPOINT/$repo/resolve/main/$path"
  fetch_file "$url" "$f" "$label"
  if ! check_file "$f" "$sha" "$size" "$label"; then
    rm -f "$f.sha256ok"
    die "$label failed verification after download (delete $f and rerun)"
  fi
done

say 'final verification'
ok=1
for e in "${FILES[@]}"; do
  IFS='|' read -r rel repo path sha size label <<< "$e"
  check_file "$DL/$rel" "$sha" "$size" "$label" || ok=0
done
[ "$ok" = 1 ] || die "some model files are missing or invalid"
printf '  downloads dir: %s\n' "$(du -sh "$DL" | awk '{print $1}')"
df -h "$HOME" | awk 'NR==2 {print "  home disk: " $4 " free of " $2}'
say 'step 04 done'
REMOTE
