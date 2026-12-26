#!/usr/bin/env bash
# 04-download-model.sh — IQ4K 三分片 + MTP 头 + 视觉投影器 +（可选）多语言修复 LoRA。
#
# 两种来源，自动择优：
#   * 预置文件：本地多线程下载后由 scripts/upload-cache.sh 传到 $MODEL_DIR 的，
#     用 HF 镜像 API 提供的 LFS SHA-256 校验，通过即完全跳过下载。
#   * 缺失文件：用 huggingface_hub 的 hf download 按"单文件"下载（断点续传 + LFS 校验），
#     不会像整仓下载那样把预置文件重新下一遍，也不会拉无关文件。
# 不调用上游 install.sh 的下载段：那段把校验 API 硬编码为 huggingface.co，国内不通。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
log 'ensuring Qwen4-35B-A3B model files (verifying pre-seeded files first)'
remote_exec <<'REMOTE'
MD="$(rp "$MODEL_DIR")"
VENV="$(rp "$DEPLOY_ROOT")/.download-venv"
MANIFEST="$(rp "$CACHE_DIR")/hf-manifest.txt"
mkdir -p "$MD" "$(dirname "$MANIFEST")"
printf '  HF_ENDPOINT: %s\n' "$HF_ENDPOINT"
printf '  pypi index: %s\n' "$PYPI_INDEX"

# 从镜像 API 拉每个仓库的 LFS 文件清单，输出 "repo sha256 path" 三列。
manifest_repo() {
  python3 -c '
import json,sys,time,urllib.request,os
ep=os.environ["HF_ENDPOINT"]; repo=sys.argv[1]
u=ep+"/api/models/"+repo+"/tree/main?recursive=true"
d=None; last=None
for i in range(4):
    try:
        d=json.load(urllib.request.urlopen(u,timeout=60)); break
    except Exception as e:
        last=e; time.sleep(5*(i+1))
if d is None: raise SystemExit("mirror API failed for "+repo+": "+str(last))
for x in d:
    o=(x.get("lfs") or {}).get("oid")
    if o and len(o)==64: print(repo+" "+o+" "+x["path"])
' "$1"
}
say 'fetching LFS SHA-256 manifest from mirror API'
REPOS=("$HF_REPO" "$MMPROJ_REPO")
[ "${LANGFIX:-0}" = 1 ] && REPOS+=("$LANGFIX_REPO")
: > "$MANIFEST"
for r in "${REPOS[@]}"; do
  manifest_repo "$r" >> "$MANIFEST"
done
printf '  manifest entries: %s\n' "$(wc -l < "$MANIFEST")"

sha_of() { awk -v r="$1" -v p="$2" '$1==r && $3==p {print $2; exit}' "$MANIFEST"; }
verified() {
  local want got
  want="$(sha_of "$1" "$2")"
  [ -n "$want" ] || return 1
  [ -s "$MD/$2" ] || return 1
  got="$(sha256sum "$MD/$2" | cut -d' ' -f1)"
  [ "$got" = "$want" ]
}

# 必需文件，格式 "repo|相对路径"（相对路径与 hf download --local-dir 的落盘位置一致）。
FILES=(
  "$HF_REPO|$MAIN_GGUF"
  "$HF_REPO|${MAIN_GGUF/-00001-of-00003/-00002-of-00003}"
  "$HF_REPO|${MAIN_GGUF/-00001-of-00003/-00003-of-00003}"
  "$HF_REPO|$MTP_GGUF"
  "$MMPROJ_REPO|$MMPROJ"
)
if [ "${LANGFIX:-0}" = 1 ]; then
  FILES+=("$LANGFIX_REPO|$LANGFIX_FILE")
else
  say 'language-fix LoRA: skipped (langfix=0)'
fi

say 'checking pre-seeded files against LFS SHA-256'
MISSING=()
for e in "${FILES[@]}"; do
  repo="${e%%|*}"; rel="${e#*|}"
  [ -n "$(sha_of "$repo" "$rel")" ] || {
    printf 'ERROR: no LFS checksum in manifest for %s/%s\n' "$repo" "$rel" >&2; exit 1; }
  if verified "$repo" "$rel"; then
    printf '  OK       %-70s %s\n' "$rel" "$(du -h "$MD/$rel" | cut -f1)"
  else
    printf '  MISSING  %s\n' "$rel"
    MISSING+=("$e")
  fi
done

if [ "${#MISSING[@]}" -gt 0 ]; then
  say 'preparing downloader (huggingface_hub)'
  if [ ! -x "$VENV/bin/hf" ]; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade -i "$PYPI_INDEX" 'huggingface_hub>=0.34'
  fi
  for e in "${MISSING[@]}"; do
    repo="${e%%|*}"; rel="${e#*|}"
    say "downloading $repo/$rel (resumable; LFS verified)"
    "$VENV/bin/hf" download "$repo" "$rel" --local-dir "$MD"
  done
else
  say 'all files present and verified — no download needed'
fi

say 'final verification'
ok=1
for e in "${FILES[@]}"; do
  repo="${e%%|*}"; rel="${e#*|}"
  if verified "$repo" "$rel"; then
    printf '  OK  %-70s %s\n' "$rel" "$(du -h "$MD/$rel" | cut -f1)"
  else
    printf '  FAILED  %s\n' "$rel"; ok=0
  fi
done
[ "$ok" = 1 ] || { printf 'ERROR: incomplete model files; rerun this step to resume\n' >&2; exit 1; }
say 'step 04 done'
REMOTE
