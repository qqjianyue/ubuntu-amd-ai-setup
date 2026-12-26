#!/usr/bin/env bash
# 01-fetch-src.sh — 准备 Strata-rdna3 / llama.cpp / rocWMMA 三份源码（全部解到远端 $HOME/ubuntu-amd-ai-setup/engine-strata-rdna3/src 下）。
#
# 流程（幂等）：
#   1) 本地 downloads/src/ 下没有 tarball 时，本地用 curl 从 codeload 下载（失败再走 git_mirror_prefix 兜底）；
#   2) 把 tarball scp 到远端 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/downloads/src/（远端大小一致则跳过）；
#   3) 远端按 commit 标记解包：
#        <src_dir>                          Strata-rdna3（含 tools/ serve/ strata_control/）
#        <src_dir>/third_party/llama.cpp    llama.cpp（ggml + gguf-py + mtmd）
#        <src_dir>/third_party/rocwmma      rocWMMA headers
#      第三方的位置与 fork setup.py / tools/_paths.py 的默认查找路径一致（gguf-py 无需额外环境变量）。
#
# 用法：bash scripts/01-fetch-src.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

LOCAL_SRC="$(local_path "$LOCAL_CACHE_DIR")/src"
ssh_ok || die "ssh $SSH_TARGET 不可达"
REMOTE_HOME="$(remote_home)"
REMOTE_SRC="$REMOTE_HOME/$DOWNLOADS_DIR/src"
mkdir -p "$LOCAL_SRC"
remote_mkdir "$REMOTE_SRC"

gh_fallback() {  # codeload URL -> gh-proxy 包装的 github archive URL
  local url="$1" conv
  conv="$(printf '%s' "$url" | sed -E 's#^https://codeload\.github\.com/([^/]+/[^/]+)/tar\.gz/(.+)$#https://github.com/\1/archive/\2.tar.gz#')"
  if [ "$conv" != "$url" ]; then printf '%s%s' "$GIT_MIRROR_PREFIX" "$conv"; else printf '%s%s' "$GIT_MIRROR_PREFIX" "$url"; fi
}

ensure_tar() {  # ensure_tar <filename> <primary-url> <label>
  local name="$1" url="$2" label="$3" lf alt
  lf="$(resolve_local_cached "src/$name" || true)"
  if [ -n "$lf" ]; then
    log "local tarball present: $lf ($(du -h "$lf" | cut -f1))"
    return 0
  fi
  lf="$LOCAL_SRC/$name"
  if [ ! -s "$lf" ]; then
    log "downloading $label -> downloads/src/$name"
    if ! curl -fL --retry 3 --connect-timeout 20 -o "$lf.part" "$url"; then
      rm -f "$lf.part"
      alt="$(gh_fallback "$url")"
      log "primary failed; trying $alt"
      curl -fL --retry 3 --connect-timeout 20 -o "$lf.part" "$alt"
    fi
    [ -s "$lf.part" ] || die "failed to download $label"
    mv "$lf.part" "$lf"
  else
    log "local tarball present: downloads/src/$name ($(du -h "$lf" | cut -f1))"
  fi
}

upload_tar() {  # upload_tar <filename>
  local name="$1" lf rf="$REMOTE_SRC/$1" ls rs
  lf="$(resolve_local_cached "src/$name" || true)"
  [ -n "$lf" ] || lf="$LOCAL_SRC/$name"
  [ -s "$lf" ] || die "tarball missing: $name"
  ls="$(file_size "$lf")"
  rs="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "if [ -f $(shquote "$rf") ]; then wc -c < $(shquote "$rf"); else echo 0; fi" | tr -d ' ')"
  if [ "$ls" = "$rs" ]; then
    log "remote tarball present: $name ($ls bytes)"
  else
    log "uploading $name ($ls bytes)"
    scp -q "${SSH_OPTS[@]}" "$lf" "$SSH_TARGET:$rf.part" < /dev/null
    ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "mv -f $(shquote "$rf.part") $(shquote "$rf")"
  fi
}

ensure_tar "$STRATA_SRC_TAR" "$STRATA_TARBALL_URL" "Strata-rdna3 @ $STRATA_COMMIT"
ensure_tar "$LLAMA_SRC_TAR" "$LLAMA_TARBALL_URL" "llama.cpp @ ${LLAMA_COMMIT:0:7}"
ensure_tar "$ROCWMMA_SRC_TAR" "$ROCWMMA_TARBALL_URL" "rocWMMA @ ${ROCWMMA_COMMIT:0:7}"

upload_tar "$STRATA_SRC_TAR"
upload_tar "$LLAMA_SRC_TAR"
upload_tar "$ROCWMMA_SRC_TAR"

log 'extracting on remote (idempotent)'
remote_exec <<'REMOTE'
SRC="$(rp "$SRC_DIR")"
DL="$(rp "$DOWNLOADS_DIR")/src"
LLAMA="$SRC/third_party/llama.cpp"
ROCWMMA="$SRC/third_party/rocwmma"
mkdir -p "$(dirname "$SRC")" "$SRC/third_party"

extract_strip() {  # extract_strip <tarfile> <dest>
  local tar="$1" dest="$2" tmp
  [ -s "$tar" ] || die "missing tarball $tar (run 01 locally / upload-downloads.sh)"
  tmp="$dest.tmp.$$"
  rm -rf "$tmp"
  mkdir -p "$tmp"
  tar -xzf "$tar" -C "$tmp" --strip-components=1
  rm -rf "$dest"
  mv "$tmp" "$dest"
}

say 'Strata-rdna3 source'
if [ -f "$SRC/setup.py" ] && [ "$(cat "$SRC/.strata-src-commit" 2>/dev/null || true)" = "$STRATA_COMMIT" ]; then
  printf '  present: %s @ %s\n' "$SRC" "$STRATA_COMMIT"
else
  printf '  extracting %s\n' "$STRATA_SRC_TAR"
  extract_strip "$DL/$STRATA_SRC_TAR" "$SRC"
  printf '%s' "$STRATA_COMMIT" > "$SRC/.strata-src-commit"
fi

say 'llama.cpp (third_party/llama.cpp)'
if [ -d "$LLAMA/ggml" ] && [ -d "$LLAMA/gguf-py/gguf" ]; then
  printf '  present: %s\n' "$LLAMA"
else
  printf '  extracting %s\n' "$LLAMA_SRC_TAR"
  mkdir -p "$SRC/third_party"
  extract_strip "$DL/$LLAMA_SRC_TAR" "$LLAMA"
fi
[ -f "$LLAMA/ggml/CMakeLists.txt" ] || die "llama.cpp extraction incomplete ($LLAMA)"
[ -d "$LLAMA/gguf-py/gguf" ] || die "llama.cpp gguf-py missing ($LLAMA/gguf-py)"

say 'rocWMMA (third_party/rocwmma)'
if [ -f "$ROCWMMA/library/include/rocwmma/rocwmma.hpp" ]; then
  printf '  present: %s\n' "$ROCWMMA"
else
  printf '  extracting %s\n' "$ROCWMMA_SRC_TAR"
  mkdir -p "$SRC/third_party"
  extract_strip "$DL/$ROCWMMA_SRC_TAR" "$ROCWMMA"
fi
[ -f "$ROCWMMA/library/include/rocwmma/rocwmma.hpp" ] || die "rocWMMA extraction incomplete ($ROCWMMA)"

say 'required fork files'
for f in setup.py CMakeLists.txt tools/qwen4_split_gguf.py tools/iq_pack.py tools/dflash2_pack.py tools/strata_tokenizer.py \
         serve/server.py strata_control/drafting.py src/program/generate.cpp include/strata/core/geometries/q4_lite.hpp; do
  [ -f "$SRC/$f" ] || die "missing $f in $SRC (is commit $STRATA_COMMIT correct?)"
  printf '  OK  %s\n' "$f"
done
printf '  LLAMA_CPP_COMMIT in setup.py: '; grep -m1 '^LLAMA_CPP_COMMIT' "$SRC/setup.py" || true
printf '  ROCWMMA_COMMIT  in setup.py: '; grep -m1 '^ROCWMMA_COMMIT' "$SRC/setup.py" || true
say 'step 01 done'
REMOTE
