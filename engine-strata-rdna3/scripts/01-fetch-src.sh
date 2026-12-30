#!/usr/bin/env bash
# 01-fetch-src.sh — 准备 Strata-rdna3 / llama.cpp / rocWMMA 三份源码（全部解到远端 $HOME/ubuntu-amd-ai-setup/engine-strata-rdna3/src 下）。
#
# Strata-rdna3 源码有两种来源（由 config/strata.conf 的 strata_local_repo 或环境变量 STRATA_LOCAL_REPO 选择）：
#   * 本地 git repo（推荐追新）：用 `git archive` 把 strata_local_ref（默认 main）指向的 commit 导出成
#     Strata-rdna3-local-<短 sha>.tar.gz，上传远端并按完整 commit 记录标记；只导出已提交内容。
#   * 默认 tarball 模式（strata_local_repo 留空）：按 strata_commit 从 codeload 下载（失败走 git_mirror_prefix）。
# llama.cpp / rocWMMA 始终按 config 的 pin 从 tarball 准备（本地 repo 的 git archive 不含 third_party 里的大目录）。
#
# 流程（幂等）：
#   1) 本地 downloads/src/ 下准备/下载 tarball；
#   2) scp 到远端 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/downloads/src/（远端大小一致则跳过）；
#   3) 远端按 commit 标记解包（更新源码时保留 build-q4lite / build-vision 构建目录，便于增量编译）：
#        <src_dir>                          Strata-rdna3（含 tools/ vision/ serve/ strata_control/）
#        <src_dir>/third_party/llama.cpp    llama.cpp（ggml + gguf-py + mtmd）
#        <src_dir>/third_party/rocwmma      rocWMMA headers
#      第三方位置与 fork setup.py / tools/_paths.py 的默认查找路径一致（gguf-py 无需额外环境变量）。
#
# 用法：bash scripts/01-fetch-src.sh
#       或 STRATA_LOCAL_REPO=D:/workspace/git/Strata-rdna3 bash scripts/01-fetch-src.sh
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

# 远端已有同名非空 tarball 时直接用远端那份，不再要求本机有文件或能重新下载
# （本机 github 不可达、备份盘未挂载时，远端上次部署留下的 llama.cpp / rocWMMA 源码包仍可复用）。
ensure_remote_tar() {  # ensure_remote_tar <filename> <primary-url> <label>
  local name="$1" url="$2" label="$3" rf="$REMOTE_SRC/$1" rs
  rs="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "if [ -s $(shquote "$rf") ]; then wc -c < $(shquote "$rf"); else echo 0; fi" | tr -d ' ')"
  if [ "${rs:-0}" -gt 0 ] 2>/dev/null; then
    log "remote tarball present: $name ($rs bytes)"
    return 0
  fi
  ensure_tar "$name" "$url" "$label"
  upload_tar "$name"
}

SRC_TAR="$STRATA_SRC_TAR"
SRC_MARK="$STRATA_COMMIT"
LOCAL_REPO_RAW="${STRATA_LOCAL_REPO:-}"
if [ -n "$LOCAL_REPO_RAW" ]; then
  # ---- 本地 git repo 模式 ----
  command -v git >/dev/null 2>&1 || die "git not found on this machine (needed for STRATA_LOCAL_REPO)"
  LOCAL_REPO="$(local_path "$LOCAL_REPO_RAW")"
  if ! git -C "$LOCAL_REPO" rev-parse --git-dir >/dev/null 2>&1; then
    printf 'ERROR: strata_local_repo 不是有效的 git 仓库: %s\n' "$LOCAL_REPO" >&2
    printf '       请改 %s 的 strata_local_repo=...（留空即回到 tarball 模式）\n' "$LLM_CONF" >&2
    printf '       或临时用环境变量 STRATA_LOCAL_REPO=<本地 repo 路径> 覆盖。\n' >&2
    exit 1
  fi
  REF="${STRATA_LOCAL_REF:-HEAD}"
  [ -n "$REF" ] || REF=HEAD
  RESOLVED_COMMIT="$(git -C "$LOCAL_REPO" rev-parse --verify "${REF}^{commit}" 2>/dev/null || true)"
  [ -n "$RESOLVED_COMMIT" ] || die "cannot resolve '$REF' to a commit in local repo $LOCAL_REPO"
  SHORT="${RESOLVED_COMMIT:0:8}"
  SRC_TAR="Strata-rdna3-local-${SHORT}.tar.gz"
  SRC_MARK="$RESOLVED_COMMIT"
  log "local repo mode: $LOCAL_REPO @ $REF -> $RESOLVED_COMMIT"
  DIRTY="$(git -C "$LOCAL_REPO" status --porcelain -uno 2>/dev/null || true)"
  if [ -n "$DIRTY" ]; then
    log "WARNING: local repo has uncommitted tracked changes; git archive exports committed tree $SHORT only:"
    printf '%s\n' "$DIRTY" | sed 's/^/  /' >&2
  fi
  LOCAL_TAR="$LOCAL_SRC/$SRC_TAR"
  if [ ! -s "$LOCAL_TAR" ] || [ "$(cat "$LOCAL_TAR.commit" 2>/dev/null || true)" != "$RESOLVED_COMMIT" ]; then
    log "exporting git archive -> downloads/src/$SRC_TAR"
    rm -f "$LOCAL_TAR.part" "$LOCAL_TAR.commit"
    git -C "$LOCAL_REPO" archive --format=tar.gz --prefix=Strata-rdna3/ -o "$LOCAL_TAR.part" "$RESOLVED_COMMIT"
    mv -f "$LOCAL_TAR.part" "$LOCAL_TAR"
    printf '%s' "$RESOLVED_COMMIT" > "$LOCAL_TAR.commit"
  else
    log "local tarball present: downloads/src/$SRC_TAR ($(du -h "$LOCAL_TAR" | cut -f1))"
  fi
  upload_tar "$SRC_TAR"
else
  log "tarball mode: strata_commit=$STRATA_COMMIT (strata_local_repo empty)"
  ensure_remote_tar "$STRATA_SRC_TAR" "$STRATA_TARBALL_URL" "Strata-rdna3 @ $STRATA_COMMIT"
fi

ensure_remote_tar "$LLAMA_SRC_TAR" "$LLAMA_TARBALL_URL" "llama.cpp @ ${LLAMA_COMMIT:0:7}"
ensure_remote_tar "$ROCWMMA_SRC_TAR" "$ROCWMMA_TARBALL_URL" "rocWMMA @ ${ROCWMMA_COMMIT:0:7}"

log 'extracting on remote (idempotent)'
remote_exec_extra "SRC_TAR=$(shquote "$SRC_TAR") SRC_MARK=$(shquote "$SRC_MARK")" <<'REMOTE'
SRC="$(rp "$SRC_DIR")"
DL="$(rp "$DOWNLOADS_DIR")/src"
LLAMA="$SRC/third_party/llama.cpp"
ROCWMMA="$SRC/third_party/rocwmma"
mkdir -p "$(dirname "$SRC")" "$SRC/third_party"

# 更新源码时保留构建目录（顶层目录名来自配置），下次 02 可按 commit 标记决定增量/重建。
BUILD_KEEP_DIRS=("$BUILD_DIR" "${VISION_BUILD_DIR:-build-vision}")
extract_strip() {  # extract_strip <tarfile> <dest>
  local tar="$1" dest="$2" tmp keep=() d
  [ -s "$tar" ] || die "missing tarball $tar (run 01 locally / upload-downloads.sh)"
  tmp="$dest.tmp.$$"
  rm -rf "$tmp"
  mkdir -p "$tmp"
  tar -xzf "$tar" -C "$tmp" --strip-components=1
  if [ -d "$dest" ]; then
    for d in "${BUILD_KEEP_DIRS[@]}"; do
      [ -n "$d" ] || continue
      if [ -d "$dest/$d" ]; then
        rm -rf "$tmp.keep.$d"
        mv "$dest/$d" "$tmp.keep.$d"
        keep+=("$d")
      fi
    done
    rm -rf "$dest"
  fi
  mv "$tmp" "$dest"
  for d in "${keep[@]}"; do
    if [ -d "$tmp.keep.$d" ]; then
      mv "$tmp.keep.$d" "$dest/$d"
    fi
  done
}

say 'Strata-rdna3 source'
if [ -f "$SRC/setup.py" ] && [ "$(cat "$SRC/.strata-src-commit" 2>/dev/null || true)" = "$SRC_MARK" ]; then
  printf '  present: %s @ %s\n' "$SRC" "$SRC_MARK"
else
  printf '  extracting %s\n' "$SRC_TAR"
  extract_strip "$DL/$SRC_TAR" "$SRC"
  printf '%s' "$SRC_MARK" > "$SRC/.strata-src-commit"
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
         tools/vision/strata_vision.cpp tools/vision/CMakeLists.txt tools/vision/gguf_meta.h \
         serve/server.py strata_control/drafting.py src/program/generate.cpp include/strata/core/geometries/q4_lite.hpp; do
  [ -f "$SRC/$f" ] || die "missing $f in $SRC (is commit $SRC_MARK correct?)"
  printf '  OK  %s\n' "$f"
done
printf '  source commit marker: %s\n' "$(cat "$SRC/.strata-src-commit" 2>/dev/null || echo '?')"
printf '  LLAMA_CPP_COMMIT in setup.py: '; grep -m1 '^LLAMA_CPP_COMMIT' "$SRC/setup.py" || true
printf '  ROCWMMA_COMMIT  in setup.py: '; grep -m1 '^ROCWMMA_COMMIT' "$SRC/setup.py" || true
say 'step 01 done'
REMOTE
