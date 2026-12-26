#!/usr/bin/env bash
# scripts/prefetch.sh — 本地（Windows/Git Bash）运行，生成"可预先多线程下载"的清单。
#
#   bash scripts/prefetch.sh            # 生成清单 + 打印各项就绪状态 + aria2 输入 + 缺失项 URL
#   bash scripts/prefetch.sh --urls     # 只打印还缺的 URL（可直接粘进迅雷批量任务）
#   bash scripts/prefetch.sh --download # 本机装了 aria2c 时，用 16 连接并发下载
#   bash scripts/prefetch.sh --verify   # 对已下文件做 SHA-256 校验（慢，40 GB 级）
#   bash scripts/prefetch.sh --offline  # 不联网，用现有清单只看状态/生成 URL（API 限流时用）
#
# 生成物（均可审核）：
#   config/prefetch-manifest.txt   TSV: target repo sha256 size url remote_relpath local_filename
#   <local_cache_dir>/aria2-input.txt
#
# 清单来自 HF 镜像 API 的 LFS 元数据（权威 SHA-256 + 精确字节数），
# 与 04-download-model.sh 用的是同一份数据源；不含任何私密值。
#
# 大文件备份盘（2026-12-22 起）：工作区磁盘空间吃紧，大文件可能已迁到
# config/data-backup.conf 指定的备份根目录。状态检查与 upload-cache.sh
# 都会自动回退到 <backup_dir>/engine-llamaccp-avalon/data/ 查找；新下载的文件放工作区
# local_cache_dir 或备份目录都可以。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
eval_conf

[ -n "$LOCAL_CACHE_DIR" ] || die "local_cache_dir is empty in $LLM_CONF"
# 目录指向校验（2026-12-26）：local_cache_dir / backup_dir 指向别的机器的路径时立刻停，
# 而不是等到后面报"文件找不到"。相对路径不存在是正常的（还没下载），这里会建目录。
check_data_dirs "${RAW_LOCAL_CACHE_DIR:-}" "$LOCAL_CACHE_DIR"
mkdir -p "$LOCAL_CACHE_DIR"
MANIFEST="$ROOT/config/prefetch-manifest.txt"
ARIA="$LOCAL_CACHE_DIR/aria2-input.txt"
MODE="${1:---all}"

if [ "$MODE" = --offline ]; then
  [ -s "$MANIFEST" ] || die "no existing manifest at $MANIFEST (run without --offline first)"
  log 'offline mode: reusing existing manifest'
else
  log 'fetching LFS metadata from HF mirror to build the prefetch manifest'
  TMP="$MANIFEST.tmp"
  rc=0
  python3 - <<'PY' > "$TMP" || rc=$?
import json, os, sys, time, urllib.request
# Windows Python 写重定向文件默认用 \r\n；强制 \n，避免路径末尾带上 CR。
sys.stdout.reconfigure(newline="\n")
ep = os.environ["HF_ENDPOINT"].rstrip("/")
def tree(repo):
    u = f"{ep}/api/models/{repo}/tree/main?recursive=true"
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(u, timeout=60) as r:
                return {x["path"]: x for x in json.load(r)}
        except Exception as e:
            last = e
            time.sleep(3 * (attempt + 1))
    raise SystemExit("mirror API failed for %s: %s" % (repo, last))
main = os.environ["MAIN_GGUF"]
shards = [main,
          main.replace("-00001-of-00003", "-00002-of-00003"),
          main.replace("-00001-of-00003", "-00003-of-00003")]
hf = os.environ["HF_REPO"]
wanted = [(hf, s) for s in shards] + [
    (hf, os.environ["MTP_GGUF"]),
    (os.environ["MMPROJ_REPO"], os.environ["MMPROJ"]),
]
if os.environ.get("LANGFIX", "0") == "1":
    wanted.append((os.environ["LANGFIX_REPO"], os.environ["LANGFIX_FILE"]))
cache, rows = {}, []
for repo, rel in wanted:
    if repo not in cache:
        cache[repo] = tree(repo)
    x = cache[repo].get(rel)
    if not x:
        raise SystemExit("missing in mirror manifest: %s/%s" % (repo, rel))
    sha = (x.get("lfs") or {}).get("oid") or "-"
    size = x.get("size") or 0
    rows.append(("model", repo, sha, str(size),
                 f"{ep}/{repo}/resolve/main/{rel}", rel, os.path.basename(rel)))
tarball = os.environ["ROCM_TARBALL"]
rows.append(("cache", "-", "-", "-",
             os.environ["ROCM_TARBALL_BASE"].rstrip("/") + "/" + tarball,
             "-", tarball))
for r in rows:
    print("\t".join(r))
PY
  if [ "$rc" -ne 0 ] || [ ! -s "$TMP" ]; then
    unlink "$TMP" 2>/dev/null || true
    [ -s "$MANIFEST" ] || die "cannot fetch LFS metadata and no existing manifest at $MANIFEST"
    log 'WARN: mirror API unavailable (rate limit?); reusing existing manifest'
  else
    mv "$TMP" "$MANIFEST"
  fi
fi
printf '  manifest: %s\n' "$MANIFEST"

human() { awk -v b="$1" 'BEGIN { printf "%.2f GB", b/1e9 }'; }
# 大文件可能已迁到备份盘（config/data-backup.conf）：状态检查同时认工作区与备份根。
BACKUP_ROOT="$(data_backup_root)"
declare -a NEED_URLS=() NEED_NAMES=()
: > "$ARIA"
printf '== prefetch status (local cache: %s) ==\n' "$LOCAL_CACHE_DIR"
if [ -n "$BACKUP_ROOT" ]; then
  printf '   (backup root : %s/engine-llamaccp-avalon/data — 工作区缺失时自动回退到这里查找)\n' "$BACKUP_ROOT"
fi
while IFS=$'\t' read -r target repo sha size url rel localname; do
  [ -n "$target" ] || continue
  localname="${localname%$'\r'}"
  lf="$(resolve_cached_file "$localname" || true)"
  need=0
  if [ -n "$lf" ]; then
    actual="$(stat -c %s "$lf")"
    if [ "$size" != "-" ] && [ "$actual" != "$size" ]; then
      st='PARTIAL'; need=1
    elif [ "$size" = "-" ]; then
      st='PRESENT'
    else
      st='OK'
    fi
    shown="$(human "$actual")"
    if [ -n "$BACKUP_ROOT" ]; then
      case "$lf" in
        "$BACKUP_ROOT"/*) st="$st(backup)" ;;
      esac
    fi
  else
    actual=0; st='MISSING'; need=1
    shown="$(if [ "$size" != "-" ]; then human "$size"; else printf 'unknown'; fi)"
  fi
  printf '  [%-14s] %-12s %s\n' "$st" "$shown" "$localname"
  if [ "$need" = 1 ]; then
    NEED_URLS+=("$url"); NEED_NAMES+=("$localname")
    {
      printf '%s\n' "$url"
      printf '  out=%s\n' "$localname"
      printf '  dir=%s\n' "$LOCAL_CACHE_DIR"
      printf '  split=16\n'
      printf '  max-connection-per-server=16\n'
      printf '  min-split-size=16M\n'
      printf '  continue=true\n'
    } >> "$ARIA"
  fi
done < "$MANIFEST"

printf '\n== summary ==\n'
printf '  total entries: %s, still needed: %s\n' "$(wc -l < "$MANIFEST")" "${#NEED_URLS[@]}"
printf '  aria2 input:   %s\n' "$ARIA"
if [ -n "$BACKUP_ROOT" ]; then
  printf '  backup root:   %s/engine-llamaccp-avalon/data\n' "$BACKUP_ROOT"
fi

case "$MODE" in
  --urls)
    printf '\n== URLs to feed into a multithread downloader ==\n'
    if [ "${#NEED_URLS[@]}" -eq 0 ]; then printf '  (nothing to download)\n'
    else printf '%s\n' "${NEED_URLS[@]}"; fi
    ;;
  --download)
    command -v aria2c >/dev/null 2>&1 || die 'aria2c not found; install aria2 or use --urls with a download manager'
    aria2c -i "$ARIA" -j 4 --file-allocation=none --console-log-level=warn
    ;;
  --verify)
    printf '\n== SHA-256 verification of present files ==\n'
    while IFS=$'\t' read -r target repo sha size url rel localname; do
      [ -n "$target" ] || continue
      localname="${localname%$'\r'}"
      [ "$sha" != "-" ] || continue
      lf="$(resolve_cached_file "$localname" || true)"
      [ -n "$lf" ] || { printf '  MISSING  %s\n' "$localname"; continue; }
      got="$(sha256sum "$lf" | cut -d' ' -f1)"
      [ "$got" = "$sha" ] && printf '  OK       %s\n' "$localname" || printf '  MISMATCH %s\n' "$localname"
    done < "$MANIFEST"
    ;;
  --all|*)
    if [ "${#NEED_URLS[@]}" -gt 0 ]; then
      printf '\n== URLs still needed (paste into Xunlei / aria2) ==\n'
      printf '%s\n' "${NEED_URLS[@]}"
      printf '\n  then: bash scripts/upload-cache.sh\n'
      if [ -n "$BACKUP_ROOT" ]; then
        printf '  (下载好的文件也可以直接放到 %s/engine-llamaccp-avalon/data/ —— upload-cache.sh 会在那里找到)\n' "$BACKUP_ROOT"
      fi
    else
      printf '\n  everything is downloaded; run: bash scripts/upload-cache.sh\n'
    fi
    ;;
esac
