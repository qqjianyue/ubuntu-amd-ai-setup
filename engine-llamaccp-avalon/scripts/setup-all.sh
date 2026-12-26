#!/usr/bin/env bash
# setup-all.sh — 编排入口。按顺序执行 00..05；支持单步重跑。
#
#   bash scripts/setup-all.sh              # 预检 + 全部安装
#   bash scripts/setup-all.sh --list       # 列出步骤
#   bash scripts/setup-all.sh --dry-run    # 只打印将执行的步骤
#   bash scripts/setup-all.sh --step=4     # 只跑 04-download-model.sh
#   bash scripts/setup-all.sh --from=3     # 从 03 跑到最后
#
# 重建完整环境： bash scripts/teardown.sh --yes && bash scripts/setup-all.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf

STEPS=(00-preflight.sh 01-install-deps.sh 02-install-rocm.sh
       03-build-avalon.sh 04-download-model.sh 05-install-service.sh)
DESC=(
  '只读预检（不修改远端）'
  'apt 依赖 + render/video 组 + 内核内存参数'
  'ROCm 10.2 私有前缀（不动系统包）'
  '编译 Avalon HIP 后端 gfx1100'
  '国内镜像下载 IQ4K 三分片 + MTP + mmproj'
  '生成 systemd 服务并启用、健康检查'
)

usage() {
  printf 'usage: %s [--list | --dry-run | --step=N | --from=N]\n' "${0##*/}"
  printf '  N is the step number 0..5 shown by --list\n'
  printf '  If prefetch_upload=1, upload-cache.sh runs automatically before step 2.\n'
}

if [ "$#" -eq 0 ]; then
  start=0; end=5; dry=0
else
  start=0; end=5; dry=0; listed=0
  for a in "$@"; do
    case "$a" in
      --list)
        for i in "${!STEPS[@]}"; do printf '  %s  %-24s %s\n' "$i" "${STEPS[$i]}" "${DESC[$i]}"; done
        listed=1 ;;
      --dry-run) dry=1 ;;
      --step=*)  start="${a#*=}"; end="$start" ;;
      --from=*)  start="${a#*=}" ;;
      -h|--help) usage; exit 0 ;;
      *) printf 'unknown option: %s\n' "$a" >&2; usage; exit 1 ;;
    esac
  done
  if [ "$listed" = 1 ]; then exit 0; fi
  [[ "$start" =~ ^[0-5]$ ]] || die "step must be 0..5"
  [[ "$end"   =~ ^[0-5]$ ]] || die "step must be 0..5"
  [ "$start" -le "$end" ] || die 'start > end'
fi

log "config loaded from $LLM_CONF (private values never read here)"
for i in $(seq "$start" "$end"); do
  s="$LIB_DIR/${STEPS[$i]}"
  if [ "$dry" = 1 ]; then
    printf '[%s] would run %s — %s\n' "${0##*/}" "${STEPS[$i]}" "${DESC[$i]}"
    continue
  fi
  # 可选加速：在 02 之前把本地多线程预下载的大文件传上去，02/04 会自动识别并跳过下载。
  if [ "$i" = 2 ] && [ "$(conf_get "$LLM_CONF" prefetch_upload || true)" = 1 ]; then
    log '===== optional: upload locally pre-downloaded files ====='
    bash "$LIB_DIR/upload-cache.sh" || die 'upload-cache.sh failed (set prefetch_upload=0 to skip)'
  fi
  log "===== step $i: ${DESC[$i]} ====="
  bash "$s" || die "step $i (${STEPS[$i]}) failed — fix it then rerun with --step=$i or --from=$i"
done
[ "$dry" = 1 ] || log 'all requested steps completed'
