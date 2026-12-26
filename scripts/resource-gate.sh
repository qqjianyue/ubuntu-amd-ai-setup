#!/usr/bin/env bash
# scripts/resource-gate.sh — 启动前资源闸门（三引擎共享的单一真源）。
#
# 闸门逻辑只此一份：启动前读取空闲显存与空闲内存，任一低于阈值则说明原因并拒绝启动。
#
# ⚠ 阈值是引擎专属判断值，本脚本刻意不带默认值：调用方必须显式传参
#   （resource_gate <need_vram_gib> <need_ram_gib>，或经 MIN_FREE_VRAM_GIB /
#   MIN_FREE_RAM_GIB 环境变量）。阈值改动只改调用方配置，本文件无需变动。
#
# 接线方式（三个引擎都复用本文件定义的函数，不再各自内联）：
#   * Strata / Avalon：各自的 lib.sh 在 _remote_exec / remote_exec_extra 里把本文件注入
#     远端 bash -s 流（注入前置 RESOURCE_GATE_LIB_ONLY=1，只定义函数不执行），随后远端脚本
#     调用 resource_gate；阈值来自各引擎配置（Strata: strata.conf、Avalon: llm.conf 的
#     min_free_vram_gib / min_free_ram_gib，经 load_conf 导出为 MIN_FREE_VRAM_GIB /
#     MIN_FREE_RAM_GIB）。
#   * vLLM：start.sh 在远端主机本机运行，source 随 start.sh 一起部署到远端 bin/ 的副本
#     （从仓库根 scripts/ 复制），阈值硬编码在 start.sh（取自 config/engine-vllm-rocm.conf
#     的预留值）。找不到副本则拒绝启动（fail-closed）。
#   * 手工自检：bash scripts/resource-gate.sh          # 只打印当前空闲资源
#               bash scripts/resource-gate.sh 46 30    # 并按给定阈值执行闸门
#
# 口径（与原 Strata 内联闸门、eval ResourceSampler 一致）：
#   * 空闲显存 = /sys/class/drm/card* 中 total 最大那张卡的 (total - used)；
#     单机单 GPU 语义（多 DRM 节点取算力卡）。
#   * 空闲内存 = /proc/meminfo 的 MemAvailable。
#   * 阈值容差 0.05 GiB（沿用原 Strata 闸门语义）。
#   * fail-closed：阈值缺失/非法、显存读不到、内存读不到，一律拒绝启动并说明原因。

# 测试/排障用根目录覆盖（默认 /，即真实 sysfs/proc）。单测用临时目录假树注入。
resource_gate_root_prefix() {
  local root="${RESOURCE_GATE_ROOT:-/}"
  case "$root" in
    /) printf '' ;;
    *) printf '%s' "${root%/}" ;;
  esac
}

# 读取空闲显存与可用内存，设置全局供 resource_gate / 自检使用：
#   RG_VRAM_CARD RG_VRAM_TOTAL_GIB RG_VRAM_FREE_GIB RG_RAM_AVAIL_GIB（均 GiB，两位小数）
# 任一资源读不到时向 stderr 说明原因并返回 1。
resource_gate_measure() {
  local prefix f d used total best_total=-1 best_used=0 best_card="" found=0
  prefix="$(resource_gate_root_prefix)"
  for f in "$prefix"/sys/class/drm/card*/device/mem_info_vram_total; do
    [ -e "$f" ] || continue
    total="$(cat "$f" 2>/dev/null)" || continue
    case "$total" in ''|*[!0-9]*) continue ;; esac
    d="$(dirname "$f")"
    used="$(cat "$d/mem_info_vram_used" 2>/dev/null)" || used=0
    case "$used" in ''|*[!0-9]*) used=0 ;; esac
    found=1
    if [ "$total" -gt "$best_total" ]; then
      best_total="$total"
      best_used="$used"
      best_card="$(basename "$(dirname "$d")")"
    fi
  done
  if [ "$found" != 1 ]; then
    printf 'ERROR: resource gate: 读不到显存（%ssys/class/drm/card* 无可用 mem_info_vram_total）；拒绝启动\n' "$prefix" >&2
    return 1
  fi
  RG_VRAM_CARD="$best_card"
  RG_VRAM_TOTAL_GIB="$(awk -v t="$best_total" 'BEGIN { printf "%.2f", t / 1073741824 }')"
  RG_VRAM_FREE_GIB="$(awk -v u="$best_used" -v t="$best_total" 'BEGIN { printf "%.2f", (t - u) / 1073741824 }')"

  local ram_kb=""
  if [ -r "$prefix/proc/meminfo" ]; then
    ram_kb="$(awk '/^MemAvailable:/ {print $2; exit}' "$prefix/proc/meminfo" 2>/dev/null)" || ram_kb=""
  fi
  case "$ram_kb" in ''|*[!0-9]*) ram_kb="" ;; esac
  if [ -z "$ram_kb" ]; then
    printf 'ERROR: resource gate: 读不到内存（%sproc/meminfo 无 MemAvailable）；拒绝启动\n' "$prefix" >&2
    return 1
  fi
  RG_RAM_AVAIL_GIB="$(awk -v k="$ram_kb" 'BEGIN { printf "%.2f", k / 1048576 }')"
  return 0
}

# 资源闸门主函数：resource_gate [need_vram_gib] [need_ram_gib]
# 缺省阈值取 MIN_FREE_VRAM_GIB / MIN_FREE_RAM_GIB 环境变量（各引擎配置导出）。
# 逐项打印实测值；不足则说明原因并返回 1；全部满足返回 0。调用方据此拒绝或继续启动。
resource_gate() {
  local need_vram="${1:-${MIN_FREE_VRAM_GIB:-}}"
  local need_ram="${2:-${MIN_FREE_RAM_GIB:-}}"

  case "$need_vram" in
    ''|*[!0-9.]*|*.*.*)
      printf 'ERROR: resource gate: 显存阈值缺失或非法（MIN_FREE_VRAM_GIB=%q）；拒绝启动\n' "$need_vram" >&2
      return 1 ;;
  esac
  case "$need_ram" in
    ''|*[!0-9.]*|*.*.*)
      printf 'ERROR: resource gate: 内存阈值缺失或非法（MIN_FREE_RAM_GIB=%q）；拒绝启动\n' "$need_ram" >&2
      return 1 ;;
  esac

  resource_gate_measure || return 1

  local rc=0
  printf '  VRAM: %s GiB free of %s GiB on %s (need >= %s GiB)\n' \
    "$RG_VRAM_FREE_GIB" "$RG_VRAM_TOTAL_GIB" "$RG_VRAM_CARD" "$need_vram"
  if ! awk -v f="$RG_VRAM_FREE_GIB" -v n="$need_vram" 'BEGIN { exit (f + 0.05 < n) ? 1 : 0 }'; then
    printf 'ERROR: resource gate: 空闲显存不足：%s GiB < %s GiB（可能有其它 GPU 进程占用；请手动停止后重试）\n' \
      "$RG_VRAM_FREE_GIB" "$need_vram" >&2
    rc=1
  fi
  printf '  RAM: %s GiB available (need >= %s GiB)\n' "$RG_RAM_AVAIL_GIB" "$need_ram"
  if ! awk -v a="$RG_RAM_AVAIL_GIB" -v n="$need_ram" 'BEGIN { exit (a + 0.05 < n) ? 1 : 0 }'; then
    printf 'ERROR: resource gate: 空闲内存不足：%s GiB < %s GiB（可能有其它进程占用大量内存；请手动停止后重试）\n' \
      "$RG_RAM_AVAIL_GIB" "$need_ram" >&2
    rc=1
  fi
  if [ "$rc" != 0 ]; then
    return 1
  fi
  printf '  resource gate: OK\n'
  return 0
}

# 自动执行守卫：仅当本文件被直接执行（bash scripts/resource-gate.sh [vram] [ram]）时运行自检/闸门。
# 被 source、或被 lib.sh 注入远端脚本流（RESOURCE_GATE_LIB_ONLY=1）时只定义函数，不产生任何输出。
if [ "${RESOURCE_GATE_LIB_ONLY:-0}" != 1 ] && [ "${BASH_SOURCE[0]:-}" = "$0" ]; then
  if [ "$#" -ge 2 ]; then
    resource_gate "$1" "$2"
    exit $?
  elif [ "$#" -eq 1 ]; then
    printf 'ERROR: resource-gate.sh 直接执行时需要两个阈值（need_vram_gib need_ram_gib），或都不传（仅打印当前空闲资源）\n' >&2
    exit 2
  else
    if resource_gate_measure; then
      printf 'VRAM: %s GiB free of %s GiB on %s\n' "$RG_VRAM_FREE_GIB" "$RG_VRAM_TOTAL_GIB" "$RG_VRAM_CARD"
      printf 'RAM:  %s GiB available (MemAvailable)\n' "$RG_RAM_AVAIL_GIB"
    else
      exit 1
    fi
  fi
fi
