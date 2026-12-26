#!/usr/bin/env bash
# scripts/emergency-disable.sh — 重启抢跑：目标机一上线就立刻禁用 avalon-server。
#
# 背景：scripts/05-install-service.sh 生成并 `systemctl enable --now` 了
#   /etc/systemd/system/${service_name}.service。
# 当服务 OOM / 陷入重启风暴、sshd 无法 fork 而完全失联时，光强制重启不够：
#   开机自启会再次拉起服务，重新吃满内存 -> 再次失联。
# 本脚本在本地 Git Bash 高频轮询 ssh，把「探测」和「禁用」合并成一次 ssh 往返：
#   ssh 一旦能真正执行远端命令（不只是 22 端口通），立刻 mask + stop + disable，
#   抢在服务加载完 43 GB 模型之前把 unit 彻底钉死。mask 是持久化的，
#   之后无论重启、依赖拉起还是 Restart=on-failure 都不会再启动它。
#
# 私密约定：sudo 密码只在运行时从 config/secret/ubuntu-private.conf 读取，
#   经 ssh stdin 注入远端，绝不 echo、绝不落盘、绝不写进日志。
#
# 用法（先起脚本，再强制重启目标机）：
#   bash scripts/emergency-disable.sh
#   bash scripts/emergency-disable.sh --interval 1 --max-seconds 0 --diagnose
#   bash scripts/emergency-disable.sh --unmask     # 恢复期：解除 mask（不启动）
#
# 参数：
#   --interval N      轮询间隔秒数，默认 1（ssh 自身 ConnectTimeout=3）
#   --max-seconds N   最长等待秒数，0 = 无限（默认，直到成功或 Ctrl-C）
#   --diagnose        成功后额外抓 free / dmesg OOM / journalctl 尾巴
#   --unmask          单次执行 systemctl unmask + disable，供后面重跑 --step=5 用
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf

INTERVAL=1
MAX_SECONDS=0
DIAGNOSE=0
MODE=race
usage() {
  cat <<'USAGE'
usage: emergency-disable.sh [--interval N] [--max-seconds N] [--diagnose] [--unmask]
  default: loop until the host comes back, then mask/stop/disable the service
  --unmask: one-shot unmask + disable (keeps it stopped) before rerunning --step=5
USAGE
}
while [ $# -gt 0 ]; do
  case "$1" in
    --interval)    INTERVAL="${2:?need value}"; shift 2 ;;
    --max-seconds) MAX_SECONDS="${2:?need value}"; shift 2 ;;
    --diagnose)    DIAGNOSE=1; shift ;;
    --unmask)      MODE=unmask; shift ;;
    -h|--help)     usage; exit 0 ;;
    *) die "unknown arg: $1 (try --help)" ;;
  esac
done

# 抢跑专用：短连接超时 + 短存活探测，避免「端口通但无 banner」或命令被 OOM 掐断时
# 单次 ssh 挂太久、拖慢轮询。不代表普通步骤的 SSH_OPTS（lib.sh 里的那份不动）。
SSH_OPTS=(
  -o BatchMode=yes
  -o ConnectTimeout=3
  -o ConnectionAttempts=1
  -o ServerAliveInterval=3
  -o ServerAliveCountMax=8
  -o StrictHostKeyChecking=accept-new
  -o NumberOfPasswordPrompts=0
)
SVC="$(conf_get "$LLM_CONF" service_name).service"

# 一次性构造远端 payload：配置导出 + sudo 密码前导 + 公共 prelude + 动作本体。
# 每轮复用同一份，避免反复读取私密文件。
build_payload() {
  {
    printf '%s' "$CONF_EXPORTS"
    sudo_preamble
    printf '%s\n' "$REMOTE_PRELUDE"
    if [ "$MODE" = unmask ]; then
      cat <<'REMOTE'
SVC="${SERVICE_NAME}.service"
if [ "$SUDO_MODE" = denied ]; then
  printf 'ERROR: sudo password unavailable\n' >&2; exit 1
fi
sudocmd systemctl unmask "$SVC"
sudocmd systemctl disable "$SVC" 2>/dev/null || true
printf 'AVALON_UNMASKED_OK enabled=%s active=%s\n' \
  "$(systemctl is-enabled "$SVC" 2>/dev/null || true)" \
  "$(systemctl is-active "$SVC" 2>/dev/null || true)"
REMOTE
    else
      cat <<'REMOTE'
SVC="${SERVICE_NAME}.service"
if [ "$SUDO_MODE" = denied ]; then
  printf 'ERROR: sudo password unavailable\n' >&2; exit 1
fi
# 1) 第一动作就 mask：禁止开机自启 / 依赖拉起 / Restart 之后的所有 start
sudocmd systemctl mask "$SVC" 2>/dev/null || true
# 2) 停当前实例（OOM 下 systemctl 可能 fork 慢，靠本地 ssh 存活超时兜底）
sudocmd systemctl stop "$SVC" 2>/dev/null || true
# 3) 兜底：unit 已 mask 但残留进程还占着内存时直接杀掉
pkill -f "$(rp "$AVALON_DIR")/build/bin/llama-server" 2>/dev/null || true
# 4) 清 StartLimit 失败计数、去掉 enable 符号链接
sudocmd systemctl reset-failed "$SVC" 2>/dev/null || true
sudocmd systemctl disable "$SVC" 2>/dev/null || true
STATE="$(systemctl is-enabled "$SVC" 2>/dev/null || true)"
ACTIVE="$(systemctl is-active "$SVC" 2>/dev/null || true)"
if [ "$STATE" = masked ]; then
  printf 'AVALON_DISABLED_OK enabled=%s active=%s\n' "$STATE" "$ACTIVE"
else
  printf 'AVALON_DISABLED_PENDING enabled=%s active=%s\n' "$STATE" "$ACTIVE" >&2
  exit 1
fi
REMOTE
    fi
  }
}

PAYLOAD="$(build_payload)"

# 一次 ssh 往返 = 一次探测 + 一次执行。stdout 出现标记才算成功；
# ssh 通但命令被 OOM 掐断（无标记）会自然进入下一轮重试。
one_round() {
  printf '%s\n' "$PAYLOAD" | ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'bash -s' 2>/dev/null
}

if [ "$MODE" = unmask ]; then
  log "one-shot unmask of ${SVC} on ${SSH_TARGET}"
  out="$(one_round)" || true
  printf '%s\n' "$out"
  [[ "$out" == *AVALON_UNMASKED_OK* ]] || die "unmask did not confirm"
  log "unmask done; now edit engine-llamaccp-avalon/config/llm.conf (lower ctx_size/parallel_slots/ubatch) then: bash engine-llamaccp-avalon/scripts/setup-all.sh --step=5"
  exit 0
fi

log "watching ${SSH_TARGET}: will mask + stop + disable ${SVC} the moment ssh works"
log "start this BEFORE force-rebooting the target; Ctrl-C to abort"
attempt=0
started=$SECONDS
while :; do
  attempt=$((attempt + 1))
  out="$(one_round)" && rc=0 || rc=$?
  if [[ "$out" == *AVALON_DISABLED_OK* ]]; then
    printf '%s\n' "$out"
    # 二次确认：5 秒后复查，防止 mask 之后又被别的东西拉起
    sleep 5
    verify="$(ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
      'printf "enabled=%s active=%s\n" "$(systemctl is-enabled '"$SVC"' 2>/dev/null || true)" "$(systemctl is-active '"$SVC"' 2>/dev/null || true)"' 2>/dev/null)" || true
    if [[ "$verify" == *enabled=masked* && "$verify" == *active=inactive* ]]; then
      log "CONFIRMED after ${attempt} attempts: ${verify}"
      break
    fi
    log "mask was undone or service still active (${verify:-no reply}); keep racing"
  elif [ -n "$out" ]; then
    log "attempt ${attempt}: host up but disable not confirmed (rc=${rc}); retrying"
  else
    log "attempt ${attempt}: ssh not ready (rc=${rc}); waiting for reboot..."
  fi
  if [ "$MAX_SECONDS" -gt 0 ] && [ $((SECONDS - started)) -ge "$MAX_SECONDS" ]; then
    die "gave up after ${MAX_SECONDS}s (${attempt} attempts); service is still not masked"
  fi
  sleep "$INTERVAL"
done

if [ "$DIAGNOSE" = 1 ]; then
  log "collecting post-mortem diagnostics"
  { printf 'SVC=%s\n' "$(shquote "$SVC")"; cat <<'DIAG'
printf '== free ==\n'; free -h
printf '== OOM / killed process ==\n'
(dmesg 2>/dev/null | grep -iE 'oom|killed process|out of memory' | tail -20) || printf '(dmesg restricted or empty)\n'
printf '== journal tail ==\n'
journalctl -u "${SVC}" --no-pager -n 40 2>/dev/null | tail -40 || true
DIAG
  } | ssh "${SSH_OPTS[@]}" "$SSH_TARGET" 'bash -s' 2>/dev/null || true
fi

log "service is masked and stopped. To rebuild later:"
log "  bash engine-llamaccp-avalon/scripts/emergency-disable.sh --unmask"
log "  # edit engine-llamaccp-avalon/config/llm.conf: ctx_size=262144, parallel_slots=2, ubatch=8192"
log "  bash engine-llamaccp-avalon/scripts/setup-all.sh --step=5"
