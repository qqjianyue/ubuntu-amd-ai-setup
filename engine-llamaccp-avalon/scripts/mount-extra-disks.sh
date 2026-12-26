#!/usr/bin/env bash
# mount-extra-disks.sh — 挂载当前启动系统之外的其它磁盘（幂等，可重复运行；在哪套 Ubuntu 启动都适用）。
#
# 目标机当前有两块 NVMe 各装了一套 Ubuntu（LVM: ubuntu-vg 在 Fanxiang 2T，ubuntu-vg-1 在 Intel 512G）
# 以及一块 USB 4.5T NTFS 移动硬盘 KESU：
#   1) USB 数据盘 KESU：/dev/sda2（NTFS, label KESU），读写 -> /mnt/kesu（内核 ntfs3；卷带 dirty 标志时自动加 force）
#   2) 另一套 Ubuntu 的 LVM 根卷（ext4）-> /mnt/other-ubuntu，**只读**挂载，避免误改另一套系统
#   （/dev/sda1 是 Microsoft Reserved 分区，无文件系统，不挂载。）
#
# 临时挂载，不写 /etc/fstab；重启后需要再次运行本脚本。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
log 'mounting extra disks (NTFS data disk rw, other Ubuntu LV ro)'
remote_exec_sudo <<'REMOTE'
ROOT_REAL="$(readlink -f "$(findmnt -n -o SOURCE /)")"
NTFS_DEV=/dev/disk/by-label/KESU
NTFS_MNT=/mnt/kesu
OTHER_MNT=/mnt/other-ubuntu

say "root is on $ROOT_REAL"

say 'NTFS data disk (KESU)'
if [ -b "$NTFS_DEV" ]; then
  REAL="$(readlink -f "$NTFS_DEV")"
  CUR="$(findmnt -n -o TARGET --source "$REAL" 2>/dev/null | head -1 || true)"
  if [ -n "$CUR" ]; then
    printf '  already mounted: %s -> %s\n' "$REAL" "$CUR"
  else
    sudocmd mkdir -p "$NTFS_MNT"
    MOPT="uid=$(id -u),gid=$(id -g),umask=0022"
    if sudocmd mount -t ntfs3 -o "$MOPT" "$REAL" "$NTFS_MNT" 2>/dev/null; then
      printf '  mounted %s -> %s (ntfs3, rw)\n' "$REAL" "$NTFS_MNT"
    else
      # 该 NTFS 卷带 dirty 标志（上次非正常关机/Windows 快速启动），ntfs3 需要 force 才肯挂
      printf '  plain mount failed (likely NTFS dirty flag); retrying with force...\n'
      sudocmd mount -t ntfs3 -o "force,$MOPT" "$REAL" "$NTFS_MNT"
      printf '  mounted %s -> %s (ntfs3, rw, force — volume was marked dirty)\n' "$REAL" "$NTFS_MNT"
    fi
  fi
else
  printf '  WARN: %s not found (USB disk not attached?)\n' "$NTFS_DEV"
fi

say 'other Ubuntu system LV (ext4, read-only)'
for LV in /dev/ubuntu-vg/ubuntu-lv /dev/ubuntu-vg-1/ubuntu-lv; do
  [ -b "$LV" ] || continue
  REAL="$(readlink -f "$LV")"
  [ "$REAL" = "$ROOT_REAL" ] && continue
  CUR="$(findmnt -n -o TARGET --source "$REAL" 2>/dev/null | head -1 || true)"
  if [ -n "$CUR" ]; then
    printf '  already mounted: %s -> %s\n' "$LV" "$CUR"
  else
    sudocmd mkdir -p "$OTHER_MNT"
    if sudocmd mount -o ro "$LV" "$OTHER_MNT"; then
      printf '  mounted %s -> %s (ext4, ro)\n' "$LV" "$OTHER_MNT"
    else
      printf '  WARN: read-only mount failed for %s (journal recovery may be needed); left unmounted\n' "$LV"
    fi
  fi
done

say 'result'
df -hT "$NTFS_MNT" "$OTHER_MNT" 2>/dev/null | sed 's/^/  /' || true
for d in "$NTFS_MNT" "$OTHER_MNT"; do
  if mountpoint -q "$d"; then
    printf '  %s top level:\n' "$d"
    ls -la "$d" 2>/dev/null | head -10 | sed 's/^/    /'
  fi
done
REMOTE