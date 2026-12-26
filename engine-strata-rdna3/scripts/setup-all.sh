#!/usr/bin/env bash
# setup-all.sh — 一键按顺序执行部署流水线（不自动启动服务；启动与基准测试单独跑，方便先看 preflight）。
#
#   bash scripts/setup-all.sh
#
# 步骤：
#   00-preflight.sh        只读检查（硬件/ROCm/工具链/冲突）
#   upload-downloads.sh    先把本地 downloads/ 预下载的模型传到远端（有则传，无则跳过）
#   01-fetch-src.sh        源码（本地下载/上传/远端解包）
#   02-build.sh            q4_lite 引擎自编译 -> build-q4lite/strata
#   03-setup-python.sh     .venv + requirements.txt
#   04-download-model.sh   模型文件校验 / 缺失从 hf-mirror 远端下载
#   05-prepare-pack.sh     trunk / expert pack / DFlash2 pack / draft vocab / profile
#   06-install-service.sh  api-key / wrapper / run 配置 + 前置校验
#
# 之后（确认 Avalon 已手动停止）：
#   bash scripts/start.sh dflash2 && bash scripts/bench-stream.sh --tag dflash2
#   bash scripts/stop.sh && bash scripts/start.sh nospec && bash scripts/bench-stream.sh --tag nospec
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf

log 'pipeline: 00-preflight -> upload-downloads -> 01..06'
bash "$LIB_DIR/00-preflight.sh"
bash "$LIB_DIR/upload-downloads.sh" || true
bash "$LIB_DIR/01-fetch-src.sh"
bash "$LIB_DIR/02-build.sh"
bash "$LIB_DIR/03-setup-python.sh"
bash "$LIB_DIR/04-download-model.sh"
bash "$LIB_DIR/05-prepare-pack.sh"
bash "$LIB_DIR/06-install-service.sh"
log 'setup done. Next: (stop Avalon manually) -> bash scripts/start.sh [dflash2|nospec] -> bash scripts/bench-stream.sh --tag <name>'
