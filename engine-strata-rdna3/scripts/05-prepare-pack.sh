#!/usr/bin/env bash
# 05-prepare-pack.sh — 把下载好的 GGUF / DFlash2 变成 Strata 引擎能直接加载的产物（全部在远端 $HOME/ubuntu-amd-ai-setup/engine-strata-rdna3 下）。
#
# 步骤（幂等，可中断重跑；长步骤在远端执行）：
#   1) qwen4_split_gguf.py   shard1 -> qwen4-35b-a3b-trunk40.gguf（拆 merged tensors、去 MTP blk.40 与 PLE 表）
#   2) iq_pack.py            trunk40.gguf -> pack-trunk40/（--experts-bin --compat-bf16：index.txt / dense.bin /
#                            native_experts.txt / tokenizer/ / experts.bin ~20 GB；experts.bin 按层落盘，可续写）
#                            注意：必须对 trunk40.gguf 打包（不是原始 shard1），否则 native_experts.txt 会多出
#                            内嵌 MTP 层 blk.40（41 层），引擎按 q4_lite 40 层解析会报 malformed line
#   3) strata_tokenizer.py   若 pack 里没有 tokenizer/ 则补生成（通常 iq_pack 已调用）
#   4) dflash2_pack.py       dflash2/model.safetensors + config.json -> dflash2-pack/qwen4-35b-a3b-dflash2-q8_0.pack
#   5) gen_draft_vocab.py    tokenizer -> dflash2-pack/draft_vocab_full.bin（全词表 248,320 个 int32 恒等映射）
#   6) gen_profile.py        40×256 均匀 STRP v1 -> expert-profile.bin（上游 make_profile.py 写死 48×512，不能用）
#   7) 视觉权重：把 downloads/model 的 mmproj 链接/复制到 models/qwen4-35b-a3b/，并用 gen_vision_vocab.py
#      从 shard1 元数据生成 qwen4-35b-a3b-vision-vocab.gguf（0 张量，tokenizer.ggml.pre=qwen35）
#
# 参考：docs/rdna3/QWEN4.md「Reproduce it」与 ModelScope 440257 的实测配方。
# 用法：bash scripts/05-prepare-pack.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
load_conf
eval_conf

ssh_ok || die "ssh $SSH_TARGET 不可达"
REMOTE_HOME="$(remote_home)"
[ -n "$REMOTE_HOME" ] || die "无法获取远端家目录"

log 'uploading helper scripts (gen_profile.py / gen_draft_vocab.py / gen_vision_vocab.py)'
REMOTE_SCRIPTS="$REMOTE_HOME/$DEPLOY_ROOT/scripts"
remote_mkdir "$REMOTE_SCRIPTS"
scp -q "${SSH_OPTS[@]}" "$LIB_DIR/gen_profile.py" "$LIB_DIR/gen_draft_vocab.py" "$LIB_DIR/gen_vision_vocab.py" "$SSH_TARGET:$REMOTE_SCRIPTS/" < /dev/null

log 'preparing trunk / expert pack / DFlash2 pack / draft vocab / expert profile on remote'
remote_exec <<'REMOTE'
DEPLOY="$(rp "$DEPLOY_ROOT")"
SRC="$(rp "$SRC_DIR")"
MD="$(rp "$MODEL_DIR")"
DL="$(rp "$DOWNLOADS_DIR")"
TOOLS="$SRC/tools"
HELPER="$DEPLOY/scripts"
PY="$DEPLOY/.venv/bin/python"

[ -x "$PY" ] || die "missing $PY (run 03-setup-python.sh first)"
[ -f "$SRC/tools/qwen4_split_gguf.py" ] || die "missing source tools at $SRC (run 01-fetch-src.sh first)"
[ -s "$DL/model/$GGUF_SHARD1" ] || die "missing $DL/model/$GGUF_SHARD1 (run 04-download-model.sh first)"
[ -s "$DL/model/$GGUF_SHARD2" ] || die "missing $DL/model/$GGUF_SHARD2 (run 04-download-model.sh first)"
[ -s "$DL/dflash2/$DFLASH_MODEL" ] || die "missing $DL/dflash2/$DFLASH_MODEL (run 04-download-model.sh first)"
[ -s "$DL/dflash2/$DFLASH_CONFIG" ] || die "missing $DL/dflash2/$DFLASH_CONFIG (run 04-download-model.sh first)"
mkdir -p "$MD/dflash2-pack"

TRUNK="$MD/$TRUNK_NAME"
PACK="$MD/$PACK_NAME"
PROF="$MD/$PROFILE_NAME"
DF_OUT="$MD/dflash2-pack/$DFLASH_PACK"
DV_OUT="$MD/dflash2-pack/$DRAFT_VOCAB"

say '1/7 trunk40 GGUF (split merged tensors, drop MTP block and PLE table)'
if [ -s "$TRUNK" ]; then
  printf '  present: %s (%s)\n' "$TRUNK" "$(du -h "$TRUNK" | cut -f1)"
else
  "$PY" "$TOOLS/qwen4_split_gguf.py" --gguf "$DL/model/$GGUF_SHARD1" --out "$TRUNK.part"
  mv -f "$TRUNK.part" "$TRUNK"
  printf '  wrote %s (%s)\n' "$TRUNK" "$(du -h "$TRUNK" | cut -f1)"
fi

say '2/7 expert pack (iq_pack.py --experts-bin --compat-bf16; experts.bin ~20 GB, long)'
pack_done() {
  [ -f "$PACK/native_experts.txt" ] && [ -f "$PACK/index.txt" ] && [ -s "$PACK/dense.bin" ] && \
  [ -f "$PACK/tokenizer/vocab.json" ] && [ -s "$PACK/experts.bin" ] && [ -f "$PACK/experts.bin.src.json" ] || return 1
  # 必须正好是 Qwen4 trunk 层数（40）；旧版对 shard1 打包会多出 MTP 层 40，必须重打
  local nl
  nl="$(awk '!/^#/ && NF {n++} END {print n+0}' "$PACK/native_experts.txt")"
  [ "$nl" = "$QWEN4_LAYERS" ]
}
if pack_done; then
  printf '  present: %s (%s)\n' "$PACK" "$(du -sh "$PACK" | cut -f1)"
else
  rm -rf "$PACK"
  "$PY" "$TOOLS/iq_pack.py" --gguf "$TRUNK" --out "$PACK" --experts-bin --compat-bf16
  pack_done || die "iq_pack finished but the pack is incomplete or has wrong layer count ($PACK)"
  printf '  wrote %s (%s)\n' "$PACK" "$(du -sh "$PACK" | cut -f1)"
fi

say '3/7 tokenizer/'
if [ -f "$PACK/tokenizer/vocab.json" ] && [ -f "$PACK/tokenizer/chat_template.jinja" ]; then
  printf '  present: %s/tokenizer\n' "$PACK"
else
  "$PY" "$TOOLS/strata_tokenizer.py" --gguf "$DL/model/$GGUF_SHARD1" --out "$PACK"
  [ -f "$PACK/tokenizer/vocab.json" ] || die "tokenizer generation failed"
fi
TOK_N="$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1], encoding="utf-8"))))' "$PACK/tokenizer/vocab.json")"
printf '  tokenizer vocab size: %s (expected %s)\n' "$TOK_N" "$VOCAB_SIZE_EXPECT"
[ "$TOK_N" = "$VOCAB_SIZE_EXPECT" ] || die "tokenizer vocab size $TOK_N != $VOCAB_SIZE_EXPECT"

say '4/7 DFlash2 drafter pack'
if [ -s "$DF_OUT" ] && [ "$(head -c 4 "$DF_OUT")" = "DF2P" ]; then
  printf '  present: %s (%s)\n' "$DF_OUT" "$(du -h "$DF_OUT" | cut -f1)"
else
  "$PY" "$TOOLS/dflash2_pack.py" "$DL/dflash2/$DFLASH_MODEL" "$DL/dflash2/$DFLASH_CONFIG" "$DF_OUT.part"
  mv -f "$DF_OUT.part" "$DF_OUT"
  [ "$(head -c 4 "$DF_OUT")" = "DF2P" ] || die "dflash2 pack has no DF2P magic: $DF_OUT"
  printf '  wrote %s (%s)\n' "$DF_OUT" "$(du -h "$DF_OUT" | cut -f1)"
fi

say '5/7 draft vocab (identity map of all token ids, int32)'
"$PY" "$HELPER/gen_draft_vocab.py" --tokenizer "$PACK/tokenizer" --out "$DV_OUT" --expect "$VOCAB_SIZE_EXPECT"

say '6/7 expert profile (STRP v1, layers x experts = uniform)'
"$PY" "$HELPER/gen_profile.py" --layers "$QWEN4_LAYERS" --experts "$QWEN4_EXPERTS" --out "$PROF"

VISION_MODE="${VISION_MODE:-off}"
VISION_MMPROJ="${VISION_MMPROJ:-}"
VISION_VOCAB="${VISION_VOCAB:-qwen4-35b-a3b-vision-vocab.gguf}"
VISION_VOCAB_PRE="${VISION_VOCAB_PRE:-qwen35}"
say '7/7 vision weights (mmproj + metadata-only vocab GGUF)'
if [ -n "$VISION_MODE" ] && [ "$VISION_MODE" != off ]; then
  [ -n "$VISION_MMPROJ" ] || die "vision_mode=$VISION_MODE but vision_mmproj is empty in config"
  [ -s "$DL/model/$VISION_MMPROJ" ] || die "missing $DL/model/$VISION_MMPROJ (run 04-download-model.sh first)"
  if [ ! -s "$MD/$VISION_MMPROJ" ] || \
     [ "$(wc -c < "$MD/$VISION_MMPROJ" | tr -d ' ')" != "$(wc -c < "$DL/model/$VISION_MMPROJ" | tr -d ' ')" ]; then
    ln -f "$DL/model/$VISION_MMPROJ" "$MD/$VISION_MMPROJ" 2>/dev/null || cp -f "$DL/model/$VISION_MMPROJ" "$MD/$VISION_MMPROJ"
  fi
  printf '  mmproj: %s (%s)\n' "$MD/$VISION_MMPROJ" "$(du -h "$MD/$VISION_MMPROJ" | cut -f1)"
  "$PY" "$HELPER/gen_vision_vocab.py" --gguf "$DL/model/$GGUF_SHARD1" --out "$MD/$VISION_VOCAB" --pre "$VISION_VOCAB_PRE"
  printf '  vocab:  %s (%s)\n' "$MD/$VISION_VOCAB" "$(du -h "$MD/$VISION_VOCAB" | cut -f1)"
else
  printf '  vision disabled (vision_mode=%s)\n' "${VISION_MODE:-off}"
fi

say 'final verification'
ok=1
verify_list=("$TRUNK" "$PACK/index.txt" "$PACK/dense.bin" "$PACK/native_experts.txt" "$PACK/experts.bin" \
         "$PACK/experts.bin.src.json" "$PACK/tokenizer/vocab.json" "$PACK/tokenizer/chat_template.jinja" \
         "$DF_OUT" "$DV_OUT" "$PROF")
if [ -n "$VISION_MODE" ] && [ "$VISION_MODE" != off ]; then
  verify_list+=("$MD/$VISION_MMPROJ" "$MD/$VISION_VOCAB")
fi
for f in "${verify_list[@]}"; do
  if [ -s "$f" ]; then printf '  OK  %-72s %s\n' "${f#$HOME/}" "$(du -h "$f" | cut -f1)"; else printf '  MISSING  %s\n' "$f"; ok=0; fi
done
EXPECT_DV=$((4 * VOCAB_SIZE_EXPECT))
GOT_DV="$(wc -c < "$DV_OUT" | tr -d ' ')"
[ "$GOT_DV" = "$EXPECT_DV" ] || { printf '  BAD draft vocab size %s != %s\n' "$GOT_DV" "$EXPECT_DV"; ok=0; }
EXPECT_PROF=$((24 + 8 * QWEN4_LAYERS * QWEN4_EXPERTS))
GOT_PROF="$(wc -c < "$PROF" | tr -d ' ')"
[ "$GOT_PROF" = "$EXPECT_PROF" ] || { printf '  BAD profile size %s != %s\n' "$GOT_PROF" "$EXPECT_PROF"; ok=0; }
[ "$ok" = 1 ] || die "prepared pack verification failed"
df -h "$HOME" | awk 'NR==2 {print "  home disk: " $4 " free of " $2}'
say 'step 05 done'
REMOTE
