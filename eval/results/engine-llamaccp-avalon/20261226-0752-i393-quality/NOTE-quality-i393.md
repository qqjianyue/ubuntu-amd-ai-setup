# 基准 I-384K · quality / ref440257 / conformance 补齐

- 日期：2026-12-26
- 配置：`llm.conf.baseline-I-20261226-393k.conf`（`-c 393216` / `--parallel 2` / `-kvu` / `cache_ram 0` / `-ub 4096`）
- 服务：`http://192.168.31.160:8080`，`total_slots=2`、`n_ctx=393216`

## 1. 结果总览

| 套件 | run 目录 | 结果 | 耗时 |
| --- | --- | --- | --- |
| conformance | `20261226-0749-i393-conformance` | **2/2**（large_payload_multiturn、multimodal_image） | ~30 s |
| ref440257 | `20261226-0749-i393-ref440257` | **12/12**（english_tech / code_hip / chinese_reasoning / niah-4K/16K/32K，各 2 轮） | ~60 s |
| quality | `20261226-0752-i393-quality`（本目录） | **50/56** | 78.7 s |

conformance 的 `not_applicable` 项未变（tool_calls / reasoning_content 拆分 / video data URL 等按 SPEC 归为不适用）。

## 2. quality 六个失败题

| 题 | 失败 check | 说明 |
| --- | --- | --- |
| instr-wc-en-12 | word_count_en | 词数族，要求英文 12 词 |
| instr-wc-en-16 | word_count_en | 要求英文 16 词 |
| instr-wc-en-20 | word_count_en | 要求英文 20 词 |
| instr-wc-zh-20 | word_count_zh | 要求中文 20 字 |
| longctx-contradiction-8k | answer | 8K 矛盾识别 |
| longctx-contradiction-32k | answer | 32K 矛盾识别 |

通过的词数题：instr-wc-en-8、instr-wc-zh-10、instr-wc-zh-15（容差 ±1 口径已生效）。

## 3. 三引擎 / 多档 quality 对照（同一套 56 题）

| run | 档位 | 通过 | 失败集合 |
| --- | --- | --- | --- |
| `engine-llamaccp-avalon/20261225-1515-quality` | H 档 512K/2slot | 45/56 | wc-en 4 题 + wc-zh-15/20 + math-percent-2 + multihop-8k/32k + contradiction-8k/32k |
| `engine-llamaccp-avalon/20261225-1954-b-quality` | B 档 256K/1slot | 45/56 | wc-en 4 题 + wc-zh-15/20 + starts-ocean + math-percent-4 + multihop-32k + contradiction-8k/32k |
| `engine-strata-rdna3/20261225-2004-s-quality` | Strata dflash2 | 49/56 | wc-en-12/20 + wc-zh-10/20 + starts-ocean + contradiction-8k/32k |
| `engine-vllm-rocm/20261225-2140-v-quality-tol1-r3` | vLLM（tol=1，r3，**旧 seed 口径，已作废**） | 149/168 = 88.7%（≈49.7/56） | 三连灭 wc-en-12/16/zh-20 + contradiction-8k/32k |
| **`engine-vllm-rocm/20261226-0806-v-quality-seedfix-r3`** | **vLLM（seed 修正后，现行档）** | **149/168 = 88.7%（≈49.7/56）** | 三连灭 wc-en-16/en-20/contradiction-8k/32k |
| **`engine-llamaccp-avalon/20261226-0752-i393-quality`** | **I-384K** | **50/56** | wc-en-12/16/20 + wc-zh-20 + contradiction-8k/32k |

本轮 50/56，比 H/B 各多 5 题、比 Strata 多 1 题；变绿的题是 `instr-wc-en-8`、`instr-wc-zh-15`、`longctx-multihop-8k/32k`、`math-percent-2`。
vLLM 折算后 ≈49.7，与 I-384K 的 50 基本持平（口径差：vLLM 是 repeats=3，Avalon 这里只有 repeats=1）。

## 4. 读法与边界

1. **不要把这 5 题当作 384K 池的"质量提升"**。quality 是 `repeats:1`，单次采样；词数族与 multihop 题本身就是低裕度判定（差 1 个词就翻红）。
2. **两个 contradiction 题在四个引擎上全红**（Avalon H/B/I、Strata、vLLM），是题面+模型共同导致的稳定失败，属"模型能力弱项"而非部署问题。
3. 词数族是所有引擎的主要失分区（vLLM 在 seed 修正后仍是 `wc-en-16`/`wc-en-20` 三连灭，12 与 zh-20 是 1/3），根因是模型数不准词，而非判定口径 —— 容差已放到 ±1。
4. 要下"哪档质量更好"的结论，Avalon 侧也必须把 `suites.quality.repeats` 从 1 提到 3 取区间（单轮 78.7 s，3 轮约 4 分钟），才能与 vLLM 的 149/168 严格同口径对比；当前 vLLM 已是 repeats=3（`20261226-0806`）。

## 5. 复现

```bash
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite conformance --tag i393-conformance --baseline I --ssh-target qqjianyue@192.168.31.160
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite ref440257    --tag i393-ref440257    --baseline I --ssh-target qqjianyue@192.168.31.160
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite quality      --tag i393-quality      --baseline I --ssh-target qqjianyue@192.168.31.160
```
