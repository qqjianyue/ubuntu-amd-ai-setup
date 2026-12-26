# vLLM ROCm · quality 重跑（seed 方式修正后，repeats=3）

- 日期：2026-12-26 08:06–08:11
- 服务：`http://192.168.31.160:8082`（`--max-model-len 307200`、`--max-num-seqs 16`、MTP 2、prompt-tokens-details 开）
- 配置：`engine-vllm-rocm/config/eval.json`，`suites.quality.repeats=3`
- 结果：**149/168 = 88.7%**，耗时 300 s

## 1. 为什么重跑

`eval/harness/suites/quality.py:186-187` 修正：多 seed 用例过去只变**生成的 prompt**，而词数族这类固定 prompt 在每次 repeat 里发出的是**逐字节相同的请求**（`temperature=0`），
测出来的是引擎确定性而不是模型方差。修正后 `prepared.seed = seed`，每个 trial 用不同采样 seed。
本轮即修正后的首次 vLLM 全量。

## 2. 与修正前那轮（`20261225-2140-v-quality-tol1-r3`）对比

| 项 | 修正前 | 修正后 |
| --- | --- | --- |
| 总分 | 149/168 = 88.7% | **149/168 = 88.7%** |
| 全灭（0/3） | wc-en-12、wc-en-16、wc-zh-20、contradiction-8k、contradiction-32k | **wc-en-16、wc-en-20、contradiction-8k、contradiction-32k** |
| 部分通过（1–2/3） | wc-en-20=1/3、math-percent-2=2/3、math-percent-4=2/3 | wc-en-12=1/3、wc-zh-20=1/3、starts-ocean=2/3、math-rate-1=2/3、math-percent-4=2/3 |

**总分一字不差，但题目落点全变了** —— 说明 88.7% 是这个模型在 vLLM 上的稳定水平，而具体哪道题翻红是采样噪声；
反过来说，修正前那轮"wc-en-12 三连灭"其实是**同一条请求重放三次**得到的伪确定性，属于必须修的口径 bug。

## 3. 跨引擎 quality 对照（同一 56 题）

| 引擎 / 档位 | 口径 | 通过 | 折算 56 题 |
| --- | --- | --- | --- |
| Avalon I-384K | repeats=1 | 50/56 | 50.0 |
| Avalon H（512K/2slot） | repeats=1 | 45/56 | 45.0 |
| Avalon B（256K/1slot） | repeats=1 | 45/56 | 45.0 |
| Strata dflash2 | repeats=1 | 49/56 | 49.0 |
| **vLLM ROCm（seed 修正后）** | **repeats=3** | **149/168 = 88.7%** | **≈49.7** |

结论：在 3 次重复的严格口径下，vLLM 与 Avalon I-384K 的 quality 基本持平（≈49.7 vs 50.0），
此前"Avalon 45 vs vLLM 38"的差距**主要来自口径（repeats 与 seed 方式）**，不是引擎质量差。

## 4. 稳定失败项（4 题，三连灭）

- `instr-wc-en-16`、`instr-wc-en-20`：英文精确词数，模型数不准
- `longctx-contradiction-8k`、`longctx-contradiction-32k`：矛盾识别，四个引擎全红

## 5. 复现

```bash
bash ~/ubuntu-amd-ai-setup/engine-llamaccp-avalon/... # 先停 Avalon（pkill Avalon/build/bin/llama-server）
bash ~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/start.sh
python eval/harness/cli.py run --engine engine-vllm-rocm --suite quality --tag v-quality-seedfix-r3 --ssh-target qqjianyue@192.168.31.160
```
