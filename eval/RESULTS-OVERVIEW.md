# 五档测评总表 · Avalon B / H / I、Strata RDNA3、vLLM ROCm

> 单卡 Radeon PRO W7900D 48 GB（47.98 GiB），AMD Ryzen 9 3950X，60 GiB RAM，目标机 `192.168.31.160`。
> 数据来源：各引擎 `config/` 快照 + `eval/results/<engine>/<run>/summary.json`（逐 run 路径见文末）。
> 口径提醒：Avalon 三档与 Strata/vLLM 的 `single` 用例集**不同**（Avalon 只有 2K/256K；Strata 4K/16K/32K；vLLM 4K/32K/256K），性能数字只在同用例内可比。
>
> ⚠️ **2026-12-26 起 single 口径已统一**：三引擎一律 `2K/4K/16K/32K/128K`（`2048/4096/16384/32768/131072` token；前四档 `repeats:3`、128K `repeats:1`），**256K 与 64K 用例取消**（省时）；Strata 服务端改为 `--max-context 135168`（132K）+ 16 GiB 会话/prompt 缓存（`prod-dflash2-132k-cache16g`），冷 prefill 靠每请求 `cache_prompt:false` + single 的随机 nonce 头（`cache_n==0` 断言）。因此**下文所有性能数字仍是旧口径的历史 run**（2K/4K/32K/256K），新口径需按 §6 的命令重跑后才可横比。

## 1. 启动配置对照

| 项 | Avalon B | Avalon H | Avalon I（现行 384K） | Strata RDNA3 | vLLM ROCm |
| --- | --- | --- | --- | --- | --- |
| 端口 | 8080 | 8080 | 8080 | 8081 | 8082 |
| 引擎/版本 | llama.cpp AMD 分支 `llama-server` 0.8.0-dev（Clang 24） | 同左 | 同左 | Strata `serve/server.py` + DFlash2 草稿 | vLLM 0.35.0 ROCm |
| 模型量化 | Qwen4-35B-A3B **IQ4K**（gguf） | 同左 | 同左 | Qwen4-35B-A3B **Q4_K_M** + DFlash2 草稿 q8_0 | **AWQ W4A16**（bf16 敏感层） |
| 上下文 | `-c 262144`（1 slot 吃满） | `-c 524288`（2 slot × 262144） | `-c 393216`（2 slot 共享池） | `--max-context 135168`（132K，2026-12-26 起） | `--max-model-len 307200` |
| 槽位/并发 | `--parallel 1` | `--parallel 2` | `--parallel 2` + **`-kvu`（unified 池）** | 单流（上游不支持并行） | `--max-num-seqs 16` |
| KV 类型 | K `q8_0` / V `q4_0` | 同左 | 同左（+ `ctkd/ctvd f16`） | **int8**、`--kv-grow` | `--kv-cache-dtype auto`、BLNHC 布局 |
| 批处理 | `-b 32768 -ub 32768`（实际自动回退 8192） | 同左（实际回退 8192） | `-b 32768 -ub 4096`（**必须 4096**） | 内部按页（1088 token/页） | 默认（`max_num_batched_tokens` 未调） |
| 投机 | `draft-mtp` 4 drafts，`p_min 0.9`，`ubd 1024`，`draft_vocab=cjk` | 同左 | 同左 | DFlash2 `--spec 8 --draft-conf 0.35` | MTP `num_speculative_tokens=2` |
| 显存/内存策略 | `ngl auto` + `--fit on`；`cache-ram 8192`；`ctx-checkpoints 0` | `ngl 999` + `fit off`；**`cache-ram 8192`**（2026-12-26 由 16384 降）；`ctx-checkpoints 1` | `ngl 999` + `fit off`；**`cache-ram 0`**；`ctx-checkpoints 1` | `--ple-io ram`；**会话/prompt 缓存 8 GiB**（`conversation-cache-mib 8192` + `--prompt-cache 6`，2 slot） | `--gpu-memory-utilization 0.95`；`--engram-config {"cpu_offload":true}`；**KV offload 8 GiB 到主机内存** |
| 多模态/LoRA | mmproj Q8_0 + `multilingual-fix` LoRA | 同左 | 同左（`--no-mmproj-offload`） | 无 | mmproj 走 encoder cache（16384 token 预算） |
| 启动脚本 | `engine-llamaccp-avalon/scripts/start-once.sh` → 远端 `bin/avalon-start-once.sh`（含资源闸门 46/30 GiB） | 同左 | 同左 | `engine-strata-rdna3/scripts/start.sh`（检测 Avalon 在跑即拒绝） | `engine-vllm-rocm/scripts/start.sh` → 远端 `bin/start.sh`（闸门 **44/32 GiB**，2026-12-26 起内存阈值含 8 GiB KV offload 缓冲） |
| 配置快照 | `llm.conf.baseline-B-20261225-gate.conf` | `llm.conf.baseline-H-20261225-gate.conf` | `llm.conf.baseline-I-20261226-393k.conf` | `config/profiles/prod-dflash2-132k-cache8g.conf`（2026-12-26 起；`...-cache16g.conf` 与无缓存档 `prod-dflash2-128k.conf` 均保留为历史口径） | `scripts/start.sh`（参数内联）+ `config/engine-vllm-rocm.conf` |

## 2. 启动资源：常驻显存 / 峰值 / 内存

| 配置 | 常驻显存（请求前） | 评测期峰值 | 启动前 MemAvailable | 运行期最低 MemAvailable | 加载耗时（实测） |
| --- | --- | --- | --- | --- | --- |
| Avalon B | **31.53 GiB** | 31.53 GiB | 35.31 GiB | 34.98 GiB | ~2.5 min（模型 37 GB + KV） |
| Avalon H | **46.68 GiB** | 46.69 GiB | 16.11 GiB | **13.91 GiB** | ~2.5–3 min（含 3 次 ubatch 回退） |
| Avalon I@512K（历史） | 46.57 GiB | 46.73 GiB | 34.21 GiB | 32.84 GiB | ~3 min（回退到 `-ub 4096`） |
| **Avalon I@384K（现行）** | **39.88 GiB** | 40.07 GiB | 36.13 GiB | 34.90 GiB | ~40 s（`-ub 4096` 一次成功，热缓存） |
| Strata RDNA3 | **23.79 GiB** | 23.80 GiB | 26.22 GiB | 26.19 GiB | 未单独计时 |
| vLLM ROCm | **44.38 GiB**（长上下文请求时 46.81） | 46.81 GiB | 30.36 GiB | 30.30 GiB | **87 s 模型加载**（25.8 GiB），全程约 3 min 到 `/health` 200 |

读法：
1. **显存三档分化**：Strata 23.8 < Avalon B 31.5 < Avalon I@384K 39.9 < vLLM 44.4 < Avalon H 46.7 GiB。Avalon H 只剩 1.3 GiB 余量（13.9 GiB MemAvailable 是 `cache_ram=16384` 把权重/KV 缓存放内存的代价）。
2. **I@384K 是唯一"既省显存又能跑 256K×3"的 Avalon 档**：比 H 少 6.7 GiB 显存、多 21 GiB 可用内存。
3. vLLM 常驻 44.4 GiB 是 `gpu-memory-utilization 0.95` 预占 KV 池的结果，不是全部用满。
4. Strata 的 23.8 GiB / 26 GiB MemAvailable 是**缓存关闭**时测的（旧口径）；2026-12-26 起开 8 GiB 会话缓存预算（当日由 16 GiB 降）且 `--max-context` 抬到 132K，显存约 +0.06 GiB（KV +4K token），内存上限按需增长，重跑后需重新记这一行。

## 3. 各套件测评情况总表

| 套件 | Avalon B | Avalon H | Avalon I@512K | **Avalon I@384K** | Strata RDNA3 | vLLM ROCm |
| --- | --- | --- | --- | --- | --- | --- |
| `smoke` | 8/8 | 8/8 | 8/8 | **8/8** | 7/7 | 10/10（含补丁后回归） |
| `single` | 6/6（2K×3 + 256K×3） | 4/4 | 4/4（256K `repeats:1`） | **6/6（256K×3 全过）** | 9/9（4K/16K/32K×3） | 9/9（4K/32K/256K×3） |
| `concurrency` | 3/3（仅 N1） | 6/6（N1/N2） | 6/6 | **6/6** | 配置禁用（单流） | 10/10（N1/2/4/8/16） |
| `ref440257` | 12/12 | 12/12 | 未跑 | **12/12** | 12/12 | 12/12 |
| `quality` | 45/56 | 45/56 | 未跑 | **50/56**（r1） | 49/56（r1）、146/168（r3） | 149/168 = 88.7%（r3，现行） |
| `conformance` | 2/2 | 2/2 | 未跑 | **2/2** | 1/1 | 8/8（0005 补丁后；补丁前 6/8） |
| `spec_stats` | 配置禁用 | 配置禁用 | 配置禁用 | 配置禁用 | 配置禁用 | 4/4 |

说明：
- **`single` 的 case 集在 2026-12-26 变了**：本表通过数来自旧口径（Avalon 2K+256K / Strata 4K+16K+32K / vLLM 4K+32K+256K）；新口径统一 2K…128K、每档 3 轮，需重跑后本行数字才会更新（旧 run 仍保留可查）。
- Avalon 的 `spec_stats` 哲学不同：草稿统计已随 `single` 响应的 `timings` 产出（`draft_accept_rate`、`mean_accept_len`），不需要独立 `/metrics` 协议；vLLM 才有独立 `/metrics` 计数契约。
- Avalon I@512K 只有 smoke/single/concurrency 三套（2026-12-25 那轮），quality/ref/conformance 是在 384K 版上补的。
- vLLM `conformance` 的 6/8 → 8/8 是指 `reasoning_content_split`、`reasoning_stream_order` 两项，靠 0005 补丁让响应同时输出 `reasoning_content` 才转绿。

## 4. 关键性能对照（同用例内可比）

### 4.1 短上下文单流（Avalon 2K / Strata 4K / vLLM 4K）

| 配置 | decode 出字 t/s | prefill t/s | TTFT |
| --- | --- | --- | --- |
| Avalon B（2K） | **217.4** | 4493.9 | 0.575 s |
| Avalon H（2K） | 96.7 ⚠️ 污染单样本 | 2718.9 | 3.112 s |
| Avalon I@512K（2K） | 202.0 | 4189.3 | 0.506 s |
| **Avalon I@384K（2K）** | **194.1** | 3798.1 | 0.577 s |
| Strata（4K） | 187.1 | **6041.3** | 0.725 s |
| vLLM（4K） | 152.0 | 2633.1 | 1.579 s |

### 4.2 长上下文单流（256K；Strata 只有 32K 档）

| 配置 | decode 出字 t/s | prefill t/s | TTFT | 备注 |
| --- | --- | --- | --- | --- |
| Avalon B（256K） | **180.8** | 5019.9 | **53.5 s** | 1 slot 吃满，最快 |
| Avalon H（256K） | 117.7 | 2119.4 | 121.0 s | 2 slot 非 unified，进不了 pos_mode |
| Avalon I@512K（256K） | 136.9 | 4179.6 | 61.4 s | 只能 `repeats:1`（第 2 条会撞 QSA 断言） |
| **Avalon I@384K（256K）** | **125.4** | 4155.2 | 61.8 s | 3/3 通过 |
| Strata（32K） | 189.8 | 6441.3 | 5.24 s | 上限 128K，无 256K 档 |
| vLLM（256K） | 145.0 | 2273.7 | 115.5 s | 300K 上限 |

### 4.3 并发（16K prompt，Avalon 只有 N1/N2；vLLM 有 1–16）

| 配置 | N1 decode / e2e | N2 decode / e2e |
| --- | --- | --- |
| Avalon B | 217.9 / 90.6 | 不支持（1 slot） |
| Avalon H | 183.1 / 72.5 | 94.7 / 35.0 |
| Avalon I@512K | 179.3 / 80.1 | 97.3 / 36.8 |
| **Avalon I@384K** | **175.2 / 76.7** | **98.9 / 36.7** |

vLLM 的并发档位与计价口径不同（无 decode 逐字速率，只有 TTFT/e2e；N1→N16 的 19K prompt e2e 从 26.8 → 2.3 t/s，TTFT 7.8 → 68.6 s），横向比较请看 vLLM 自己的 `20261225-2038-v-concurrency`。

## 5. 结论速览

1. **Avalon I@384K 是当前最优 Avalon 档**：显存 39.9 GiB（比 H 省 6.7），256K×3 全过、并发与 512K 版持平（N2 98.9 vs 97.3），只牺牲 2K 单流 4%（194 vs 202）。
2. **Avalon B 是"最快但最短"**：256K TTFT 53.5 s / decode 180.8 t/s 全场第一档，代价是没有并发（1 slot）且只佔 31.5 GiB。
3. **Strata 显存最省、prefill 最强**（6.0–6.5K t/s），但上限 128K、单流，且 quality 与 Avalon 同档（49 vs 50）。
4. **vLLM 功能最全**（16 并发、tool_calls、reasoning 双字段、独立 `/metrics`），代价是显存最贵、4K 单流 decode 最低（152）、256K TTFT 最慢（115.5 s）。
5. **quality 的跨引擎差距基本被口径吃掉**：统一到 `repeats:3` 后 vLLM 149/168（≈49.7/56），与 Avalon I@384K 的 50/56 持平；Avalon 侧若要严格对比需把 `suites.quality.repeats` 提到 3。

## 6. 逐 run 路径索引

| 配置 | smoke | single | concurrency | ref440257 | quality | conformance | spec_stats |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Avalon B | `20261225-1919-b-smoke` | `20261225-1946-b-single-ctlfirst` | `20261225-1923-b-concurrency` | `20261225-1953-b-ref440257` | `20261225-1954-b-quality` | `20261225-1919-b-conformance` | — |
| Avalon H | `20261225-1853-h-smoke` | `20261225-1853-h-single` | `20261225-1900-h-concurrency` | `20261225-1322-ref440257` | `20261225-1515-quality` | `20261225-1853-h-conformance` | — |
| Avalon I@512K | `20261225-2242-i-smoke` | `20261225-2230-i-single-v2` | `20261225-2235-i-concurrency` | — | — | — | — |
| Avalon I@384K | `20261226-0731-i393-smoke` | `20261226-0731-i393-single` | `20261226-0735-i393-concurrency` | `20261226-0749-i393-ref440257` | `20261226-0752-i393-quality` | `20261226-0749-i393-conformance` | — |
| Strata | `20261225-2002-s-smoke` | `20261225-2003-s-single` | 禁用 | `20261225-2003-s-ref440257` | `20261225-2004-s-quality`、`20261225-2017-s-quality-r3` | `20261225-2002-s-conformance` | — |
| vLLM | `20261225-2128-v-smoke-p5` | `20261225-2031-v-single` | `20261225-2038-v-concurrency` | `20261225-2043-v-ref440257` | `20261226-0806-v-quality-seedfix-r3`（现行） | `20261225-2127-v-conformance-p5` | `20261225-2044-v-spec_stats` |

（路径前缀均为 `eval/results/<engine>/`；Avalon 的 engine 目录为 `engine-llamaccp-avalon`，Strata 为 `engine-strata-rdna3`，vLLM 为 `engine-vllm-rocm`。）

### 口径与不可比清单

- **Avalon H 的 2K 数字（96.7）不可当干净对照**：单轮样本，且排在 3×256K 之后（见 `NOTE-ctl2k-degraded.md`）。
- **Avalon I@512K 的 256K 只有 `repeats:1`**：第 2 条 256K 冷输入会撞 `qsa-select.cu:377` 的 `n_kv <= 491520` 断言（见 `NOTE-kvu-qsa-assert.md`）。
- **Avalon 的 `-ub` 实际生效值不同**：B/H 自动回退到 8192，512K 版回退到 4096，384K 版固定 4096 —— prefill 数字里含着这一层差异。
- **quality 的 repeats 不统一**：Avalon 三轮均为 `repeats:1`，Strata 有 r1/r3 两轮，vLLM 现行是 r3。折算口径见 §5 结论第 5 条。
