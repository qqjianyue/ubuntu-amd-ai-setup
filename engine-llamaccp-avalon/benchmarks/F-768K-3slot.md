# 基准 F · 768K / 3 slots · + mmproj + LoRA · -b 8192 -ub 4096 ✅

> 2026-12-21 10:10 —— 相对 E 改 3 项：**加回 `--mmproj … --no-mmproj-offload`**、**加回 `--lora`（多语言 fix）**、**`-b 2048 -ub 512` → `-b 8192 -ub 4096`**（PID 25378）✅ **完整基准**（4 轮：3 轮 256K + 1 轮 2K 对照）（`-ub 8192` 实测 OOM 起不来，见下文 §「`-ub 8192` 实测起不来」）
>
> 配置文件：`../config/llm.conf.baseline-F-768K-3slot-20261221-104748.conf`（原始备份）

## 概述

相对基准 E 只改 3 项：**加回 `--mmproj … --no-mmproj-offload`**、**加回 `--lora`（多语言 fix）**、**`-b 2048 -ub 512` → `-b 8192 -ub 4096`**。
目的：验证基准 E 的 prefill 只有 ~1730 t/s（vs B/D ~5010）是不是被小 ubatch 拖住。
**结论：拖住了一半** —— prefill +70%，但仍比 D 档低 41.3%；decode 完全没变。

## 配置

| 项 | 值 |
|---|---|
| 启动参数 | `-c 786432 -b 8192 -ub 4096 -fa on -ctk q4_0 -ctv q4_0 -ctkd f16 -ctvd f16 --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.9 -ubd 1024 --parallel 3 --fit off --n-gpu-layers 999 --cache-ram 0 --ctx-checkpoints 1 --jinja --mmproj … --no-mmproj-offload --lora … --spec-draft-vocab cjk.bin` |
| 与 E 的差异 | 加回 mmproj、加回 LoRA、`-b 2048 -ub 512` → `-b 8192 -ub 4096` |
| 进程 / 就绪 | PID **25378**，**35 s** 就绪 |

## 测试明细（4 轮）

> **口径与基准 B/D/E 完全一致**：`bash scripts/bench-token.sh`（3 轮 256K 冷预填 + 1 轮 2K 短对照，全部 `cache_prompt:false` + 不同随机 token，回读 `cache_n` 断言为 0）。
> **投机口径与 A~D/E 一致**（`--spec-type draft-mtp`），出字 t/s 直接可比。PID 25378，测试期间不重启服务。

| 轮次 | prompt tok | prefill | prefill t/s | decode t/s | 真实步/s | ms/步 | cache_n | 草稿接受率 | mean len |
|---|---|---|---|---|---|---|---|---|---|
| run1 | 256000 | 78.18 s | 3274.5 | 127.11 | 29.79 | 33.57 | 0 | 100%（196/196） | 4.92 |
| run2 | 256000 | 87.91 s | 2912.0 | 106.52 | 25.80 | 38.76 | 0 | 100%（194/194） | 4.88 |
| run3 | 256000 | 96.78 s | 2645.2 | 100.95 | 23.66 | 42.27 | 0 | 100%（196/196） | 5.00 |
| ctl-2k（短上下文对照） | 2048 | 0.88 s | 2325.4 | 131.01 | 31.22 | 32.03 | 0 | 100%（195/195） | 4.98 |

**3 次 256K 无缓存汇总**（全部 `cache_n=0`）：

| 指标 | 基准 B（256K/1 槽） | 基准 D（512K/1 槽） | 基准 E（3 槽，`-ub 512`） | **基准 F（3 槽，`-ub 4096`）** | F vs E | F vs D |
|---|---|---|---|---|---|---|
| prefill 均值 | 5010 t/s | 5012.8 t/s | 1731.9 t/s | **2943.9 t/s**（2645.2 ~ 3274.5） | **+70.0%** | **−41.3%** |
| prefill 耗时 | 50.7 ~ 51.5 s | 50.6 ~ 51.4 s | 135.5 ~ 157.9 s | **78.2 ~ 96.8 s** | −41% | +56% |
| decode 出字均值 | 175.5 t/s | 162.6 t/s | 112.6 t/s | **111.5 t/s**（100.9 ~ 127.1） | **−0.9%** | −31.4% |
| decode 真实前向均值 | 40.0 步/s | 36.6 步/s | 26.05 步/s | **26.42 步/s**（23.66 ~ 29.79） | +1.4% | −27.8% |
| 单步真实前向耗时 | 25.06 ms | 27.71 ms | 38.49 ms | **38.20 ms**（33.57 ~ 42.27） | **−0.8%** | **+37.9%** |
| 草稿接受率 | 100% | 100% | 100%（len 4.94~4.98） | **100%**（len 4.88~5.00） | 持平 | 持平 |
| 整请求 wall | 52 ~ 55 s | 52.7 ~ 55.5 s | 137.7 ~ 153.4 s | **80.3 ~ 99.4 s** | −42% | +52% |
| 2K 对照：prefill / decode / ms每步 | 3383.7 / 209.85 / 20.00 ms | 3332.6 / 198.79 / 21.11 ms | 1725.0 / 116.21 / 34.42 ms | **2325.4 / 131.01 / 32.03 ms** | +34.8% / +12.7% / −6.9% | −30.2% / −34.1% / +51.7% |

**逐轮退化**（与 E 档同型，比 D/B 档明显）：
- F 档 prefill **3274.5 → 2912.0 → 2645.2 t/s（−19.2%）**，耗时 78.2 → 96.8 s。
- 对照：D 档 5061.9 → 5016.6 → 4983.5（−1.6%）、B 档 ~5000 几乎不降。
- 同期资源并未耗尽：`kv` 恒为 6346 MiB、`[mem] free` 仅 6929 → 6889 → 6819 MiB、swap 恒 0 B。**退化原因仍未定位**（推测与 3 槽共享 + q4_0 主 KV 的逐步换页有关，**未做单变量验证**）。

## 占用明细（刚启动 → 跑完基准后）

| 项 | 刚启动 | **跑完基准后** | 口径 |
|---|---|---|---|
| 全卡已用 | 41.19 GiB / 47.98 GiB（85.9%） | **41.46 GiB / 47.98 GiB（86.4%）** | `mem_info_vram_used` / `_total`（全程只涨 0.27 GiB） |
| 全卡空闲 | 6.79 GiB | **6.52 GiB** | 总量 − 已用 |
| 进程独占 VRAM | 40.90 GiB（42,890,948 KiB） | **41.17 GiB**（43,176,272 KiB） | `/proc/<pid>/fdinfo` → `drm-resident-vram` |
| 服务端自报 free | 7134 MiB | **6787 MiB** | `[mem] gpu ROCm0: free`（逐轮 6929→6889→6819→6787） |
| KV cache | 6346 MiB | **6346 MiB** | 全程**零增长**（主 KV 5589 + 草稿 KV 757） |
| 专家缓存池 | 无 | **无** | 对比基准 C 的 `pool … (47110 MiB)` |
| 内存 used / free | 23 / 14 GiB | **23 / 13 GiB** | `free -h` |
| **available** | 37 GiB | **36 GiB** | 真实余量 |
| **swap** | **0 B** | **0 B / 8.0 GiB** | 全程零增长 |
| 进程 VmRSS | 42.42 GiB（44,477,432 kB） | **43.79 GiB**（45,921,188 kB） | `VmRSS` |
| RssAnon / RssFile / RssShmem | 15.77 / 21.85 / 4.80 GiB | **16.60 / 22.30 / 4.90 GiB** | `/proc/<pid>/status` |
| Private_Clean / Private_Dirty | 22.10 / 20.31 GiB | **22.55 / 21.24 GiB** | GGUF 只读映射 / 匿名脏页 |
| **Locked / VmSwap** | **0 / 0** | **0 / 0** | 对比基准 C 的 19.90 GiB Locked |
| VmPeak / VmSize / 线程 | 95.42 / 95.42 GiB，53 | **99.39 / 99.39 GiB，53** | 虚拟地址空间 |

smaps 映射级（跑完基准后）：

| 映射 | size | rss | locked | swap |
|---|---|---|---|---|
| `FILE Qwen4-35B-A3B-Avalon-IQ4K-…`（GGUF 分片 mmap） | 21.99 GiB | **21.76 GiB** | 0 | 0 |
| `[anon]` 匿名 | 28.64 GiB | 15.43 GiB | 0 | 0 |
| `FILE zero (deleted)`（compute/共享缓冲段） | **4.90 GiB** | 4.90 GiB | 0 | 0 |
| `[heap]` | 1.38 GiB | 1.17 GiB | 0 | 0 |
| `FILE mtp-Qwen4-35B-A3B-shared-Q8_0.gguf`（草稿模型） | 0.80 GiB | 0.31 GiB | 0 | 0 |

→ GGUF 分片仍 **21.76 GiB 全常驻**，**零 locked、零 swap**；`zero (deleted)` 共享段 4.90 GiB（E 档 1.59 GiB）—— 大 ubatch 的代价。

## ⚠️ `-ub 8192` 实测起不来（逐组合实测）

**首次启动直接失败**：`sched_reserve` 阶段 OOM → 降级 → 仍然失败 → 进程 abort。

```
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1895.79 MiB on device 0: cudaMalloc failed: out of memory
E ggml_gallocr_reserve_n_impl: failed to allocate ROCm0 buffer of size 1987882752
E graph_reserve: failed to allocate compute buffers
W sched_reserve: compute buffer allocation failed, retrying with n_ubatch = 512
E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 979.04 MiB on device 0: cudaMalloc failed: out of memory
terminate called after throwing an instance of 'std::runtime_error'
  what():  failed to allocate compute pp buffers
```

**启动期显存时间线**（每 0.25 s 采样 `mem_info_vram_used`）：

| 时刻 | 全卡已用 | 全卡空闲 | 发生了什么 |
|---|---|---|---|
| 2 s | 21 GiB | 26 GiB | 主模型加载中 |
| 30 s | 27 GiB | 20 GiB | 主模型 + 草稿模型加载完 |
| **31 s** | **47 GiB** | **0 GiB** | **初始化 slots / 申请 compute buffer → 显存打满** |
| 39 s | — | — | 进程 abort |

**逐组合实测**（每次都是完整启动一次，采样峰值显存）：

| 组合 | `-b` | `-ub` | 结果 | 峰值显存 |
|---|---|---|---|---|
| E 基线（无 mmproj/lora） | 2048 | 512 | ✅ READY 32 s | 34 GiB |
| E 基线 | 8192 | 512 | ✅ READY 30 s | 34 GiB |
| E 基线 | 4096 | 512 | ✅ READY 31 s | 34 GiB |
| E 基线 | 2048 | 2048 | ✅ READY 32 s | 36 GiB |
| E 基线 | 8192 | 2048 | ✅ READY 32 s | 36 GiB |
| E 基线 | 2048 | 8192 | ✅ READY 32 s | 39 GiB |
| E 基线 | 4096 | 4096 | ✅ READY 32 s | 41 GiB |
| **E 基线** | **8192** | **8192** | **⛔ FAIL 39 s** | **47 GiB** |
| E + mmproj | 2048 | 512 | ✅ READY 31 s | 34 GiB |
| E + LoRA | 2048 | 512 | ✅ READY 31 s | 34 GiB |
| F 全量（+mmproj+LoRA） | 2048 | 512 | ✅ READY 31 s | 34 GiB |
| F 全量 | 2048 | 2048 | ✅ READY 32 s | 39 GiB |
| **F 全量** | **8192** | **8192** | **⛔ FAIL 40 s** | **47 GiB** |
| **F 全量 + `--ctx-checkpoints 0`** | **8192** | **8192** | **⛔ FAIL 40 s** | **47 GiB** |
| **F 全量 + `-c 655360`**（每槽 218453） | **8192** | **8192** | ✅ READY 34 s | **45 GiB** |
| **F 全量** | **8192** | **4096** | ✅ READY 34 s | **41 GiB**（**当前部署**） |
| F 全量 | 8192 | 2048 | ✅ READY 32 s | 36 GiB |

**结论**：
1. **吃显存的是 ubatch，不是 batch，也不是 mmproj/LoRA**：`b8192 ub512` 与 `b2048 ub512` 峰值都是 34 GiB；单独加 mmproj 或 LoRA 也都不涨。
2. **显存随 ubatch 单调上升**：512 → 34 GiB，2048 → 36 GiB，4096 → 41 GiB，**8192 → 47 GiB（超过 47.98 GiB 总量 → OOM）**。
3. **腾显存的可行性**：关 `--ctx-checkpoints` 没用（仍 47 GiB 失败）；把总上下文从 786432 缩到 655360 可以起来（峰值 45 GiB），但**每槽上下文从 262144 掉到 218453**，与"每槽 300K 以上"的目标相反。

**机制（源码）**：
- `src/llama-context.cpp:404`：`cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch)` → **有效 ubatch = min(n_batch, n_ubatch)**。
- `src/llama-context.cpp:208`：`params.n_ubatch = n_ub > 512 ? std::max<uint32_t>(512, n_ub / 2) : n_ub;` → **Avalon 对 ub>512 会把 batch 折半、分两阶段跑**。
- `src/llama-context.cpp:1146` 注释：*"the routed experts' outputs before their weighted sum, n_embd x n_expert_used x n_ubatch: 931 MiB"* → **MoE 专家路由的中间张量随 n_ubatch 线性增长**，这是大 ubatch 吃显存的直接原因。

## 可选方案（实测后定稿）

| 方案 | `-b` | `-ub` | `-c` | 每槽上下文 | 峰值显存 | 256K prefill | 说明 |
|---|---|---|---|---|---|---|---|
| **当前部署** | 8192 | **4096** | 786432 | **262144** | 41 GiB | **2943.9 t/s** | 能启动且保留每槽 256K；ubatch 是 E 档的 8×，prefill 比 E 档 +70% |
| 更保守 | 8192 | 2048 | 786432 | 262144 | 36 GiB | 未测 | 余量 12 GiB，显存更宽松；**性能未实测** |
| 坚持 ub 8192 | 8192 | 8192 | **655360** | **218453** | 45 GiB | 未测 | 能启动，但每槽上下文缩到 218K，违背 300K+ 的初衷 |
| 坚持 ub 8192 + 保上下文 | 8192 | 8192 | 786432 | 262144 | — | — | **实测起不来**（OOM） |

## 与 E / D 的占用对比（刚启动口径）

| 指标 | 基准 D（512K/1 槽） | 基准 E（786432/3 槽，ub 512） | **基准 F（+mmproj+LoRA，ub 4096）** |
|---|---|---|---|
| 全卡显存 | 34.94 GiB（72.8%） | 34.31 GiB（71.5%） | **41.19 GiB（85.9%）** |
| 显存空闲 | 13.04 GiB | 13.67 GiB | **6.79 GiB** |
| 进程独占 VRAM | 34.62 GiB | 34.03 GiB | **40.90 GiB** |
| KV（服务端自报） | 5603 MiB | 6346 MiB | **6346 MiB** |
| 内存 used / available | 19 / 40 GiB | 19 / 41 GiB | **23 / 37 GiB** |
| swap | 77 MiB | 0 B | **0 B** |
| 进程 VmRSS | 39.74 GiB | 38.43 GiB | **42.42 GiB** |
| `Locked` / `VmSwap` | 0 / 0 | 0 / 0 | **0 / 0** |
| `Private_Clean`（GGUF 常驻） | 22.06 GiB | 22.10 GiB | **22.10 GiB** |
| 专家缓存池 | 无 | 无 | **无** |
| 预填吞吐 | 5013 t/s | 1731.9 t/s | **2943.9 t/s** |
| decode 出字 | 162.6 t/s | 112.6 t/s | **111.5 t/s** |
| 单步真实前向 | 27.71 ms | 38.49 ms | **38.20 ms** |

> 上表为**刚启动口径**；F 档**跑完基准后**的稳态见上文「占用明细」（显存 41.46 GiB / 86.4%，内存 available 36 GiB，swap 0 B）。

## 性能对比（完整 256K 基准，4 轮）

| 指标 | 基准 D（512K/1 槽） | 基准 E（786432/3 槽，`-ub 512`） | **基准 F（786432/3 槽，`-ub 4096`）** | F vs E | F vs D |
|---|---|---|---|---|---|
| 256K prefill 均值 | 5012.8 t/s | 1731.9 t/s | **2943.9 t/s**（2645.2 ~ 3274.5，3 次） | **+70.0%** | **−41.3%** |
| 256K prefill 耗时 | 50.6 ~ 51.4 s | 135.5 ~ 157.9 s | **78.2 ~ 96.8 s** | −41% | +56% |
| 预填分段速率（32K → 256K） | 5499.6 → 4984.8 t/s（−9.4%） | 1939.1 → 1696.5 t/s（−12.5%） | **3276.6 → 2647.5 t/s（−19.2%）** | — | 衰减更陡 |
| decode 出字均值 | 162.6 t/s | 112.6 t/s | **111.5 t/s**（100.9 ~ 127.1） | **−0.9%** | −31.4% |
| decode 真实前向均值 | 36.6 步/s | 26.05 步/s | **26.42 步/s**（23.66 ~ 29.79） | +1.4% | −27.8% |
| 单步真实前向耗时 | 27.71 ms | 38.49 ms | **38.20 ms**（33.57 ~ 42.27） | **−0.8%** | **+37.9%** |
| 2K 对照：prefill / decode / ms每步 | 3332.6 / 198.79 / 21.11 ms | 1725.0 / 116.21 / 34.42 ms | **2325.4 / 131.01 / 32.03 ms** | +34.8% / +12.7% / −6.9% | −30.2% / −34.1% / +51.7% |
| 草稿接受率 | 100% | 100%（len 4.94~4.98） | **100%**（len 4.88~5.00） | 持平 | 持平 |
| 整请求 wall | 52.7 ~ 55.5 s | 137.7 ~ 153.4 s | **80.3 ~ 99.4 s** | −42% | +52% |

**三条结论**：
1. **ubatch 只治 prefill，不治 decode**：ubatch 512 → 4096（8×）把 prefill 从 1731.9 拉到 **2943.9 t/s（+70%）**，但 decode 出字 112.6 → **111.5 t/s（−0.9%）**、单步 38.49 → **38.20 ms（−0.8%）**。→ **E/F 档每步贵 38 ms（vs D 档 27.71 ms）的原因与 ubatch 无关**，嫌疑仍指向"权重没全部进显存、每步过 PCIe"。
2. **但仍比基准 D 低 41.3%**（2943.9 vs 5012.8 t/s）→ 还有别的原因（3 槽共享、主 KV `q4_0/q4_0`、权重未全部进显存）**未做单变量隔离**。
3. **F 档出现与 E 档同型的逐轮退化，且更陡**：prefill **3274.5 → 2912.0 → 2645.2 t/s（−19.2%）**（E 档 −12.5%、D 档 −1.6%）。同期 `kv` 恒 6346 MiB、`[mem] free` 6929 → 6889 → 6819 MiB、swap 恒 0 B，**资源并未耗尽，退化原因仍未定位**（未做单变量验证）。

**为什么 `-ub 8192` 是死路**：786432 上下文下峰值 47 GiB > 47.98 GiB 总量，起不来；只有缩上下文到 655360（每槽 218453）才能起。**因此 F 档的 4096 已是"保留每槽 262144"前提下的上限**。若还要继续追 prefill 速度，方向不是继续抬 ubatch，而是（`--fit on`、草稿 KV 量化、减槽位）。

> 返回总览：[../BASELINE.md](../BASELINE.md)
