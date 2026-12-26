# 基准 D · 512K / 1 slot · 草稿 KV f16/f16 · + mmproj ✅

> 2026-12-21 00:22 —— **512K / 1 slot**（`parallel_slots` 改回 1），草稿 KV `f16/f16` + mmproj（PID 40646）✅ 完整基准，占用全面恢复正常
>
> 配置文件：`../config/llm.conf.baseline-D-512K-1slot-20261221-082314.conf`（原始备份）

## 配置

由基准 C 的超配直接改出：`config/llm.conf` 的 `parallel_slots` 2 → **1**（`ctx_size` 仍为 524288），
`bash scripts/start-once.sh --generate-only` 重新生成 wrapper 后 `setsid nohup` 启动。
旧实例优雅停止用时 **8 秒**（SIGINT），显存随即归零（0.03 GiB）、内存 available 回到 58 GiB、8080 释放。

| 项 | 值 |
|---|---|
| 启动参数 | `-c 524288 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 -ctkd f16 -ctvd f16 --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.9 -ubd 1024 --parallel 1 --mmproj … --no-mmproj-offload --lora … --spec-draft-vocab cjk.bin` |
| 服务端确认 | `n_slots = 1, n_ctx_slot = 524288, kv_unified = 'false'`（**每槽吃满 512K，上下文能力没减半**） |
| 进程 / 就绪 | PID 40646，**145 s**（2:32）加载完成 |
| 启动期告警 | **C 档的三个告警全部消失**：`MoE expert cache shared with the draft context` ❌ / `cudaMalloc failed` ❌ / `prompt cache limited to 0 MiB` ❌ |
| `-ub` 实际生效 | **32768（无降级）** |

## 测试明细（6 轮）

> 与基准 B **完全相同的口径、同一脚本**：`bash scripts/bench-token.sh --tokens 256000 --runs 3 --npredict 256`
> → run1 / run2 / run3 / ctl-2k / ctl-CACHEHIT / run-final。
> **"无缓存"规则同前**：`cache_prompt:false` + 每次不同随机 token 序列 + 回读服务端 `cache_n` 断言为 0。

| 轮次 | prompt tok | prefill | prefill t/s | decode t/s | 真实步/s | ms/步 | cache_n | 草稿接受率 |
|---|---|---|---|---|---|---|---|---|
| run1 | 256000 | 50.57 s | 5061.9 | 130.80 | 29.12 | 34.34 | 0 | 100%（199/199） |
| run2 | 256000 | 51.03 s | 5016.6 | 169.03 | 38.30 | 26.11 | 0 | 100%（198/198） |
| run3 | 256000 | 51.37 s | 4983.5 | 159.13 | 37.30 | 26.81 | 0 | 100%（196/196） |
| ctl-2k（短上下文对照） | 2048 | 0.61 s | 3332.6 | 198.79 | 47.37 | 21.11 | 0 | 100%（195/195） |
| ctl-CACHEHIT（**未命中**） | 256000 | 50.98 s | 5021.7 | 170.11 | 37.88 | 26.40 | **0** | 100%（199/199） |
| run-final | 256000 | 51.40 s | 4980.2 | 183.69 | 40.18 | 24.89 | 0 | 100%（200/200） |

**5 次 256K 无缓存汇总**（run1/2/3 + ctl-CACHEHIT + run-final，均 `cache_n=0`）：

| 指标 | 基准 B（256K/1 槽） | **基准 D（512K/1 槽）** | 变化 |
|---|---|---|---|
| prefill 均值 | 5010 t/s（4966.5 ~ 5047.0） | **5012.8 t/s（4980.2 ~ 5061.9）** | **+0.1%（持平）** |
| prefill 耗时 | 50.7 ~ 51.5 s | **50.6 ~ 51.4 s** | 持平 |
| decode 出字均值 | 175.5 t/s（160.4 ~ 185.7） | **162.6 t/s（130.8 ~ 183.7）** | **−7.4%** |
| decode 真实前向均值 | 40.0 步/s（35.7 ~ 42.0） | **36.6 步/s（29.1 ~ 40.2）** | **−8.7%** |
| 单步真实前向耗时 | 25.06 ms（23.8 ~ 28.0） | **27.71 ms（24.9 ~ 34.3）** | **+10.6%** |
| 草稿接受率 | 100%（mean len 4.90 ~ 4.98） | **100%（mean len 4.90 ~ 4.96）** | 持平 |
| 整请求 wall | 52 ~ 55 s | **52.7 ~ 55.5 s** | 持平 |
| 2K 对照：prefill / decode / ms每步 | 3383.7 t/s / 209.85 t/s / 20.00 ms | **3332.6 t/s / 198.79 t/s / 21.11 ms** | −1.5% / −5.3% / **+5.6%** |

**预填分段速率**（run-final，服务端日志）：32K **5499.6** → 64K 5412.0 → 96K 5324.5 → 128K 5246.6 → 160K 5174.3 → 192K 5109.9 → 224K 5048.3 → 256K **4984.8 t/s**（32K→256K 共 **−9.4%**，与 A/B 两档的 −11% 同量级）。

**缓存命中对照仍未命中**（`cache_n=0`）：8 GiB 的 RAM prompt cache 装不下 3 条不同的 256K KV（每条约 2.8 GiB），LRU 把 run1 那条挤掉了 —— 与基准 A/B 的行为一致。

**基准 D 与基准 B 的差异定位**：
- **prefill 完全持平**（+0.1%）→ 512K 的上下文容量本身不带来预填损失。
- **decode 每步贵 10.6%**（27.71 vs 25.06 ms），而 **2K 短上下文只贵 5.6%**（21.11 vs 20.00 ms）→ 退化随上下文长度放大，与基准 A→B 的"f16 草稿 KV 代价随上下文放大"属同类效应（草稿上下文现按 512K 分配且为 f16）。
- ⚠️ **这是推断，未做单变量隔离**（缺 512K + 草稿 KV `q8_0` 的对照轮）。
- `W spec begin: ctx_dft pos_max=255995 < N-1=255999 … Drafts may degrade` 在本次 8 次 256K 预填中出现 8 次，属已知提示。

## 显存占用明细

| 项 | 刚启动 | **跑完完整基准后** | 口径 |
|---|---|---|---|
| 全卡已用 | 34.94 GiB / 47.98 GiB（72.8%） | **35.01 GiB / 47.98 GiB（73.0%）** | `mem_info_vram_used` / `_total`（基准全程只涨 0.10 GiB） |
| 全卡空闲 | 13.04 GiB | **12.97 GiB** | 总量 − 已用 |
| 进程独占 VRAM | 34.62 GiB（36,307,972 KiB） | **34.69 GiB** | `/proc/<pid>/fdinfo` → `drm-resident-vram` |
| GTT 已用 | 0.03 GiB（36,032,512 B） | 0.03 GiB | GTT 几乎未用 → pinned 走 mlock / 主机 RAM |
| KV cache | **5603 MiB（5.47 GiB）** | **5603 MiB** | 服务端 `[mem] gpu ROCm0: kv 5603 MiB` —— 基准 B（256K）是 2843 MiB，**正好两倍**；基准全程**未增长**（预分配） |
| 服务端自报空闲 | 13500 ~ 13564 MiB | **13386 ~ 13436 MiB** | `[mem] gpu ROCm0: free` |
| **专家缓存池** | **无（无 pool 字段）** | **无** | 对比基准 C 的 `pool 3088/24267 experts (47110 MiB)` |
| 权重布局 | `model 37154 MiB (dense 37154, experts 0)` | 同左 | **专家没有被放回 host** → 池子无从创建 |

## 内存占用明细

| 项 | 刚启动 | **跑完完整基准后** | 口径 |
|---|---|---|---|
| 系统 used / free | 19 GiB / 19 GiB / 60 GiB | **27 GiB / 10 GiB / 60 GiB** | `free -h` —— 增量来自 **RAM prompt cache 填满**（8 GiB 上限） |
| **available** | 40 GiB | **32 GiB** | 真实余量 —— 仍有 32 GiB |
| buff/cache | 24 GiB | 24 GiB | 页缓存（模型分片） |
| **swap** | 77 MiB / 8.0 GiB（≈0） | **77 MiB / 8.0 GiB（≈0，零增长）** | 对比基准 C 的 3.5 GiB |
| 进程 VmRSS | 39.74 GiB（41,668,860 kB） | **47.68 GiB**（49,990,164 kB） | `VmRSS`（+7.94 GiB = prompt cache 里的 KV 副本） |
| RssAnon / RssFile / RssShmem | 16.27 / 22.11 / 1.37 GiB | **23.99 / 22.23 / 1.45 GiB** | `/proc/<pid>/status` |
| Private_Clean / Private_Dirty | 22.06 / 16.86 GiB | **22.49 / 25.19 GiB** | GGUF 只读映射 / 匿名脏页 |
| **Locked** | **0** | **0** | 对比基准 C 的 19.90 GiB（专家权重被 mlock） |
| **VmSwap / smaps Swap** | **0 / 0** | **0 / 0** | 对比基准 C 的 1.97 GiB |
| VmPeak / VmSize | 89.08 GiB / 89.08 GiB | 89.08 GiB / 89.08 GiB | 虚拟地址空间 |
| 线程 | 53 | 53 | 基准 C 是 70 |

smaps 映射级拆解：

| 映射 | size | rss | locked | swap |
|---|---|---|---|---|
| `FILE Qwen4-35B-A3B-Avalon-IQ4K-…`（GGUF 分片 mmap） | 21.99 GiB | **21.48 GiB** | 0 | 0 |
| `[anon]` 匿名（读入的权重 + 匿名脏页） | 29.14 GiB | 15.32 GiB | 0 | 0 |
| `FILE zero (deleted)`（单槽 KV 共享段） | 1.30 GiB | 1.30 GiB | 0 | 0 |
| `[heap]` | 0.73 GiB | 0.49 GiB | 0 | 0 |
| `FILE mtp-Qwen4-35B-A3B-shared-Q8_0.gguf`（草稿模型） | 0.80 GiB | 0.11 GiB | 0 | 0 |

→ GGUF 分片 21.99 GiB **全部常驻**（基准 C 被驱逐到只剩 4.05 GiB），**零 locked、零 swap**。

## 性能（完整 256K 基准，与基准 B 同口径）

| 指标 | 基准 B（256K/1 槽） | **基准 D（512K/1 槽）** | 变化 |
|---|---|---|---|
| prefill 均值（5 次 256K 无缓存） | 5010 t/s | **5012.8 t/s**（4980.2 ~ 5061.9） | **+0.1%（持平）** |
| prefill 耗时 | 50.7 ~ 51.5 s | **50.6 ~ 51.4 s** | 持平 |
| 预填分段速率（32K → 256K） | 同量级 | **5499.6 → 4984.8 t/s（−9.4%）** | 与 A/B 同量级 |
| decode 出字均值 | 175.5 t/s | **162.6 t/s**（130.8 ~ 183.7） | **−7.4%** |
| decode 真实前向均值 | 40.0 步/s | **36.6 步/s**（29.1 ~ 40.2） | **−8.7%** |
| 单步真实前向耗时 | 25.06 ms | **27.71 ms**（24.9 ~ 34.3） | **+10.6%** |
| 2K 对照 prefill / decode / ms每步 | 3383.7 t/s / 209.85 t/s / 20.00 ms | **3332.6 t/s / 198.79 t/s / 21.11 ms** | −1.5% / −5.3% / **+5.6%** |
| 草稿接受率 | 100% | **100%**（mean len 4.90 ~ 4.96） | 持平 |
| 整请求 wall | 52 ~ 55 s | **52.7 ~ 55.5 s** | 持平 |

**解读**：
- **512K 的上下文容量本身不带来预填损失**（prefill 与 256K 档持平）。
- **decode 每步贵 10.6%**，且退化随上下文放大（2K 时仅 +5.6%）→ 指向**草稿上下文按 512K 分配且为 f16**（与 A→B 的同类效应一致）。⚠️ **这是推断，未做单变量隔离**（缺 512K + 草稿 KV `q8_0` 的对照轮）。

> 返回总览：[../BASELINE.md](../BASELINE.md)
