# Avalon 的并行多流支持与吞吐分析

> 分析日期：2026-12-23  
> 范围：将“多流”理解为多个并发生成请求（server slots），而非 HIP 内部的 GPU command stream。

## 结论摘要

Avalon 支持多个并发请求，沿用 llama.cpp server 的 slots 和 continuous batching：多个请求共享模型与 GPU，兼容的生成步骤可以合并成 batch 执行。它不是每个请求各自占用一条独立 GPU 计算通道，也不保证开启多流后吞吐按流数线性增长。

现有 RDNA3 主线实测显示，双流总生成吞吐约等于单流、略低约 2.8%，但单流速度大约减半。另有实验分支报告双流总吞吐提高约 23%；该结果有额外实验性改动，不能直接代表 Avalon 主线。综合而言，不能预设多流会提高 Avalon 的总 token/s；长上下文和显存紧张时还可能降低吞吐或出现稳定性问题。

## 支持方式与资源权衡

Avalon 服务端文档列出了并行解码、多用户和 continuous batching。`--parallel N` 用于设置 server slot 数。代码中按 `n_parallel` 创建 slots；生成中的兼容 slot 会把待处理 token 汇入 server batch，再一起执行 decode。相关资料：

- [Server README](https://github.com/freriadoc/Avalon/blob/main/tools/server/README.md)
- [server-context.cpp：slot 初始化](https://github.com/freriadoc/Avalon/blob/main/tools/server/server-context.cpp#L1522-L1568)
- [server-context.cpp：组装与执行 batch](https://github.com/freriadoc/Avalon/blob/main/tools/server/server-context.cpp#L3580-L3590)

并发会带来几类成本：

1. **KV cache/context 容量分配**：多 slot 需要为多个请求保留上下文空间。Avalon 的 [README Run 示例](https://github.com/freriadoc/Avalon#run)使用 `--parallel 1`，并特别提醒其他 slots 会占用各自的 KV cache 份额。
2. **专家缓存与计算缓冲竞争显存**：Avalon 面向 MoE 模型，专家缓存使用剩余显存。多 slot 和更大的 batch/ubatch 可能使计算缓冲增加、专家缓存无法按预期建立，导致专家转由 CPU 计算或其他慢路径。
3. **单流延迟与公平性**：即使 aggregate throughput 有提升，每个流通常也会变慢；并发 prefill 还可能影响正在生成的请求。
4. **多序列/模型路径限制**：MTP、Qwen4 的 recurrent/GDN 路径和统一 KV 等配置会影响多 slot 的正确性与性能，不能只看 `--parallel` 数值判断支持质量。

## RDNA3 公开实测

### Avalon 主线：RX 7900 XTX（gfx1100）

[Issue #135](https://github.com/freriadoc/Avalon/issues/135) 报告了 Qwen4-35B-A3B、ROCm 10.2、MTP 的并发测试。报告使用 Avalon `78f18d370`（2026-12-09），两客户端的 aggregate 生成 token/s 在 3 分钟负载下统计：

| 配置 | 3 分钟负载下报告的 aggregate 生成吞吐 | 报告的每流生成速度 |
|---|---:|---:|
| `--parallel 1`，1 个客户端 | 约 141 tok/s | 约 195 tok/s |
| `--parallel 2 --kv-unified`，2 个并发客户端 | 约 137 tok/s | 中位数约 87–102 tok/s |

按报告的 aggregate 数值比较，双流约比单流低 **2.8%**；单流速度一栏则显示双流时每个请求大约减半。issue 没有提供足够信息将 aggregate 和每流速度按同一统计窗口、同一计算口径完全对齐，因此 2.8% 仅根据它明确报告的 aggregate 数值计算，不应从每流速度反推 aggregate。该结论来自一组用户报告、负载时间有限，适合作为信号而非跨模型定律。该 issue 还记录了 `--parallel 3–4` 的异常/挂起，以及 slot 增多时显存、计算缓冲和专家缓存压力。短暂达到较高的瞬时速度但随后挂起，不能算作有效的稳定吞吐提升。

### 实验分支：RX 7800 XT（gfx1101）

同一 issue 的后续评论记录了另一个用户 fork/实验分支的数据：32K 与 8K 两个暖请求重叠时约 **100.8 tok/s/流，合计约 201 tok/s**；该分支单个 32K 请求约 **164 tok/s**，表面上双流总吞吐高约 **23%**。[对应评论与详细数据](https://github.com/freriadoc/Avalon/issues/135#issuecomment-7643069684)

这组数据说明多流在某些场景确实可能提高总吞吐，但它使用了额外实验性改动，且两流的输入长度不相同，不是同版本、同负载的严格主线对照。应把它视为潜在可能，而不是 Avalon 主线的性能承诺。

### 稳定性报告

[Issue #179](https://github.com/freriadoc/Avalon/issues/179) 报告在 4 slots 并发负载下出现异常输出；涉及 MTP 和冷 prompt 的行为因具体配置而异。它是特定机器/模型/参数下的用户复现，不证明所有多 slot 都有问题，但说明上生产前应验证长时间并发、冷启动和取消/替换请求等情形。

## 如何解读已发布的性能数字

Avalon README 中 RX 7900 XT 上的 Qwen3.8 约 98 tok/s、Qwen4 最高约 151.4 tok/s 等数字，主要是单请求或“每次一个 server”的基准，不是多请求 aggregate benchmark。它们不能直接用来推算多流吞吐。

总吞吐和单流速度需要分开看：

- **aggregate throughput**：并发请求在统一墙钟时间内完成的总 token 数 ÷ 墙钟时间。
- **per-stream throughput**：每个请求各自的生成速度。
- 同时记录 **TTFT**（首 token 延迟）、prompt 长度、生成 token 数、KV 类型、batch/ubatch、MTP 设置、缓存冷热、显存余量和专家缓存状态。

比较时应固定模型、量化、提示长度、生成长度、温度和服务器参数，先测 `--parallel 1`，再测 `--parallel 2` 等；至少重复多轮，并报告中位数和波动。不要将 prefill 的 prompt tokens/s 与 generation 的 output tokens/s 混为一谈。

## 实用判断

- **单用户追求最快响应/生成**：先按项目推荐使用 `--parallel 1`。
- **多用户服务追求总吞吐**：可测试多 slot，但只有在 aggregate token/s 确实增加、TTFT 和稳定性可接受时才算收益。
- **长上下文或显存接近满载**：优先检查 KV/context 预算、计算缓冲和 MoE 专家缓存是否仍在 GPU；增加 slot 未必有利。
- **启用 MTP 或 Qwen4 recurrent/GDN 相关路径**：用目标版本与真实流量做 soak/stress 测试，不要仅凭短时跑通判断可用。

## 参考链接

- [Avalon 源码与 README](https://github.com/freriadoc/Avalon)
- [Avalon server 文档](https://github.com/freriadoc/Avalon/blob/main/tools/server/README.md)
- [RX 7900 XTX 多 slot 吞吐与稳定性报告（Issue #135）](https://github.com/freriadoc/Avalon/issues/135)
- [4 slots 并发输出报告（Issue #179）](https://github.com/freriadoc/Avalon/issues/179)
