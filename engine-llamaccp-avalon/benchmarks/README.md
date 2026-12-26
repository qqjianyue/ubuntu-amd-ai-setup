# benchmarks 目录索引

本目录存放各档基准的**单档详细数据**（测试轮次明细 + 配置/占用/性能明细），与总览 [../BASELINE.md](../BASELINE.md)（跨档对比表 + 机制 + 复现）配套使用。

## 文件清单

| 文件 | 档位 | 内容 |
|---|---|---|
| [A-256K-1slot.md](A-256K-1slot.md) | 基准 A | 256K / 1 slot，草稿 KV `q8_0/q8_0`、无 mmproj（11 轮两批） |
| [B-256K-1slot.md](B-256K-1slot.md) | 基准 B | 256K / 1 slot，草稿 KV `f16/f16` + mmproj（6 轮） |
| [C-512K-2slot.md](C-512K-2slot.md) | 基准 C ⛔ | 512K / 2 slots，中止（0 轮完成） |
| [D-512K-1slot.md](D-512K-1slot.md) | 基准 D | 512K / 1 slot（6 轮，完整基准） |
| [E-768K-3slot.md](E-768K-3slot.md) | 基准 E | 768K / 3 slots，`-b 2048 -ub 512`（6 轮 + 无投机对照） |
| [F-768K-3slot.md](F-768K-3slot.md) | 基准 F | 768K / 3 slots，`-b 8192 -ub 4096` + mmproj + LoRA（4 轮 + `-ub 8192` OOM 实测） |
| [G-768K-3slot.md](G-768K-3slot.md) | 基准 G | 768K / 3 slots，主 K 换回 `q8_0`（4 轮，KV 单变量隔离） |
| [H-524288-2slot.md](H-524288-2slot.md) | 基准 H | 524288 / 2 slots，`-b 32768 -ub 32768`（实际生效 8192）；4 轮（3×256K + 2K 对照）+ 4 组复测与 **prefill 三档结论** |
| [机制分析.md](机制分析.md) | — | 显存/内存放大机制（源码级）+ 基准 C 启动期异常 + D/E/G 反向验证 |
| [baseline-table.html](baseline-table.html) | — | 可交互基准对照表（A~H 八档汇总，由 `scripts/gen-baseline-table.py` 生成） |
| [baseline-G-usage.html](baseline-G-usage.html) | 基准 G | 基准 G 显存与内存占用详解 |

## 对应关系

- 每个单档文件 ↔ `../config/llm.conf.baseline-{档位}-*.conf`（配置快照）
- 跨档对比（八档大横表、环境表、配置差异表）→ [../BASELINE.md](../BASELINE.md)
- 复现方法、口径边界 → [../BASELINE.md](../BASELINE.md) 末尾
