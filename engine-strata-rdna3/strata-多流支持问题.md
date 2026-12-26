# Strata / Strata-rdna3 并发多流支持调查

调查日期：2026-12-23  
调查对象：

- 上游 Strata：本地 checkout `../Strata`（本仓库的同级目录），`715c2c3b1`
- RDNA3 fork：本地 checkout `../Strata-rdna3`（本仓库的同级目录），`d353f0a2`
- 公开 issue/PR 与本地文档、源码交叉核对

> 路径说明（2026-12-26）：下文引用的两个外部 checkout 用**相对仓库根**的路径表示
> （`../Strata`、`../Strata-rdna3`），即它们必须与本仓库同级放置。它们不属于本仓库，
> 换机器后需要重新 clone 到同级目录（commit 号见上），否则本文引用的文件读不到。

## 1. 摘要

1. **上游 Strata 支持并发请求（batch slots）**，由 `parallel` / `--batch N` / `--slots N` 显式开启，默认是单请求。它把多个会话放进同一个 batch window 一起 decode。该功能是 opt-in，不是默认开启，也不保证所有模型、上下文、显存配置都加速。
2. **AMD 并非“不支持并发”。** 上游 Strata 的 HIP 后端已经实现 batch 支持，公开文档有四卡 R9700（gfx1201）的 batch 正确性与吞吐测试；AMD 也在 Qwen4 的主引擎路线上支持 `--batch N`，但默认并发数是 1，需要用户显式请求。
3. **RDNA3（gfx1100）的多流问题主要是实现和资源约束，不是“硬件完全不能多流”。** 实际公开数据表明 gfx1100 上 `--batch 2` 可以运行，但存在：
   - MTP/speculative decoding 在并发 slot 中默认不工作，需要 `--batch-mtp`，而后者在部分场景仍可能更慢；
   - slot 占用 VRAM/KV/RAM，可能压缩专家缓存；
   - gfx1100 的硬件 compute queue 数量有限，流共享 queue 时存在死锁/挂起风险；
   - Strata-rdna3 自己的多流路径是实验性的，当前公开 README 仍警告“Qwen4 一次只 serve 一个 stream”。
4. **Strata-rdna3 当前不应被当作“已正式支持多请求并发”的版本使用。** 它的仓库历史中确实加入过 Qwen4 多流实现，并在 2026-12-21 短暂加入过 README 的多会话性能段，但当天因“长 prompt 下并发回复与单流不一致 / 长上下文并发可能崩溃”撤下了该段；2026-12-22 的 commit 又把 streamed slots 默认改为排队而非并发；同时存在开放的 one-GPU `--batch` 正确性 issue #52。
5. **对 Strata-rdna3 的 RDNA3 使用场景，当前最稳妥的结论是：单流是已优化、已证明的路径；并发多流只能作为实验功能验证，不能直接用于生产。** 若需要并发，应优先评估上游 Strata 的 batch slots，并针对具体模型、卡数、上下文和 MTP 配置做 A/B，而不是假设“RDNA3 多流天然不行”或“开了 parallel 就一定更快”。

---

## 2. “多流”的两种含义

需要区分两个层次，否则容易得出错误结论：

### 2.1 多请求并发 / batch slots

多个客户端同时发请求，一个 engine 进程同时持有多个会话 slot，在同一个或相邻的 verify/batch window 中推进多个请求。对应配置主要是：

- `parallel: N`
- `--batch N` / `--slots N`
- `--batch-groups G`
- `--batch-mtp`

这是本调查中“并发多流”的主要含义。

### 2.2 单个请求内部的多 GPU stream / HIP queue

一个请求内部为了 prefill、decode、copy、MTP draft、shared expert、TP exchange 等使用多条 HIP stream，最终落到 GPU 的 hardware queue 上。这不是多客户端并发，但会影响多流的稳定性：

- RoCM/HIP 默认 `GPU_MAX_HW_QUEUES=4`；
- gfx1100（RX 7900 XTX）的 KFD `num_cp_queues` 为 8；
- 当 engine 使用的 stream 数超过可用 queue 数时，多个 stream 会共享 queue；若一个 verify window 在 host 上自旋等待，而它等待的工作排在同一 queue 后面，就可能死锁/挂起。

因此，“多流有问题”在 RDNA3 上更多体现为 **queue 数有限 + stream 调度/同步设计问题**，而不是 GPU 无法同时处理多个 stream。

---

## 3. 上游 Strata 的并发支持

### 3.1 官方机制

上游 `docs/BATCHING.md` 明确说明：

- 默认一次处理一个请求，其余请求在 server 队列等待；
- 设置 `parallel=N`（engine 参数 `--batch N` / `--slots N`）后，engine 保持最多 N 个会话 slot，并把多个会话放在同一个 batch/verify window 中 decode；
- 多个 GPU 的 layer split 可以配合 `--batch-groups`，让不同 GPU 同时处理不同 slot group；
- 请求数超过 slot 数时，多出的请求排队；
- 默认 solo 路径支持 MTP drafts；进入 batch slot 后默认每个 slot 每步只 decode 一个 token，不自动做 per-slot MTP draft；`--batch-mtp` 是 opt-in 的额外功能，会增加每个 slot 的 draft state/显存占用；
- 默认 `--prefill` 的 admission 是一次一个的，冷 prompt 的 prefill 不会自动并行；长 prompt 可能阻塞/拖慢已 decoding 的 slots；
- slot 的 K/V、recurrent state、conversation cache 等都会占用显存/系统内存；如果专家缓存被挤占，单请求速度和并发速度都会下降。

参考：`Strata/docs/BATCHING.md`。

### 3.2 AMD / HIP 支持情况

上游文档和代码并没有把 AMD 排除在并发支持之外：

- `docs/QWEN4_35B.md` 第 0 节写明：AMD (HIP) 从 0.2.34 起走主 `strata` engine，支持“one request or several”（`--batch N`），但默认仍是 1 个请求（`MAIN_PARALLEL_DEFAULT_ONE`）。
- `docs/BATCHING.md` 的 “Windows of 16 rows, and the four-card AMD profile” 记录了 HIP build 的 16-row window，以及四卡 Radeon AI PRO R9700 的 profile。
- 公开正确性测试记录：
  - 4 x R9700，`--batch 16 --batch-groups 1`（单个 16-row window）：16/16 个 greedy 输出与单流一致；
  - 4 x R9700，64 slots in 4 groups of 16：64/64 一致；
  - 32 slots in 4 groups of 8：32/32 一致。
- 但也有范围限制：
  - `STRATA_PIPED_CONCURRENT` 等实验性并发 prefill/decode 功能在 `BATCHING.md` 中标注为“Built for CUDA and HIP，但 HIP 未在本机 GPU 上运行验证”；
  - 某些实验特性测试明确写着 “Not run: AMD (HIP)”；
  - 四卡 R9700 是 gfx1201（RDNA4），不是 gfx1100（RDNA3）。

这说明：**Strata 的 HIP 后端已有多请求 batch 支持，并在 RDNA4 多卡上做了正式验证；RDNA3 不能由此自动等同于同样成熟，但也不是被排除的架构。**

### 3.3 AMD/RDNA3 相关的公开性能与问题记录

#### 上游 issue #9546：gfx1100 上 Qwen4 `--batch 2`

环境：

- 上游 Strata 0.1.78，ROCm 7.1；
- RX 7900 XTX 24 GB（gfx1100）；
- Qwen4-35B-A3B UD-Q4_K_M，Q4 lite geometry，MTP drafter `mtp-rt-blk40`；
- `parallel: 2`，engine 实际启动 `--batch 2`。

结果（同一台机器，两个独立启动的 engine 复现）：

| 配置 | 并发流 | 每流 draft 数 | 每流 decode tok/s | 总 tok/s |
|---|---:|---:|---:|---:|
| 1 slot（2 客户端排队） | 2 | 187 / 189 | 139 / 137 | 122 |
| 2 slots，无 `--batch-mtp` | 2 | 0 / 0 | 51–55 | 96 |
| 2 slots + `--batch-mtp` | 2 | 约 134 / 流 | 62–66 | 114 |

其他观察：

- 2-slot engine 上单个请求仍然可以 draft（约 125 tok/s）；
- 并发时 `--batch` 默认关掉 per-slot MTP，是总吞吐下降的主要原因之一；
- 2 个 slot 的 session 占用约 6.05 GiB VRAM，使 expert cache 从 7,685 slots 降到 4,385 slots；将 cache 缩到 3,000 slots 本身只损失约 6–10%，无法解释 0 drafts 和每流约 60% 的下降；
- 加 `--batch-mtp` 后总吞吐恢复到约 114 tok/s，但每流仍低于单 slot 的 139/137 tok/s；
- issue 仍为 open/backlog，报告者注明只在一台机器复现、未测其他 GPU。

**结论：gfx1100 上 Qwen4 的 `--batch 2` 能运行且能完成请求，但默认 MTP 行为 + slot VRAM 成本会让并发吞吐低于单流；这是配置相关的性能问题，不是“RDNA3 无法并发”。**

#### 上游 issue #8030：R9700（gfx1201/RDNA4）并行 slot 成本

这是 AMD 的另一代卡，不能直接证明 RDNA3，但可以作为“AMD/HIP 多流行为”的旁证：

- 1M 上下文时，slot K/V pinned RAM 约 10.31 GiB/slot；512K 约 5.16 GiB；262K 约 2.6 GiB；
- 在 64 GB RAM + 32 GB VRAM 的机器上，`parallel 2` 的短 burst 总吞吐在 1M/512K 下比排队还低（约 -23% / -8%），262K 约 -6% 到持平；
- `--batch-mtp` 在部分设置下有额外 prefill 成本；
- 结论是：上下文越长、slot 越多，VRAM/RAM 代价越大；batch 的价值是降低并发等待/TTFT，而不是保证短 burst 的总吞吐一定更高。

因此，即使上游 HIP batch 功能正确，**性能也高度依赖上下文、显存、专家缓存、MTP 和请求形态**。

---

## 4. Strata-rdna3 的实际状态

### 4.1 README 的公开声明

`Strata-rdna3/README.md` 当前明确写：

> **Qwen4 serves one stream at a time.** Support for several streams at once (parallel requests) is work in progress and may take some time. Until then, requests are answered one after another.

也就是说，**对外承诺的稳定能力仍是单流**。README 中展示的性能数字也主要是单流（1 GPU 或 2 GPU tensor parallel 对单个请求）；2 GPU tensor parallel 是“一个请求使用两张卡”，不是“多条请求同时运行”。

另外：

- `docs/rdna3/QWEN4.md` 详细描述单流/TP 优化，没有把多请求并发作为已交付能力宣传；
- `docs/rdna3/FLASH_NEXT.md` 仍注明 multi-client server (`--batch`) 在 fork 中运行较旧的 engine，迁移到 main 是单独项目。

### 4.2 源码和历史：多流确实被实现过，但属于实验性/有问题

不能简单说“Strata-rdna3 完全没有多流代码”。从 git 历史看：

| 时间 | commit | 内容 |
|---|---|---|
| 2026-12-14 | `a0bc6d3a` | README 加入 “Qwen4 serves one stream at a time…work in progress” 警告 |
| 2026-12-15 | `0503a4c9` | 实现 Qwen4 tensor-parallel pair 的 multi-stream batching：`--batch 8 --batch-context 32768`；提交说明称 batched replies 与 solo bitwise 相同 |
| 2026-12-21 | `b8af99af` | README 加入 “Several conversations at once (2 GPUs)” 一节，声称 2x RX 7900 XTX 上 Qwen4 多会话吞吐提升（Q4 16 streams 823 tok/s vs 单流 346，2.37x；Q8 4 streams 389 tok/s，1.54x），并写“一卡一次只服务一个会话” |
| 2026-12-21 | `73d90312` | 同一天撤下上述 README 一节，commit message：直到并发长 prompt 回复能与 solo 一致、长上下文并发不会导致 engine crash 之前，不公开宣传 |
| 2026-12-22 | `f238e64d` | 修复取消 prompt read 后 engine 退出；将 streamed slots 默认改为排队而非并发（除非 `--force`）；加启动自检/自动降 slot |
| 2026-12-22 | `d353f0a2`（当前） | 继续调整 `--batch` slot 容量/完整度处理；仍未包含 issue #52 的修复提交 |

当前源码中可以看到：

- TP pair 的 batch slot 路径（`--tensor-parallel 2` + `--batch`）；
- 单 GPU 的 on-cache slot 路径（在满足 geometry/elastic/cache 条件时）；
- `--batch-context`、`--batch`、`--batch-mtp`、`STRATA_BATCH_ROWS` 等批处理参数；
- 但也存在多道限制/回退：
  - Q8_0 / Q6_K 专家在单卡上会拒绝 `--batch`（CPU miss 路径导致 batched 回复不一致且更慢，提示改用 TP pair）；
  - 带 penalty / logit_bias 的请求会单独运行，不进入 batch slot（`d352c41a`）；
  - session save/restore 与 `--batch` 冲突；
  - streamed slots（slot K/V 超过 VRAM 后流到 host RAM）默认关闭，除非 `--force`；原因见 `f238e64d`：Q4 256K 时串行 21.0 tok/s，而 8 个 streamed slots 只有 15.1–15.7 tok/s；
  - server 启动自检如果发现并发 slot 不划算/放不下，会自动减少 slot 或退回单请求并让其余请求排队。

因此，当前 fork 的真实状态是：**存在实验性多流代码，但公开文档和默认运维策略都把它当作未完成/未验证能力，不能等价于上游 Strata 的稳定 batch 支持。**

### 4.3 开放 issue #52：one-GPU `--batch` 的正确性 bug

Strata-rdna3 issue #52（open，创建于 2026-12-22）：

- 标题：`[Engine] --batch on one GPU: a yielded prompt read is copied over resident experts (non-finite logits, #879)`
- 环境：RX 7900 XTX（gfx1100），Qwen4-35B-A3B，q4_lite build，`--batch 2`，`--batch-context 131072`，DFlash2，`--spec 8`，长 prompt 约 103K tokens + 4 秒后发送短请求；
- 现象：5/5 次 fresh start 均出现 non-finite logits；其中 3 次 server retry 成功，2 次短请求以 `NaN twice in a row (#879)` 失败；
- 触发条件：长 prompt read 期间发生 give-way（让位给短请求），`STRATA_DF2_SLOT_GUARD=1` 报 `a slot drafter wrote its ring area while the batch slots hold experts`；
- issue 中分析的原因：`give_way` 调用 `copy_to_slot` 时没有检查 `ms.claimed`；solo read 期间 slot 内存借给了专家缓存，copy 覆盖了标记为 resident 的专家；
- 报告者给出本地修复思路（`ms.on && !ms.claimed` 时只记录已读部分，等 loan 归还并 `ms_claim()` 成功后再 copy），但截至当前本地 checkout，未看到该修复合并。

源码复核也吻合：当前 `src/program/generate.cpp` 的 `give_way` 仍直接调用 `copy_to_slot(ys, pre, ye)`，没有 `ms.claimed` 前置检查。

**这直接说明：在 Strata-rdna3 的 gfx1100 单卡 `--batch` 路径中，长 prompt 被短请求抢占时存在可复现的正确性风险，不能视为稳定多流支持。**

---

## 5. AMD / RDNA3 对多流是否有问题？

### 5.1 不是“AMD 不能多流”，而是硬件/驱动约束与实现复杂度

公开证据显示：

- HIP 支持多 stream；Strata 上游已在 RDNA4 四卡上做过多 slot 正确性和吞吐验证；
- gfx1100（RX 7900 XTX）在 KFD 中通常提供 8 个 compute queue（`num_cp_queues=8`）；
- HIP 默认 `GPU_MAX_HW_QUEUES=4`，但 Strata-rdna3 的 geometry build 会使用多于 4 条 stream（main、copy/staging、MTP draft、shared expert、TP exchange 等），如果只开 4 个 queue，stream 会共享 hardware queue；
- Strata-rdna3 commit `6b614ec9` 明确记录：one-card Q4 MTP 曾因为 drafter 与 expert-adapt stream 共用 queue，verify window 自旋等待 host flag 而死锁/挂起；此后默认按 KFD `num_cp_queues` 打开 queue（XTX 为 8），并记录 stream 共享 queue 的情况；
- `docs/rdna3/QWEN4.md` 也写明 TP pair 需要 7 个以上 HIP hardware queues，默认 4 时首个 decode window 会挂起，engine 现在会提升到 8（shipped configs 设置 8）。

所以，RDNA3 上确实容易出现多 stream 相关问题，但性质是：

1. **hardware queue 数量有限**；
2. **stream 共享 queue 后，同步/等待设计容易死锁**；
3. **多 stream 的 VRAM/state 复制和同步成本高**；
4. **需要按 GPU 架构管理，而不是所有 AMD 卡统一用同一 queue 配置**。

这不是“RDNA3 不具备多 stream 能力”。更准确的说法是：**RDNA3 对多流的资源约束更紧，engine 必须专门处理 queue、同步和内存；处理不好就会表现为挂起、性能下降或结果错误。**

### 5.2 多请求并发的性能结论

综合公开数据：

- **gfx1100 / RX 7900 XTX / Qwen4：**
  - `--batch 2` 能运行，但 upstream issue #9546 实测两流总吞吐 96 tok/s（无 `--batch-mtp`）/ 114 tok/s（有 `--batch-mtp`），低于单 slot 的 109–124 tok/s；
  - Strata-rdna3 曾公开（后撤回）的 2-GPU 数据声称多会话吞吐可达单流的 1.54–2.37x，但因为长 prompt 一致性/长上下文并发稳定性问题撤下，当前不能作为稳定承诺；
  - Strata-rdna3 当前单卡 `--batch` 有 issue #52 的正确性 bug。
- **gfx1201 / R9700（RDNA4）：**
  - 上游 Strata 的 batch 在四卡/多卡上通过正确性测试，说明 HIP 多 slot 路径本身可以工作；
  - 但在 1M/512K 等大上下文、小 RAM 条件下，slot K/V 占用可能让并发短 burst 总吞吐低于排队；`--batch-mtp` 也可能增加 prefill 成本。
- **通用规律：**
  - 上下文越长、slot 越多，K/V 和 session state 占用越大；
  - 专家不能全部常驻 VRAM 时，不同会话路由到不同专家，batch 可能不会摊薄专家读取，反而增加调度/同步成本；
  - MTP/DFlash2 在并发 slot 中的默认行为会影响吞吐，需要显式配置并实测；
  - 开启并发不等于降低单请求延迟：solo 请求可能因 slot 占用 expert cache 而变慢。

---

## 6. 融合后的最终结论

### 对上游 Strata

**支持。** Strata 有明确的并发请求/batch slots 设计，文档、参数和 HIP 实现都存在；AMD 也有支持路径和公开验证案例（主要是 RDNA4/R9700 多卡）。但：

- 默认是单请求；AMD/Qwen4 默认并发数也是 1，需要显式设 `parallel` / `--batch N`；
- 并发是性能和资源权衡，不保证线性加速；
- gfx1100 上已有明确案例显示 Qwen4 `--batch 2` 的并发吞吐可能低于单流，尤其是默认未开 `--batch-mtp` 时；
- 某些高级并发/流水线功能在 HIP 上标注为未验证或实验性。

### 对 Strata-rdna3

**对外不支持稳定的 Qwen4 并发多流。** README 明确说“one stream at a time / work in progress”；源码里虽然有实验性 multi-stream 实现，且曾在 2026-12-21 短暂公开 2-GPU 多会话数据，但当天就因长 prompt 一致性和长上下文并发崩溃风险撤回；2026-12-22 又把 streamed slots 默认禁用、改为少开 slot 或排队；当前还开放 one-GPU `--batch` 的 non-finite logits bug（issue #52）。因此：

- **单流**：Strata-rdna3 在 RDNA3 上经过大量优化和验证，是当前推荐路径；
- **多流**：只能作为实验性功能，不能作为生产可依赖能力；尤其在 on-GPU 单卡、长 prompt yield、长上下文、DFlash2/MTP、streamed K/V 等组合下风险较高。

### 对“AMD/RDNA3 多流是否有问题”的最终判断

**不能概括为“AMD/RDNA3 对多流有硬件缺陷”。** 更准确的结论是：

- AMD HIP 支持多 stream，Strata 上游已在部分 AMD 卡（尤其 RDNA4 多卡）实现并验证 batch slots；
- RDNA3 的 gfx1100 有实际的并发运行案例，但存在：
  - hardware queue 数量/共享导致的挂起/死锁风险（需要 engine 正确设置 queue 和同步）；
  - MTP/speculative decoding 与 batch slot 的交互成本；
  - VRAM/KV/expert cache 随 slot 数增加而下降；
  - fork 自身的实验性多流路径尚未解决正确性/长上下文稳定性问题。
- 因此，**RDNA3 不是“不能多流”，而是“多流更依赖具体 engine 实现、资源配置和模型/上下文设置，当前 Strata-rdna3 尚未把它做成稳定能力”。**

---

## 7. 使用建议

### 如果使用 Strata-rdna3 的 Qwen4 性能配置

1. **默认保持单流**（`parallel: 1`，不要依赖 `--batch`），这是当前文档和性能数据支持的路径。
2. 如果一定要实验多流：
   - 优先只在 **2 GPU tensor-parallel** 配置下尝试，并确认 `--tensor-parallel 2` 与 `--batch` 同时生效；
   - 使用短/中等上下文，避免长 prompt 与短请求竞争触发 give-way；
   - 避免默认 streamed slots；不要把 `--force` 当作生产配置；
   - 打开 `STRATA_DF2_SLOT_GUARD=1` 等 guard，观察 `non-finite logits`、`DF2 SLOT GUARD`、`strata batch` 日志；
   - 每个并发回复必须与同请求单流回复逐 token 对比，不能只看“能返回”；
   - 观察实际 `batch_slots` 数（可能被自检降低）和 `/v1/status` 的并发状态。
3. 如果目标是多客户端稳定服务，优先考虑上游 Strata 的 batch slots，或使用多进程/多 engine 实例分摊请求。

### 如果使用上游 Strata 的 AMD 并发

1. 显式设置 `"parallel": N` 或 `--parallel N`，并检查 engine 报告的 `batch_slots`；不要只看请求参数。
2. 确认显存/内存预算：
   - 每个 slot 的 K/V、session state、expert cache 占用；
   - KV streaming 时每个 slot 的 pinned RAM；
   - 是否需要减少 `--max-context` / `--batch-context`。
3. 对 MTP/speculative decoding 配置做 A/B：
   - 默认 batch slot 不做 per-slot MTP；
   - 如使用 `--batch-mtp`，确认显存与 prefill 成本可接受，且实测总吞吐/每流吞吐是否真的更好。
4. 对 gfx1100 多卡/多流：
   - 确认 `GPU_MAX_HW_QUEUES` 至少满足 engine stream 需求（fork 文档提到 TP pair 需要 7+，通常设为 8；上游/驱动默认 4 可能导致共享 queue）；
   - 避免自行强行限制 queue 数导致 stream 共享；
   - 用短/长混合流量和取消请求做压力测试。
5. 验收指标至少包括：
   - 总 tok/s 与每流 tok/s；
   - TTFT、最长停顿；
   - greedy 输出与 solo 逐 token 一致性；
   - 是否出现 `non-finite`、GPU hang、stall、engine restart；
   - VRAM/RAM 峰值与 expert cache 命中/大小。

---

## 8. 证据索引

### 本地文件（上游 Strata）

- `../Strata\docs\BATCHING.md`
- `../Strata\docs\QWEN4_35B.md`
- `../Strata\docs\AMD_HIP.md`
- `../Strata\docs\QWEN36.md`
- `../Strata\terminal\strata_control\qwen4_family.py`（`MAIN_PARALLEL_DEFAULT_ONE = ("hip",)`）
- `../Strata\engine\src\program\generate.cpp`（HIP batch/window、queue、Qwen4 逻辑）

### 本地文件（Strata-rdna3）

- `../Strata-rdna3\README.md`（“Qwen4 serves one stream at a time”）
- `../Strata-rdna3\docs\rdna3\QWEN4.md`
- `../Strata-rdna3\docs\rdna3\FLASH_NEXT.md`
- `../Strata-rdna3\src\program\generate.cpp`
- `../Strata-rdna3\serve\server.py`
- `../Strata-rdna3\benchmarks\strata_benchmarks\chart_multistream.py`
- Git commits：`a0bc6d3a`、`0503a4c9`、`b8af99af`、`73d90312`、`f238e64d`、`6b614ec9`、`d353f0a2`

### 公开 issue

- 上游 Strata issue #9546：`https://github.com/Niko1221/Strata/issues/9546`  
  gfx1100 / RX 7900 XTX 上 Qwen4 `--batch 2` 的 MTP 与吞吐回退。
- 上游 Strata issue #8030：`https://github.com/Niko1221/Strata/issues/8030`  
  R9700（gfx1201）parallel-slot 成本矩阵；作为 AMD/HIP 并发成本旁证。
- Strata-rdna3 issue #52：`https://github.com/nicejunjie/Strata-rdna3/issues/52`  
  one-GPU `--batch` 在长 prompt give-way 后覆盖 resident experts，导致 non-finite logits。

---

## 9. 一句话结论

**Strata 上游有并发 batch slots 支持，AMD/HIP 也能运行，但性能依赖上下文/显存/MTP 配置；Strata-rdna3 当前仍以单流为稳定路径，其多流实现是实验性的，且 RDNA3 单卡 `--batch` 存在开放的 correctness bug。RDNA3 的问题不是“不能多流”，而是 queue 资源有限、同步实现复杂、并发 slot 成本高，以及 fork 尚未把该路径验证到稳定可用。**
