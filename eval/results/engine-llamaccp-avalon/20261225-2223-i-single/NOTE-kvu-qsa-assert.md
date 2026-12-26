# NOTE：基准 I（`-kvu` + 512K 统一 KV 池）在重复 256K 冷输入时崩溃

- 时间：2026-12-25 22:23（run `engine-llamaccp-avalon/20261225-2223-i-single`）
- 配置：基准 I = 基准 H + `kv_unified=1`（`-kvu`）+ `cache_ram=0`；`-c 524288`、`--parallel 2`、`ngl 999`、`fit off`、`ctx-checkpoints 1`、`draft-mtp`
- 现象：`ctl-2k` ×3 全过；`256K` r0 过（TTFT 61.06 s / prefill 4204 tok/s / decode 105.6 tok/s）；`256K` r1 在 prompt 处理到 **90%** 时服务端 abort，r2 直接 `ConnectionRefused`。
- 根因（服务端日志）：

```
/home/qqjianyue/ai-setup/Avalon/ggml/src/ggml-cuda/qsa-select.cu:377:
    GGML_ASSERT(n_kv <= qsa_tiles_max_kv) failed
```

  - `qsa_tiles_max_kv = 480 << 10 = 491520`（`ggml/src/ggml-cuda/qsa-select.cu:89`），是 QSA tiles kernel 的位图共享内存上限。
    位图密度 1 bit / KV cell（`extern __shared__ uint32_t bits[]`，`atomicOr(&bits[c>>5], 1u<<(c&31))`，源码注释：
    "32 KiB at 256k cells"），故 480K cells = 60 KiB；块内 LDS 上限 64 KiB（RDNA3/gfx11 每 workgroup 硬限，
    NVIDIA 用 `cudaFuncSetAttribute` 同样只申请 61440 B），留 4 KiB 给 `warp_sums[16] + base` 静态共享与分配粒度对齐。
  - `kv_unified=1` 时 `src/llama-context.cpp:448` 让 `n_ctx_seq = n_ctx`，整机只有 **一个** 524288 cells 的 KV 池；
    非 unified 的 H 是 2 × 262144，单槽 `n_kv` 上限 262144。
  - 第一次 256K 请求结束（`release: n_tokens = 256255`，slot 1）后，第二次 256K 落在 **slot 0**；unified 只有一条流，
    两槽的 cells 必须共存，第二次的 cells 从第一条的高水位之后（256256）开始密集分配，而 QSA 掩码按
    `used_max_p1` 的高水位建位图（`src/llama-kv-cache.cpp:1430-1435`，`n_kv = PAD(used_max_p1, max(n_pad,256))`），
    即 span 是两条上下文之和，不是最大值。
  - 数字对账：`256256 + 235682 = 491938 > 491520` 断言；上一批 `256256 + 231618 = 487874 < 491520` 通过，
    正好落在日志最后一个 `progress = 0.90` 之后。**注意两条 256K 本身就有 512000 tokens > 491520**，
    所以即使零碎片也过不去 —— 真正撞的是 QSA 位图的 480K cells 上限（=524288 池的 93.75%），不是显存池容量。
  - 为什么 H 不撞：`n_stream = n_parallel = 2`，每槽一条独立流、各 262144，新任务只 `seq_rm` 自己那条 seq
    （`server-context.cpp` `prompt_clear()` → `mem.seq_rm(id,-1,-1)`）后原地重写，`used_max_p1` 永远 ≤262144。
  - 结论：**512K 统一池 + 2 slot 装不下两条 256K 上下文，且越界时不是降级而是 abort。**
- 处置：`config/baselines/I.json` 把 `256K` 用例的 `repeats` 定为 **1**（`ctl-2k` 仍 3），并在 overlay `note` 里写明原因；
  干净复跑见 `20261225-2230-i-single-v2`（4/4 通过）。
- 对"能不能当生产配置"的结论：**这档不能直接上线**。要长期用 unified，`-c` 需降到 `393216`（384K）以下留出余量，
  或对长上下文保留 non-unified（例如长上下文专用单槽档），二选一。
- 另注：本档启动时 compute buffer 在 `-ub 32768` 上连续 OOM 三次，最终由上游自动回退到 `n_ubatch = 4096`
  （H 回退到 8192），所以 I 的 prefill 数字天然吃亏一档，比较 prefill 时要记住这一点（decode 基本不受影响）。

---

## 附录：别把这里的"崩溃"当成"爆显存"

同一档位（I）在不同上下文宽度上其实有**两种完全不同的失败**，2026-12-26 把 `-c` 收到 393216 时才分清楚，这里放在一起以免混用：

| | A. 512K 池 · 两条 256K 同时驻留 | B. 大 `-ub` · 启动期图缓冲 OOM |
| --- | --- | --- |
| 现象 | 第二个 256K 跑到 90% 时 `GGML_ASSERT(n_kv <= qsa_tiles_max_kv)` → `ggml_abort`（进程死，r2 直接 ConnectionRefused） | 日志刷 `allocating N MiB ... cudaMalloc failed: out of memory` + `retrying with n_ubatch`，仍打印 `model loaded`/`listening`，首个请求报 `CUBLAS_STATUS_INTERNAL_ERROR`(hipblasGemmEx) → abort |
| 判定依据 | `n_kv`（span 高水位）撞 **491520** 这个 QSA 位图上限 | `ggml_gallocr` 的 compute buffer 按 `(n_ctx × ubatch)` 增长，把显存吃光 |
| 是否显存不足 | **不是**。池宽 524288 cells 够用，撞的是位图 60 KiB / 块内 LDS 64 KiB 的硬限 | **是**。门槛数字：`-ub 32768` 首切要 77,394 MiB、16384 要 38,966 MiB；`-ub 8192` 切图成功后连 1725 MiB 的 decode 图都申请不到 |
| 触发条件 | `-kvu` + 连续两次长上下文冷输入 | `-ub` 过大（本档必须固定 4096） |
| 显存侧实测 | 稳态 `[mem] model 37154 MiB (dense 37154, experts 0)`、`gpu ROCm0: free 1646 MiB, kv 6151 MiB`；评测期峰值 46.65 GiB / 47.98 GiB | 启动即失败，无稳态 |
| 分辨方法 | 日志里有 `GGML_ASSERT` + `qsa-select.cu:377` | 日志里有 `retrying with n_ubatch`（有它就不是池容量问题） |
| 现行结论 | 512K 统一池不可作生产档；收到 `-c 393216` 后同一批用例 3/3 全过 | 384K 档固定 `-ub 4096` 后一次启动成功 |

后一条（B）的完整取证与 4096 的实测数字见 `eval/results/engine-llamaccp-avalon/20261226-0731-i393-single/NOTE-i393-kvu-384k.md`。
对照日志：远端 `logs/avalon-nohup.log.bak.20261225-231831`（512K 成功档的 `[mem]` 行与回退链）。
