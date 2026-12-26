# 基准 I（`-c 393216` / `--parallel 2` / `-kvu`）· 三套件实测

- 日期：2026-12-26
- 快照：`engine-llamaccp-avalon/config/llm.conf.baseline-I-20261226-393k.conf`
- overlay：`engine-llamaccp-avalon/config/baselines/I.json`（profile `q8_0-q4_0-256k-2slot-kvu-393k-mtp`，`limits.max_context=393216`）
- 目标机：`qqjianyue@192.168.31.160`（u3950x），W7900D 47.98 GiB
- 结果目录：本 run（single）、`../20261226-0731-i393-smoke`、`../20261226-0735-i393-concurrency`

## 1. 启动：`-ub` 是本档的硬前提

| 尝试 | `-ub` | 结果 |
| --- | --- | --- |
| run `20261226-0721` | 32768（快照原值） | 首次图切 77,394 MiB OOM → 16384 要 38,966 MiB 也 OOM → 跳到 512 连 15.69 MiB 都失败 → 首个请求 `CUBLAS_STATUS_INTERNAL_ERROR`(hipblasGemmEx) → `ggml_abort` |
| 2026-12-26 07:25 | 8192 | 8192 档图切成功但吃满显存，随后 1725.63 MiB 的 decode 图失败 → 512 档 1107.58 MiB 也失败 → abort |
| 2026-12-26 07:29 | **4096** | ✅ 一次成功，日志无 `retrying with n_ubatch`，40 s 后 `/health` 200 |

结论：`sched_reserve` 的 compute buffer 随 `(n_ctx × ubatch)` 增长，384K 上下文下 `-ub ≥ 8192` 会把 48 GiB 吃光；
**本档必须固定 `-ub 4096`**。这也解释了 512K 档为何每次都自动回退到 4096 才成功。

## 2. 套件结果（全绿）

| 套件 | run | 结果 |
| --- | --- | --- |
| smoke | `20261226-0731-i393-smoke` | 8/8（health/auth/models/chat/chat_stream/props/completion/deployment_probe） |
| single | `20261226-0731-i393-single`（本目录） | 6/6：ctl-2k r0–r2 + **256K r0–r2 全过** |
| concurrency | `20261226-0735-i393-concurrency` | 6/6：N1/N2 × r0–r2，`streams` 全 ok |

### 关键数字（median，repeats=3）

| 指标 | ctl-2k | 256K | N1-p16384 | N2-p16384 |
| --- | --- | --- | --- | --- |
| decode 出字 t/s | 194.1（156.1–202.5） | 125.4（97.4–152.0） | 175.2 | 98.9 |
| prefill t/s | 3798 | 4155 | 4615 | 1898 |
| TTFT | 0.577 s | 61.78 s | 3.62 s | 8.76 s |
| e2e t/s | 134.7 | 4.0 | 76.7 | 36.7 |
| draft accept / 平均接受长 | 1.00 / 4.29 | 1.00 / 4.42 | — | — |
| 显存峰值 | 39.88 GiB | 39.96 GiB | 39.99 GiB | 40.07 GiB |

## 3. 两种失败形态的区分（本轮核心目的）

- **512K 池（`20261225-2223-i-single`）**：两条 256K 冷输入同时驻留，`n_kv` 结算 256256 + 235682 = **491938 > 491520**
  → `qsa-select.cu:377` 断言 `n_kv <= 491520` 失败 → abort。属于**池宽超过 QSA tile 位图上限**。
- **384K 池（本轮）**：512000 tokens 本身就 > 393216 池宽，第二个 256K 请求进来必须驱逐第一个，
  任意时刻 span ≤ 393216（比 491520 还低 25%），**不会碰到断言**；连跑 3 次全部通过。
- **另一种"失败"**：`-ub` 过大导致的启动期 compute buffer OOM，形态是"服务打印 model loaded/listening 但首个请求 abort"，
  与"池容量不足"完全不同 —— 排查时先看日志有没有被 `retrying with n_ubatch` 洗过，就能立刻分开。

## 4. 与 512K 版的代价对比

2K 单流 −3.9%（decode 202.0→194.1）、prefill −9.3%；256K 与并发吞吐基本不动（N1 179.3→175.2，N2 97.3→98.9）；
显存峰值 46.65→39.96 GiB。即：**512K 那多出的 128K 池宽在这张卡上从未被真正用上，却把断言踩爆了。**

## 5. 复现

```bash
# 本地
SSH_TARGET=qqjianyue@192.168.31.160 LLM_CONF=config/llm.conf.baseline-I-20261226-393k.conf bash scripts/start-once.sh --generate-only
# 目标机
cd ~/ubuntu-amd-ai-setup/engine-llamaccp-avalon && setsid nohup bash bin/avalon-start-once.sh > logs/avalon-nohup.log 2>&1 &
# 本地跑套件
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite single --tag i393-single --baseline I --ssh-target qqjianyue@192.168.31.160
```

口径提醒：`-kvu` 下 `-c` 是整池 cell 数，也是**单请求最大 span**；`limits.max_context` 必须等于 `ctx_size`（不是 `ctx//slots`）。
