# eval/ — 公共评测资产（规范 · schema · 脚本 · 结果）

> **当前阶段：阶段 1（2026-12-25）**。
> 已完成：口径规范 `SPEC.md`、三份 JSON Schema、各引擎能力配置 `engine-*/config/eval.json`；
> 公共 harness 已实现 **`smoke` 套件**（`health`/`auth`/`models`/`chat`/`chat_stream` + 引擎扩展检查）、
> **`single` 套件**（三引擎统一流式：Avalon 原生 `/completion` SSE、Strata `/v1/chat/completions` SSE + 精确编码、vLLM `/v1/completions` SSE + `/metrics` 增量）与
> **`concurrency` 套件**（N 路并发 barrier 同时开火 + batch-summary 行；适用 Avalon / vLLM，Strata 配置禁用并写明原因）、
> **`spec_stats` 套件**（vLLM：3 条固定文本 prompt × 300 tok × 4 轮，逐请求 `/metrics` 增量统计草稿接受率/位置接受率/mean_accept_len；Avalon/Strata 配置禁用，草稿统计随 `single` timings 产出；运行前探测 spec_decode 指标名并把 `/version` 与指标名写入 `run.engine.runtime`）与
> **`ref440257` 套件**（能力/精度：短文本 3 类 + NIAH 4K/16K/32K 精确长度检索；Avalon `/apply-template` + `/tokenize`、Strata 离线 tokenizer 精确编码、vLLM `/tokenize` chat 模板 + 精确 token id；三引擎均适用）与
> **`conformance` 套件**（独立类别「接口契约」：引擎专属 pass/fail 检查，覆盖工具 schema、推理分离、多模态、超大载荷；由早期历史探针收编而来（原脚本已清理），`stats` 为空，不进性能套件、不做跨引擎排名；见 `SPEC.md` §6.6）与
> **`quality` 套件**（自建确定性任务题库：指令遵循/结构化抽取/数学应用/长上下文理解 4 类 56 题；零外部数据集、无 LLM 裁判，确定性判分 + 每题黄金样例；npredict 为生成上限、允许提前 EOS；三引擎均适用；见 `SPEC.md` §6.7 与 `QUALITY-DESIGN.md`）。
> 已对运行中的 vLLM（8082）实测：`smoke` 结果见 `results/engine-vllm-rocm/20261224-2307-smoke/`；`single` 做了 1K prompt/32 tok 轻量实测通过（流式请求、`/metrics` 增量与结果 schema 自校验均通过）。
> Avalon 8080 / Strata 8081 当前服务未运行，二者 `single` 的响应解析/timings 仅通过离线假服务端测试，尚未对真实端点实测；
> Strata 的远端精确编码器预检已实测（用远端真实 tokenizer + chat template 精确编码 4K/16K/32K tokens 通过，仅因服务未启动在连接阶段失败）。
> `concurrency` 目前仅通过离线假服务端单测（含 Avalon slot 预检、只测配置档位、vLLM 无 `/metrics` 轮询、Strata 禁用/强制启用拒绝、CLI 退出码、eval 配置同步脚本）；
> 待 SSH 可达后对 vLLM 做轻量实测入库。Avalon 部署/重启脚本（`05-install-service.sh`、`start-once.sh`、`restart-service.sh`）已接入
> `parallel_slots -> config/eval.json limits.max_streams` 同步；运行并发测试时 Avalon `/props total_slots` 必须与之一致。
> `spec_stats` 与 `ref440257` 目前均通过离线假服务端单测（`spec_stats` 含指标别名、预检不可用、不变式校验、runtime 元数据、资源峰值采样；`ref440257` 覆盖 Avalon `/apply-template`+`/tokenize`、vLLM `/tokenize` + 精确 token id、Strata 离线编码三条链路以及检索失败、预检失败、能力/配置校验、CLI 分发）；`ref440257` 已在 Avalon 基准 H 真实服务上跑通并入库，vLLM/Strata 未跑全量。
> `conformance` 已通过离线假服务端单测（9 类检查全通过/失败分支、配置与适配器能力校验、CLI 退出码、schema 自校验、无性能字段与无 key 泄漏）；尚未对真实服务跑全量入库。
> `quality` 已通过离线假服务端单测（51 用例：12 判分器 × 黄金样例、题库结构与种子确定性、longctx 精确编码、配置/预检校验、三引擎端到端机制与 schema 自校验）；三引擎真实测均已入库（2026-12-26）：Avalon I-384K 50/56、Avalon H 45/56、Strata 49/56、**vLLM 现行档 `20261226-0806-v-quality-seedfix-r3` 149/168 = 88.7%（repeats=3，seed 已进入采样；`20261225-2140` 旧口径作废）**。
> 资源峰值采样由公共 `sampler.py` 统一采集（0.5s；首点为请求前基线，输出行内原始字节 `vram_before_bytes`/`vram_peak_bytes`/`vram_total_bytes`/`mem_available_before_bytes`/`mem_available_min_bytes`、逐卡 `vram_cards`，以及 stats `vram_peak_gib`/`vram_total_gib`/`mem_avail_min_gib`/`vram_before_gib`/`vram_peak_delta_gib`/`mem_avail_before_gib`/`mem_avail_drop_gib`；缺失 `None`），`single`/`concurrency`/`spec_stats`/`ref440257`/`quality` 五套件共用；资源采样无需引擎适配器额外代码。
> **未完成**：报告/覆盖矩阵（`report.py`；报告层需展示上述资源字段与逐卡明细；vLLM 侧 `concurrency`/`spec_stats`/`conformance`/`ref440257` 待补真实轻量实测入库）。
> 迁移完成前，各引擎现有的 `engine-*/scripts/bench-*` 仍是可用入口，历史报告保留在原处。

## 文件索引

| 路径 | 作用 |
|---|---|
| [`SPEC.md`](SPEC.md) | **口径唯一真源**：指标定义/公式、统一协议（warmup/统计/无缓存/断言）、7 个标准套件（含 smoke 检查项、conformance 检查目录与 quality 任务题库）、引擎配置语义、结果格式、历史字段对照 |
| [`schema/eval-config.schema.json`](schema/eval-config.schema.json) | `engine-*/config/eval.json` 的 JSON Schema（`llm-eval-config/v1`） |
| [`schema/summary.schema.json`](schema/summary.schema.json) | 标准结果 `summary.json` 的 JSON Schema（`llm-eval/v1`） |
| [`schema/request.schema.json`](schema/request.schema.json) | 标准结果 `requests.jsonl` 每行的 JSON Schema（`llm-eval/v1`） |
| [`QUALITY-DESIGN.md`](QUALITY-DESIGN.md) | `quality` 套件设计文档：题库结构（4 类 56 题）、判分器、执行协议、测试策略与阶段 2 规划（口径真源仍是 `SPEC.md` §6.7） |
| [`harness/README.md`](harness/README.md) | 公共评测脚本：已实现模块、CLI 用法、本地/远端拆分执行流程、smoke/single/concurrency/ref440257/spec_stats/conformance/quality 契约与后续规划 |
| [`tests/README.md`](tests/README.md) | 公共层离线单测（`test_smoke.py` + `test_single.py` + `test_ref440257.py` + `test_concurrency.py` + `test_spec_stats.py` + `test_conformance.py` + `test_quality.py` + `test_probe.py` + `test_resource_gate.py` + `test_split_execution.py`：假服务端、假 /proc//sys 树、schema 校验、退出码、共享资源闸门、本地/远端拆分执行） |
| [`results/README.md`](results/README.md) | 标准结果库布局、命名约定、历史结果迁移状态 |
| `engine-llamaccp-avalon/config/eval.json` | Avalon 引擎能力配置（可做/不可做 + 参数覆盖） |
| `engine-strata-rdna3/config/eval.json` | Strata 引擎能力配置 |
| `engine-vllm-rocm/config/eval.json` | vLLM 引擎能力配置 |

## 快速使用（当前可用：smoke、single、ref440257、concurrency、spec_stats、conformance、quality）

> **执行位置（2026-12-25 拆分）**：`run` 一律在本地经 LAN 调用目标服务执行 API 类测评，
> 临场显存/内存采样与 `deployment_probe` 留在目标机（SSH 注入采集代码，不落盘）；
> **不存在把 harness 上传到目标机执行的兜底模式**：本地环境缺失时预检打印安装/配置提示并退出，请先把本地环境搭建好。
> 需要：Python ≥3.10、OpenSSH 免密、HTTP 端口可达、API key；Strata 精确编码另需一次性
> `python eval/harness/cli.py sync-encoder --engine engine-strata-rdna3` 并 `pip install jinja2 regex`。

```bash
# 本地执行 API 测评 + 远端采集临场资源（唯一执行路径；结果直接写 eval/results/）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite smoke --tag smoke
python eval/harness/cli.py run --engine engine-vllm-rocm --suite single --tag single
python eval/harness/cli.py run --engine engine-vllm-rocm --suite ref440257 --tag ref440257
python eval/harness/cli.py run --engine engine-strata-rdna3 --suite ref440257 --tag ref440257
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite ref440257 --tag ref440257
python eval/harness/cli.py run --engine engine-vllm-rocm --suite concurrency --tag concurrency
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite concurrency --tag concurrency
python eval/harness/cli.py run --engine engine-vllm-rocm --suite spec_stats --tag spec_stats

# 跑 conformance（独立类别：引擎专属接口契约 pass/fail，不进性能套件/不做跨引擎排名）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite conformance --tag conformance
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite conformance --tag conformance
python eval/harness/cli.py run --engine engine-strata-rdna3 --suite conformance --tag conformance

# 跑 quality（自建确定性任务题库：指令遵循/抽取/数学/长上下文 4 类 56 题；允许提前 EOS）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite quality --tag quality
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite quality --tag quality
python eval/harness/cli.py run --engine engine-strata-rdna3 --suite quality --tag quality

# 离线单测（假服务端，不连远端）
python -m unittest discover -s eval/tests -t . -v
```

> `single` 的 vLLM 路径按 `/metrics` 逐请求增量计时；运行期间请保持 vLLM 服务独占（若有并发请求，trial 会以 metrics 污染失败，不会静默采信）。
> `single` 已统一为三引擎同口径 **2K/4K/16K/32K/128K**（前四档 `repeats:3`、128K 只跑 1 轮，`npredict=256`），单引擎全量约十分钟内；本地执行无整体超时参数，按需自行中止即可。
> Strata 的 `single` 冷 prefill 靠"每请求 `cache_prompt=false` + 每 trial 随机 nonce 头"（服务端默认开 8 GiB 会话缓存，2026-12-26 起；当日由 16 GiB 降），并断言 `cache_n==0`；`ref440257`/`quality` 靠每 trial 唯一文本、`cache_prompt=false`。
> `concurrency` 只测 `suites.concurrency` 配置的档位（Avalon `[1,2]`、vLLM `[1,2,4,8,16]`）；vLLM 并发批不查 `/metrics`（只记客户端 e2e/ttft/wall 与 usage 计数）；
> Avalon 运行前会 `GET /props` 校验 `total_slots == limits.max_streams`（部署/重启脚本已自动把 `parallel_slots` 同步进 `config/eval.json`），不一致会拒绝运行；
> Strata 暂不支持多流，其配置 `suites.concurrency.enabled=false` 并写明原因。

## 分层（一句话版）

1. **规范**（`eval/SPEC.md`）：测什么、怎么量、结果长什么样；
2. **公共脚本**（`eval/harness/`，阶段 1 实现）：套件、指标、断言、结果落盘、报告渲染，引擎无关；
3. **引擎能力配置**（`engine-*/config/eval.json`）：本引擎适用哪些套件、参数覆盖、不适用原因（声明式，不放代码）；
4. **标准结果**（`eval/results/<engine>/<run-id>/`）：`summary.json` + `requests.jsonl`，可入库；
   人写的机制分析/结论仍在各引擎 `BASELINE.md` / README，引用 `run.id`。

## 覆盖矩阵（镜像各 `eval.json`；实现状态：smoke、single、ref440257、concurrency、spec_stats、conformance、quality 已实现，报告层待续实现）

| 套件 | engine-llamaccp-avalon | engine-strata-rdna3 | engine-vllm-rocm |
|---|---|---|---|
| `smoke` | 适用 | 适用 | 适用 |
| `single`（已实现，流式） | 适用：`token_ids`（`/completion` SSE），统一口径 2K/4K/16K/32K×3 + 128K×1 | 适用：`text_exact` + 3 暗号检索（chat SSE + 精确编码 + 随机 nonce 头），同口径 | 适用：`token_ids`（`/v1/completions` SSE + `cache_salt` + `/metrics` 增量），同口径 |
| `ref440257`（已实现，能力/精度） | 适用：3 短文本 + 3 档 NIAH（4K/16K/32K）×2，`/apply-template`（thinking off）→ `/tokenize`（content 模式）取精确 token id → `/completion` 流式 + `cache_prompt=false` | 适用：3 短文本 + 3 档 NIAH（4K/16K/32K）×2，离线 tokenizer + chat template 精确编码，`/v1/chat/completions` 流式 | 适用：3 短文本 + 3 档 NIAH ×2，`/tokenize`（chat 模板、add_generation_prompt=true、thinking off）取精确 token id 后走 `/v1/completions` + `cache_salt` + `/metrics` 增量 |
| `concurrency`（已实现） | 适用：只测 `levels=[1,2]` × 16K prompt（上限 `limits.max_streams=2`，部署/重启自动同步 `parallel_slots`，运行前 `/props total_slots` 必须一致）；每流 timings + `id_slot` | **不适用**：Strata 暂不支持多流（当前仅单流/单 slot，多路请求排队串行），配置 `enabled=false` + reason（`engine-strata-rdna3/README.md` §特别注意事项、`strata-多流支持问题.md`） | 适用：只测 `levels=[1,2,4,8,16]` × 短/19K prompt（上限 `limits.max_streams=16`=`max_num_seqs`）；并发批不查 `/metrics`，仅客户端 e2e/ttft/wall + usage |
| `spec_stats`（已实现，vLLM） | 不单列：草稿统计随 `single` timings 产出（配置禁用） | 不单列：草稿统计随 `single`/`ref440257` timings 产出（配置禁用） | 适用：`/metrics` 逐请求增量，3 固定文本 prompts × 300 tok × 4 轮；预检探测指标名（兼容 `_total` 别名）与 `/version`；`run.engine.runtime` 记录版本/指标名/可用性 |
| `conformance`（已实现，独立类别） | 适用 2 项：`large_payload_multiturn`（6 轮 × 30K 字符、`max_tokens=8192`）、`multimodal_image`（mmproj 已启用）；其余 7 项记 `not_applicable` + 原因（无工具解析器/reasoning parser/视频样片等） | 适用 1 项：`large_payload_multiturn`（6 轮 × 30K 字符、`max_tokens=8192`）；其余 8 项记 `not_applicable` + 原因（无工具解析器/reasoning parser/视觉塔等） | 适用 8 项：`tool_schema_large`、`tool_call_parse`、`reasoning_effort_compat`、`reasoning_content_split`、`reasoning_stream_order`、`multimodal_image`、`multimodal_unsupported`、`large_payload_multiturn`（12 轮 × 30K 字符 + 6 工具、`max_tokens=64000/8192`）；`multimodal_video` 记 `not_applicable`（缺真实 MP4 样片，可配 `params.video_data_url` 启用）。仅 pass/fail，不参与排名 |
| `quality`（已实现，能力/精度） | 适用：4 类 56 题（instruction 20 / extract 12 / math 16 / longctx 8），`/apply-template`（thinking off）+ `/tokenize` 精确编码，`ignore_eos=false` 允许提前 EOS + `cache_prompt=false`；longctx 8K/32K 档经 `fit_exact` 精确编码 | 适用：同左负载；离线 tokenizer + chat template 精确编码；OpenAI chat 天然 EOS 停止（`ignore_eos` 不上线） | 适用：同左负载；`/tokenize`（chat 模板）精确 token id + `cache_salt` + `/metrics` 增量 |

> `eval.json` 的 `enabled=true` 只表示**该引擎适用**该套件，不代表公共 harness 已实现或已有标准结果
> （结果状态 `not_run` 由报告层表达）。

## 迁移状态（与旧资产的关系）

| 旧资产 | 现状 | 计划 |
|---|---|---|
| `engine-*/scripts/bench-*` + `test-bench-*` | 仍可用，继续作为当前入口 | 阶段 1-2 迁到 `eval/harness/` 后改为一行 shim 或更新文档 |
| `engine-strata-rdna3/benchmarks/results/` | 手工/旧脚本产出 | 阶段 3 结构性迁移到 `eval/results/engine-strata-rdna3/` |
| `engine-vllm-rocm/data/bench-*.{json,txt}` | 旧验证脚本/手工产出 | 阶段 3：json 可映射部分迁移；conc 文本表建议用新 harness 重跑留档 |
| `engine-llamaccp-avalon/benchmarks/A~H*.md` | 手写历史报告（原始 JSONL 未归档，H 报告字段与当前脚本已漂移） | 保留为 legacy 结论文档，不机械转换；需要标准结果时按快照配置复测补 run |
| 原 `probes/*.ps1` | vLLM 接口契约历史探针（大工具 schema / 超长多轮 / tool parser 调研；原脚本已清理） | **已收编为独立 `conformance` 类别**（`eval/harness/suites/conformance.py` + `adapters/conformance.py`，见 `SPEC.md` §6.6）；不进性能套件/不做跨引擎排名 |
| `engine-llamaccp-avalon/scripts/gen-baseline-table.py` | 从手写 Markdown 反向生成 HTML | 过渡工具；阶段 3 起由 `report.py` 以 `summary.json` 为数据源生成对照表 |
