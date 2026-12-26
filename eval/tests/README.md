# eval/tests/ — 公共评测层测试

> **当前状态（阶段 1，2026-12-25）：`test_smoke.py`（12 个用例）+ `test_single.py`（23 个用例）+ `test_ref440257.py`（10 个用例）+ `test_concurrency.py`（25 个用例）+ `test_spec_stats.py`（9 个用例）+ `test_conformance.py`（9 个用例）+ `test_quality.py`（51 个用例）+ `test_probe.py`（26 个用例）+ `test_resource_gate.py`（13 个用例）+ `test_split_execution.py`（12 个用例），共 190 个用例全部通过**。
> 测试只依赖 Python 标准库 + 本地假 HTTP 服务端，不连远端、不读真实 key。`test_resource_gate.py` 额外需要可用的 bash（Windows 上为 Git Bash/MSYS；找不到时整个模块跳过）。

## 运行

```bash
python -m unittest discover -s eval/tests -t . -v
```

## 已实现

### `test_smoke.py`（12 用例）

| 覆盖 |
|---|
| 三份 `engine-*/config/eval.json` 叠加 `baselines/<active>.json` 后能通过 `eval-config.schema.json` 校验，overlay 自身过 `eval-baseline.schema.json`；`enabled=false` 缺 `reason` 被拒；配置里列出的 smoke 检查名都有对应适配器方法；`engine_meta` 含 `quant`/`kv_dtype`（Avalon/vLLM 含 `speculative`） |
| 假服务端下 vLLM/Avalon/Strata 适配器全部检查通过；`chat`/`chat_stream` 负载中的引擎差异字段（`enable_thinking=false`、`stream_options`、`cache_prompt=false`） |
| 失败语义：health 503、models 空列表、chat 空 content、stream 未正常终止、tokenize 500、缺 key、auth 未返回 401、未知检查名 |
| Strata `/health` 的 `loaded` 语义；Avalon `/completion` 的 `tokens_predicted`/`timings.prompt_n` |
| `result.py` 写出后用 `summary.schema.json` / `request.schema.json` 逐行校验；结果文件不含 API key |
| `cli.py run-local` 本地进程内退出码（0 通过 / 2 检查失败 / 1 套件禁用） |

### `test_single.py`（23 用例）

| 覆盖 |
|---|
| Avalon 流式 `/completion`：SSE `data:` 分块（忽略 `:` ping、无 `[DONE]`）、最终块 `stop:true` + `timings`、`ttft_s`、`prompt_n/cache_n/predicted_n/prefill_ms/decode_ms` 指标与统计；两 trial 输入 token 序列不同；缺最终块/缺 timings/error 事件/cache 命中/长度不足均判失败 |
| vLLM 流式 `/v1/completions`：`stream_options.include_usage`、唯一 `cache_salt`、`ignore_eos`、`ttft_s`；`/metrics` 前后快照增量（含 metrics 延迟 0.15s 轮询等待，`client_wall_s` 不含轮询）；prefill/decode/草稿指标与 `mean_accept_len=1+accepted/draft_steps`；并发污染（count 增量=2）判失败；缺 usage、未终止、`cached_tokens!=0`、`prefill_kv_computed` 不符、长度不足均判失败；cached details 缺失时用 kv 验证；无 spec metrics 时省略草稿字段；`/metrics` 缺必需 prefill/decode 指标在 warmup 前即失败 |
| Strata 流式 `/v1/chat/completions` + monkeypatch 假精确编码器：`text_exact` 文本长度严格等于 target、每 trial 文本不同、`codes` 3 暗号入 prompt/出 content；`cache_prompt=false`、`enable_thinking=false`、`stream_options.include_usage`；timings/usage 指标与统计；`retrieval=none` 构造无暗号文本；cache 命中/缺暗号/缺 timings/未终止/长度不足/prompt 数不符均判失败（prompt 不符时 `no_cache_verified=False` 且 `protocol.no_cache.verified=False`）；nospec（无草稿字段）省略草稿指标 |
| 错误响应正文不泄漏：三引擎 HTTP 500 / 非 SSE 的 200 响应、vLLM `/metrics` 非 200 只记录状态、Content-Type 与字节数（或服务端 JSON error 对象），不把响应正文写入 `requests.jsonl`；`summary.run.engine` 含 SPEC §5.6 元数据（`quant`/`kv_dtype`/`speculative`/`profile`/`max_context`）；vLLM `check_metrics` 使用 `endpoint.metrics_path` |
| 预检：`token_ids`+`codes`、`max(tokens)+npredict > max_context`、重复 case 名、适配器能力不匹配、缺 key 均在发请求前报错；warmup 失败中止且只发 warmup 请求；`warmup=false` 跳过预热 |
| 采样器集成：用临时 sysfs/meminfo 文件验证基线/峰值/最小值、逐卡 `vram_cards` 写入行，stats 含 `vram_peak_gib`/`vram_total_gib`/`mem_avail_min_gib`/`vram_before_gib`/`vram_peak_delta_gib`/`mem_avail_before_gib`/`mem_avail_drop_gib`；双卡动态变化验证逐卡峰值、基线、`metrics.resource_stat_value` 增量与缺失返回 `None` |
| `cli.py run-local --suite single` 退出码（0 通过 / 2 断言失败且结果落盘 / 1 预热失败不落盘 / 1 已有非空输出目录被拒绝且旧结果不变）；写出结果逐行通过 schema 校验且不含 API key |
| `metrics.py` 公式/舍入/聚合、Prometheus 解析（标签、时间戳、NaN/Inf、`parse_prometheus_labelled` 标签求和与 `prometheus_positions` 分位解析）；`prompts.py` 随机 token 范围与 seed 确定性、`trial_seed`、`build_exact_text` 精确长度与暗号 |
| vLLM `runtime` 元数据：`/version` 记录 `engine_version`、`spec_decode.available/source=metrics/reason` 与各指标实际名；缺草稿计数器时省略草稿字段并标 `available=false`；草稿不变式（`predicted_n − accepted − Δdrafts ∈ [-2,2]`）失配报 `spec_decode invariant mismatch` |

### `test_ref440257.py`（10 用例）

| 覆盖 |
|---|
| `prompts.py` 公共常量：`REF_SHORT` 3 任务、`REF_NIAH` 3 档（3090/12298/24574）与校验串 `RDNA3-W7900D-<label>`、`build_niah_text` 精确长度/校验串唯一/trial 去重/过短报错、`REF440257_REFERENCE` |
| vLLM 完整链路（假服务端 `/tokenize` + `/v1/completions` + `/metrics`）：`text_exact` 经 `/tokenize`（`messages` + `enable_thinking=false`）得到精确 token id 后发送；6 个 case 中短文本 3 类 + 小 NIAH 档在 2 轮下全部通过；`reference`/`protocol`/`runtime` 元数据、逐行资源/草稿/`true_decode_steps`、stats（prefill/decode/draft/mean_accept_len）与 schema 校验 |
| vLLM 检索失败：仅 NIAH 行 `retrieval_pass=false`（错误含缺失校验串），短文本仍通过；`checks.failed=["niah-4K/r0"]`、该 case stats 为空 |
| Strata 完整链路（假编码器 + 假服务端）：离线计数精确长度、`/v1/chat/completions` 请求体（`cache_prompt=false`、`enable_thinking=false`）、NIAH 校验串落入 prompt 与回答、timings 指标与 stats 汇总、schema 校验 |
| CLI `run-local --suite ref440257` 正常分发并写结果（退出 0，stdout `[PASS] niah-4K-r0`） |
| Avalon 完整链路（假服务端 `/apply-template` + content 模式 `/tokenize` + `/completion` 流式）：thinking off 模板、精确 token id、`cache_prompt=false`、timings/draft/stats/schema 校验全通过 |
| Avalon 检索失败与预检失败：仅 NIAH 行 `retrieval_pass=false`；缺 `chat_template`、`/apply-template` 500、`/tokenize` 500 均显式报错 |
| CLI `run-local --suite ref440257` Avalon 分发；能力/配置校验：未声明 `text_exact` 时报 `does not support the ref440257 suite`；`npredict=0` 与 `max(NIAH target)+npredict > limits.max_context` 在发请求前报错 |

### `test_concurrency.py`（25 用例）

| 覆盖 |
|---|
| 仓库 `eval.json` + 基线 overlay 的并发配置：Avalon 基线 H（`levels=[1,2]`/`max_streams=2`/profile `2slot`）与 B（`levels=[1]`/`max_streams=1`/profile `1slot`）除基线字段外逐字段相同、`active` 与 `_provenance.baseline` 一致；vLLM `levels=[1,2,4,8,16]`/`max_streams=16`；Strata `enabled=false` + `reason` 含「多流」；合并结果过 schema 校验；经 `load_engine_config` 验证 `prompt_mode="token_ids"` 合法、其他值被 schema 拒绝、`roles[].npredict` 省略时默认取套件值 |
| `sync-eval-config.py`：按 `llm.conf` 的 (ctx_size, parallel_slots) 指纹唯一命中 overlay（只改 `max_streams` 一行、保留内联格式、写 `active`、二次运行幂等）；指纹无匹配/多份匹配/`max_context` 与 `ctx_size//slots` 不符/非法 conf 值均非零退出且不改文件；`parallel_slots=auto` 告警不改写；仓库现状（`llm.conf` ↔ `active` ↔ overlay 指纹）自证一致 |
| `_parse_suite_config`：只生成配置定义的档位（`levels × prompt_tokens` 笛卡尔积）、`prompt_tokens=0 → 50`、默认 `npredict=256`/`repeats=1`、`roles` 展开（标签/role/params/context 校验）；重复/非法/超 `max_streams`/超 `max_context`/`prompt_mode` 非 `token_ids` 等均报错 |
| Avalon：仅测 `[1,2]` 两档（行序 N 条 request + 1 条 batch-summary）；`timings`/`prefill_tok_s`/`decode_tok_s` 指标、`slot_ids`（每批落在不同 slot）、批 `ok`/`wall_s`/`aggregate_*`/`latency_*`、stats 仅含通过批；每流 prompt 不同；`repeats=2` + 服务端延迟下 `max_active>=2`（barrier 真并发）且每批 `slot_ids` 为 `{0,1}` |
| Avalon 预检/上限：`/props total_slots` 与 `limits.max_streams` 漂移拒绝且不发生成请求；缺 `total_slots` 报错；`/props` HTTP 500 不泄漏响应正文；档位超过 `limits.max_streams` 在发任何请求前报错 |
| Avalon 失败模式：HTTP 500、非 SSE、cache 命中、输出不足、缺 timings、缺最终 `stop=true`；单流失败（按 seed 精确命中某一流）→ batch `ok=1/2`、`checks.failed=["N2-p64/r0"]`、整批不进 stats；错误不泄漏响应正文；prompt 构造中途失败 → 整批 0/2 失败、`wall_s=0`、`slot_ids=null` 且不发出任何流式请求（不启动 barrier 线程） |
| vLLM：并发流式 `/v1/completions`（`include_usage`、每流唯一 `cache_salt`、`ignore_eos`、`temperature=0`/`seed=42`），全程零 `GET /metrics`/`/props`；每流仅客户端 `e2e_tok_s`/`ttft_s`/`client_wall_s`（prefill/decode/draft 为 null）；`cached_tokens==0` 无缓存验证；批 `aggregate_*`/`latency_*`、stats 不含 prefill/decode/draft；服务端延迟下 `max_active>=2` |
| vLLM 失败模式：HTTP 500、非 SSE、`cached_tokens!=0`、`prompt_tokens_details` 缺失（`no_cache_verified=null` → `exact_input_pass` 失败）、输出不足、缺 usage、未终止；单流失败 → `ok=1/2`；失败路径同样无 `GET /metrics` |
| Strata：禁用配置被 CLI 拒绝（退出 1，stderr 含原因，不产生结果目录）；强制 `enabled=true` 时 `validate_concurrency_config`/CLI 均在发请求前报 `does not support the concurrency suite` |
| CLI `run-local --suite concurrency`：通过退出 0（stdout 打印 `[PASS] <case>-r<trial> batch streams=N ok=N/N` 与 checks 汇总）；断言失败退出 2 且结果落盘、`checks.failed` 列出失败批；非空输出目录退出 1；warmup 失败退出 1 且不建结果目录（只发 1 次非流式 warmup 请求）；结果逐行通过 schema 校验且不含 API key |
| 并发采样器集成：临时 sysfs/meminfo 文件 → `vram_before_bytes`/`vram_peak_bytes`/`vram_total_bytes`/`vram_cards`/`mem_available_before_bytes`/`mem_available_min_bytes` 写入每条流 request 行、batch-summary 行不含显存字段、case stats 含 7 个资源 stats 字段（`n`=流数） |
| `sync-eval-config.py`：`parallel_slots=4` 只更新 `limits.max_streams`（`max_context`/`suites`/`engine_meta` 不变、LF 行尾），重复执行为 no-op；`parallel_slots=auto` 告警不改写；`0`/非法/缺失键退出 1 不改写；部署脚本（`lib.sh`/`05-install-service.sh`/`start-once.sh`/`restart-service.sh`）已接线 |
| `metrics.py` 新增并发指标舍入位数与 `CONCURRENCY_BATCH_FIELDS`；`prompts.py` `SHORT_PROMPT_TOKENS=50`、`concurrency_seed` 唯一性；适配器并发能力声明（Strata 拒绝，Avalon/vLLM 仅接受 `token_ids`） |

### `test_spec_stats.py`（9 用例）

| 覆盖 |
|---|
| `SpecStatsFakeServer` 下 4 轮 × 3 prompt × 串行 `/v1/completions` 文本 prompt：每轮聚合一行 request、`case=spec`、`draft_pos_accept` 逐位置（Σpos/draft_steps）、`mean_accept_len`/`draft_accept_rate` 与 `timings` 同口径、stats 汇总与 checks 全通过；结果逐行通过 schema 校验且不含 key |
| 资源峰值采样：临时 sysfs/meminfo 文件 → 每轮行基线/峰值/`vram_cards`/内存字段，stats 含 7 个资源字段（`n`=轮数） |
| 指标别名：兼容不带 `_total` 后缀的 `spec_decode_num_*` 计数器名；`runtime.spec_decode.metrics` 记录实际名 |
| 懒注册计数器：首探查缺失时发一次不计分 warmup 再探查，成功则继续 |
| 缺草稿计数器：预检失败退出 1，报 `spec_stats unavailable: <缺失指标名> (vLLM <version>)`，不发送任何计分请求 |
| 不变式失配：`predicted_n − accepted − Δdrafts` 超差时该轮失败并记 `spec_decode invariant mismatch` |
| 能力与配置校验：Avalon 强制 `source=timings` 报 `does not support spec_stats`；`prompts=4` 等越界配置在发请求前报错 |
| CLI `run-local --suite spec_stats` 正常分发并写结果 |
| `metrics.py` `parse_prometheus_labelled`（带/不带标签、多位置标签求和）与 `prometheus_positions`（`position="i"` 解析） |

### `test_conformance.py`（9 用例）

| 覆盖 |
|---|
| 三份 `engine-*/config/eval.json` 的 `conformance` 配置通过 schema 校验；`checks ∪ not_applicable` 覆盖 9 类检查目录；`suites/conformance.py` 与 `adapters/conformance.py` 由本地 harness 直接加载 |
| `parse_suite_config` 拒绝：空/未知/重复 check、`checks` 与 `not_applicable` 重叠、未知/空原因、`multimodal_video` 缺 `video_data_url`、超大载荷估算超 `limits.max_context`、非法参数 |
| 适配器能力不匹配（Strata 强制 `tool_call_parse`）与套件禁用在发请求前报错且不产生结果目录 |
| vLLM 全 8 项检查通过：工具 schema 大载荷（31 工具、>100 KB）、`tool_call_parse`、`reasoning_effort` 接受/拒绝、推理分离、SSE 思考顺序、图片/不支持附件、12 轮 × 30K + 6 工具 + `max_tokens=64000/8192`；`summary.run.category=conformance`、`stats={}`、`protocol.metric_source={}`、无耗时/吞吐字段、行内 `contract` 证据、无 API key 泄漏 |
| 失败语义：HTTP 400、无 `tool_calls`、非法 `tool_calls` 参数、缺 `reasoning_content`、`<think>` 泄漏、思考 delta 迟到、`reasoning_effort` 未拒绝、附件未拒绝、大载荷某档 400；单项失败不中断后续检查，退出 2 且结果落盘、`checks.failed` 列出失败项 |
| `multimodal_video` 配置 `video_data_url` 后通过；Avalon（2 项）与 Strata（1 项）引擎专属检查通过且 `not_applicable` 原因随结果落盘 |

### `test_quality.py`（51 用例）

| 覆盖 |
|---|
| 判分器单测：12 个构造器（词数英/中、关键词包含/排除、语言、JSON 键类型、开头语、答案 token/int/date/one-of）黄金样例通过 + 变异样本失败 + 边界（空文本、缺标记、多行答案取最后一行等）；`grade_case` 只返回可序列化行（判分 callable 不落盘） |
| 题库结构：题数 20/12/16/8、目录顺序（instruction→extract→math→longctx）、case id 唯一、种子推导确定性（同种子同文本同答案、异种子异实例）、T3 百分比族整除保证（p∈{10,20,25,50} 整除 100，m·p/100 恰为整数答案）、`build_cases` 子集保序/拒绝未知或空选择 |
| longctx：`mock.patch.object(quality_longctx, "QUALITY_LONGCTX", SMALL_LONGCTX)` 缩小档位；`fit_exact` 精确 token 数、事实内容按种子生成并按段落位置（1/4、1/2、3/4 处）散布嵌入、目标不符拒绝、contradiction 族一致性分支 |
| 配置解析：`repeats`/`tasks` 合法性（含重复 task、非列表 tasks）、`limits.max_context` 始终要求、longctx 最大档目标 + npredict 超 `max_context` 拒绝；适配器能力校验（三引擎均声明 `text_exact`；未声明时 `validate_quality_config` 报 `does not support the quality suite`） |
| `_evaluate_checks` 分支：exact_input（sent/prompt_n/usage/no_cache/longctx target）、output_length（上限 + usage 一致）、retrieval 各失败路径与全通过 |
| 端到端机制（三引擎假服务端完整 quality 流）：请求体 `ignore_eos=false`/npredict/temperature=0/seed=42（Strata 请求体不含 `ignore_eos`）、行数、summary+每行 request schema 自校验、行内 `quality` 证据结构（无 `test` callable、无响应正文、无密钥泄漏）、`protocol` 无 npredict、无 `run.category`；假服务端返回固定文本判分必不通过，故只断言结构不断言 `passed=True` |

### `test_probe.py`（26 用例）

| 覆盖 |
|---|
| `redact_args` 脱敏：内联敏感值（`--api-key <hex>`）打码为 `***`、`--flag=value` 形态、其它敏感 flag（token/secret/password/credential）、≥24 位 hex 独立 token 兜底 `***hex***`、短 hex 与普通 token 保留、`--api-key-file <路径>` 路径形态不脱敏 |
| `collect` 证据采集（假 `/proc`+`/sys` 树注入 `root`）：逐卡显存跳过 connector/坏卡、meminfo kB→字节、进程 status、smaps_rollup、smaps 按映射聚合、cmdline NUL→空格、find_pids 子串匹配与缺目录、进程显存 fdinfo KiB→字节（多 fd 取最大）、无 renderD fd 时 `process_vram=null`；完整证据键全集、内联 key 打码、进程缺失仍返回键全集、空 root 全缺失报错 |
| `check_deployment_probe` 接线（mock 注入假树 root）：假树下通过且行内带 `probe`、进程缺失时失败但仍附证据且 `error` 说明原因、缺 `process_pattern` 配置即 fail、`probe` 在 `ALLOWED_ROW_FIELDS`、经 `run_smoke` 端到端行通过 request schema 校验且不含密钥 |
| fdinfo 解析单测无需 symlink；进程显存经 renderD symlink 的用例在无 symlink 特权（Windows 未开开发者模式）时跳过 |

### `test_resource_gate.py`（13 用例）

| 覆盖 |
|---|
| 共享闸门 `scripts/resource-gate.sh`：source 仅定义函数无输出；阈值满足通过、显存/内存不足拒绝并说明原因；阈值缺失/非法 fail-closed；无参时用 `MIN_FREE_VRAM_GIB`/`MIN_FREE_RAM_GIB` 环境变量；读不到显存/内存 fail-closed |
| 自检模式：直接执行无参打印当前空闲资源（含 `(MemAvailable)`）、单参为用法错误退出 2 |
| 注入流形态（与 lib.sh 远端 `bash -s` 一致）：`RESOURCE_GATE_LIB_ONLY=1` 标记 + 闸门全文 + 调用行真实执行（非 echo），定义出可用函数且自检不触发；闸门文件无尾换行时仍可解析 |
| bash 发现：Windows 上探测候选并验证 `uname -s` 为 MSYS 系（Git Bash）；无可用 bash 时整个模块跳过 |

### `test_split_execution.py`（12 用例）

| 覆盖 |
|---|
| `runtime` 上下文（api_key 仅内存、reset 清空、hostname 目标机覆盖、未知字段拒绝）；`resolve_client_base_url` 显式/派生 |
| `RemoteSampleFeed`（假 SSH 进程输出 JSONL 流、window 切片、request_sample）与注入 `sampler.py` 独立可执行性 |
| `ResourceSampler` 通过 runtime feed 产出基线/峰值/逐卡结果与既有 5 套件接口完全兼容 |
| `check_deployment_probe` 使用 runtime.probe_collector（不读本地 /proc）；本地 preflight 缺依赖时输出可执行安装/配置提示 |
| **CLI 只有本地执行**：`--mode remote` / `--keep-remote` / `--timeout` 均被拒绝；无 `build_upload_tar` 等上传 helper；`run` 始终分发到本地拆分执行；三份 `eval.json` 无 `remote.python` |

## 备注

- `test_single.py` 的共享假服务端已补充 `/tokenize`（按字符数返回 tokens 并关联 `RDNA3-W7900D-*` 校验串）与 Strata/vLLM 回答携带 NIAH 校验串，供 `test_ref440257.py` 复用；
- `test_quality.py` 的 vLLM 机制测试设 `state["vllm"]["spec"] = False` 关闭假服务端投机计数：假计数固定（draft_steps=4/accepted=3，不随 npredict 缩放），quality 的 npredict=256 会触发 vLLM 适配器 spec 不变式校验；质量评分不依赖投机指标，真实引擎计数随生成长度缩放、无此问题（不改共享假服务端，避免影响 ref440257 对草稿指标的既有断言）；
- `ref440257` 与 `quality` 套件的 Avalon 真实测已跑通入库（见 `eval/results/engine-llamaccp-avalon/`）；Strata/vLLM 待服务可达后补跑。

约定：

- 原 `engine-*/scripts/test-*.py` 在旧脚本迁移完成前保持不动；迁移后要么删除、要么改调公共测试。
