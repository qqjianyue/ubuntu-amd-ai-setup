# 评测口径规范（SPEC）— llm-eval/v1

> 状态：**阶段 0 定稿，阶段 1 进行中（2026-12-25）**。公共评测脚本 `eval/harness/` 已实现 `smoke`、
> `single`（三引擎统一流式）、`conformance`（接口契约独立类别，引擎专属 pass/fail；见 §6.6）、
> `concurrency`（Avalon / vLLM 适用；Strata 暂不支持多流，配置 `enabled=false`）、
> `ref440257`（短文本 3 类 + NIAH 3 档；三引擎均适用：Avalon `/apply-template` + `/tokenize`、Strata 离线 tokenizer + chat template、
> vLLM `/tokenize` chat 模板 + 精确 token id，均为 `text_exact`）与 `spec_stats`（vLLM metrics 来源：3 固定 prompt × 300 tok ×
> 4 轮；Avalon/Strata 配置 `enabled=false`，草稿统计随 `single`/`ref440257` timings 产出）。vLLM 适配器在运行前探测
> `/version` 与 spec_decode 指标名（兼容 `_total` 别名），校验 `Δnum_drafts_total` 不变式并写入
> `summary.run.engine.runtime`。资源峰值采样由公共 `ResourceSampler` 采集（采样起点的显存/主机内存基线、整窗峰值与
> 最小值、逐卡 `vram_cards`）；基线/增量与逐卡均为只增可选字段，规范仍为 `llm-eval/v1`。
> 本文件是唯一口径真源，旧脚本 `engine-*/scripts/bench-*` 作为历史实现保留。
> 规范版本：`llm-eval/v1`。任何字段/公式变更都必须同步升版本并更新本文件。

## 1. 目的与范围

本规范定义三件事：

1. **测什么**：标准评测套件（suite）与每个套件的负载、断言、参数；
2. **怎么量**：指标名称/公式、统计口径、无缓存与可比性约束；
3. **结果长什么样**：标准结果目录、`summary.json` / `requests.jsonl` 字段与取值。

套件按目的分三类（报告/覆盖矩阵按类展示，不混排名）：

- **性能基准**：`smoke`（连通性/协议可用性检查）、`single`、`concurrency`、`spec_stats`——固定负载的吞吐/延迟/资源；
- **能力/精度**：`ref440257`、`quality`——主判通过率/能力表现。`ref440257` 为固定负载复刻
  （主判 `exact_input_pass`/`output_length_pass`/`retrieval_pass`，其 timings 与资源指标作为固定负载参考，
  不与性能套件合并排名）；`quality` 为自建确定性任务题库（指令遵循/结构化抽取/数学应用/长上下文理解，§6.7），
  主判任务级通过率（由 `cases[].checks.passed/total` 汇总），timings 与资源指标同样仅作参考；
- **接口契约（conformance）**：`conformance`——引擎专属接口契约验收（工具 schema、推理分离、多模态、
  超大载荷），只判 pass/fail 并记录结构证据，不做性能统计、不做跨引擎排名；由早期 HTTP 探针脚本收编而来（原脚本已清理，能力全部落在本套件）。

不在本规范范围内（保持独立）：

- 深度工具规划正确性、多模态（图像/视频）理解准确率等**开放式能力质量**验收——按各引擎文档手工或脚本化，不进标准套件；
  确定性自建质量任务（指令遵循/结构化抽取/数学应用/长上下文检索）由 `quality` 套件覆盖（§6.7）；
  `conformance` 只验协议与字段契约是否成立，不评模型能力优劣；
- 部署流水线与崩溃取证（`core-dump.sh` 等）——属运维资产。

## 2. 目录与文件约定

```
eval/
├── SPEC.md                  ← 本文件（口径真源）
├── README.md                ← 使用入口与目录索引
├── schema/
│   ├── eval-config.schema.json   # 引擎能力配置基座 engine-*/config/eval.json 的 schema
│   ├── eval-baseline.schema.json # 部署基线 overlay engine-*/config/baselines/<name>.json 的 schema
│   ├── summary.schema.json       # 标准结果 summary.json 的 schema
│   └── request.schema.json       # requests.jsonl 每行（JSONL）的 schema
├── harness/                 ← 标准评测脚本（含 runtime.py 上下文、remote_exec.py 远端采集；见 harness/README.md）
├── tests/                   ← 公共层假服务端单测（smoke/single/concurrency/指标/prompt/适配器/schema 校验）
└── results/                 ← 标准结果库（布局见 §8.1）
```

每引擎的**能力配置**位于 `engine-*/config/eval.json`（声明式，不放代码）；协议适配器在
`eval/harness/adapters/`（按协议族，不放在引擎目录）。

**部署基线分层**（2026-12-25 起）。同一引擎用不同 `llm.conf`（ctx_size / parallel_slots 等）跑出来的数字
不可混表，因此配置拆成两层：

| 层 | 文件 | 内容 |
|---|---|---|
| 基座 | `engine-*/config/eval.json` | 与基线无关：`engine` / `adapter` / `endpoint` / `engine_meta`（quant/kv_dtype/speculative）/ `suites.<x>.enabled|checks|repeats|npredict|cases 的测量参数`。**不含** `limits` 与 `engine_meta.profile` |
| 基线 | `engine-*/config/baselines/<name>.json` | 只含随部署变化的字段：`engine_meta.profile`、`limits.max_context`/`max_streams`、`suites.concurrency.levels`、必要时 `suites.single.cases`；并用 `llm_conf`（`file`/`ctx_size`/`parallel_slots`）登记该基线对应的启动配置指纹 |

- `config/baselines/active` 指向当前活动基线；`load_engine_config(path, baseline)` 深合并基座与
  `baselines/<name>.json` 后按 `eval-config.schema.json` 校验（基座单文件不是完整配置）。
  `run --baseline <name>` / `run-local --baseline <name>` 可显式覆盖。
- overlay 的 schema 是 `eval/schema/eval-baseline.schema.json`（`llm-eval-baseline/v1`）。
- 不变量（测试与同步脚本都校验）：`limits.max_context == 单请求可达上下文`（非 unified 为
  `llm_conf.ctx_size // llm_conf.parallel_slots`，`kv_unified=1` 时为 `llm_conf.ctx_size`）、
  `limits.max_streams == llm_conf.parallel_slots`、`max(levels) <= max_streams`。
- 一句话"哪个数字来自哪份配置"由 `summary.run.engine.config_ref`
  （形如 `engine-llamaccp-avalon/config/eval.json#baselines/B.json`）与 `summary.run.engine.baseline` 固定。
- **指纹不只 ctx/slots**（2026-12-25 起）：同一 `(ctx_size, parallel_slots)` 可以派生出多份基线，
  所以 `llm_conf` 还可声明 `kv_unified`（0/1）与 `cache_ram`（MiB）参与匹配；overlay 声明了哪些键就比哪些键，
  `scripts/sync-eval-config.py` 按此选唯一 overlay（Avalon 例：H = 524288/2/非 unified/cache_ram 16384，
  I = 524288/2/-kvu/cache_ram 0）。
- **KV 共享池的上下文口径**：`kv_unified=1` 时上游 `n_ctx_seq = n_ctx`（单请求可吃满整池），
  但池总量不变；因此 `limits.max_context` 记成 `ctx_size` 本身（= 单请求物理上限），
  非 unified 才记 `ctx_size // parallel_slots`。跨基线对比仍靠固定用例（如 128K），
  不靠 `max_context` 数字相同。
  ⚠️ 池宽还受后端 kernel 限制：Avalon 的 QSA tiles 位图上限 `qsa_tiles_max_kv = 480 << 10 = 491520`
  （`ggml/src/ggml-cuda/qsa-select.cu:89/377`），`ctx_size` 超过它会进程 abort —— 这就是基准 I
  从 524288 收到 393216 的原因（2026-12-26）。

## 3. 术语

| 术语 | 含义 |
|---|---|
| suite（套件） | 一类标准评测：`smoke` / `single` / `ref440257` / `concurrency` / `spec_stats` / `conformance` / `quality` |
| category（类别） | 套件所属用途：`performance`（性能基准）/ `capability`（能力精度）/ `conformance`（接口契约）；报告按类展示，不混排名 |
| run（一次结果） | 一个引擎用某份配置跑一个套件的一整套结果，对应 `eval/results/<engine>/<run-id>/` |
| case / cell | 套件内的一个档位（如 `4K`、`128K`、`N=16 × 19K`） |
| trial | 同一 case 的一次请求（或一轮并发批）；统计时逐 trial 记录、聚合到 case |
| 试次轮次 | 配置里的 `repeats`；单流默认 3，ref440257 默认 2，并发默认 1，quality 默认 1 |
| `not_applicable` | 该引擎**不适用**某套件（配置 `enabled=false` + `reason`），不是失败 |

## 4. 指标定义（canonical）

所有标准指标使用下表的字段名与单位。**不得把一个指标的不同口径塞进同一列比较**。

| 指标字段 | 单位 | 定义 / 公式 | 来源优先级 |
|---|---|---|---|
| `prefill_tok_s` | tok/s | `prompt_n / prefill_s`（服务端 timings 优先；否则用 `/metrics` 的 prefill time 或客户端 TTFT 近似，并标来源） | timings > metrics > client |
| `decode_tok_s` | tok/s | `predicted_n / decode_s`（含投机命中 token，即"出字速度"口径）。**只有服务端给出 decode 段计时（timings 或 `/metrics`）时才报告**；两者皆无时省略本指标，用 `e2e_tok_s` 表达端到端速度，不得用客户端端到端结果冒充 decode。vLLM `/metrics` 的 `request_decode_time_seconds` 从首 token 到末 token（不含首 token 生成），256 token 时 `predicted_n/decode_s` 较逐输出 token 口径高约 0.4% | timings > metrics |
| `decode_step_tok_s` | step/s | `max(predicted_n − draft_n_accepted, 0) / decode_s`（真实主模型前向步速）；需要 decode 段计时 + 草稿字段，二者缺一即省略。vLLM 由 `metrics` 的 decode 时间与 `Δaccepted` 换算（来源标 `derived`） | timings / metrics(derived) |
| `e2e_tok_s` | tok/s | `completion_tokens / client_wall_s`（含 prefill 与 HTTP 开销）；**禁止与 `decode_tok_s` 混列** | client |
| `ttft_s` | s | 流式请求从发出到首个内容/推理 delta 到达的时间（客户端） | client |
| `client_wall_s` | s | 客户端端到端墙钟（含排空流） | client |
| `draft_accept_rate` | 0–1 | **统一为 token 级**：被接受的草稿 token 数 / 草稿 token 总数（不含目标模型每步必出的 1 个）。timings 引擎（Avalon/Strata）= `draft_n_accepted / draft_n`（`draft_n` 是草稿 token 总数，不是草稿步数）；vLLM `/metrics` = `Δspec_decode_num_accepted_tokens_total / Δspec_decode_num_draft_tokens_total`。无草稿则省略。**各引擎口径相同，但采集来源不同（必须标注 `metric_source`）；跨引擎对比还要求同模型、同草稿数 k**——k 不同时全位置混合的平均接受率会因深位被稀释，不可直接比较 | timings / metrics |
| `mean_accept_len` | tok/step | 每步平均产出 token 数（含目标模型必出 1 个），**统一口径**：`1 + accepted / draft_steps`，当 `predicted_n = draft_steps + accepted` 时等价于 `predicted_n / (predicted_n − accepted)`。timings 引擎未直接给步数，用 `draft_steps = true_decode_steps = predicted_n − draft_n_accepted`；vLLM 用 `Δspec_decode_num_drafts_total`，并以不变式 `predicted_n − accepted − Δdrafts ∈ [-2, 2]` 交叉校验（首个输出 token 由 prefill 步产生、末步截断；超出即判失败，见 §6.2/§6.5）。不要与 `draft_accept_rate` 混用 | timings / metrics |
| `draft_pos_accept` | 0–1[] | 各草稿位置接受率：`第 i 位被接受的草稿 token 数 / 草稿步数`（vLLM `Δspec_decode_num_accepted_tokens_per_pos_total{position=i} / Δspec_decode_num_drafts_total`）；**仅 vLLM 提供**，timings 引擎无此明细则省略（不得由聚合值反推） | metrics（仅 vLLM） |
| `vram_peak_gib` | GiB | 请求期间 `/sys/class/drm/card*/device/mem_info_vram_used` 采样最大值（取最大卡） | sampler |
| `vram_total_gib` | GiB | 同源 `mem_info_vram_total` | sampler |
| `mem_avail_min_gib` | GiB | 请求期间 `/proc/meminfo MemAvailable` 采样最小值 | sampler |
| `vram_before_gib` | GiB | 采样起点（请求/批/轮开始前首点）`mem_info_vram_used`（取最大卡），即请求前基线 | sampler |
| `vram_peak_delta_gib` | GiB | 峰值相对基线的增量：`(vram_peak_bytes − vram_before_bytes) / 2^30`（≥0；首点计入峰值，缺基线省略） | sampler（derived） |
| `mem_avail_before_gib` | GiB | 采样起点 `/proc/meminfo MemAvailable`（请求前主机可用内存基线） | sampler |
| `mem_avail_drop_gib` | GiB | 可用内存最大降幅：`(mem_available_before_bytes − mem_available_min_bytes) / 2^30`（≥0；缺基线省略） | sampler（derived） |
| `aggregate_tok_s` | tok/s | 并发批：所有流 completion tokens 总和 / 批墙钟 | client + usage |
| `aggregate_prefill_tok_s` | tok/s | 并发批：所有流 prefill tokens 总和 / 批墙钟（仅作参考，服务端计时不可得时等价于 `aggregate_tok_s` 的 prefill 部分） | client + usage |
| `per_stream_tok_s` | tok/s | 并发批：`aggregate_tok_s / N` | derived |
| `latency_mean_s` / `latency_max_s` | s | 并发批：单流请求端到端延迟的均值/最大值 | client |

`ok`（`"ok/N"`，成功请求数/总数）只出现在 `requests.jsonl` 的 `batch-summary` 行，不进 `summary.json` 的 `stats`
（`summary.json` 用 `cases[].checks.passed/total` 表达）。

**舍入约定**（写入结果前统一）：tok/s 类保留 1 位小数（decode 可 2 位）；`*_s` 保留 3 位；
接受率/比例保留 4 位小数（`0–1` 的小数，不是百分数）；GiB 保留 2 位；`*_ms` 整数。
原始字节/毫秒字段（`vram_peak_bytes` 等）在 `requests.jsonl` 中保留整数，不四舍五入。
资源字段说明：`vram_peak_bytes`/`vram_total_bytes`/`vram_before_bytes`/`mem_available_*_bytes` 为跨卡聚合后的最大已用/总量与
起始/最小可用内存；逐卡明细在 `vram_cards`（`{card: {before_bytes, peak_bytes, total_bytes}}`，仅 `requests.jsonl` 行，
不进 `stats`；缺失卡为 `null`）。基线与峰值/最小值来自同一次采样的首点与整窗（`ResourceSampler` 0.5 s 间隔）。

## 5. 统一协议规则

### 5.1 预热（warmup）

- 任何套件开测前必须发一次**不计入结果**的短请求（`warmup: true`），等待完成；目的：触发 Triton/JIT、图捕获、首次分配。
  **例外：`smoke` 不做预热**（见 §6.1，`protocol.warmup=false`；其首个 `chat` 本身即最小生成探测）。
- warmup 参数固定：短 prompt（约 128 token 以内）+ `npredict ≤ 128`；结果中不得出现 warmup 行。
- 服务重启后未 warmup 的数据视为无效（vLLM 首次请求会被 JIT 拖低，Strata 已有此约定）。

### 5.2 生成参数与统计

- 生成参数：`temperature=0`、固定 `seed`（默认 `42`；`single` 的 `token_ids` 模式每 trial 使用不同 seed 构造不同输入，见 §5.3）、
  `max_tokens = npredict`、非思考（`enable_thinking=false` / `chat_template_kwargs` 等价开关，引擎支持时）。
- 生成长度必须打满 `npredict`（支持 `ignore_eos` 的引擎开启；否则断言 `completion_tokens == npredict`）。
- **统计口径**：逐 trial 记录原始值；聚合到 case **以中位数（median）为主值**，同时给出
  `min`、`max`、`mean`、`n`（有效 trial 数，失败的 trial 不计入并单独记入 failed）。
  `summary.json` 的每个指标统一为 `{ "median": ..., "min": ..., "max": ..., "mean": ..., "n": ... }`。
- 失败的 trial（HTTP 错误、断言失败、超时）记入 `requests.jsonl`（`error` 非空）和 `checks.failed`，
  不进入统计分布；一个 case 只要有失败 trial，`checks.passed < checks.total`，run 级 `checks.passed=false`。

### 5.3 prompt 构造模式（`prompt_mode`）

| 模式 | 定义 | 能测检索/精度 | 说明 |
|---|---|---|---|
| `token_ids` | 请求体直接携带 token id 数组（跳过 tokenizer/chat template），长度严格等于 target；每 trial 用不同随机 seed 产生高熵 token 序列 | 否 | 无缓存最严格（无公共前缀）；Avalon `/completion`、vLLM `/v1/completions` 支持；`retrieval` 必须为 `none` |
| `text_exact` | 离线用**服务端同款 tokenizer + chat template** 编码文本，使服务端实际评估的 prompt token 数严格等于 target；每 trial 文本不同（trial 标记） | 是（可埋校验码） | Strata `audit` 现有做法；断言 `usage.prompt_tokens == prompt_n == target` |
| `none` | 不构造固定输入（`smoke` 等无固定负载的套件） | 否 | 仅用于 `smoke`；`summary.protocol.prompt_mode` 允许取值 |
| `est` | 文本估算长度（如按句数 × 固定 token 数） | 否 | **仅兼容历史，不得写入标准结果**；结果 schema 不收录该取值 |

- `retrieval: "codes"`（仅 `text_exact` 可用）：文本中埋入 3 个醒目的唯一暗号（默认 `ALPHA-7391` /
  `BRAVO-2846` / `CHARLIE-6158`，分别放在文档开头/中间/结尾），要求回答按顺序复述；断言（§5.5）为 3 个暗号全部出现在回答中才 `retrieval_pass=true`（不单独校验出现顺序）。
- 措辞避免“secret / password”等触发模型拒答的字样（沿用 Strata 现有实现口径）。

### 5.4 无缓存（冷输入）约束

每个 trial 必须满足其一并记录到 `protocol.no_cache = { "method": ..., "verified": true|false }`：

| 引擎 | 方法 | 验证断言 |
|---|---|---|
| Avalon | 请求体 `cache_prompt: false` + 每 trial 不同随机 token 序列 | 响应 `timings.cache_n == 0` |
| Strata | 服务端以 `--conversation-cache-mib 0 --prompt-cache 0` 启动 + 请求 `cache_prompt: false` + 每 trial 文本不同 | 响应 `timings.cache_n == 0` 且 `prompt_n == target` |
| vLLM | 请求体带唯一 `cache_salt`（随机 hex）+ 每 trial 不同随机 token 序列 | 可得的检查全部成立且至少一个可得：`usage.prompt_tokens_details.cached_tokens == 0`；`/metrics` 的 `Δrequest_prefill_kv_computed_tokens_sum == prompt_tokens`。并发套件（§6.4）不查 `/metrics`（批内并发无法区分单请求计数），仅用 `cached_tokens == 0`；该字段缺失时 `no_cache_verified=null` 且 `exact_input_pass=false` |

- 所有请求都断言 `exact_input_pass`（§5.5）；服务端/客户端无法给出缓存计数的，`verified` 写 `false`，不得写 `true`。
- 需要模拟多轮前缀复用/缓存命中的场景**不属于**标准套件（现有实现已移除 ctl-CACHEHIT），按需单独立项。

### 5.5 断言与通过条件（`checks`）

逐请求 4 个断言，汇总为 `passed`：

| 断言 | 条件 |
|---|---|
| `no_cache_verified` | §5.4 的验证断言成立 |
| `exact_input_pass` | 发送与服务端评估的 prompt token 数均 == target（`prompt_tokens_sent == prompt_n == target`；响应带 `usage.prompt_tokens` / `tokens_evaluated` 时也须 == target）且 `no_cache_verified` |
| `output_length_pass` | 生成 token 数 == `npredict`（`predicted_n == npredict`；响应带 `usage.completion_tokens` 时也须 == npredict） |
| `retrieval_pass` | `retrieval=codes`：3 个校验暗号全部出现；`ref440257` NIAH：校验串出现；短文本：回答非空；`retrieval=none`：恒 `true` |

`passed = exact_input_pass && output_length_pass && retrieval_pass`；run 级 `checks = { "passed": bool, "failed": [case/trial 标识...] }`。
任何失败都以非零退出码结束运行（沿用 Strata `bench-stream.py` 约定）。

**套件专属语义偏差**在 §6 各套件定义中显式声明，不改变字段名与 schema。当前仅 `quality`（§6.7）：
`npredict` 为生成**上限**而非精确长度，允许提前 EOS 停止，故 `output_length_pass` 判
`1 ≤ predicted_n ≤ npredict`（响应带 `usage.completion_tokens` 时仍须与 `predicted_n` 一致）；
`exact_input_pass` 无固定 target，判编码保真（`prompt_tokens_sent == prompt_n`，`usage.prompt_tokens` 可得时须一致）
且 `no_cache_verified`；`retrieval_pass` 承载任务级判分（约束全部满足 / 答案与期望一致）。

### 5.6 指标来源标记与可比性

- `protocol.metric_source` 是 **指标名 → 来源** 的映射，来源取值：
  `timings`（服务端自报耗时）、`metrics`（`/metrics` 计数器/直方图增量）、`client`（客户端墙钟/TTFT）、`derived`（由上述字段换算）。
  示例（vLLM `single`）：`{"prefill_tok_s": "metrics", "decode_tok_s": "metrics", "decode_step_tok_s": "derived", "e2e_tok_s": "client", "ttft_s": "client", "draft_accept_rate": "metrics", "mean_accept_len": "metrics"}`
  （vLLM 的 prefill/decode 段时间取 `/metrics` 逐请求直方图增量，草稿统计取 spec_decode 计数器增量，见 §6.2）。
- 每个 run 的结果元数据必须包含：引擎 id、模型、量化/精度、投机配置（如 `mtp-2` / `dflash2` / `none`）、KV 类型、
  `max_context`、配置快照引用（`config_ref`）。缺少这些信息的 run 不得进入跨引擎/跨档对比表。
  有部署基线概念的引擎（Avalon 的 H/B）还须带 `baseline`，`config_ref` 形如
  `engine-llamaccp-avalon/config/eval.json#baselines/B.json`——同一引擎换基线就等于换了一份测量定义，
  没有 `baseline` 的 run 不得与别的基线同表。
- 运行期探测信息写在 `run.engine.runtime`（vLLM）：`engine_version`（`GET /version` 原样字符串）与
  `spec_decode: {available, source, metrics: {drafts, draft_tokens, accepted, accepted_per_pos}, reason}`，
  `metrics` 为实际解析到的 Prometheus 指标名（未探测到时为 `null`）；`available=false` 时 `reason` 必须写明原因
  （如 `vLLM /metrics missing spec_decode counters: ...`）。`runtime` 仅在实际探测后写入（`single`/`spec_stats`）。
- **可比性**：只有“同套件 + 同协议（`prompt_mode`、`npredict`、`no_cache`、`repeats`）+ 同模型”才允许同表对比；
  不同 `metric_source` 的同一指标在对照表中必须显式标注来源。

### 5.7 执行位置与客户端指标口径（2026-12-25 拆分）

为避免目标机运行评测进程干扰性能发挥，harness 按职责拆分执行位置（规范版本仍为 `llm-eval/v1`，仅新增可选元数据字段，不改指标定义）。`cli.py run` **只有一条执行路径**，不存在把 harness 上传到目标机运行的兜底模式；本地环境缺项时预检打印安装/配置提示并退出，由用户先把本地环境搭建好。

- **本地运行（唯一执行路径）**：所有可通过 HTTP API 远程调用的套件与检查——`smoke` 的 HTTP 项、`single`、`ref440257`、`concurrency`、`spec_stats`、`conformance`、`quality`——在本地客户端执行；HTTP 目标为 `endpoint.client_base_url`（或由 `config/ubuntu.conf` 的 `server` + `base_url` 端口派生）；API key 由本地环境变量/文件提供，或经 SSH 从远端 `endpoint.api_key_file` 只读入本地进程内存，不落盘、不写结果。本地前提：Python ≥3.10、OpenSSH 客户端与免密登录、目标服务监听 `0.0.0.0` 且 LAN 端口可达、API key 可获取。
- **远端运行**：必须读取目标机 `/proc` + `/sys` 的两类采集留在目标机：
  1. `ResourceSampler`（0.5 s 采样，覆盖 `single`/`ref440257`/`concurrency`/`spec_stats`/`quality`），按每个 trial/batch/round 的本地时间窗与结果合并，字段与公式不变（§4）；
  2. `smoke.deployment_probe`（§6.1/§6.1.1），单次采集脱敏证据。
  采集代码经 SSH stdin 注入远端 `python3 -u -`，**不上传测评 harness、不在目标机写文件**；目标机只需标准 `python3`（本地预检会验证），采集器只用标准库；`conformance` 不采样资源，不启采集连接。
- **Strata `text_exact` 编码**：Strata 无 HTTP `/tokenize` 接口，使用 `cli.py sync-encoder` 一次性同步的服务端同款 tokenizer + chat template 镜像（`remote.local_encoder_dir`，本机依赖 `jinja2`、`regex`），保证与服务端逐 token 一致；评测时不再读取目标机源码或配置目录。
- **客户端指标口径**：LAN 调用会引入网络 RTT（本机至 `192.168.31.160` 实测约 85 ms），计入 `ttft_s`、`client_wall_s`、`e2e_tok_s`、`aggregate_tok_s` 等 `client` 来源指标；服务端 `timings` 与 `/metrics` 来源指标不受影响。与历史（拆分前在目标机进程内执行）结果对比同一指标时，必须标注 `metric_source` 与执行位置。`summary.run.env.host` 始终记录**目标机**主机名，`summary.run.env.notes` 可标注执行位置。

## 6. 标准套件定义

套件清单固定为 5 个：`smoke`、`single`、`ref440257`、`concurrency`、`spec_stats`。新增套件需先更新本文件。

### 6.1 `smoke`（健康与基本生成）

- 目的：确认服务就绪、鉴权生效、能完成最小生成（非流式 + 流式）；**不做性能统计**，只记检查结果与参考时延。
- 标准检查项（跨引擎同语义，固定 5 项）：
  1. `health`：`GET /health`（不带 key）。适配器归一化就绪语义：
     Avalon = HTTP 200 且 JSON `status=="ok"`（加载中 middleware 返回 503）；
     Strata = HTTP 200 且 `status=="ok"`、`loaded==true`（加载中仍 200）；
     vLLM = HTTP 200（空 body 即可）。
  2. `auth`：不带 key `GET /v1/models` 必须返回 401/403；返回 200 视为鉴权未生效，判失败。
  3. `models`：带 key `GET /v1/models` 返回 HTTP 200，`data` 为非空数组且每个条目有非空字符串 `id`。
     **不**强匹配配置里的逻辑模型名（Avalon 返回的 `id` 是 GGUF 模型名）。
  4. `chat`：`POST /v1/chat/completions`，`model=endpoint.model`，单条短 user prompt，`max_tokens=16`、
     `temperature=0`、`seed=42`、`stream=false`；支持非思考开关的引擎带
     `chat_template_kwargs={"enable_thinking":false}`（Strata/vLLM；Avalon 不带）；断言 HTTP 200、无 `error`、
     `choices[0].message` 的 `content` 或 `reasoning_content` 非空（不要求打满 `max_tokens`）。
  5. `chat_stream`：同 `chat` 参数但 `stream=true`（Strata/vLLM 加 `stream_options={"include_usage":true}`）；
     断言 HTTP 200、至少 1 个 SSE `data:` 块、收到 `content`/`reasoning_content` delta、以 `[DONE]` 或
     `finish_reason` 正常终止；记录 `ttft_s`（首个内容/推理 delta 到达）与 `client_wall_s`。
- 引擎扩展检查（可选，不属于跨引擎标准集；由 `engine-*/config/eval.json` 的 `suites.smoke.checks` 显式列出）：
  - Avalon（`llamacpp`）：`props`（`GET /props` 200 且含正整数 `n_ctx` 与 `total_slots`）、
    `completion`（`POST /completion`，token id 短 prompt + `n_predict=8` + `cache_prompt=false`，
    断言 `tokens_predicted>=1` 且 `content` 非空，记录 `prompt_n`/`predicted_n`）。
  - Strata（`strata`）：`props`。
  - vLLM（`vllm`）：`health_generate`（`GET /health_generate` 200，真实生成级就绪）、
    `version`（`GET /version` 200 且含 `version` 字符串）、
    `tokenize_roundtrip`（`POST /tokenize` 得 `tokens` → `POST /detokenize` 还原非空文本）、
    `metrics`（`GET /metrics` 200 且非空）。
- 共享扩展检查 `deployment_probe`（三引擎均声明，不属于跨引擎标准 5 项）：**部署后专项探测**——启动参数 /
  显存 / 内存（采集口径参考 Avalon 运维脚本 `collect-usage.sh`）。进程匹配 pattern 取
  `suites.smoke.probe.process_pattern`（缺配置即 fail，不静默跳过）；**不发任何 HTTP 请求**，直接在 harness
  所在主机读 `/proc` + `/sys`。通过判据：进程找到 + `cmdline` 可读 + ≥1 张卡显存 `total` 可读且 >0 +
  `MemAvailable` 可读。证据（已脱敏 `cmdline`、逐卡显存、进程显存 fdinfo、meminfo、进程状态、smaps）无论
  成败都写入该行 `probe` 字段（结构见 §6.1.1），失败时 `error` 说明原因并附证据。启动前的空闲显存/内存
  闸门属部署期约束（见各引擎启动脚本共享的 `scripts/resource-gate.sh`），不在本检查内。
- 预热与协议字段：smoke **不做**预热（`protocol.warmup=false`，首个 `chat` 本身即最小生成探测）；
  `protocol.prompt_mode="none"`、`protocol.no_cache={"method":"not_applicable_smoke","verified":false}`、
  `temperature=0`、`seed=42`、`metric_source={"ttft_s":"client","client_wall_s":"client"}`。
- 产物形状：`cases` 只有一个 `case:"smoke"`，`params.checks` 列出实际执行的检查名，`stats={}`，
  `checks={passed,total}`；`requests.jsonl` 每个检查一行 `kind:"request"`（`name=<检查名>`、`trial`=序号、
  `checks.exact_input_pass/output_length_pass/retrieval_pass=null`、`passed`、`error`；`chat`/`chat_stream`
  可带 `client_wall_s`/`ttft_s`/`predicted_n`/`npredict`，`completion` 可带 `prompt_n`，`deployment_probe`
  可带 `probe`——见 §6.1.1）；run 级 `checks.failed` 列出失败检查名。
- 通过条件：所有执行的检查全部通过；任一失败以非零退出码结束。

#### 6.1.1 `deployment_probe` 的行内 `probe` 证据字段

`deployment_probe` 检查行携带一个可选 `probe` 对象（schema 严格，`request.schema.json` 的
`requestRow.properties.probe`），键全集固定、与进程是否找到无关（失败时也附证据便于诊断）：

| 键 | 含义 |
|---|---|
| `pattern` | 实际使用的进程匹配子串（`suites.smoke.probe.process_pattern`） |
| `found_pids` / `pid` | 匹配到的全部 pid / 取用的首个 pid（未找到为 `null`） |
| `cmdline` | 该进程 `/proc/<pid>/cmdline`（NUL→空格、**已脱敏**；未找到为 `null`） |
| `vram_cards` | 逐 DRM 卡显存字节（`total_bytes`/`used_bytes`/`gtt_used_bytes`，来自 `/sys/class/drm/card*/device/mem_info_vram_*`） |
| `process_vram` | 进程 fdinfo 显存（`fd_count` + `total_vram_bytes`/`shared_vram_bytes`/`resident_vram_bytes`，多 fd 取最大值；无 renderD fd 为 `null`） |
| `meminfo` | `/proc/meminfo` 关键项（kB→字节：`mem_total_bytes`/`mem_free_bytes`/`mem_available_bytes`/`buffers_bytes`/`cached_bytes`/`swap_total_bytes`/`swap_free_bytes`） |
| `process_status` | `/proc/<pid>/status` 关键项（`vm_rss_bytes`/`vm_swap_bytes`/`threads` 等） |
| `smaps_rollup` / `smaps_top` | `/proc/<pid>/smaps_rollup` 与按映射聚合的 smaps 峰值 |
| `errors` | 采集过程中的非致命错误（字符串数组） |

脱敏规则：敏感 flag（`api-key`/`api_key`/`apikey`/`token`/`secret`/`password`/`credential`，精确匹配）
的值打码为 `***`，`--flag=value` 与 `--flag value` 两形均处理；`--api-key-file <路径>` 为路径形态、不脱敏；
≥24 位 hex 独立 token 兜底打码为 `***hex***`。**结果不存响应正文与密钥**。

### 6.2 `single`（单流 prefill + decode，冷输入，流式）

- 参数（`eval.json` 的 `suites.single`）：
  `prompt_mode`（`token_ids` | `text_exact`）、`retrieval`（`none` | `codes`；`token_ids` 必须为 `none`）、
  `npredict`（默认 256）、`repeats`（默认 3）、`cases: [{ "name": "4K", "tokens": 4096, "repeats": 3? }]`
  （case 级 `repeats` 覆盖默认值）；`warmup` 默认 `true`。
- **统一口径（2026-12-26 起，三引擎共用）**：`2K/4K/16K/32K/128K` =
  `2048/4096/16384/32768/131072` token；`2K/4K/16K/32K` 各 `repeats: 3`，**`128K` 只跑 `repeats: 1`**。
  此前的 Avalon `ctl-2k` 即 `2K`；各引擎原有的 `256K` 用例**已取消**，`64K` 档也已取消（都为省时；
  长上下文结论由 128K 档 + 历史 run 承载，128K 单轮即可给出 TTFT 与稳态 decode）。
  注意：`repeats:1` 的档位不取中位数，`summary.json` 里 `stats.<metric>.median` 退化为单值，不具波动信息。
  引擎侧上限必须容得下最大档 + npredict：Avalon B/H 每请求 262144、I 393216、vLLM 307200、
  Strata 135168（`--max-context 135168`，为 131072+256 留 4K 余量）。
- 预检：`max(tokens) + npredict ≤ limits.max_context`，否则运行前直接报错（不静默截断）；
  `prompt_mode`/`retrieval` 与适配器能力不匹配、重复 case 名、缺 API key 也直接报错（退出码 1，不发请求）。
- 预热：开测前发 1 次不计入结果的短请求（`protocol.warmup=true`；失败直接中止，退出码 1）。
- 三引擎统一走**流式接口**，每个 trial 一条 SSE 流：
  - Avalon（`llamacpp`，`prompt_mode=token_ids`）：`POST /completion`，`prompt` 为随机 token id 数组，
    `n_predict=npredict`、`cache_prompt=false`、`temperature=0`、`seed=42`、`ignore_eos=true`、`stream=true`；
    SSE 为 `data: <json>` 块（忽略空行与 `:` 心跳注释）；**原生 `/completion` 流结束不发 `[DONE]`**，
    以最终块 `stop:true`（带 `timings`）作为正常终止，缺最终块或缺 `timings` 判失败；最终块 `content` 为空对象属正常。
    `ttft_s` 为首个非空 `content` delta 或首个 partial 块到达；指标取 `timings` 的
    `prompt_n/cache_n/prompt_ms/predicted_n/predicted_ms/draft_n/draft_n_accepted`
    （`tokens_evaluated`/`tokens_predicted`/`tokens_cached` 用于 usage/cache 交叉校验）。
  - Strata（`strata`，`prompt_mode=text_exact`）：用远端 fork 源码（`remote.src_dir`）与当前 active-profile
    （`remote.run_dir/active-profile`，缺省 `dflash2`）对应 run 配置里的 tokenizer + chat template 离线编码，
    `fit_exact` 构造恰好等于 target token 数的文本（每 trial 带唯一 trial 标记；`retrieval=codes` 时埋 3 个暗号）；
    `POST /v1/chat/completions`，`messages` + `max_tokens=npredict`、`temperature=0`、`seed=42`、
    `cache_prompt=false`、`chat_template_kwargs={"enable_thinking":false}`、`stream=true`、
    `stream_options={"include_usage":true}`；SSE 以 `[DONE]` 或 `finish_reason` 终止；
    指标取最终块的 `timings` + `usage`。
    **冷 prefill 的双重保证**（服务端自 2026-12-26 起默认开 8 GiB 会话缓存，当日由 16 GiB 降）：每 trial 的 prompt 头部
    额外注入随机 nonce（`no_cache.method = cache_prompt_false+server_cache_on+cache_buster_head`），
    `fit_exact` 仍精确命中 target token 数；再以 `cache_n == 0` + `prompt_n == target` 断言证明未命中缓存。
    `ref440257` 的 NIAH 文本靠每 trial 唯一 trial_tag（`+unique_niah_text`）、`quality` 题面固定
    （`+fixed_prompts`）不改题面，二者冷 prefill 仅靠每请求 `cache_prompt=false`，`cache_n` 仍逐条记录并断言。
  - vLLM（`vllm`，`prompt_mode=token_ids`）：`POST /v1/completions`，`prompt` 为随机 token id 数组、
    `max_tokens=npredict`、`temperature=0`、`seed=42`、`ignore_eos=true`、`stream=true`、
    `stream_options={"include_usage":true}`、每 trial 唯一 `cache_salt`（随机 hex）；
    SSE 解析 `choices[0].text` delta、`usage`（含 `prompt_tokens_details.cached_tokens`），以 `[DONE]` 或
    `finish_reason` 终止；`ttft_s` 为首个非空 text delta。每 trial 请求前后各取一次 `/metrics`
    （`endpoint.metrics_path`，默认 `/metrics`，不鉴权）快照并求增量；请求结束后轮询等待
    `vllm:request_prefill_time_seconds_count` 与 `vllm:request_decode_time_seconds_count` 增量出现（最多约 10s）。
    **串行独占要求**：两项 count 增量必须都等于 1，否则该 trial 判失败
    （`vLLM per-request metrics contaminated by concurrent requests`），不静默采信；
    `prefill_ms = Δrequest_prefill_time_seconds_sum*1000`、`decode_ms = Δrequest_decode_time_seconds_sum*1000`、
    `prompt_n/predicted_n/cache_n` 取 `usage`；`no_cache_verified` 要求可得的检查全部成立且至少一个可得：
    `cached_tokens == 0` 与 `Δrequest_prefill_kv_computed_tokens_sum == prompt_tokens`；
    草稿：`draft_n=Δspec_decode_num_draft_tokens_total`、`draft_n_accepted=Δspec_decode_num_accepted_tokens_total`、
    `draft_steps=Δspec_decode_num_drafts_total`（token 级口径，与 Avalon/Strata `timings.draft_n/draft_n_accepted` 同义；
    `draft_steps` 是草稿步数，不要与 `draft_n` 混用；`mean_accept_len=1+accepted/draft_steps`）；
    指标名兼容带/不带 `_total` 别名；满长度（`predicted_n == npredict`）时校验不变式
    `|predicted_n − accepted − Δdrafts| ≤ 2`，超出判 `spec_decode invariant mismatch`（不采信该组计数）；
    `client_wall_s` 只量 HTTP 流，不含 metrics 轮询与等待。
    运行时元数据写入 `summary.run.engine.runtime`：`engine_version`（`/version`）与各 spec_decode 指标实际解析名
    （`available=false` 时带 `reason`，`single` 仍可继续但必须显式记录不可用）。
- 输入与采样：请求采样固定 `temperature=0`、`seed=42`；`token_ids` 模式每 case/trial 用
  `seed = 2001 + 1000*case_index + trial` 生成高熵 token id（不跨 trial 共享前缀），与采样 seed 分离。
  `text_exact` 模式响应必须满足 `usage.prompt_tokens == timings.prompt_n == prompt_tokens_sent == target`；
  `token_ids` 模式响应必须满足 `prompt_n == prompt_tokens_sent == target`（响应带 usage/`tokens_evaluated` 时也须等于 target）。
- 无缓存：见 §5.4；`protocol.no_cache = {"method": <适配器声明>, "verified": <全部 trial 均通过该验证>}`。
- 断言（§5.5）逐 trial：
  `exact_input_pass = (prompt_tokens_sent == prompt_n == target，且响应 usage/tokens_evaluated 若存在也 == target，且 no_cache_verified)`；
  `output_length_pass = (predicted_n == npredict，且响应 usage.completion_tokens 若存在也 == npredict)`；
  `retrieval_pass`：`retrieval=none` 恒 `true`；`retrieval=codes` 时响应 `content` 必须包含 3 个暗号（`CODES` 定义）。
  任一断言失败该 trial `error` 写明失败断言与关键数值；失败 trial 记入 `requests.jsonl` 与 `checks.failed`，不进入统计分布。
- 逐 trial 记录字段：`kind=request`、`suite=single`、`case`、`trial`、`name="<case>-r<trial>"`、`stream=1`、
  `input_tokens_target`、`prompt_tokens_sent`、`prompt_n`、`cache_n`、`no_cache_verified`、`predicted_n`、`npredict`、
  `prefill_ms`、`prefill_tok_s`、`decode_ms`、`decode_tok_s`、`decode_step_tok_s`、`e2e_tok_s`、`client_wall_s`、`ttft_s`、
  `draft_n`、`draft_n_accepted`、`draft_accept_rate`、`mean_accept_len`、`true_decode_steps`、
  `vram_before_bytes`、`vram_peak_bytes`、`vram_total_bytes`、`vram_cards`、`mem_available_before_bytes`、
  `mem_available_min_bytes`、`checks{...}`、`error`。
  响应正文不写入结果。
- 统计：每个 case 仅用**通过断言**的 trial 聚合 §4 指标（中位数为主值 + min/max/mean/n）；
  无值的指标不写入 `stats`（如无投机字段时的草稿指标、无 sysfs 时的显存/内存指标）。
  `summary.protocol` 含：`prompt_mode`、`no_cache`、`temperature=0`、`seed=42`、`npredict`、`repeats`（默认值）、
  `warmup`、`metric_source`（Avalon/Strata：prefill/decode/decode_step/draft 指标=`timings`、e2e/ttft/client_wall=`client`；
  vLLM：prefill_tok_s/decode_tok_s/draft_accept_rate/mean_accept_len=`metrics`、decode_step_tok_s=`derived`、
  e2e/ttft/client_wall=`client`）。`cases[].params` 含 `input_tokens`、`npredict`、`repeats`、`streams=1`、`retrieval`；
  `checks.failed` 元素为 `"<case>/r<trial>"`。run 级 `checks.passed` 要求全部 trial 通过。
- 退出码：全部通过 0；有 trial 失败（断言/HTTP/协议/metrics 污染）2 且结果落盘；配置/预检/预热/取 key 失败 1。

### 6.3 `ref440257`（ModelScope 440257 复刻负载，固定；能力/精度套件）

- 负载固定（prompt 原文与构造统一在公共 `prompts.py`：`REF_SHORT`、`REF_NIAH`、`NIAH_TOPICS`、`build_niah_text`）：
  - 短文本 3 任务（`text_exact`，thinking off，`npredict=256`，每任务 `repeats` 轮）：
    `english_tech`、`code_hip`、`chinese_reasoning`；
  - NIAH 3 档（固定长度与校验串，每档 `repeats` 轮）：
    `4K → 3090 tokens / RDNA3-W7900D-4K`、`16K → 12298 / RDNA3-W7900D-16K`、`32K → 24574 / RDNA3-W7900D-32K`；
    校验串埋在文档中段（`Paragraph <n/2>`），问题要求回答先给出该串；
  - case 名：`english_tech`、`code_hip`、`chinese_reasoning`、`niah-4K`、`niah-16K`、`niah-32K`；
    行 `name = "<case>-r<trial>"`（短文本 case 名即任务名）。
- 参数（`eval.json` 的 `suites.ref440257`）：`npredict`（默认 256）、`repeats`（默认 2，作用于全部 6 个 case）；
  prompt_mode 固定 `text_exact`。预检：`max(NIAH target)+npredict ≤ limits.max_context`，否则发请求前报错。
- 适配器能力：`ref440257_prompt_modes` 必须含 `text_exact`、并声明 `ref440257_no_cache_method` 与
  `ref440257_metric_source`；未声明时在预检阶段报 `adapter <name> does not support the ref440257 suite`
  （三引擎均已声明：Avalon `cache_prompt_false+apply_template_tokenize`；Strata
  `cache_prompt_false+server_cache_on+unique_niah_text`；vLLM `cache_salt+tokenize_chat_text`）。
  - Avalon（`llamacpp`）：`POST /apply-template` 以 `messages` + `add_generation_prompt=true` +
    `chat_template_kwargs={"enable_thinking":false}` 渲染完整 prompt（默认 high reasoning 会输出 `reasoning_content`，
    必须显式关闭），再 `POST /tokenize` 以 `{"content": rendered, "add_special": false}` 取精确 token id；
    **注意 Avalon 的 `/tokenize` 不识别 `messages`，会静默返回空 `tokens`，绝不可按 vLLM chat 方式调用**。
    `preflight_ref440257` 检查 `/props.chat_template` 并做一次最小模板+分词往返；生成的 token id 数组传给
    `/completion`（`cache_prompt=false`、`ignore_eos`、`stream=true`），直接复用 `single` 的 timings 路径与
    `timings.cache_n == 0` 无缓存断言（顶层 `tokens_cached` 可能非 0，不作为判据）。
  - Strata（`strata`）：沿用 `single` 的离线编码器（远端同款 tokenizer + chat template，`enable_thinking=false`），
    `POST /v1/chat/completions` 流式 + `cache_prompt=false`；`prepare_text_prompt` 用编码器计数并校验精确长度。
  - vLLM（`vllm`）：`POST /tokenize` 以 `messages` + `add_generation_prompt=true` + `chat_template_kwargs={"enable_thinking":false}` 取得与 chat
    路由一致的 token id（预检先做一次 `/version`、`/metrics` 与一次短 `/tokenize` 探测）；随后把同一 token id 数组
    作为 `/v1/completions` 的 `prompt` 发送（`max_tokens`、`temperature=0`、`seed=42`、`ignore_eos`、`stream=true`、
    `stream_options.include_usage`、每 trial 唯一 `cache_salt`），指标/无缓存/草稿校验与 `single` 的 vLLM 路径一致
    （逐请求 `/metrics` 增量、count 增量必须为 1、`|predicted_n − accepted − Δdrafts| ≤ 2`）。
  - 短文本：编码固定 prompt 文本得到 `input_tokens_target`（服务端 tokenizer/template 下的精确值），响应必须
    `prompt_tokens_sent == prompt_n == input_tokens_target`（usage 若存在亦相等）。
  - NIAH：`build_niah_text(count, target, code, trial_tag)` 用 `fit_exact` 构造恰好 `target` tokens 的文档；
    `prepare_text_prompt(..., expected_tokens=target)` 再次精确校验，校验失败记 `prepare_prompt failed`（不发请求）。
- 断言（§5.5）逐 trial：`exact_input_pass = (prompt_tokens_sent == prompt_n == target 且 usage.prompt_tokens 若存在
  也 == target 且 no_cache_verified)`；`output_length_pass = (predicted_n == npredict 且 usage.completion_tokens 若存在
  也 == npredict)`；`retrieval_pass`：短文本 = 回答正文非空；NIAH = 回答包含 `RDNA3-W7900D-<label>`。
- 行/结果：`requests.jsonl` 每 trial 一行 `kind=request`、`suite="ref440257"`，字段与 `single` 相同（含资源基线/峰值/
  逐卡字段；`checks{exact_input_pass,output_length_pass,retrieval_pass,passed}`、`error`）；响应正文不写入结果。
  `summary.protocol` 含 `prompt_mode="text_exact"`、`no_cache{method,verified}`、`temperature=0`、`seed=42`、
  `npredict`、`repeats`、`warmup`、`metric_source`（Strata=`timings`/`client`；vLLM=`metrics`/`derived`/`client`）。
  每个 case 的 `params` 含 `kind`（`short`/`niah`）、`input_tokens`、`npredict`、`repeats`、`streams=1`、`retrieval`
  （`nonempty`/`code`），短文本另含 `task`，NIAH 另含 `label`、`expected_code`；`stats` 沿用 §4 `STAT_FIELDS`
  （只聚合该 case 通过断言的 trial，无值指标省略）；`checks.failed` 元素为 `"<case>/r<trial>"`。
  根级 `reference` 注明口径来源：`ModelScope 440257 (task categories reproduced; NIAH lengths 3090/12298/24574)`。
- 定位：本套件是**能力/精度**评测（通过率/检索命中为主），其 prefill/decode/资源指标仅作固定负载参考，
  不得与 `single`/`concurrency` 混列性能排名。
- 退出码：全部通过 0；有 trial 失败（断言/HTTP/协议/metrics 污染）2 且结果落盘；配置/预检/预热/取 key 失败 1。

### 6.4 `concurrency`（N 路并发扩展）

- 适用引擎：Avalon（`llamacpp`）与 vLLM（`vllm`）；**Strata 暂不支持多流**（当前仅单流/单 slot，多路请求会排队串行，
  测不出真并发），`engine-strata-rdna3/config/eval.json` 的 `suites.concurrency.enabled=false` 并写明 `reason`；
  Strata 适配器不声明并发能力，CLI 在 `enabled=false` 时直接退出 1；即使强制 `enabled=true`，也会在档位/上限校验与发请求前
  报 `adapter strata does not support the concurrency suite`（取 API key 失败等更早的前置错误除外）。
- 参数（`eval.json` 的 `suites.concurrency`）：
  - `prompt_mode` 固定 `token_ids`（唯一支持的并发输入模式；其他取值运行前报错）。
  - `levels`（并发档位，如 `[1,2]` / `[1,2,4,8,16]`，非空、唯一、正整数）、
    `prompt_tokens`（每路 prompt token 目标列表，默认 `[0]`，非空、唯一、整数 ≥ 0；`0` 解析为短 prompt
    `prompts.SHORT_PROMPT_TOKENS=50`）、`npredict`（默认 256）、`repeats`（默认 1）。
    未配置 `roles` 时按 `levels × prompt_tokens` 笛卡尔积生成 case，case 名 `N<level>-short`（`prompt_tokens=0`）
    或 `N<level>-p<tokens>`；每档共 `level` 条流，标签 `s1..sN`，`role=null`。
  - 可选 `roles`：`[{ "name": "main", "prompt_tokens": 16384, "npredict": 512, "count": 1 }, ...]`
    （`name` 非空唯一、`prompt_tokens` 整数 ≥ 0、`npredict` 正整数默认取套件 `npredict`、`count` 正整数）。
    指定 `roles` 时忽略 `levels`/`prompt_tokens`：按 `count` 展开流（`count>1` 标签 `f"{name}{k+1}"`，否则 `name`；
    `role=name`），case 名 `roles-<name>x<count>+...`，总流数即该 case 的并发数。
  - **并发套件只测配置里定义的并发档位**：`levels` 定义了哪些档位就只测哪些（例如 `[1,2]` 只测 1 路与 2 路），
    不会自行补测或外推其他档位。
- 预检（全部在发任何生成请求前完成；失败退出码 1、不发请求）：
  - 静态：`levels`/`prompt_tokens`/`roles` 合法性（非空、唯一、类型与范围、重复 case/role 名）；
    每条流满足 `tokens + stream_npredict ≤ limits.max_context`；任意 case 的流数 `≤ limits.max_streams`；
    缺 API key 也直接报错。
  - 运行时并发上限（`adapter.preflight_concurrency`）：
    - Avalon：`GET /props`（带鉴权）读取运行中服务的 `total_slots`（必须为正整数），要求
      `total_slots == limits.max_streams`；不一致直接报错拒绝运行（提示按当前 `parallel_slots` 重新部署/重启，
      使配置同步后再测），不静默按旧配置测。
    - vLLM：并发上限取 `limits.max_streams`（与 `engine-vllm-rocm.conf` 的 `max_num_seqs=16` 人工保持一致），
      不访问 `/metrics`。
    - 任何 case 的流数超过运行时上限都**拒绝运行**（不自动排队，避免给出误导性的“并发”数字）。
  - Avalon slot 同步：`engine-llamaccp-avalon/scripts/sync-eval-config.py` 从 `config/llm.conf` 读
    `ctx_size` 与 `parallel_slots`，按这两个值在 `config/baselines/*.json` 的 `llm_conf` 指纹里找**唯一**匹配的
    overlay，校验 `limits.max_context` 等于该档单请求可达上下文（非 unified = `ctx_size // parallel_slots`，
    unified = `ctx_size`），只更新该 overlay 的 `limits.max_streams`，
    并把 `config/baselines/active` 指向它（**不改其他字段**；值相同不重写；`parallel_slots=auto` 告警且不改写；
    指纹无匹配或匹配多份时非零退出，要求显式补/合并基线）。
    `05-install-service.sh` 部署成功、`start-once.sh` 生成启动文件成功（含 `--generate-only`）后由 `lib.sh`
    的 `sync_eval_config` 自动调用；`restart-service.sh` 经 `start-once.sh --generate-only` 自动覆盖。
- 预热：`warmup` 默认 `true`；Avalon 发一次不计入结果的短 `/completion` 非流式请求；vLLM 发一次非流式
  `/v1/completions` 短请求（并发预热**不查 `/metrics`**）；预热失败中止，退出码 1。
- 输入与协议：请求采样固定 `temperature=0`、`seed=42`；`prompt_mode=token_ids` 用随机 token id 数组，
  每流 seed = `5001 + 100000*case_index + 1000*trial + stream_index`（`stream_index` 从 0 起），
  保证跨流、跨 trial 输入互不相同（无共享前缀，禁止跨路前缀复用）。
  - Avalon：`POST /completion`，`stream=true`、`n_predict=stream_npredict`、`cache_prompt=false`、
    `temperature=0`、`seed=42`、`ignore_eos=true`；沿用 §6.2 原生 SSE 解析（最终 `stop:true` 块带 `timings`）；
    每流记录服务端 `timings`（`prompt_n/cache_n/prompt_ms/predicted_n/predicted_ms/draft_n/draft_n_accepted`）与
    最终块 `id_slot`；`no_cache_verified = (cache_n == 0)`；`ttft_s`/`client_wall_s` 为客户端。
  - vLLM：`POST /v1/completions`，`stream=true`、`max_tokens=stream_npredict`、`temperature=0`、`seed=42`、
    `ignore_eos=true`、`stream_options={"include_usage":true}`、**每流唯一 `cache_salt`**（随机 hex）；
    沿用 §6.2 SSE 解析（`choices[0].text` delta、`usage`，以 `[DONE]`/`finish_reason` 终止）。
    并发批**不查询 `/metrics`**（批内并发请求无法区分单请求计数，避免污染与串行开销），每流只记客户端
    `e2e_tok_s`/`ttft_s`/`client_wall_s` 与 `usage` 计数（`prompt_tokens`/`completion_tokens`/
    `prompt_tokens_details.cached_tokens`）；`cache_n=cached_tokens`，`no_cache_verified=(cached_tokens == 0)`
    （字段缺失时为 `null`，见 §5.4）；`prefill_ms/decode_ms/prefill_tok_s/decode_tok_s/draft_*` 均为 `null`。
- 执行：每批先由主线程为全部流构造 prompt（任一构造失败就把该批全部流记为失败并不启动线程，避免 barrier 死锁）；
  随后为 N 条流创建 `threading.Barrier(N)`（放行时记录批开始时刻），各流线程同时开火调用
  `adapter.execute_concurrency_stream(prepared, stream_npredict)`（异常只记该流失败，不中断其他流）。
  批墙钟 `wall_s` = barrier 释放时刻到所有流结束（最晚结束时刻）的秒数。
  `ResourceSampler` 覆盖整批（线程启动前开始、全部 join 后停止），写入基线 `vram_before_bytes`/`mem_available_before_bytes`、
  峰值 `vram_peak_bytes`/`vram_total_bytes`/`mem_available_min_bytes` 与逐卡 `vram_cards` 到该批**每条 `kind=request` 行**
  （批内各行值相同；`batch-summary` 行无显存/内存字段）。
- 每流断言（§5.5）：
  `exact_input_pass = (prompt_tokens_sent == prompt_n == target，usage.prompt_tokens 若存在也 == target，且 no_cache_verified is True)`；
  `output_length_pass = (predicted_n == stream_npredict，usage.completion_tokens 若存在也 == stream_npredict)`；
  `retrieval_pass` 恒 `true`；`passed = exact_input_pass && output_length_pass && retrieval_pass`。
  失败 `error` 写明失败断言与关键数值（≤400 字符），不写响应正文/生成文本：HTTP 非 200 只记状态码与正文字节数；
  非 SSE 只记 content-type 与正文字节数；若响应或 SSE 事件是 JSON `error` 对象，可附加其 error 摘要（≤160 字符，与 single 一致）。
- 逐流记录（`kind=request`）：`suite=concurrency`、`case`、`trial`、`name="<case>-r<trial>-<label>"`、`role`（level 模式为
  `null`）、`stream`（该批内 1..N）、`input_tokens_target`、`prompt_tokens_sent`、`prompt_n`、`cache_n`、
  `no_cache_verified`、`predicted_n`、`npredict`（该流 `stream_npredict`），以及与 §6.2 相同的指标字段
  `prefill_ms/prefill_tok_s/decode_ms/decode_tok_s/decode_step_tok_s/e2e_tok_s/client_wall_s/ttft_s/draft_n/
  draft_n_accepted/draft_accept_rate/mean_accept_len/true_decode_steps`、
  `vram_before_bytes/vram_peak_bytes/vram_total_bytes/vram_cards/mem_available_before_bytes/mem_available_min_bytes`、
  `checks{...}`、`error`。响应正文不写入结果。
- 批汇总记录（`kind=batch-summary`，每批一行，紧跟在该批 N 条 request 行之后）：
  `suite=concurrency`、`case`、`trial`、`streams=N`、`wall_s`（3 位）、`prompt_tokens_total`（已得流 `prompt_n` 之和，
  缺则回退 `prompt_tokens_sent`）、`predicted_total`（已得流 `predicted_n` 之和，缺记 0）、
  `aggregate_tok_s = predicted_total / wall_s`（1 位；`wall_s<=0` 记 `0.0`，不可为 `null`）、
  `per_stream_tok_s = (predicted_total / wall_s) / N`（用未舍入值再保留 1 位；`wall_s<=0` 记 `0.0`）、
  `aggregate_prefill_tok_s = prompt_tokens_total / wall_s`（1 位；`wall_s<=0` 为 `null`）、
  `latency_mean_s` / `latency_max_s`（该批各流 `client_wall_s` 的均值/最大值，3 位；无可得值为 `null`）、
  `ok = "<通过流数>/N"`（`^\d+/\d+$`）、`slot_ids`（按流顺序收集各流 `id_slot`；vLLM 或全部缺失写 `null`）、
  `error`（全流通过为 `null`，否则汇总失败流 `"<label>: <reason>"`，≤400 字符）。
- 批通过条件：该批 N 条流 `checks.passed` 全部为 `true`（即 `ok == "N/N"` 且无错误）。失败批记入
  `checks.failed`，元素为 `"<case>/r<trial>"`（不含 role/stream 后缀）。
- 统计（`summary.cases[].stats`）：只采用**通过整批**（全部流通过）的批；批次指标取自通过批的
  `batch-summary` 行（`aggregate_tok_s`、`aggregate_prefill_tok_s`、`per_stream_tok_s`、`latency_mean_s`、
  `latency_max_s`，每个值一个样本），流指标取自通过批的 request 行（§4 `STAT_FIELDS` 中的全部字段，含显存/内存 GiB），
  统一用 `{median,min,max,mean,n}` 聚合；无值的字段不写入 `stats`。`ok` 不出现在 `stats`（见 §4/§8.2）。
  `cases[].params`：`streams`（该 case 并发数）、`prompt_tokens`（按流解析后的 target 列表）、`npredict`、`repeats`；
  level 模式另含 `level`，roles 模式另含 `roles`（解析后的 `{name,prompt_tokens,npredict,count}` 列表）。
  `cases[].checks = {passed: 通过批数, total: 该 case 批数}`。
- `summary.protocol`：`prompt_mode="token_ids"`、`no_cache={method: <适配器声明>, verified: <全部 request 行
  no_cache_verified 均为 true>}`、`temperature=0`、`seed=42`、`npredict`（套件值）、`repeats`（套件默认值）、
  `warmup`、`metric_source`：
  - Avalon：`prefill_tok_s/decode_tok_s/decode_step_tok_s/draft_accept_rate/mean_accept_len = "timings"`；
    `e2e_tok_s/ttft_s/client_wall_s/aggregate_tok_s/aggregate_prefill_tok_s/latency_mean_s/latency_max_s = "client"`；
    `per_stream_tok_s = "derived"`。
  - vLLM：`e2e_tok_s/ttft_s/client_wall_s/aggregate_tok_s/aggregate_prefill_tok_s/latency_mean_s/latency_max_s = "client"`；
    `per_stream_tok_s = "derived"`（不含 prefill/decode/draft 键）。
- 退出码：全部批通过 0；有批/流失败（断言/HTTP/协议/超时）2 且结果落盘；配置/预检/预热/取 key 失败 1。
- 共享前缀模式（模拟主/子 agent 共享系统提示）**暂不进标准套件**，作为可选实验参数保留在 adapter 扩展位。

### 6.5 `spec_stats`（投机解码接受统计 / A/B 选型）

- 适用：需要独立统计草稿接受率的 A/B（如 vLLM MTP 草稿数选型）。Avalon/Strata 的草稿统计已随 `single` timings 产出，
  配置 `enabled=false` + `reason`（适配器 `spec_stats_sources` 为空，强制启用会在发请求前报不支持）。
- 参数：`source`（`timings` | `metrics`；当前仅实现 vLLM `metrics`）、`prompts`（固定 prompt 数量，默认 3，取值 1..3，
  取 `prompts.SPEC_PROMPTS` 前 N 条：paged attention KV cache / speculative decoding / ROCm-HIP）、
  `npredict`（默认 300）、`repeats`（默认 4，即轮数）。预检：`npredict < limits.max_context`（否则退出 1）。
- 负载与产物：每轮按顺序串行请求 `prompts` 条固定英文 prompt（`temperature=0`、`seed=42`、`ignore_eos`、
  `stream_options.include_usage`、每请求唯一 `cache_salt`；vLLM 走 `/v1/completions` 流式文本 prompt），
  一轮聚合为一行 `kind=request`（`case="spec"`、`trial=轮号`、`name="spec-r<trial>"`）。`summary.json` 只有一个
  case `spec`，`stats` 为各轮指标的 `{median,min,max,mean,n}`（`STAT_FIELDS` + `draft_steps`/`draft_n`/`draft_n_accepted`），
  `params={prompts,npredict,repeats,source}`；`protocol.prompt_mode="none"`、
  `no_cache.method="cache_salt+fixed_text_prompts"`、`metric_source` 同 §4。全量默认 3×300×4 = 3,600 completion tokens。
- 每轮行字段：`prompt_n`（各 prompt `usage.prompt_tokens` 之和）、`cache_n`、`no_cache_verified`、`predicted_n`
  （各请求 `completion_tokens` 之和）、`npredict`（=`prompts × npredict` 总目标）、`prefill_ms`/`prefill_tok_s`、
  `decode_ms`/`decode_tok_s`、`decode_step_tok_s`、`true_decode_steps`、`e2e_tok_s`、`client_wall_s`（各请求
  `client_wall_s` 之和，不含 `/metrics` 快照开销）、`draft_n`（草稿 token 总数）、`draft_n_accepted`（接受草稿 token 数）、
  `draft_steps`（草稿步数）、`draft_accept_rate`、`mean_accept_len`、`draft_pos_accept`（按位置接受率数组，仅 vLLM 可得）、
  显存/内存采样（整轮覆盖：`vram_before_bytes`/`vram_peak_bytes`/`vram_total_bytes`/`vram_cards`/
  `mem_available_before_bytes`/`mem_available_min_bytes`）、`checks`、`error`。断言：`exact_input_pass = (no_cache_verified 为 true 且 prompt_n 可得)`、
  `output_length_pass = (predicted_n == prompts × npredict)`、`retrieval_pass=true`；失败轮记入
  `summary.checks.failed` 为 `"spec/r<trial>"`，不进入统计。
- 口径（与 §4 一致，统一 token 级）：
  - `source=timings`（仅约定，未实现适配器；Avalon/Strata 不启用）：取响应 `timings.draft_n` / `timings.draft_n_accepted`；
    `draft_accept_rate = draft_n_accepted / draft_n`；`mean_accept_len = predicted_n / (predicted_n − draft_n_accepted)`；
    `draft_steps = predicted_n − draft_n_accepted`（推导）；无 `draft_pos_accept`。
  - `source=metrics`（vLLM，已实现）：每请求前后 `/metrics` 快照增量 `spec_decode_num_drafts_total` /
    `num_draft_tokens_total` / `num_accepted_tokens_total` / `num_accepted_tokens_per_pos_total{position=i}`
    （计数器名兼容带/不带 `_total` 别名）；`draft_accept_rate = Σaccepted / Σdraft_tokens`；
    `mean_accept_len = 1 + Σaccepted / Σdrafts`；`draft_pos_accept[i] = Σaccepted_per_pos[i] / Σdrafts`。
  - **口径统一说明**：两种来源的 `draft_accept_rate` 都是 **token 级**（接受草稿 token / 草稿 token 总数），定义一致、
    可同表对照，但必须标注 `metric_source`。真正不同的是：
    (a) 采集方式：timings 来自响应字段；vLLM 来自 `/metrics` 全局计数器增量，要求测试期间独占服务（`single`/`spec_stats`
    用 per-request 快照增量 + `count==1` 强制，污染即判失败）；
    (b) `draft_pos_accept` 仅 vLLM 可得，timings 引擎省略（不得由聚合值反推）；
    (c) 跨引擎对比必须同模型、同草稿数 k；k 不同时全位置平均接受率会因深位被稀释而不可直接比较
    （vLLM MTP-1/2/3 的 73.1%/53.9%/38.5% 是 k 的构成不同，不是口径不同），此时比位置 0 接受率与 `mean_accept_len`。
  - **不变式校验**：每请求 `predicted_n − accepted − Δdrafts` 理论约 0..1（首个输出 token 由 prefill 步产生、末步可能截断），
    `|predicted_n − accepted − Δdrafts| > 2` 判该请求失败（`spec_decode invariant mismatch`），不采信该组计数。
  - **vLLM 版本/指标可用性与预检**：不同 vLLM 版本暴露方式可能不同（V1 计数器即上述 `spec_decode_*_total`；
    若只有 `spec_decode_draft_acceptance_rate` 等 Gauge 则不能做增量，视为不可用；若启用实验性的
    `--per-request-spec-decode-metrics`，响应会带 `metrics.speculative_decoding`，其中
    `draft_acceptance_rate = num_accepted_draft_tokens / num_draft_tokens`、`mean_acceptance_length = 1 + accepted / num_spec_steps`，
    与 token 级口径一致，当前不依赖）。`preflight_spec_stats` 在预热/计分请求前探测 `/version` 与 `/metrics`：
    必需计数器（drafts/draft_tokens/accepted）缺失时先发一次不计分短探测请求再探（兼容计数器在首次投机解码后才注册），
    仍缺失则直接失败（退出 1）并报 `spec_stats unavailable: <缺失指标名> (vLLM <version>)`，不发任何计分请求；
    `accepted_per_pos` 缺失不影响必需指标与通过条件，只是省略 `draft_pos_accept`。解析到的实际指标名与版本写入
    `summary.run.engine.runtime`（结构见 §5.6）；不得静默省略后当作 0。

### 6.6 `conformance`（接口契约验收，独立类别）

- **目标**：验证引擎服务能否被真实 Agent 客户端（MiniMax Code / Qoder 等 OpenAI 兼容客户端）接入，
  覆盖四类契约：**工具 schema**（大 schema 不 400、工具调用可解析）、**推理分离**（`reasoning_content` /
  `content` 分离、`reasoning_effort` 词汇兼容、SSE 思考边界顺序）、**多模态**（声明支持的 `image_url`/
  `video_url` 可用、不支持的 `audio_url`/`file` 明确拒绝）、**超大载荷**（超长多轮 + 大 schema + 大 `max_tokens`
  上限不报错/不截断）。**只判 pass/fail**，不采吞吐/延迟/资源指标，不参与跨引擎排名；与早期
  历史探针的关系见 §1（原脚本已清理，能力全部收编入本套件）。
- **适用性与配置**：`suites.conformance` 的 `checks` 列出该引擎适用的检查 ID，`not_applicable` 以
  `{check_id: reason}` 显式记录不适用检查及原因（与 `enabled=false` + `reason` 语义一致，都会进入覆盖矩阵）；
  适配器通过 `conformance_checks` 声明可执行的检查，强制配置未声明检查在发请求前报错。
- **检查目录（check ID）与默认参数**：
  | check ID | 契约断言 | 关键默认参数 |
  |---|---|---|
  | `tool_schema_large` | 31 工具 × 220 字符描述 + 1200 行 system prompt + `tool_choice="auto"` 返回 HTTP 200；若出现 `tool_calls` 则结构合法 | `tool_count=31`, `tool_desc_chars=220`, `system_prompt_lines=1200` |
  | `tool_call_parse` | 强制明确的工具调用提示返回 `tool_calls`，`function.name=get_weather`、`arguments` 为含 `city` 的 JSON | — |
  | `reasoning_effort_compat` | 每个 `reasoning_effort_accepted` 值返回 HTTP 200；每个 `reasoning_effort_rejected` 值返回 HTTP 400 | `accepted=[none,minimal,low,medium,high,max]`, `rejected=[]` |
  | `reasoning_content_split` | 响应同时含非空 `reasoning_content` 与 `content`，`content` 不泄漏 `<think>`/`</think>` 且两者不同 | `reasoning_max_tokens=256` |
  | `reasoning_stream_order` | 流式 SSE 同时产出 `reasoning_content` 与 `content` delta，且思考 delta 不出现在正文 delta 之后（对应 `reports/minimax-code-bug-report-first-token-newline.md`） | `reasoning_max_tokens=256` |
  | `multimodal_image` | `image_url`（PNG data URL）返回 HTTP 200，可选记录 `usage` 中的图片 token 数 | 内置 1×1 PNG |
  | `multimodal_video` | `video_url` 返回 HTTP 200；必须提供 `params.video_data_url`（真实样片） | `video_data_url` 必填 |
  | `multimodal_unsupported` | `audio_url` 与 `type:"file"` 均返回 HTTP 400（钉死客户端附件声明边界） | 固定期望 HTTP 400 |
  | `large_payload_multiturn` | 12 轮 × 30000 字符 filler（可选 + 6 工具）+ `max_tokens∈{64000,8192}` 均返回 HTTP 200 且响应体合法 | `large_payload_rounds=12`, `large_payload_chars_per_round=30000`, `large_payload_max_tokens=[64000,8192]`, `large_payload_include_tools=false` |
- **预检（发请求前，失败退出 1）**：配置合法性/未知或重复 check ID/`checks` 与 `not_applicable` 重叠/
  适配器能力不足/`multimodal_video` 缺 `video_data_url`/`large_payload_multiturn` 的保守估算
  `(chars_per_round*rounds)//4 + max(max_tokens) > limits.max_context`。不做 warmup、不采样资源。
- **执行**：按 `checks` 顺序逐项执行，单项失败不中断后续检查；每项产生一条 `kind=request` 行
  （`case="conformance"`、`name=<check_id>`、`trial` 为序号、`exact_input_pass/output_length_pass/retrieval_pass=null`，
  通过与否看 `checks.passed` 与 `error`）。允许携带 `contract` 对象记录结构证据（HTTP 状态、字段计数、
  工具名、token 数等），**不得写响应正文或密钥，不得写耗时/吞吐字段**。
- **产物**：`summary.run.suite="conformance"`、`summary.run.category="conformance"`，
  `protocol={prompt_mode:"none", no_cache:{method:"not_applicable_conformance", verified:false}, warmup:false, metric_source:{}}`，
  `cases=[{case:"conformance", params:{checks, not_applicable, params}, stats:{}, checks:{passed,total}}]`，
  `checks.failed` 为失败 check ID 列表，`reference` 指明本规范 §6.6。写出前经 `result.py` schema 自校验。
- **退出码**：全部通过 0；任一检查失败 2（结果仍落盘）；配置/预检/取 key 失败 1。

### 6.7 `quality`（自建确定性质量任务，能力/精度套件）

- **目标**：评测模型在**确定性、自建**任务题库上的基础输出质量——零外部数据集（零污染、零数据集许可问题），
  题目全部为人工策展或模板 + 种子生成，期望答案唯一可推导，判分完全基于规则（**无 LLM 裁判**）。
  四类任务共 56 题：

  | task | 名称 | 题数 | 判分（确定性规则） |
  |---|---|---|---|
  | `instruction` | 规则约束指令遵循（IFEval 式） | 20 | 逐约束校验：英文词数 / 汉字字数（±1 容差计数，见下）、关键词包含/排除、回答语言、JSON 结构（键与类型）、开头语；全部约束满足才通过 |
  | `extract` | 结构化抽取精确匹配 | 12 | 种子随机化实体文本（订单/库存/日程模板族）+ 单字段提问；从 `答案：<值>` 抽取并精确匹配期望 token |
  | `math` | 数学应用题数值答案 | 16 | 模板族（线性方程/速率时间路程/百分比/进出库存）+ 种子系数，生成器以同一种子产出题干与整数答案；从 `答案：<数字>` 抽取数值匹配 |
  | `longctx` | 长上下文理解 | 8 | 8K/32K 两档（目标 8192/24574 token，经 `fit_exact` 用引擎同款编码精确 fit）× 细节检索/多跳求和/矛盾判断/属性查找，短答案精确匹配 |

- **题库载体**：`eval/harness/quality/` Python 模块（curated 常量 + 种子生成器 + 判分器 + 每题示例响应
  `example_response()`，示例响应同时作为判分器的黄金样例单测）。理由：题库作为 harness 内 Python 模块随本地
  harness 一起执行、零网络依赖；独立 JSON 题库目录会引入额外数据同步负担。题库版本号 `QUALITY_DATA_VERSION`
  写入每个 case 的 `params.data_version`。
- **输出规则偏差（相对 §5.5 通用断言，见 §5.5 偏差声明）**：`npredict` 为生成**上限**（max_tokens），
  允许提前 EOS 停止——适配器以 `ignore_eos=false` 发送（Strata 走 OpenAI chat 接口天然 EOS 停止，该参数不适用）。
  故 `output_length_pass = 1 ≤ predicted_n ≤ npredict`（响应带 `usage.completion_tokens` 时须与 `predicted_n` 一致）；
  `exact_input_pass` 无固定 target：`prompt_tokens_sent == prompt_n`（`usage.prompt_tokens` 可得时须一致）且 `no_cache_verified`；
  `retrieval_pass` = 任务级判分通过。`passed = exact_input_pass && output_length_pass && retrieval_pass`。
- **种子与可复现**：采样 temperature=0、seed=42（§5.2）。种子实例化任务（`extract`/`math`/`longctx`）的
  实例种子为 `prompts.trial_seed(case_index, trial)`——每 case/每 trial 文本不同且期望答案由同一种子唯一推导；
  `instruction` 与 `longctx` 的题干为固定文本（`longctx` 文档经 `fit_exact` 精确编码，验证事实的内容由种子决定、
  位置按文档段落数散布在 1/4、1/2、3/4 处嵌入）。
- **词数族的容差与多种子**（2026-12-25 起）：`wc-en`/`wc-zh` 共 7 题的目标是"精确 N 词/字"，但模型实测偏差为
  0、1、2、6 个单位不等（同一 prompt 同一引擎可变），单次采样无法区分"计数能力差"与"偶然漂移一个单位"。
  两条口径因此显式化：
  1. **容差** `tolerance=1`（`WC_TOLERANCE`，`graders.check_word_count_{en,zh}` 支持 `±tolerance`，默认 0 保持
     精确语义）。±1 是仍能区分"会数但措辞漂移"与"不会数"的最大值；≥2 的偏差按真实失败计。
     容差写入 `cases[].params.tolerance`，是测量定义的一部分——不同容差的两次运行不可直接比较。
  2. **多种子**：这 7 题 `seeded=true`，每 trial 的请求体带 `seed=prompts.trial_seed(...)`（`PreparedPrompt.seed`
     下发到适配器；`None` 时仍为 42 保持其它套件字节一致）。固定题干 + 固定 seed 会让每次重复发出**完全相同**的
     请求、只测到引擎确定性，因此必须换 seed 才能测到模型方差。该族应配 `repeats≥3` 读"每 case 通过次数"。
- **判分证据**：约束级明细写入 `requests.jsonl` 行内可选 `quality` 对象
  （`{task, family, seed, checks: [{id, expected?, passed}]}`——期望值即各约束自身的 `expected`，
  不单设 answer 字段），**不存响应正文**（与 conformance `contract` 同一纪律）；pass/fail 仍以 `checks.passed` 与 `error` 为准。
  per-case `params` 记录 `task`/`family`/`npredict`/`repeats`/`streams`/`data_version`/`input_tokens`
  （约束 ID 明细在行内 `quality.checks`；`longctx` 另含 `tier`）。
- **评分口径**：头条分数为任务通过率 `task_pass_rate = Σ cases[].checks.passed / Σ cases[].checks.total`
  （用现有字段表达，不新增 schema 字段）；per-case 性能/资源统计沿用 §4/§5.2（`_case_stats` 仅聚合 passed 行），
  仅作固定负载参考，不与性能套件合并排名。各任务 npredict：`instruction`/`math` 256，`extract` 128，`longctx` 128。
- **预检（发请求前，失败退出 1）**：配置合法性（未知/重复 task、非法 repeats）、适配器能力
  （`quality_prompt_modes` 须含 `text_exact`，编码器就绪同 ref440257）、`longctx` 最大档目标 + npredict
  不得超 `limits.max_context`。warmup 遵循 `warmup` 配置（§5.1）。
- **产物**：`summary.run.suite="quality"`（不写 `run.category`——仅 conformance 写 category，能力/精度归类见 §1）；
  `protocol={prompt_mode:"text_exact", no_cache:{method: 适配器声明, verified}, temperature:0, seed:42, repeats, warmup, metric_source}`，
  `protocol.npredict` 省略（npredict 逐 case 不同，写入 `cases[].params.npredict`）；`cases` 每题一条；
  `checks.failed` 元素为 `"<case>/r<trial>"`；`reference` 指向本节与 `eval/QUALITY-DESIGN.md`。写出前经 `result.py` schema 自校验。
- **退出码**：全部通过 0；任一题失败 2（结果仍落盘）；配置/预检/取 key 失败 1。
- **阶段 2 规划**：代码单测类任务（需沙箱执行器）推迟实现，见 `eval/QUALITY-DESIGN.md`。

## 7. 引擎能力配置（`engine-*/config/eval.json` + `config/baselines/<name>.json`）

Schema：基座 `eval/schema/eval-config.schema.json`，基线 overlay `eval/schema/eval-baseline.schema.json`；
`load_engine_config` 深合并两者后再校验（分层规则见 §2）。语义：

| 字段 | 说明 |
|---|---|
| `schema` | 固定 `"llm-eval-config/v1"`（overlay 为 `"llm-eval-baseline/v1"`） |
| `engine` | 引擎目录名，如 `engine-vllm-rocm` |
| `adapter` | 协议适配器名：`llamacpp` / `strata` / `vllm` |
| `engine_conf` | 引擎主配置（相对仓库根），用于结果元数据与漂移对照，如 `engine-vllm-rocm/config/engine-vllm-rocm.conf` |
| `engine_meta` | 可选：结果元数据静态引擎属性 `quant` / `kv_dtype` / `speculative` / `profile`（§5.6）；`profile` 属于基线层，写在 overlay；动态属性（如 Strata active-profile）由适配器覆盖 |
| `remote.deploy_root` | 远端部署根（相对远端 `$HOME`），如 `ubuntu-amd-ai-setup/engine-vllm-rocm` |
| `remote.src_dir` / `remote.run_dir` | 仅 `cli.py sync-encoder` 使用：fork 源码目录与运行配置目录（相对远端 `$HOME`），用于一次性同步 tokenizer 镜像 |
| `remote.local_encoder_dir` | 仅 Strata：本机 tokenizer 镜像目录（相对仓库根，由 `sync-encoder` 生成）；评测时不再读取目标机源码 |
| `endpoint.base_url` | 远端本机地址（如 `http://127.0.0.1:8082`），用于端口派生与本地模式下的元数据 |
| `endpoint.client_base_url` | 本地评测实际访问的 LAN 地址（如 `http://192.168.31.160:8082`）；缺省由 `config/ubuntu.conf` 的 `server` + `base_url` 端口派生 |
| `endpoint.api_key_file` | 远端 API key 文件（相对远端 `$HOME`）；本地模式经 SSH 只读入本地进程内存，绝不打印、不落盘、不写入结果；可用 `api_key_env` / `local_api_key_file` 覆盖 |
| `endpoint.model` | 结果元数据里的逻辑模型名（`qwen4-35b-a3b`）；llama.cpp 原生接口不校验该字段 |
| `endpoint.metrics_path` | 可选，默认 `/metrics`（vLLM 投机/预填统计用） |
| `limits.max_context` | **基线层**：单请求可达上下文，单请求 token 数（`max(tokens)+npredict`）不得超；须等于非 unified 的 `llm_conf.ctx_size // llm_conf.parallel_slots`，或 `kv_unified=1` 时的 `llm_conf.ctx_size`（此时它就是池宽，见 §2 末条）。⚠️ 还须 ≤ 后端 kernel 上限（Avalon QSA：491520） |
| `limits.max_streams` | **基线层**：引擎确认的并发上限。Avalon=`parallel_slots`，部署/重启时由 `scripts/sync-eval-config.py` 按指纹写入对应 overlay，运行时 `/props total_slots` 必须与之一致；vLLM=`max_num_seqs`，人工保持一致；Strata=1 |
| `llm_conf.file` / `llm_conf.ctx_size` / `llm_conf.parallel_slots` | **仅 overlay**：该基线对应的启动配置指纹，供同步脚本唯一匹配；`file` 只作说明 |
| `llm_conf.kv_unified` / `llm_conf.cache_ram` | **仅 overlay，可选**：同一 `(ctx_size, parallel_slots)` 派生多份基线时用来消歧（如 Avalon H 非 unified / I 为 `-kvu`）；overlay 声明了才参与匹配 |
| `warmup` | 是否执行 §5.1 预热（默认 `true`，不建议关） |
| `suites.<name>.enabled` | **该引擎是否适用**该套件：`true`=适用（不代表 harness 已实现/已跑过）；`false`=不适用，必须带 `reason` |
| `suites.<name>.reason` | `enabled=false` 时必填：不适用原因 + 出处（文档/配置），会进入覆盖报告 |
| `suites.smoke.probe.process_pattern` | 可选：`deployment_probe` 检查的进程匹配子串（见 §6.1/§6.1.1）；声明了 `deployment_probe` 检查就必须提供，缺失即 fail |
| `suites.conformance.checks` | 该引擎适用的接口契约检查 ID 列表（见 §6.6） |
| `suites.conformance.not_applicable` | `{check_id: reason}`：该引擎不适用但仍属 conformance 目录的检查及原因，进入覆盖矩阵 |
| `suites.conformance.params` | 可选：覆盖 §6.6 检查目录中的默认负载参数（工具数/描述长度/推理词汇/多轮规模/`max_tokens` 档位等） |
| `suites.quality.tasks` | 可选：只跑指定任务子集（`instruction` / `extract` / `math` / `longctx` 的子集，见 §6.7；缺省全跑） |
| `suites.quality.repeats` | 可选：每题试次轮数，默认 1 |
| 其余套件参数 | 见 §6 各套件参数；未写项取 §6 默认值 |

**适配器（adapter）职责边界**（阶段 1 实现，供配置对照）：

1. 传输与鉴权：URL、请求体形状、key 读取、流式/非流式解析；
2. 输入构造：`token_ids`（直接给 id 数组）或 `text_exact`（用引擎同款 tokenizer/模板离线编码到精确 target）；
3. 指标提取：从响应 `timings` / `usage` / `/metrics` 增量 / 客户端墙钟取数，并填 `metric_source`；
4. 无缓存控制：按 §5.4 注入参数并读取验证字段；
5. 上限校验：`/props`、`/health`、`max_context`、并发上限；
6. **不做**：套件编排、断言判定、统计聚合、结果落盘、报告渲染（全部在公共层 `suites/`、`metrics.py`、`result.py`、`report.py`）。

## 8. 标准结果格式

### 8.1 目录与命名

```
eval/results/<engine>/<YYYYMMDD-HHMM>-<tag>/
├── summary.json      # 机器真源（schema: eval/schema/summary.schema.json）
└── requests.jsonl    # 每请求一行（schema: eval/schema/request.schema.json）
```

- `<tag>`：语义标签，如 `single-bf16-300k-mtp2`、`ref440257-dflash2`、`conc-maxseq16`；同一 tag 不得重复覆盖（新跑带新时间戳）。
- `summary.run.id` = `<engine>/<YYYYMMDD-HHMM>-<tag>`，与目录一一对应。
- 响应正文（content）默认**不写入**标准结果；需要留存时放同目录 `raw/<case>-<trial>.json`（体积大时由 `.gitignore` 排除）。
- 结果目录可入库（仓库现有 `.gitignore` 未排除 `eval/`）；`requests.jsonl` 只存指标/断言/错误及 conformance 的
  `contract` 结构证据（HTTP 状态/字段计数等），不存正文与密钥。
- 报告按 `run.category` 分三类展示（性能基准 / 能力精度 / 接口契约）；`conformance` 的 `stats` 恒为空，不参与跨引擎排名。

### 8.2 `summary.json` 结构（完整字段约束见 schema）

```json
{
  "schema": "llm-eval/v1",
  "run": {
    "id": "engine-vllm-rocm/20261224-1630-single-bf16-300k-mtp2",
    "suite": "single",
    "tag": "single-bf16-300k-mtp2",
    "started_at": "2026-12-24T16:30:00+08:00",
    "duration_s": 612.0,
    "engine": {
      "id": "engine-vllm-rocm", "adapter": "vllm", "model": "qwen4-35b-a3b",
      "quant": "AWQ-W4A16", "kv_dtype": "bf16", "speculative": "mtp-2",
      "profile": "bf16-300k-mtp2", "max_context": 307200,
      "config_ref": "engine-vllm-rocm/config/eval.json",
      "engine_conf": "engine-vllm-rocm/config/engine-vllm-rocm.conf"
    },
    "env": { "host": "u3950x", "gpu": "Radeon PRO W7900D 48GiB (gfx1100)" }
  },
  "protocol": {
    "prompt_mode": "token_ids",
    "no_cache": { "method": "cache_salt+random_token_ids", "verified": true },
    "temperature": 0, "seed": 42, "npredict": 256, "repeats": 3, "warmup": true,
    "metric_source": {
      "prefill_tok_s": "metrics", "decode_tok_s": "metrics",
      "decode_step_tok_s": "derived", "e2e_tok_s": "client", "ttft_s": "client",
      "client_wall_s": "client", "draft_accept_rate": "metrics",
      "mean_accept_len": "metrics"
    }
  },
  "cases": [
    {
      "case": "4K",
      "params": { "input_tokens": 4096, "npredict": 256, "repeats": 3, "streams": 1, "retrieval": "none" },
      "stats": {
        "prefill_tok_s": { "median": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "n": 3 },
        "decode_tok_s": { "median": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "n": 3 },
        "e2e_tok_s": { "median": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "n": 3 },
        "draft_accept_rate": { "median": 0.0, "min": 0.0, "max": 0.0, "mean": 0.0, "n": 3 },
        "vram_peak_gib": { "median": 43.5, "min": 43.5, "max": 43.5, "mean": 43.5, "n": 3 }
      },
      "checks": { "passed": 3, "total": 3 }
    }
  ],
  "checks": { "passed": true, "failed": [] }
}
```

- `cases[].stats` 的键名必须来自 §4 的指标字段；并发套件的 case 参数含 `streams`、`prompt_tokens`、`npredict`、`repeats`
  （level 模式另含 `level`，roles 模式另含 `roles`），统计 `aggregate_tok_s`、`aggregate_prefill_tok_s`、`per_stream_tok_s`、
  `latency_mean_s`、`latency_max_s` 及各流指标；`ok` 只出现在 `requests.jsonl` 的 `batch-summary` 行，不写入 `stats`。
- `checks.failed` 元素格式：`"<case>/<trial>"`（如 `"256K/r2"`）或 `"<case>/<trial>/<role>"`。
- 根级可选 `reference`（字符串）：负载口径来源说明（当前 `ref440257` 写入 `ModelScope 440257 ...`，`quality` 写入题库口径指针）。
- 覆盖状态（`passed` / `failed` / `not_applicable` / `not_run`）是**报告层**概念，由 `eval.json` 的 `enabled/reason` + `results/` 里是否存在对应 run 合成，不写入单 run 的 `summary.json`。

### 8.3 `requests.jsonl` 每行（完整字段见 schema）

- `kind`: `"request"`（单请求/并发单流）或 `"batch-summary"`（并发批汇总）。
- 单请求行核心字段：`run_id`、`suite`、`case`、`trial`、`name`、`role?`、`stream?`、
  `input_tokens_target`、`prompt_tokens_sent`、`prompt_n`、`cache_n`、`no_cache_verified`、`predicted_n`、`npredict`、
  `prefill_ms`、`prefill_tok_s`、`decode_ms`、`decode_tok_s`、`e2e_tok_s`、`client_wall_s`、`ttft_s`、
  `draft_n`、`draft_n_accepted`、`draft_accept_rate`、`mean_accept_len`、`decode_step_tok_s`、`draft_pos_accept?`、
  `vram_before_bytes`、`vram_peak_bytes`、`vram_total_bytes`、`vram_cards`、`mem_available_before_bytes`、`mem_available_min_bytes`、
  `checks: { exact_input_pass, output_length_pass, retrieval_pass, passed }`、`error`。
- `batch-summary` 行核心字段：`run_id`、`suite:"concurrency"`、`case`、`trial`、`streams`、`wall_s`、`prompt_tokens_total`、
  `predicted_total`、`aggregate_tok_s`、`per_stream_tok_s`、`aggregate_prefill_tok_s`、`latency_mean_s`、`latency_max_s`、
  `ok`、`slot_ids?`、`error`。

### 8.4 报告分层

- **机器层**：`eval/harness/report.py` 只从 `summary.json` 生成单 run 表与跨 run/跨引擎对照表（Markdown / HTML）；
  覆盖报告由 `eval.json` + `results/` 合成（`not_applicable` 必带 `reason`）。
- **人写层**：`engine-*/BASELINE.md`、各 README 的机制分析与选型结论保持手写，数字表引用 `run.id`；
  不再从手写 Markdown 反向解析生成 HTML（`gen-baseline-table.py` 为过渡工具）。
- 历史 Markdown 报告（Avalon `benchmarks/A~H*.md` 等）标注为“历史口径”，不改写、不伪造为机器结果。

## 9. 历史字段对照（迁移用）

| 现有字段 / 写法 | 来源 | 标准字段 |
|---|---|---|
| `prefill_tps`、`prefill_tps_median`、“prefill t/s” | Avalon / Strata / 旧报告 | `prefill_tok_s` |
| `decode_tps_output`、`decode_tps`、`decode_tps_median`、“decode t/s” | Avalon / Strata / 旧报告 | `decode_tok_s` |
| `decode_tps_true_model_steps`、`decode_tps_true_steps_median`、“真实步/s”、`true decode t/s` | Avalon / Strata | `decode_step_tok_s` |
| `avg_tps`（MTP 选型 json）、`AggregateTokPerSec`、`PerStreamTokPerSec` | vLLM | `e2e_tok_s`、`aggregate_tok_s`、`per_stream_tok_s` |
| `draft_accept_rate`、“草稿接受率” | Avalon / Strata / vLLM | `draft_accept_rate` |
| `accept_per_draft_token`（= `accepted / draft_tokens`）、`drafts`/`draft_tokens`/`accepted` | vLLM MTP json | `draft_accept_rate`（token 级，与 timings 同口径；跨 k 不可直接比）、`draft_steps`/`draft_n`/`draft_n_accepted` |
| `mean_accept_len`、“mean len” | vLLM / Avalon H 报告 | `mean_accept_len` |
| `draft_n` / `draft_n_accepted` / `true_decode_steps` | Avalon / Strata | 同名（`requests.jsonl`） |
| `ttft_s` | Strata | `ttft_s` |
| `no_cache_verified` | Avalon / Strata | 同名 |
| `vram_peak_bytes`、`vram_peak_gib_max`、“峰值显存” | Avalon / Strata / 旧报告 | `vram_peak_bytes`（原始）/ `vram_peak_gib`（统计） |
| `mem_available_min_bytes`、`mem_available_min_gib` | Avalon / Strata | `mem_available_min_bytes` / `mem_avail_min_gib` |
| 请求前显存/内存基线、`vram_cards` 逐卡峰值/总量、显存峰值增量、内存可用降幅 | 新增（方案 B，旧脚本无） | `vram_before_bytes`/`mem_available_before_bytes`/`vram_cards`（行）；`vram_before_gib`/`vram_peak_delta_gib`/`mem_avail_before_gib`/`mem_avail_drop_gib`（stats） |
| `MeanLatency` / `MaxLatency` | vLLM bench-conc.ps1 | `latency_mean_s` / `latency_max_s` |
| `MeanLatency` 之外的 `PromptTokPerSec` / `CompletionTok` / `WallSec` | vLLM bench-conc.ps1 | `aggregate_prefill_tok_s` / `predicted_total` / `wall_s` |

## 10. 版本与变更规则

- 规范版本写在 `summary.json` 的 `schema`（`llm-eval/v1`）与 `eval.json` 的 `schema`（`llm-eval-config/v1`）。
- 改指标公式、改断言条件、改字段语义 → 必须升 `v2` 并保留旧版本 schema（`schema/summary.v1.schema.json` 形式）供历史结果读取。
- 只增可选字段、不改语义 → 保持 `v1`，更新 schema 与对照表。
- 新增套件或新增 prompt_mode → 先改本文件 §5/§6，再改 schema 与实现。
