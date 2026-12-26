# eval/harness/ — 公共评测脚本

> **当前状态（阶段 1，2026-12-25）：已实现 `smoke`、`single`、`ref440257`、`concurrency`、`spec_stats`、`conformance` 与 `quality` 套件**（`single` 三引擎统一流式；`ref440257` 能力/精度：Avalon `/apply-template` + `/tokenize`、Strata 离线编码、vLLM `/tokenize` chat 模板 + 精确 token id，三引擎均适用；`concurrency` 适用 Avalon/vLLM，Strata 暂不支持多流、配置禁用；`spec_stats` 适用 vLLM `/metrics` 草稿接受统计，Avalon/Strata 配置禁用；`conformance` 为独立类别「接口契约」，引擎专属 pass/fail，不进性能套件、不做跨引擎排名；`quality` 为自建确定性任务题库——指令遵循/结构化抽取/数学应用/长上下文理解 4 类 56 题，零外部数据集、无 LLM 裁判，三引擎均适用，见 `eval/QUALITY-DESIGN.md`）。
> `smoke` 已在 vLLM 8082 实测通过；`single` 已在 vLLM 8082 做 1K prompt/32 tok 轻量实测通过（Avalon 服务已可达但 `single` 实测尚未入库；Strata/vLLM 服务未运行，仅离线假服务端测试）。
> `ref440257` / `quality` 已对真实服务跑通入库（Avalon I-384K：`eval/results/engine-llamaccp-avalon/20261226-0749-i393-ref440257`、`.../20261226-0752-i393-quality`；**vLLM quality 现行档 `eval/results/engine-vllm-rocm/20261226-0806-v-quality-seedfix-r3`，149/168，seed 已进入采样**）；vLLM 侧其余套件（`concurrency` / `spec_stats` / `conformance` / `ref440257`）仍仅离线假服务端测试。
> 实现遵循 `eval/SPEC.md`（`llm-eval/v1`）与 `eval/schema/*.schema.json`。**执行位置拆分（2026-12-25）**：
> `cli.py run` 一律在本地跑 API 类测评（HTTP LAN 直连目标服务），本地环境必须预先搭建好；
> 只有目标机临场显存/内存采样与 `deployment_probe` 留在远端（经 SSH 注入 `sampler.py`/`probe.py` 执行，不落盘、不上传测评代码）；
> **没有上传 harness 到目标机执行的兜底模式**。Strata 的 `text_exact` 精确编码通过本机 tokenizer 镜像完成
> （`sync-encoder` + `pip install jinja2 regex`）。公共 harness 自身仍只用标准库。

## 已实现模块

```
eval/harness/
├── cli.py              # 入口：run（本地拆分执行）/ run-local（进程内测试入口）/ sync-encoder
├── runtime.py          # 进程内运行时上下文（api_key、sample_feed、probe_collector、target_host）
├── remote_exec.py      # 远端证据采集（SSH stdin 注入 sampler.py / probe.py，目标机零落盘）
├── engine_config.py    # 读取并校验 engine-*/config/eval.json
├── http_client.py      # 标准库 HTTP 客户端（请求/SSE 流式、客户端墙钟、Bearer 鉴权）
├── apikey.py           # 本地进程内注入/读取 API key（只在内存中，不打印/不落盘）
├── schema_check.py     # 标准库 JSON Schema 子集校验器（$ref/oneOf/allOf/if-then 等）
├── result.py           # summary.json / requests.jsonl 写出 + schema 自校验
├── prompts.py          # 输入构造：随机 token id（含并发 seed 规则/短 prompt=50）、text_exact fit_exact、CODES、SPEC_PROMPTS、REF_SHORT/REF_NIAH/NIAH_TOPICS/build_niah_text（ref440257）
├── metrics.py          # §4 指标公式唯一实现、舍入、聚合 {median,min,max,mean,n}、Prometheus 解析（含带标签/按 position）
├── sampler.py          # 公共资源采样器（single/ref440257/concurrency/spec_stats/quality 共用）：0.5s 采样，首点为基线，输出基线/峰值/最小值/逐卡 vram_cards（无文件则为 None）
├── probe.py            # smoke deployment_probe 证据采集：读主机 /proc 与 /sys（进程 cmdline/显存 fdinfo/meminfo/status/smaps、逐卡显存），cmdline 脱敏；不发 HTTP 请求
├── quality/            # quality 题库（SPEC §6.7，见 eval/QUALITY-DESIGN.md）：curated.py T1-T3（约束 20/抽取 12/数学 16）+ longctx.py T4（4 问题类型 × 8K/32K 档）+ graders.py 12 个确定性判分器；每题带满足全部约束的黄金示例响应；零外部数据集、无 LLM 裁判
├── adapters/
│   ├── base.py         # 公共检查 health/auth/models/chat/chat_stream/props/deployment_probe + single/ref440257/concurrency/spec_stats/conformance/quality 接口与能力声明
│   ├── conformance.py  # 9 类接口契约检查实现（工具 schema/工具调用解析/reasoning_effort/推理分离/流式顺序/多模态/超大载荷）；仅 pass/fail + contract 结构证据
│   ├── llamacpp.py     # Avalon：completion；single 原生 /completion SSE（stop:true+timings）；ref440257 /apply-template（thinking off）+ /tokenize（content）精确编码；concurrency 复用同协议并记录 id_slot，preflight 校验 /props total_slots == limits.max_streams；conformance 声明 large_payload_multiturn/multimodal_image
│   ├── strata.py       # Strata：health 需 loaded=true；single/ref440257 走 /v1/chat/completions SSE + 离线精确编码；不声明并发能力；conformance 声明 large_payload_multiturn
│   └── vllm.py         # vLLM：chat/健康扩展；single 走 /v1/completions SSE + cache_salt + /metrics 增量；ref440257 /tokenize chat 模板精确 token id；concurrency 流式但不查 /metrics；spec_stats 文本 prompt；探测 /version 与 spec_decode 指标名（_total 别名）、不变式校验、runtime 元数据；conformance 声明全部 9 类检查
└── suites/
    ├── smoke.py        # smoke 编排：按 eval.json checks 顺序执行、汇总 checks、组装 summary/rows
    ├── single.py       # single 编排：预检、预热、逐 trial 流式请求、断言、统计、summary/rows
    ├── ref440257.py    # ref440257 编排：短文本 3 类 + NIAH 3 档精确构造、精确输入/满长度/检索断言、stats 与 reference 字段
    ├── concurrency.py  # concurrency 编排：只测配置档位、slot/上限预检、barrier 同步开火、逐流断言、batch-summary、统计
    ├── spec_stats.py   # spec_stats 编排：固定文本 prompt 串行轮次、逐请求 /metrics 增量聚合、Pos/MTP 接受统计、summary/rows
    ├── conformance.py  # conformance 编排：配置/能力/载荷预检、逐检查 pass/fail、contract 证据、summary.stats={}（无性能统计、无排名）
    └── quality.py      # quality 编排：题库构建、text_exact 编码、early-EOS 执行（ignore_eos=false）、约束级判分证据、summary/rows
```

未实现（后续阶段 1 续写）：`report.py`（`coverage` / `report` 子命令）。

## CLI 用法（当前可用：smoke、single、ref440257、concurrency、spec_stats、conformance、quality）

```bash
# 跑 smoke（本地执行，结果写入 eval/results/<engine>/<YYYYMMDD-HHMM>-<tag>/）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite smoke --tag smoke

# 跑 single（三引擎统一流式；配置来自 engine-*/config/eval.json 的 suites.single）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite single --tag single

# 跑 ref440257（能力/精度：短文本 3 类 + NIAH 4K/16K/32K；三引擎均适用）
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite ref440257 --tag ref440257
python eval/harness/cli.py run --engine engine-vllm-rocm --suite ref440257 --tag ref440257
python eval/harness/cli.py run --engine engine-strata-rdna3 --suite ref440257 --tag ref440257

# 跑 concurrency（只测 suites.concurrency 配置的档位；Avalon/vLLM 适用，Strata enabled=false）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite concurrency --tag concurrency
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite concurrency --tag concurrency

# 部署基线（Avalon H/B）：默认读 config/baselines/active，也可显式指定；tag 里带上基线名便于检索
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite single --baseline H --tag h-single
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite concurrency --baseline B --tag b-concurrency

# 跑 spec_stats（vLLM：3 固定 prompt x 300 tok x 4 轮；/metrics 逐请求增量）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite spec_stats --tag spec_stats

# 跑 conformance（独立类别：引擎专属接口契约 pass/fail，不进性能套件/不做跨引擎排名）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite conformance --tag conformance
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite conformance --tag conformance
python eval/harness/cli.py run --engine engine-strata-rdna3 --suite conformance --tag conformance

# 跑 quality（自建确定性任务题库：指令遵循/抽取/数学/长上下文，允许提前 EOS）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite quality --tag quality
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite quality --tag quality
python eval/harness/cli.py run --engine engine-strata-rdna3 --suite quality --tag quality

# 可选参数：--no-resource-sample（跳过远端显存/内存采样；conformance 自动跳过）
#           --ssh-target user@host（默认：SSH_TARGET 环境变量 > config/secret 的 user + config/ubuntu.conf 的 server）
# 本地环境缺项时预检会打印安装/配置提示并退出 1（不是退回目标机执行）；需 Python ≥3.10、OpenSSH、HTTP 端口可达、API key。
# 同一 tag 同一分钟会撞目录名（结果为 <YYYYMMDD-HHMM>-<tag>）；补跑换 --tag，不覆盖已有结果

# Strata 本地精确编码器镜像（一次性，需本机 pip install jinja2 regex）
python eval/harness/cli.py sync-encoder --engine engine-strata-rdna3
```

执行流程（`run`，唯一执行路径）：

1. 本地读取并校验 `engine-*/config/eval.json`（深合并 `config/baselines/<active>.json` 后才是完整配置，`--baseline` 可覆盖），确认 `suites.<suite>.enabled=true`（不适用套件直接报错并打印 `reason`）；
2. 本地环境预检并给出可操作提示：Python ≥3.10、SSH 免密、HTTP API 可达、API key（本地 `api_key_env` / `local_api_key_file` > SSH 内存读远端 `endpoint.api_key_file`）、Strata 本地镜像与依赖；
3. 需要目标机临场资源时，建立一条长连 SSH 把 `sampler.py` + 采集驱动经 stdin 注入远端 `python3 -u -`（不写文件、不上传 tar），0.5s JSONL 回传显存/内存样本；`smoke.deployment_probe` 同理单次注入 `probe.py` 回传脱敏证据；
4. 本地进程内运行 `run-local` 编排（HTTP 指向 `endpoint.client_base_url` 或由 `config/ubuntu.conf` server 派生），直接写 `eval/results/<engine>/<YYYYMMDD-HHMM>-<tag>/`；`env.host` 仍为目标机主机名，`env.notes` 记录执行位置；
5. 退出码：`0` 全部通过，`2` 有检查/trial 失败（结果仍落盘），`1` 运行/配置/预检/预热/SSH 错误。

`run-local` 是**本地进程内**的直接执行入口（离线单测与内部编排使用，不会上传到目标机）：`--config <eval.json> --suite smoke|single|ref440257|concurrency|spec_stats|conformance|quality --run-id <engine>/<stamp>-<tag> --tag <tag> --out-dir <dir>`；
`--out-dir` 已存在且非空时拒绝执行（退出码 1），不覆盖旧结果。`concurrency` 的 stdout 会额外打印
`[PASS|FAIL] <case>-r<trial> batch streams=N ok=<passed>/N`（batch-summary 行）。

## smoke 检查项与契约

标准 5 项：`health`、`auth`、`models`、`chat`、`chat_stream`（断言与产物形状见 `eval/SPEC.md` §6.1）。
另有共享扩展检查 `deployment_probe`（三引擎均声明）：部署后专项探测启动参数/显存/内存，不发 HTTP 请求、
直接读主机 `/proc`+`/sys`，证据写入行内 `probe` 字段（见 `eval/SPEC.md` §6.1/§6.1.1）。
引擎扩展检查由各引擎 `eval.json` 的 `suites.smoke.checks` 显式列出：

| 引擎 | 默认 `checks`（当前 eval.json） |
|---|---|
| Avalon（`llamacpp`） | `health, auth, models, chat, chat_stream, props, completion, deployment_probe` |
| Strata（`strata`） | `health, auth, models, chat, chat_stream, props, deployment_probe` |
| vLLM（`vllm`） | `health, auth, models, chat, chat_stream, health_generate, version, tokenize_roundtrip, metrics, deployment_probe` |

- `suites.smoke.checks` 省略时使用适配器 `default_checks`；出现未实现的检查名时该检查记失败（`unsupported check`）。
- `requests.jsonl` 每检查一行，`trial` 为检查在列表中的序号，`name` 为检查名；smoke 的
  `exact_input_pass/output_length_pass/retrieval_pass` 恒为 `null`，通过的判定看 `passed` 与 `error`。
- 失败不中断后续检查；`summary.json` 的 `checks.passed` 为整体结论，`checks.failed` 为失败检查名列表。

## single 套件契约（三引擎统一流式，SPEC §6.2）

- 流程：预检（`max(tokens)+npredict ≤ limits.max_context`、`prompt_mode`/`retrieval` 与适配器能力、API key）→
  warmup（不计入结果，失败中止退出 1）→ 每 case × trial 串行执行流式请求 → 逐 trial 断言 → 仅通过的 trial 聚合到 case 统计。
- 统一协议：`temperature=0`、`seed=42`、满长度 `npredict`；`token_ids` 每 trial 用 `2001+1000*case+trial` 生成不同随机 token 序列；
  `text_exact` 用服务端同款 tokenizer + chat template 编码到精确 target（每 trial 文本不同）。
- 逐引擎差异：
  | 引擎 | 流式接口 | 输入 | 计时/指标来源 | 无缓存验证 |
  |---|---|---|---|---|
  | Avalon | `POST /completion` SSE（无 `[DONE]`，最终块 `stop:true` + `timings`） | 随机 token id 数组 | 响应 `timings`（prefill/decode/草稿）+ 客户端 `ttft_s`/`client_wall_s` | `cache_prompt:false` + `timings.cache_n == 0` |
  | Strata | `POST /v1/chat/completions` SSE（`enable_thinking:false`、`stream_options.include_usage`） | 精确 token 数文本（本机 `remote.local_encoder_dir` 镜像的服务端同款 tokenizer；`codes` 时埋 3 暗号） | 最终块 `timings`/`usage` + 客户端 `ttft_s`/`client_wall_s` | `cache_prompt:false` + `cache_n == 0` + `prompt_n == target` |
  | vLLM | `POST /v1/completions` SSE（`ignore_eos`、`stream_options.include_usage`、唯一 `cache_salt`） | 随机 token id 数组 | 每 trial 前后 `/metrics` 快照增量（`request_prefill_time_seconds` / `request_decode_time_seconds`、`spec_decode_*`）+ 客户端 `ttft_s`/`client_wall_s` | `cached_tokens == 0` 且/或 `Δprefill_kv_computed_tokens == prompt_tokens`（可得项全部成立） |
- **vLLM 独占要求**：每 trial 要求 `Δprefill_time_seconds_count == Δdecode_time_seconds_count == 1`（请求后轮询最多约 10s 等待 metrics 落账）；
  若期间有其它请求并发，该 trial 直接以 `metrics contaminated` 失败（不静默采信）。`client_wall_s` 只量 HTTP 流，不含 metrics 轮询。
- 断言（§5.5）：`exact_input_pass`（target 与服务端评估数一致且无缓存验证通过）、`output_length_pass`（`predicted_n == npredict`）、
  `retrieval_pass`（`codes` 全命中；`none` 恒真）；失败 trial 的 `error` 写明原因，不进入统计分布。
- 产物：`summary.protocol` 记录 `prompt_mode/no_cache/temperature/seed/npredict/repeats/warmup/metric_source`；
  `summary.run.engine` 含 SPEC §5.6 元数据（`quant`/`kv_dtype`/`speculative`/`profile`/`max_context`，静态项来自 `eval.json` 的 `engine_meta`，Strata 的 `profile`/`speculative` 由 `active-profile` 动态给出）；
  `cases[].params = {input_tokens, npredict, repeats, streams:1, retrieval}`；`checks.failed` 为 `"<case>/r<trial>"` 列表。
  结果写出前经 `result.py` 校验 `summary.schema.json` / `request.schema.json`。

## concurrency 套件契约（SPEC §6.4）

- 适用：Avalon（`llamacpp`）与 vLLM（`vllm`）；**Strata 不适用**（`engine-strata-rdna3/config/eval.json` 的
  `suites.concurrency.enabled=false` + `reason`；适配器不声明并发能力，强制启用也会在运行前报错）。
- 参数：`levels`、`prompt_tokens`（`0` → 短 prompt 50 token）、`npredict`（默认 256）、`repeats`（默认 1）、可选 `roles`
  （`[{name, prompt_tokens, npredict, count}]`，指定时忽略 `levels×prompt_tokens`）。**只测配置定义的并发档位**：
  `levels=[1,2]` 只生成 N1/N2 两个 case；`prompt_mode` 固定 `token_ids`。
- 预检（发请求前，失败退出 1）：配置合法性/重复项、每条流 `tokens+npredict ≤ limits.max_context`、
  任意 case 流数 `≤ limits.max_streams`；运行时 Avalon `GET /props` 要求 `total_slots == limits.max_streams`
  （不一致拒绝，提示重新部署同步）；vLLM 上限取 `limits.max_streams`（= `max_num_seqs=16`）。超档拒绝运行不排队。
- Avalon slot 同步：`engine-llamaccp-avalon/scripts/sync-eval-config.py` 读 `config/llm.conf` 的
  `ctx_size` + `parallel_slots`，在 `config/baselines/*.json` 的 `llm_conf` 指纹里找唯一匹配的 overlay，
  校验 `limits.max_context == ctx_size // parallel_slots`，只改该 overlay 的 `limits.max_streams`，
  并把 `config/baselines/active` 指向它（`parallel_slots=auto` 告警不改写；指纹无匹配/多份匹配直接报错），
  由部署/重启脚本（`05-install-service.sh`、`start-once.sh`、`restart-service.sh`）自动调用。
- 执行：每批主线程先构造全部流 prompt（任一失败整批失败且不启动线程），随后 N 个线程在 `threading.Barrier(N)`
  同步开火；批墙钟为 barrier 释放到最晚流结束；`ResourceSampler` 覆盖整批并写入每条 request 行。
  每批输出 N 条 `kind=request` 行 + 1 条 `kind=batch-summary` 行（`ok="passed/N"`、`wall_s`、`aggregate_tok_s`、
  `per_stream_tok_s`、`aggregate_prefill_tok_s`、`latency_mean_s`、`latency_max_s`、`slot_ids`、`error`）。
- 协议/指标：Avalon 复用原生 `/completion` SSE（`cache_prompt=false`、每流独立随机 token、`timings` + `id_slot`）；
  vLLM 流式 `/v1/completions` + 每流唯一 `cache_salt` + `include_usage`，**并发批不查 `/metrics`**
  （每流仅客户端 `e2e_tok_s`/`ttft_s`/`client_wall_s` 与 usage 计数，`no_cache_verified=(cached_tokens==0)`）。
- 断言/统计：`exact_input_pass`（`prompt_tokens_sent == prompt_n == target` 且无缓存验证为 true）、
  `output_length_pass`（`predicted_n == stream_npredict`）、`retrieval_pass=true`；只有**整批全部流通过**才进入
  `cases[].stats`（批次指标取 batch-summary 行，流指标取 request 行；`ok` 不进 stats）；失败批记入
  `checks.failed` 为 `"<case>/r<trial>"`。退出码同 single：0 全部通过 / 2 有失败且结果落盘 / 1 配置/预检/预热/取 key 失败。

## ref440257 套件契约（SPEC §6.3）

- 能力/精度套件：短文本 3 类（`english_tech` / `code_hip` / `chinese_reasoning`，thinking off）+ NIAH 3 档
  （`4K`=3090 / `16K`=12298 / `32K`=24574 tokens，校验串 `RDNA3-W7900D-<label>` 埋在文档中段）；主判通过率与检索命中，
  timings/资源字段仅作固定负载参考，不与 `single`/`concurrency` 合并性能排名。
- 参数：`npredict`（默认 256）、`repeats`（默认 2，作用于 6 个 case）；预检 `max(NIAH target)+npredict <= limits.max_context`；
  prompt_mode 固定 `text_exact`。`eval.json` 未声明 `ref440257_prompt_modes` 的适配器在预检前报
  `adapter <name> does not support the ref440257 suite`（三引擎均已声明；预检阶段另校验 Avalon `/props.chat_template`）。
- 执行：短文本用适配器 `prepare_text_prompt(固定文本)`；NIAH 用 `build_niah_text(count, target, code, trial_tag)` 精确构造并
  `prepare_text_prompt(..., expected_tokens=target)` 校验；`execute_ref_prompt` 走 `single` 同款流式执行与指标提取。
  - Avalon：`/apply-template`（`add_generation_prompt=true`、`chat_template_kwargs.enable_thinking=false`）→ `/tokenize`（`content` 模式，注意 messages 会静默返回空 tokens）取精确 token id → `/completion`（`cache_prompt=false` + timings）。
  - Strata：本机镜像中的服务端同款 tokenizer + chat template 离线编码，`/v1/chat/completions` + `cache_prompt=false`。
  - vLLM：`/tokenize`（messages + `add_generation_prompt=true` + `enable_thinking=false`）拿精确 token id → `/v1/completions`（`cache_salt` + `/metrics` 增量）。
- 断言：`exact_input_pass`（`prompt_tokens_sent == prompt_n == target`，usage 若存在也相等，且 `no_cache_verified`）、
  `output_length_pass`（`predicted_n == npredict`，usage 若存在也相等）、`retrieval_pass`（短文本回答非空；NIAH 回答含校验串）。
  失败行写 `error` 并由 `checks.failed="<case>/r<trial>"` 记录，不进 stats。
- 产物：`requests.jsonl` 每 trial 一行（字段同 `single`，含资源基线/峰值/逐卡）；6 个 case 顺序固定；
  `summary.protocol` 含 `prompt_mode="text_exact"`/`no_cache`/`metric_source`/`npredict`/`repeats`/`warmup`；
  根级 `reference` 记录口径来源；case `params` 含 `kind`/`input_tokens`/`task|label+expected_code`/`retrieval`。
- 退出码：全部通过 0；任一 trial 失败 2 且结果落盘；配置/预检/预热/取 key 失败 1。

## spec_stats 套件契约（SPEC §6.5）

- 适用：需要独立草稿接受统计的 A/B（当前 vLLM `source=metrics`）；Avalon / Strata 配置 `suites.spec_stats.enabled=false`
  + `reason`（草稿统计随 `single` timings 产出；适配器不声明 spec_stats 能力，强制启用会在发请求前报
  `does not support spec_stats`）。
- 参数：`source`（默认 `metrics`，当前只实现 vLLM `metrics`）、`prompts`（固定 prompt 数 1..3，默认 3，取自
  `prompts.SPEC_PROMPTS`）、`npredict`（默认 300）、`repeats`（默认 4 轮）；预检 `npredict < limits.max_context`。
- 预检/不可用语义：`adapter.preflight_spec_stats` 先探测 `/version` 与 `/metrics` 必需计数器（`num_drafts` /
  `num_draft_tokens` / `num_accepted_tokens`，兼容 `_total` 别名）；缺失时发一次不计分短探测请求再探（兼容计数器
  首请求后才注册），仍缺失直接失败退出 1 并报 `spec_stats unavailable: <缺失指标名> (vLLM <version>)`，不发计分请求。
  `accepted_per_pos` 缺失不阻塞（只省略 `draft_pos_accept`）。
- 执行：每轮串行请求 `prompts` 条固定英文 prompt（`/v1/completions` 流式文本、`cache_salt` 每请求唯一、
  `temperature=0`、`seed=42`、`ignore_eos`、`include_usage`），每请求前后 `/metrics` 快照增量 + `count` 增量必须为 1；
  产物为一轮一行 `kind=request`（`case="spec"`、`name="spec-r<trial>"`），`summary.cases=[{case:"spec", ...}]`，
  `stats` 为各轮 `{median,min,max,mean,n}`（`STAT_FIELDS` + `draft_steps`/`draft_n`/`draft_n_accepted`），
  `draft_pos_accept` 在每轮行内（按位置接受率数组）。
- 断言/统计：`exact_input_pass=(no_cache_verified && prompt_n 可得)`、`output_length_pass=(predicted_n == prompts*npredict)`、
  `retrieval_pass=true`；失败轮记 `checks.failed="spec/r<trial>"` 且不进入 stats；退出码同 single。
- 资源峰值：`ResourceSampler` 覆盖整轮（3 条 prompt 串行期间），基线 `vram_before_bytes`/`mem_available_before_bytes`、
  峰值 `vram_peak_bytes`/`vram_total_bytes`/`mem_available_min_bytes` 与逐卡 `vram_cards` 写入该轮行，并随 `STAT_FIELDS`
  聚合为 `vram_peak_gib`/`vram_total_gib`/`mem_avail_min_gib`/`vram_before_gib`/`vram_peak_delta_gib`/
  `mem_avail_before_gib`/`mem_avail_drop_gib`（逐卡明细仅保留在行内）。
- 口径/校验：`draft_accept_rate=Σaccepted/Σdraft_tokens`（token 级，与 timings 同口径）；`mean_accept_len=1+Σaccepted/Σdrafts`；
  每请求校验 `|predicted_n − accepted − Δdrafts| ≤ 2`，超出报 `spec_decode invariant mismatch`；
  实际 `/version` 与解析到的指标名写入 `summary.run.engine.runtime.spec_decode` + `engine_version`（`single` 也写入，
  缺失时 `single` 不失败但 `available=false` + `reason`）。

## conformance 套件契约（SPEC §6.6，独立类别）

- **定位**：引擎专属接口契约验收，只判 pass/fail + `contract` 结构证据，不采吞吐/延迟/资源指标，
  不做跨引擎排名；由早期 HTTP 探针脚本收编而来（原 `probes/` 已清理）。
- **配置**：`suites.conformance` 的 `checks` 列出适用检查 ID，`not_applicable` 以 `{check_id: reason}`
  记录不适用检查及原因，`params` 覆盖默认负载参数。适配器以 `conformance_checks` 声明能力，配置 unsupported
  检查在发请求前报错。
- **检查目录（9 类）**：`tool_schema_large`（31 工具 × 220 字符 + 1200 行 system prompt + `tool_choice=auto` 不 400）、
  `tool_call_parse`（`get_weather`/`city` 参数解析）、`reasoning_effort_compat`（`accepted` 全 200、`rejected` 全 400）、
  `reasoning_content_split`（`reasoning_content` 与 `content` 分离且不泄漏 `<think>`）、
  `reasoning_stream_order`（SSE 思考 delta 不晚于正文 delta，对应 `reports/minimax-code-bug-report-first-token-newline.md`）、
  `multimodal_image`（PNG `image_url` 200）、`multimodal_video`（需 `params.video_data_url` 真实样片）、
  `multimodal_unsupported`（`audio_url` 与 `type:"file"` 均 400）、
  `large_payload_multiturn`（12 轮 × 30K 字符 + 可选 6 工具 + `max_tokens=64000/8192` 均 200）。
- **预检**：配置合法性/未知/重复/`checks` 与 `not_applicable` 重叠/适配器能力/`multimodal_video` 缺样片/
  `large_payload_multiturn` 估算 `(chars_per_round*rounds)//4 + max(max_tokens) > limits.max_context`；
  不做 warmup、不采样资源。
- **产物**：`summary.run.suite="conformance"`、`summary.run.category="conformance"`、`protocol.warmup=false`、
  `protocol.metric_source={}`、`cases[0].stats={}`、`cases[0].params` 含 `checks`/`not_applicable`/`params`；
  `requests.jsonl` 每检查一行 `case="conformance"`，`exact_input_pass/output_length_pass/retrieval_pass=null`，
  可带 `contract` 结构证据（HTTP 状态/字段计数/工具名/token 数等，不含响应正文、密钥或耗时字段）。
- **退出码**：全部通过 0；任一检查失败 2（结果仍落盘）；配置/预检/取 key 失败 1。

## quality 套件契约（SPEC §6.7，自建确定性任务题库）

- **定位**：能力/精度套件；4 类 56 题（`instruction` 约束 20 / `extract` 抽取 12 / `math` 数学 16 /
  `longctx` 长上下文 8），题库是 harness 内 Python 模块（`eval/harness/quality/`，随本地 harness 一起执行），
  零外部数据集、无 LLM 裁判；每题期望答案唯一可推导、判分为纯函数，证据存行内 `quality` 对象、不存响应正文。
  设计决策见 `eval/QUALITY-DESIGN.md`。
- **执行**：`prompt_mode=text_exact`（与 ref440257 同编码链路）；`temperature=0`、`seed=42`；
  **npredict 为生成上限、允许提前 EOS**——以 `ignore_eos=false` 发送（与 single/ref440257 的
  `ignore_eos=true` 相反；Strata 走 OpenAI chat 天然 EOS，参数不上线）。各任务 npredict：
  instruction/math 256、extract/longctx 128。种子实例化任务（extract/math/longctx）用
  `trial_seed(case_index, trial)` 实例化，题干与期望答案同种子推导。
- **断言**：`exact_input_pass`（`prompt_tokens_sent == prompt_n` 且无缓存验证；longctx 另须等于档位目标）、
  `output_length_pass`（`1 ≤ predicted_n ≤ npredict`）、`retrieval_pass`（约束级判分全通过）；
  `passed = 三者同时成立`。失败行写 `error`、记入 `checks.failed="<case>/r<trial>"`、不进 stats。
- **预检**：配置合法性（`tasks` 子集/`repeats`）→ longctx 最大档目标 + npredict ≤ `limits.max_context` →
  适配器能力（`quality_prompt_modes` 须含 `text_exact`）→ 编码器就绪（委托 ref440257 探针）→ warmup。
- **产物**：`summary.run.suite="quality"`（**不写 `run.category`**）；`protocol` 省略 `npredict`（逐 case 不同，
  写入 `cases[].params.npredict`）；行内可选 `quality={task, family, seed, checks:[{id, expected?, passed}]}`；
  `reference` 指向 SPEC §6.7 与 `eval/QUALITY-DESIGN.md`。头条分数为任务通过率
  `Σ cases[].checks.passed / Σ cases[].checks.total`（现有字段表达，不新增 schema 字段）。
- **退出码**：全部通过 0；任一题失败 2（结果仍落盘）；配置/预检/取 key 失败 1。

## 实现约束（硬要求）

- **按职责拆分执行位置**：API 可远程调用的测评一律留在本地（不上传测评代码到目标机，避免占用目标机 CPU/内存干扰性能）；只有必须读目标机 `/proc` + `/sys` 的临场显存/内存采样与 `deployment_probe` 留在远端，且采集代码经 stdin 注入、不在目标机落盘。
  本地环境（Python ≥3.10、OpenSSH、HTTP 端口可达、API key、Strata 镜像）必须事先搭建好；缺项只提示安装/配置并退出，**没有退回到目标机执行 harness 的模式**。
  API key 只存在于本地进程内存（Bearer 头），不打印、不进命令行参数、不写结果。
- **结果只由 harness 写**：写出前用 `schema_check.py` 对照 `eval/schema/*.schema.json` 自校验；
  不覆盖同 tag 已有目录；响应正文不写入标准结果。
- **可移植**：适配器之外不出现引擎名分支；引擎差异全部来自 `engine-*/config/eval.json`。
- **测试**：`python -m unittest discover -s eval/tests -t . -v`（离线假服务端，不连远端、不读真实 key）。

## 阶段 1 后续（未完成）

- `ref440257` / `quality` 已对真实服务跑通入库：Avalon I-384K（`quality` 50/56、`ref440257` 12/12）、vLLM quality（`20261226-0806-v-quality-seedfix-r3`，repeats=3，149/168）；vLLM 侧 `concurrency` / `spec_stats` / `conformance` / `ref440257` 端点待补真实轻量实测入库（`spec_stats` 全量 3×300×4、`ref440257` 3 短文本 + 3 档 NIAH ×2、`concurrency` 档位）。
- `report.py`：`report --run` / `--compare`、`coverage` 覆盖矩阵（`passed/failed/not_applicable/not_run + reason`）；报告层展示资源峰值（`vram_peak_gib`/`vram_total_gib`/`mem_avail_min_gib`）、基线（`vram_before_gib`/`mem_avail_before_gib`）与增量（`vram_peak_delta_gib`/`mem_avail_drop_gib`），逐卡 `vram_cards` 从 `requests.jsonl` 读取展示。
- 验收：Strata `single`（`text_exact` + 暗号）与 `ref440257` 指标与旧结果在噪声范围内一致，且满足 summary schema；
- 旧 `test-bench-stream.py` 的假服务端用例迁入 `eval/tests/`。
