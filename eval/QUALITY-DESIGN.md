# quality 套件设计（自建确定性质量任务）

> **口径真源是 `SPEC.md` §6.7**；本文档补充设计决策、实现结构与测试策略，不复述指标公式。
> 套件状态：**已实现，离线单测通过（51 个）**；真实服务实测待引擎可达后入库。

## 1. 目标与定位

`quality` 是**能力/精度**类套件（SPEC §1），评测模型在**确定性、自建**任务题库上的基础输出质量：

- **零外部数据集**：题库全部人工策展或「模板 + 种子」生成，零污染风险、零数据集许可问题；
- **零 LLM 裁判**：每题期望答案唯一可推导，判分完全基于规则（纯函数），同一响应文本永远判分一致；
- **零网络依赖**：题库是 harness 内的 Python 模块，随本地 harness 进程直接加载执行（评测请求本身走 LAN HTTP）。

与既有套件的关系：`ref440257` 是固定负载复刻（精度/复现基准，引用公开数据集 440257 的 NIAH 设计），
`quality` 是自建题库（能力广度：指令遵循 / 结构化抽取 / 数学应用 / 长上下文理解）。两者同为能力/精度类，
主判通过率，不与性能套件合并排名。

## 2. 设计原则

1. **期望答案唯一可推导**：种子实例化任务（T2/T3/T4）的题干与期望答案由**同一种子**经同一生成器产出，
   期望值不经过模型、不依赖外部答案库。
2. **确定性判分**：判分器是「响应文本 + 期望值」的纯函数；检查行只序列化 `{id, expected?, passed}`，
   判分 callable 本身绝不落盘。
3. **可复现**：采样 temperature=0、seed=42（SPEC §5.2）；实例种子为 `prompts.trial_seed(case_index, trial)`，
   每 case/每 trial 文本不同且答案唯一推导。
4. **抗污染**：题目不照搬公开基准；模板 + 种子使表面文本随种子变化，背题无收益。
5. **证据保留、正文不落盘**：约束级 pass/fail 证据写入行内 `quality` 对象，**不存响应正文**
   （与 conformance `contract` 字段同一纪律）；pass/fail 仍以 `checks.passed` 与 `error` 为准。
6. **题库载体为 Python 模块**：harness 全在本地执行，Python 模块可直接 import、无需额外数据同步；
   独立 JSON 题库目录会引入额外的数据分发负担；Python 模块同时让「种子生成器 + 黄金样例」可被单测直接引用。

## 3. 任务题库（4 类 56 题，`QUALITY_DATA_VERSION = "1.0.0"`）

目录顺序固定：instruction → extract → math → longctx（`quality.TASKS`）。

| task | 名称 | 题数 | family | npredict | 种子 | 判分规则（确定性） |
|---|---|---|---|---|---|---|
| `instruction` | 规则约束指令遵循（IFEval 式） | 20 | wc-en / wc-zh / kw-in / kw-not / lang / json / starts | 256 | 固定题干 | 英文词数（空白分词计数）/ 汉字字数（CJK 基字块计数）精确相等；关键词包含/排除；回答语言（无英文字母/无汉字）；JSON 键与类型结构；开头语精确前缀（strip 后、区分大小写）。多约束题须**全部**满足 |
| `extract` | 结构化抽取精确匹配 | 12 | order / inventory / schedule | 128 | `trial_seed` | 记录模板 ×4 字段，单字段提问；取响应中「答案：<值>」的最后出现处，按字段类型精确匹配（token / int / date） |
| `math` | 数学应用题数值答案 | 16 | linear / rate / percent / stock | 256 | `trial_seed` | 模板族 + 种子系数（生成器同步算出整数答案）；逐步推理后以「答案：<数字>」给出（题干要求末行），取最后出现处数值匹配 |
| `longctx` | 长上下文理解 | 8 | detail / multihop / contradiction / attribute | 128 | `trial_seed` | 事实嵌入填充文档的已知位置，经 `prompts.fit_exact` 用**引擎同款编码器**精确 fit 到目标 token 数；短答案精确匹配（整数 / token / 是否） |

要点：

- **T1 题数构成**：词数英文 4（8/12/16/20 词）+ 词数中文 3（10/15/20 字）+ 关键词包含 3 + 关键词排除 2
  + 语言约束 2 + JSON 结构 4 + 开头语 2 = 20。
- **T2 题数构成**：3 个记录模板族（订单/库存/日程）× 每族 4 个字段 = 12；字段类型覆盖 token/int/date。
- **T3 题数构成**：4 个算术族 × 4 个种子实例 = 16；百分比族保证整除（`m = a*100//p`，p ∈ {10,20,25,50}）。
- **T4 档位**：`QUALITY_LONGCTX = (("8k", 8192), ("32k", 24574))`，模块级常量，单测可 patch 缩小；
  4 种问题类型 × 2 档 = 8。contradiction 族以种子决定「声明」与「事实」是否一致（答案 是/否）。
- **黄金样例**：每题 `make(seed)` 同时产出 prompt / spec / **满足全部约束的示例响应**
  （`quality.example_response()` / longctx 的 `make_longctx` 响应），单测以黄金样例验证判分器不会误杀，
  以变异样本验证判分器不会漏杀。

### 判分器清单（`quality/graders.py`，12 个构造函数）

`check_word_count_en` / `check_word_count_zh` / `check_keyword_in` / `check_keyword_not` /
`check_language_en` / `check_language_zh` / `check_json_keys` / `check_starts_with` /
`check_answer_token` / `check_answer_int` / `check_answer_date` / `check_answer_one_of`。

每个构造器返回检查行 dict `{id, expected, test}`；`grade_case(text, spec)` 执行 test callable，
只返回可序列化的 `{id, expected?, passed}` 行写入结果。

## 4. 执行协议（相对通用套件的偏差见 SPEC §5.5 偏差声明）

- **编码**：`prompt_mode = text_exact`——用引擎自己的 tokenizer + chat template 编码（与 ref440257 同链路：
  Avalon `/apply-template` + `/tokenize`、vLLM `/tokenize`、Strata 离线编码器）。
- **npredict 是生成上限，允许提前 EOS**：与 single/ref440257 的 `ignore_eos=true` 不同，
  quality 以 `ignore_eos=false` 发送，模型自然停止；Strata 走 OpenAI chat 接口天然 EOS 停止，
  该参数被接受但**不上线**（请求体不含 `ignore_eos`）。
- **断言三件套**（行内 `checks`）：
  - `exact_input_pass`：`prompt_tokens_sent == prompt_n`（usage 可得时须一致）且 `no_cache_verified`；
    longctx 另须 `== target_tokens`（精确 fit 验证）；
  - `output_length_pass`：`1 ≤ predicted_n ≤ npredict`（usage.completion_tokens 可得时须与 predicted_n 一致）；
  - `retrieval_pass`：任务级判分全部约束通过；
  - `passed = exact_input_pass && output_length_pass && retrieval_pass`。
- **无缓存验证**：逐适配器声明（`quality_no_cache_method`：Avalon `cache_prompt_false+apply_template_tokenize`、
  vLLM `cache_salt+tokenize_chat_text`、Strata 同 single）；longctx 文档内嵌 `trial_tag`
  （`<tag>-<case>-r<trial>`）使每次请求前缀唯一，避免前缀缓存伪造「无缓存」。
- **预检顺序**（任一失败退出 1，不发请求）：配置合法性（未知/重复 task、非法 repeats）→
  `limits.max_context` 守卫（longctx 最大档目标 + npredict 不得超过 max_context；当前三引擎
  262144/131072/307200，余量充足）→ 适配器能力（`quality_prompt_modes` 须含 `text_exact`）→
  编码器就绪（委托 ref440257 探针）→ warmup（遵循 `warmup` 配置）。
- **失败隔离**：单题 prepare/执行异常记入该行 `error` 并继续后续题，不中断整个套件。

## 5. 结果 schema（llm-eval/v1 纯增量）

- **request 行**：`suite` 枚举加 `quality`；新增可选 `quality` 对象
  `{task, family, seed, checks: [{id, expected?, passed}]}`（`additionalProperties: false`，无响应正文、无密钥）。
  quality **不写** `run.category`——category 仅 conformance 写（SPEC §1/§6.6）。
- **summary**：`run.suite="quality"`；`protocol` 省略 `npredict`（逐 case 不同，写入 `cases[].params.npredict`），
  其余字段与通用协议一致（`prompt_mode`/`no_cache`/`temperature`/`seed`/`repeats`/`warmup`/`metric_source`）；
  `cases[].params` 记录 `task`/`family`/`npredict`/`repeats`/`streams`/`data_version`/`input_tokens`（longctx 另含 `tier`）；
  `checks.failed` 元素为 `"<case>/r<trial>"`。
- **头条分数**：任务通过率 `task_pass_rate = Σ cases[].checks.passed / Σ cases[].checks.total`
  （用现有字段表达，不新增 schema 字段）。
- **性能统计**：`_case_stats` 仅聚合 passed 行（复用 single 套件实现）；quality 的时延/吞吐仅作
  固定负载参考，不与性能套件合并排名。
- `reference` 字段指向 SPEC §6.7 与本文档。

## 6. 配置（`engine-*/config/eval.json`）

```json
"suites": {
  "quality": { "enabled": true, "repeats": 1 }
}
```

三引擎均启用（缺省跑全部 4 类 56 题）。可选字段：

- `tasks`：只跑指定任务子集（`instruction`/`extract`/`math`/`longctx` 的非空子集，保目录顺序，拒绝未知/重复）；
- `repeats`：每题试次轮数，默认 1。

schema：`eval/schema/eval-config.schema.json` 的 `$defs/qualitySuite`；`suites` 对象 required 已加 `quality`。

## 7. 测试策略（`eval/tests/test_quality.py`，51 个离线单测）

假服务端复用 `test_single.py` 的 `make_single_state` / `SingleFakeServerContext`，不连远端。

1. **判分器单测**（12 个构造器 × 黄金样例通过 + 变异样本失败 + 边界）；
2. **题库结构单测**：题数（20/12/16/8）、目录顺序、case id 唯一性、种子推导确定性
   （同种子同文本同答案、异种子异实例）、T3 百分比族整除保证、`build_cases` 子集/未知任务/空选择拒绝；
3. **longctx 单测**：`mock.patch.object(quality_longctx, "QUALITY_LONGCTX", SMALL_LONGCTX)` 缩小档位；
   `fit_exact` 精确 token 数、事实位置嵌入、目标不符拒绝；
4. **配置解析单测**：repeats/tasks 合法性（含重复 task）、`limits.max_context` 始终要求、longctx 档位守卫、
   适配器能力校验（三引擎声明 `text_exact`；未声明时 `validate_quality_config` 拒绝）；
5. **`_evaluate_checks` 分支单测**：exact_input/output_length/retrieval 各失败路径 + longctx target 匹配；
6. **端到端机制测试**（三引擎各跑一遍完整 quality 流）：经假服务端验证请求体
   （`ignore_eos=false`、npredict、temperature=0、seed=42；Strata 不含 `ignore_eos`）、行数、
   schema 自校验（summary + 每行 request）、行内 `quality` 证据结构、`protocol` 无 npredict、无密钥泄漏。

**端到端口径**：假服务端返回固定文本，判分必然不通过，故端到端**只断言结构与机制，绝不断言 `passed=True`**；
判分正确性由第 1、5 层覆盖。

**已知假服务端局限（非套件缺陷）**：假服务端投机解码计数固定（draft_steps=4/accepted=3，不随 npredict 缩放），
而真实引擎随生成长度缩放。quality 的 npredict=256 会触发 vLLM 适配器的 spec 不变式校验
（`predicted_n − accepted − Δdrafts ∈ ±2`）而抛错。两个 vLLM 机制测试因此设 `state["vllm"]["spec"] = False`
关闭投机计数（质量评分不依赖投机指标）。真实引擎无此问题；不改动共享假服务端，避免影响 ref440257
对 `draft_accept_rate`/`mean_accept_len` 的既有断言。

## 8. 已知局限与阶段 2 规划

- **代码单测类任务推迟实现**：判分需要沙箱执行器（隔离运行模型生成的代码），超出当前 harness 能力，留待阶段 2；
- **判分规则保守**：只校验可确定性判定的约束；无法规则化的「质量」（文风、创造性、有害性）不在本套件范围；
- **题库演进纪律**：题目/判分器任何变更须递增 `QUALITY_DATA_VERSION`（写入每个 case 的 `params.data_version`），
  跨版本结果不可直接对比；
- **真实测已三引擎入库**（2026-12-26）：Avalon I-384K（`eval/results/engine-llamaccp-avalon/20261226-0752-i393-quality/`，50/56，`repeats:1`）、Avalon H（`20261225-1515-quality`，45/56）、Strata（`20261225-2004-s-quality`，49/56）、
  **vLLM 现行档 `eval/results/engine-vllm-rocm/20261226-0806-v-quality-seedfix-r3/`（`repeats:3`，149/168 = 88.7%，seed 已进采样）**。
  注意 `20261225-2140-v-quality-tol1-r3` 因固定 prompt 家族在 repeat 间发送同一请求已作废；跨 repeats 比较须先折算到单轮（149/168 ≈ 49.7/56）。

## 9. 运行方式

```bash
# 本地执行 API 测评（HTTP LAN 直连目标服务）+ 远端仅采集临场显存/内存
python eval/harness/cli.py run --engine engine-vllm-rocm --suite quality --tag quality
python eval/harness/cli.py run --engine engine-llamaccp-avalon --suite quality --tag quality
python eval/harness/cli.py run --engine engine-strata-rdna3 --suite quality --tag quality

# 只跑部分任务（如跳过长上下文）
python eval/harness/cli.py run --engine engine-vllm-rocm --suite quality --tag quality-fast
```

- **退出码**：全部通过 0；任一题失败 2（结果仍落盘）；配置/预检/取 key 失败 1。
- **成本参考**：缺省 56 题 × 1 轮 = 56 次单流请求；主要成本为 longctx 32k 档 4 题的 ~24.6K token prefill
  与各题最多 npredict 的 decode。可先用 `tasks: ["instruction","extract","math"]` 做轻量全链路验证。