# eval/results/ — 标准评测结果库

> **当前状态（2026-12-26）：vLLM / Avalon / Strata 三引擎的 quality 均已有实机标准结果**：
> `engine-vllm-rocm/20261224-2307-smoke/`（9/9 检查通过，vLLM 0.35.0 实测）；
> `engine-llamaccp-avalon/20261225-1322-ref440257/`（能力/精度 12/12 通过：3 短文本 + NIAH 4K/16K/32K ×2，基准 H 实机，50.3 s，schema 校验通过）；
> **vLLM quality 现行档：`engine-vllm-rocm/20261226-0806-v-quality-seedfix-r3/`（`repeats=3`，seed 修正后，149/168 = 88.7%，300 s；三连灭 4 题 = wc-en-16/wc-en-20/contradiction-8k/contradiction-32k）。**
> 旧的 `engine-vllm-rocm/20261225-2140-v-quality-tol1-r3/` 已**作废**：总分同为 149/168，但固定 prompt 家族在 repeat 间发送逐字节相同请求（seed 未进采样），属伪确定性，仅留档不再引用。
> Avalon 现行档：`engine-llamaccp-avalon/20261226-0752-i393-quality/`（I-384K，50/56）；历史 H/B 档 `20261225-1515-quality` / `20261225-1954-b-quality`（45/56）。Strata：`engine-strata-rdna3/20261225-2004-s-quality/`（49/56）。
> `single` 已实现并在 vLLM 8082 做过 1K prompt/32 tok 轻量实测通过（临时验证结果未入库）；Avalon 的 `single`/`concurrency`/`conformance`/`ref440257` 已在 I-384K 档入库（`20261226-0731-*` / `20261226-0749-*`）。
> `concurrency` / `ref440257` / `spec_stats` / `conformance` / `quality` 均已实现（三引擎按能力配置适用性）；vLLM 侧的 `concurrency` / `ref440257` / `spec_stats` 仍仅离线假服务端测试通过。
> 结果格式见 `eval/SPEC.md` §8 与 `eval/schema/{summary,request}.schema.json`。
> **五档跨引擎总表**（启动配置 / 启动显存与内存 / 各套件通过数 / 关键性能）见 `eval/RESULTS-OVERVIEW.md`。

## 布局与命名

```
eval/results/
└── <engine>/                        # engine-llamaccp-avalon | engine-strata-rdna3 | engine-vllm-rocm
    └── <YYYYMMDD-HHMM>-<tag>/       # 一个 run（一个套件的一次完整执行）；同 tag 不覆盖，新跑带新时间戳
        ├── summary.json             # 机器真源（schema: llm-eval/v1）
        ├── requests.jsonl           # 每请求一行（kind=request | kind=batch-summary）
        └── raw/                     # 可选：响应正文，默认不写；体积大时由 .gitignore 排除
```

- `summary.run.id` = `<engine>/<YYYYMMDD-HHMM>-<tag>`，与目录一一对应（例：`engine-strata-rdna3/20261224-1700-ref440257-dflash2`）。
- `<tag>` 建议包含套件与配置语义：`single-bf16-300k-mtp2`、`ref440257-dflash2`、`conc-maxseq16`、`mtp2-spec`、`conformance`。
- `requests.jsonl` 只存指标/断言/错误及 `conformance` 的 `contract` 结构证据（HTTP 状态/字段计数等），不存响应正文与 API key。
- `conformance` run 的 `summary.run.category="conformance"`、`stats={}`、`protocol.metric_source={}`，报告按类别独立展示，不参与性能/能力排名。
- 结果目录可入库（现有 `.gitignore` 未排除 `eval/`）。若日后保存 `raw/` 正文，需在 `.gitignore` 增加 `eval/results/**/raw/`。
- 套件级覆盖状态（`enabled=false` + `reason`）不写进单 run 的 `summary.json`，由 `eval.json` + 本目录内容在报告层合成；
  `conformance` 的**检查级** `not_applicable` 原因随 `summary.cases[0].params.not_applicable` 一起落盘。

## 历史结果迁移状态（阶段 3 执行，当前均未迁移）

| 现有资产 | 位置 | 迁移策略 |
|---|---|---|
| Strata 4 个结果目录 | `engine-strata-rdna3/benchmarks/results/{dflash2,nospec,ref440257-dflash2,ref440257-nospec}/` | **结构性迁移**：补 `schema`、字段改名（见 SPEC §9）、移到 `eval/results/engine-strata-rdna3/<日期>-<tag>/`；原目录保留或删除由阶段 3 决定 |
| vLLM MTP 选型 3 份 | `engine-vllm-rocm/data/bench-mtp{1,2,3}-20261223.json` | 可映射为 `spec_stats` 标准 run（字段：`avg_tps`→`e2e_tok_s`、`drafts`/`draft_tokens`/`accepted`/`mean_accept_len`） |
| vLLM 单流复测 | `engine-vllm-rocm/data/bench-bf16-300k-mtp2-20261223.json` | 可映射为 `spec_stats` 标准 run |
| vLLM 256K prefill | `engine-vllm-rocm/data/bench-prefill-256k-20261223.json` | 可映射为 `single` 的单 case 记录（`metric_source=metrics/client`） |
| vLLM 并发表 | `engine-vllm-rocm/data/bench-bf16-300k-conc-20261223.txt` | 文本表，不硬解析；阶段 2 用新 harness 重跑留档 |
| Avalon A~H | `engine-llamaccp-avalon/benchmarks/A~H*.md`、`BASELINE.md` | **不机械转换**：手写历史报告、原始 JSONL 未归档、H 报告字段与当前脚本已漂移；保留为 legacy 结论文档（标注“历史口径”），需要标准结果时按配置快照复测补 run |
