# ⚠️ 本次结果已作废（seed 口径 bug）

本轮（`repeats=3`）的固定 prompt 家族（`instr-wc-*` 词数题）在三次 repeat 里发出的是**逐字节相同的请求**：
多 seed 只作用在"生成 prompt"这一步，没有写进请求的采样参数（`eval/harness/suites/quality.py` 现为 `prepared.seed = seed`）。
在 `temperature=0` 下这等于把同一请求重放三次，测到的是引擎确定性而不是模型方差。

- 作废依据：`instr-wc-en-12` 三次全红在后续修正口径的重跑里变成 1/3，落点整体位移。
- 总分不要引用这里的 149/168。

## 现行结果

`eval/results/engine-vllm-rocm/20261226-0806-v-quality-seedfix-r3/`（149/168 = 88.7%，seed 已进入采样），
见该目录 `NOTE-vllm-quality-seedfix.md`。
