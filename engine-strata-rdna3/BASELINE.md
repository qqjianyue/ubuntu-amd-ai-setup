# BASELINE — Strata-rdna3 单流基准记录

> 结果来源：`benchmarks/results/{dflash2,nospec,ref440257-dflash2,ref440257-nospec}/summary.json`（`bench-stream.sh` 自动取回）。
> 上位参考：ModelScope 440257 的 W7900D/7900XTX 实测值（见文末对照）。

## 1. 环境

| 项 | 值 |
| --- | --- |
| 日期 | 2026-12-21 |
| 主机（ssh alias） | `ubuntu`（192.168.31.160，主机名 u3950x） |
| GPU | Radeon PRO W7900D 48 GiB（gfx1100），单卡 |
| CPU / RAM | 32 线程（AVX2）/ 60 GiB |
| ROCm | `~/ubuntu-amd-ai-setup/rocm-10.2.0`（10.2.0，只读复用上级项目） |
| 引擎 | `nicejunjie/Strata-rdna3` @ `47f448fa`，`build-q4lite/strata`（50 MB），`-DSTRATA_GEOMETRY=q4_lite`，`-DSTRATA_PREFILL_MMQ=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON`，gcc 15.2 / cmake 4.2 / ninja 1.13 |
| 模型 | `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M（shard1 23.7 GB + shard2 11.5 GB），DFlash2 `RadixArk/Qwen4-35B-A3B-Dflash2`（`model.safetensors` 754 MB + `config.json` 2072 B） |
| 服务 | `serve/server.py --engine strata`，端口 8081，`--max-context 135168 --kv int8 --kv-grow --ple-io ram --conversation-cache-mib 8192 --prompt-cache 6`（2026-12-26 起；当日早间先落 16384，内存侧优先降为 8 GiB；此前为 `--max-context 131072 ... --conversation-cache-mib 0 --prompt-cache 0`） |
| 关键耗时 | 上传 7 文件（34.5 GB，内网 scp）≈16 min；编译（-j 8）≈4 min；venv ≈10 s；trunk40 拆分 ≈1 min 40 s；iq_pack（20 GB experts.bin）≈1 min 20 s；DFlash2 pack / profile ≈秒级；服务加载 20–45 s |
| 远端磁盘 | `~/ubuntu-amd-ai-setup/engine-strata-rdna3` 76 GB（models 40 GB + downloads 34 GB + src 0.5 GB + venv） |

## 2. 运行配置摘要

| profile | 投机设置 | 关键参数 |
| --- | --- | --- |
| `dflash2` | DFlash2 草稿（custom pack，`tap=block-input`，`--draft-fallback none`） | `--spec 8 --draft-conf 0.35`；`STRATA_HIP_WMMA=1 STRATA_SELECT_WMMA=1 STRATA_NO_ARENA_THP=1` |
| `nospec` | 无 drafter（`--spec 2` 走 prompt-lookup） | 同上公共参数，无 `--draft*` |

按使用目标固化的完整配置快照（`STRATA_CONF_PROFILE=<名字>` 选择，见 README「按使用目标固化的配置」）：

| 使用目标 | 配置文件 | `run_profile` | 备注 |
| --- | --- | --- | --- |
| **生产默认（2026-12-26 起）** | `config/profiles/prod-dflash2-132k-cache8g.conf` | `dflash2` | 132K（`max_context=135168`，容下 eval 的 128K 用例 + 256 输出）、KV int8、**会话/prompt 缓存 8 GiB**（`conversation_cache_mib=8192 / conversation_cache_slots=2 / prompt_cache=6`）；冷 prefill 靠每请求 `cache_prompt=false` + single 的随机 nonce 头 |
| 生产（16 GiB 缓存口径，历史） | `config/profiles/prod-dflash2-132k-cache16g.conf` | `dflash2` | 同上但缓存 16 GiB / 4 slot，2026-12-26 早间口径，保留用于复现 |
| 生产（无缓存口径，历史） | `config/profiles/prod-dflash2-128k.conf` | `dflash2` | 128K、KV int8、会话缓存关闭（`conversation_cache_mib=0 / prompt_cache=0`），440257 复现口径 |
| 256K 生产（长上下文/多轮） | `config/profiles/prod-dflash2-256k.conf` | `dflash2` | 256K、KV int8、会话缓存开启（`conversation_cache_mib=8192 / conversation_cache_slots=1 / prompt_cache=6`）；2026-12-21 部署验证：198,031 token prompt prefill 5820.8 t/s（34.19 s）、VRAM 24,390 MiB，追加轮 `cached_tokens=198,032`（0.21 s）⚠️ 快照路径有段错误，见 `CRASH-2026-12-21.md` |
| 无投机基线对照 | `config/profiles/baseline-nospec-128k.conf` | `nospec` | 同上公共参数；仅 `run_profile` 与 128K 生产配置不同 |

## 3. 单流基准结果

协议：精确 token prompt（服务端同款 tokenizer + Qwen4 模板），`max_tokens=256`，`temperature=0 seed=42`，
`enable_thinking=false`，`cache_prompt=false`，每条断言 `prompt_tokens == prompt_n == 目标长度 && cache_n == 0 &&
completion_tokens == 256` 且三个 batch id 全部在回复开头按序出现；每档 3 轮取中位数。两套各 9/9 请求通过。

### 3.1 DFlash2（`--tag dflash2`，2026-12-21 09:06 UTC）

| prompt tokens | prefill t/s (median) | prefill min/max | decode t/s (median) | decode min/max | draft accept | true decode t/s | ttft s | VRAM peak GiB | 断言 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 | 5962.2 | 5943.1 / 6002.3 | 173.7 | 172.0 / 176.4 | 54.1% | 86.15 | 0.70 | 23.82 | 3/3 pass |
| 16384 | 6365.2 | 6336.9 / 6379.1 | 182.9 | 181.4 / 183.2 | 58.3% | 87.17 | 2.59 | 23.82 | 3/3 pass |
| 32768 | 6271.5 | 6259.2 / 6291.0 | 175.6 | 175.4 / 182.5 | 57.5% | 84.37 | 5.26 | 23.82 | 3/3 pass |

`summary.json` 汇总：`passed=true`，`failed=[]`，每档 `n_requests=3`、`passed_requests=3`，`mem_available_min_gib=25.83`。

### 3.2 无投机（`--tag nospec`，2026-12-21 09:09 UTC）

| prompt tokens | prefill t/s (median) | prefill min/max | decode t/s (median) | decode min/max | draft accept | true decode t/s | ttft s | VRAM peak GiB | 断言 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4096 | 6264.9 | 6128.1 / 6270.7 | 139.3 | 139.1 / 139.3 | 46.7% | 131.71 | 0.67 | 23.11 | 3/3 pass |
| 16384 | 6497.2 | 6491.5 / 6509.1 | 138.4 | 137.7 / 140.3 | 51.8% | 130.85 | 2.54 | 23.15 | 3/3 pass |
| 32768 | 6398.3 | 6369.9 / 6432.0 | 137.1 | 136.8 / 138.1 | 51.5% | 129.33 | 5.15 | 23.15 | 3/3 pass |

`summary.json` 汇总：`passed=true`，`failed=[]`，每档 `n_requests=3`、`passed_requests=3`，`mem_available_min_gib=25.85`。

### 3.3 440257 同款负载（`--suite ref440257`，2026-12-21 09:22 UTC）

原帖未公开 `benchmark_suite.py` 提示词原文；任务类别按 440257 复原（3 类 256-token 短文本 + 3 档 NIAH，
NIAH 精确构造 3,090 / 12,298 / 24,574 tokens，校验串 `RDNA3-W7900D-<CTX>` 埋在文档中段），每项 2 轮取中位数。

**DFlash2（`--tag ref440257-dflash2`）**

| 任务 / 档位 | prompt tokens | prefill t/s (median) | prefill min/max | decode t/s (median) | decode min/max | draft accept | true decode t/s | ttft s | VRAM peak GiB | 断言 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| english_tech | 124 | 1119.2 | 1114.1 / 1124.2 | 190.50 | 190.50 / 190.50 | 58.1% | 90.05 | 0.12 | 23.77 | 2/2 pass |
| code_hip | 139 | 1201.9 | 1200.3 / 1203.5 | 263.45 | 263.40 / 263.50 | 65.8% | 75.12 | 0.13 | 23.77 | 2/2 pass |
| chinese_reasoning | 184 | 1536.6 | 1535.9 / 1537.2 | 325.55 | 325.50 / 325.60 | 79.7% | 66.13 | 0.13 | 23.77 | 2/2 pass |
| niah_4K | 3090 | 5668.6 | 5667.6 / 5669.7 | 205.10 | 204.30 / 205.90 | 59.8% | 82.11 | 0.56 | 23.77 | 2/2 pass |
| niah_16K | 12298 | 6391.2 | 6381.6 / 6400.9 | 208.90 | 200.40 / 217.40 | 65.4% | 77.39 | 1.94 | 23.80 | 2/2 pass |
| niah_32K | 24574 | 6497.2 | 6494.0 / 6500.5 | 213.10 | 210.00 / 216.20 | 65.0% | 77.42 | 3.81 | 23.81 | 2/2 pass |

**无投机（`--tag ref440257-nospec`）**

| 任务 / 档位 | prompt tokens | prefill t/s (median) | prefill min/max | decode t/s (median) | decode min/max | draft accept | true decode t/s | ttft s | VRAM peak GiB | 断言 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| english_tech | 124 | 1064.7 | 992.8 / 1136.6 | 139.55 | 139.50 / 139.60 | 22.2% | 137.38 | 0.13 | 23.07 | 2/2 pass |
| code_hip | 139 | 1225.2 | 1223.6 / 1226.8 | 141.65 | 141.50 / 141.80 | 27.6% | 135.00 | 0.12 | 23.07 | 2/2 pass |
| chinese_reasoning | 184 | 1569.3 | 1568.6 / 1570.0 | 145.90 | 145.90 / 145.90 | 33.8% | 132.78 | 0.13 | 23.07 | 2/2 pass |
| niah_4K | 3090 | 5906.5 | 5894.7 / 5918.4 | 141.90 | 139.30 / 144.50 | 41.9% | 129.37 | 0.54 | 23.12 | 2/2 pass |
| niah_16K | 12298 | 6447.8 | 6433.4 / 6462.1 | 138.15 | 137.60 / 138.70 | 35.4% | 129.50 | 1.92 | 23.14 | 2/2 pass |
| niah_32K | 24574 | 6489.5 | 6486.8 / 6492.1 | 139.85 | 136.90 / 142.80 | 40.1% | 127.47 | 3.81 | 23.15 | 2/2 pass |

两套 `summary.json` 均 `passed=true`、`failed=[]`，各 12/12 请求通过（含 NIAH 校验串全部命中、每档 `cache_n=0`），
`mem_available_min_gib` 约 25.8 GiB 级别（与 3.1/3.2 同）。

### 3.4 验收结论

- 两套 profile 的 audit 套件 `summary.json` 均 `passed=true`、`failed=[]`、9/9 请求通过；`cache_n` 均为 0，输入 token 精确匹配、输出 256 tokens、三个 id 全部检回。ref440257 套件同样各 12/12 通过。
- 无投机 vs +DFlash2（audit）：prefill 基本持平（±4% 内）；4K decode 173.7 vs 139.3（+24.7%），16K 182.9 vs 138.4（+32.2%），32K 175.6 vs 137.1（+28.1%）。
- 无投机 vs +DFlash2（ref440257）：短文本 `code_hip` 263.5 vs 141.7（+86%）、`chinese_reasoning` 325.6 vs 145.9（+123%）、`english_tech` 190.5 vs 139.6（+36%）；NIAH 4K/16K/32K 205.1/208.9/213.1 vs 141.9/138.2/139.9（+40–54%）。草稿接受率 58–80%，明显高于 audit 合成审计文本的 54–61%。
- 运行中显存峰值 23.1–23.8 GiB，内存可用最低 25.8 GiB 级别，与 440257 的 23.2/23.8 GiB 一致。
- 端到端烟雾测试：`/v1/chat/completions` 带 API key 返回 `"OK-STRATA"`（5 tokens, 186.6 tok/s）；无 key 访问 `/v1/models` 返回 401。

## 4. 与 440257 对照

| 配置 | 指标 | 440257 实测（W7900D/7900XTX） | 本次结果（W7900D） | 说明 |
| --- | --- | --- | --- | --- |
| 无投机 | prefill 4K / 16K / 32K | 5482 / 6685 / 6688 | 6265 / 6497 / 6398 | 同量级；测试 prompt 内容不同 |
| 无投机 | decode 4K / 16K / 32K | 155.6 / 165.7 / 158.8 | 139.3 / 138.4 / 137.1 | 本次 `--spec 2` 的 prompt-lookup 接受率 47–52%，略低 |
| 无投机 | 峰值显存 | 23.2 GiB | 23.11–23.15 GiB | 一致 |
| +DFlash2 | prefill 4K / 16K / 32K | 5304 / 6203 / 6386 | 5962 / 6365 / 6272 | 同量级 |
| +DFlash2 | decode 4K / 16K / 32K | 282.9 / 192.6 / 210.2 | 173.7 / 182.9 / 175.6 | audit 合成审计文本的接受率 54–58%，decode 对输出文本类型敏感（见下两行 ref 套件） |
| +DFlash2 | 峰值显存 | 23.8 GiB | 23.82 GiB | 一致 |
| +DFlash2（ref 套件） | NIAH prefill 4K / 16K / 32K | 5304 / 6203 / 6386 | 5669 / 6391 / 6497 | 同量级，与帖子非常接近 |
| +DFlash2（ref 套件） | NIAH decode 4K / 16K / 32K | 282.9 / 192.6 / 210.2 | 205.1 / 208.9 / 213.1 | 16K/32K 基本一致；4K 原帖值是峰值，其短任务在本机可达 263.5（code）/325.6（中文），与帖子同量级；提示词原文未知 |
| +DFlash2（ref 套件） | 短任务 decode english / code / chinese | 原帖未分项列出 | 190.5 / 263.5 / 325.6 | 草稿接受率 58.1% / 65.8% / 79.7% |
| 无投机（ref 套件） | NIAH decode 4K / 16K / 32K | 155.6 / 165.7 / 158.8 | 141.9 / 138.2 / 139.9 | 约低 10–13%，与 audit 套件一致 |

> 对照解读：audit 套件（库存审计指南）的输出是低置信散文，`--draft-conf 0.35` 的候选窗口平均只有 ~1.85 tokens/步、
> 接受率 54–61%，所以 decode 174–183 t/s；换成 ref440257 的代码/中文/检索类输出后，窗口扩到 ~4 个候选、
> 接受率 58–80%，同一套服务/参数/草稿 pack 的 decode 达到 205–326 t/s。可见先前与 282.9 的差距主因是测试样本，
> 不是配置或 DFlash2 草稿文件。原帖的 `benchmark_suite.py` 提示词未公开，ref 套件为按类别复原，数值只能作同量级对照。

（XDX 文档表另有 prefill 16K 7107、decode 4K 237.3（English）/ 320.8（code），作为上界参考。）

## 5. 过程记录（异常与修复）

1. **首次流水线（02 构建）失败**：`02-build.sh` 把配置变量写成 `$AMGPU_TARGET`（应为 `$AMDGPU_TARGET`），cmake 配置阶段 `unbound variable` 退出。修复变量名；同时修正了 02 中 `FORCE_REBUILD` 未传入远端（`--rebuild` 会失效）和 Avalon 在跑时 awk 退出码取反的问题。重跑后编译成功。
2. **首次启动失败（引擎退出）**：`native_experts.txt: a malformed line: 40 13 13 ...`。原因：`05` 对原始 shard1（含 `blk.40` MTP 层）执行 `iq_pack.py`，写出 41 层；而 q4_lite 引擎按 40 层 trunk 解析，第 40 行越界。修复：`iq_pack.py` 改为对 `trunk40.gguf` 打包，并把“层数必须等于 40”加入 `05` 的幂等检查；重打（93 s）后启动正常，45 s 就绪。
3. **首次基准部分请求 FAIL**：初版 prompt 用 “Secret code / return the three secret codes” 措辞，模型在部分长度上以安全理由拒答（“I cannot provide the secret codes...”），或把中间记录的 id 读错。改为中性的 “SPECIAL STOCK TAKE NOTICE - batch id …” 醒目记录 + 开头按序复述要求后，两套基准 9/9 全部通过（诊断用的探针结果已清理，正式结果以 `dflash2/`、`nospec/` 为准）。
4. **停止耗时**：`stop.sh` 初版发 SIGINT 后 server 不退出，需等 60 s 才 SIGKILL；改为 SIGTERM（server 的优雅退出路径），约 15 s 内退出且显存回到 26 MiB。
5. **新增 440257 同款负载（`--suite ref440257`）**：原 `bench-stream.py` 仅有合成审计负载（接受率 54–61%、decode 173–183 t/s）；现场探针表明同一服务换输出类型后接受率为 44–100%、decode 158–464 t/s，配置与 440257 一致、草稿为同款 RadixArk q8_0 全词表，差距来自样本。新增 `--suite ref440257`（`english_tech`/`code_hip`/`chinese_reasoning` 各 2 轮 + NIAH 3,090/12,298/24,574 tokens 各 2 轮，校验串 `RDNA3-W7900D-<CTX>`）并扩展 `test-bench-stream.py` 覆盖；dflash2 与 nospec 各 12/12 通过（结果见 §3.3）。
