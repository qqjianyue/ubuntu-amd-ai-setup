# ubuntu-amd-ai-setup

在 **AMD Radeon Pro W7900D（gfx1100 / RDNA3，48 GiB）单卡 + Ubuntu 26.04**（Ryzen 3950X / 60 GiB，
主机 `192.168.31.160`）上部署 **Qwen4-35B-A3B** 大模型推理服务的三个引擎工程：
部署流水线、基准测试、调参结论全部留档在本仓库。

## 测评总结

这一轮实测在单卡 W7900D 48 GiB 上复现了 [ModelScope 社区横评（440257）](https://www.modelscope.cn/posts/440257) 的核心用例，数据与结论总体吻合：**Strata-rdna3 + DFlash2 在单流 prefill / decode 上最快，vLLM ROCm 的并发承载能力最强**。三套引擎经筛选后确定的代表方案如下：

| 引擎工程 | 代表方案 | 能力侧重 |
|---|---|---|
| `engine-llamaccp-avalon` | Avalon-IQ4K + MTP3 | 长上下文单流吞吐突出，但性能对显存/内存布局高度敏感 |
| `engine-strata-rdna3` | UD-Q4_K_M + DFlash2 | 单流 prefill / decode 最快，显存占用最低 |
| `engine-vllm-rocm` | vLLM 0.35.0（含 ROCm PLE NVFP4 修复）+ AWQ-W4A16 | 高并发与接口能力最完整 |

1. **定档方案的全维度对比**：三套引擎筛选后的启动参数、显存/内存占用、评测套件通过率与同用例性能汇总在 [`eval/RESULTS-OVERVIEW.md`](eval/RESULTS-OVERVIEW.md)，是选型与复现的总入口。

2. **Avalon 的档位分化源自显存/内存布局与计算路径**：槽位切分、KV 缓存放置、CPU 缓存与 ubatch / pos_mode 等机制相互耦合，导致基准 B、C、H、I 之间出现显著性能落差，无法仅凭启动参数预判。
   - 四档完整对照（可交互）：[`baseline-table.html`](engine-llamaccp-avalon/benchmarks/baseline-table.html)
   - 健康布局样本：[`B-256K-memory-layout.html`](engine-llamaccp-avalon/benchmarks/B-256K-memory-layout.html)、[`H-524288-2slot-memory-layout.html`](engine-llamaccp-avalon/benchmarks/H-524288-2slot-memory-layout.html)
   - 不健康布局样本：[`C-512K-2slot-memory-layout.html`](engine-llamaccp-avalon/benchmarks/C-512K-2slot-memory-layout.html)

3. **遗留问题**：Strata-rdna3 在 256K 上下文下仍会触发段错误，取证已完成但尚未修复，详见 [`CRASH-2026-12-21.md`](engine-strata-rdna3/CRASH-2026-12-21.md)。

## 三套引擎

| 引擎工程 | 端口 | 说明 |
|---|---|---|
| **engine-vllm-rocm** | **8082** | BF16 KV（`--kv-cache-dtype auto`，容量 643,705 tokens）+ `max_model_len=307200`（300K）+ `max_num_seqs=16` + MTP-2；单流 ~96–102 tok/s，16 路 aggregate 498.9 tok/s（2026-12-23）。已加补丁 `0004` 修复 OpenAI 客户端发 `reasoning_effort=medium/none` 被 400 拒绝（详见 `engine-vllm-rocm/README.md` §3.3） |
| engine-strata-rdna3 | 8081 | 2026-12-21 有段错误取证记录，128K 无缓存配置稳定 |
| engine-llamaccp-avalon | 8080 | 基准 H（`-c 524288 --parallel 2 -b 32768 -ub 32768`，基于 G 快照）；占用、复测与 256K prefill 三档波动结论见 `engine-llamaccp-avalon/benchmarks/H-524288-2slot.md`；A~G 结论见 `BASELINE.md` |

> 三套引擎**共用同一张卡**（48 GiB 显存只容得下一个服务）；远端部署目录完全隔离并统一收敛到`~/ubuntu-amd-ai-setup/` 之下：`engine-llamaccp-avalon`、`engine-strata-rdna3`、`engine-vllm-rocm`；
>Avalon 与 Strata 共享的 ROCm 10.2.0 放在 `~/ubuntu-amd-ai-setup/rocm-10.2.0`。

## 目录结构

```
ubuntu-amd-ai-setup/
├── README.md                  ← 本文件：框架地图 + 测试索引
├── .gitignore                 ← 大文件缓存/私密配置/临时脚本的忽略规则
├── config/                    ← 三引擎共享的机器连接配置（私密）
│   ├── ubuntu.conf                # server=192.168.31.160
│   ├── data-backup.conf           # 大文件备份根目录（入库，默认留空 = 只用工作区）
│   ├── data-backup.local.conf     # 本机真实备份根目录（不入库；也可用 UBUNTU_AI_DATA_BACKUP 覆盖）
│   └── secret/                    # ubuntu-private.conf（user/password/api_key，绝不入库）
├── engine-llamaccp-avalon/    ← 引擎 1：Avalon（llama.cpp AMD 分支）
│   ├── BASELINE.md                # 七档基准总览（跨档对比 + 机制结论 + 复现方法）
│   ├── benchmarks/                # 单档明细 A~G + 机制分析.md + baseline-G-usage.html + baseline-table.html（可交互对照表）
│   ├── config/                    # llm.conf + eval.json（评测能力配置）+ 8 份基准配置快照 + prefetch 清单
│   ├── data/                      # 本地预下载大文件（不入库）
│   └── scripts/                   # 部署流水线 00→05 + 基准工具 + 运维工具 + lib.sh
├── engine-strata-rdna3/       ← 引擎 2：Strata fork（q4_lite + DFlash2）
│   ├── README.md / BASELINE.md / CRASH-2026-12-21.md
│   ├── config/                    # strata.conf + eval.json（评测能力配置）+ profiles/ + run 模板
│   ├── scripts/                   # 部署流水线 00→06 + bench-stream + 单测 + core 取证
│   ├── benchmarks/results/        # 基准结果 JSON（dflash2 / nospec / ref440257-*）
│   └── data/ src/ downloads/      # 本地预下载（不入库）
├── engine-vllm-rocm/          ← 引擎 3：vLLM 0.35.0+rocm101（BF16 KV + 300K 生产配置）
│   ├── README.md                  # 方案 + 全部实测数据（KV 对照、并发扩展、MTP 选型、接入要点）
│   ├── config/                    # engine-vllm-rocm.conf + eval.json（评测能力配置）
│   ├── patches/ requirements/
│   ├── scripts/                   # start/stop/status.sh + bench-conc.ps1（并发基准）+ apply-patches.sh（上传并应用 0001–0005 补丁）
│   └── data/                      # 本地预下载目录（模型权重/wheel 大文件已备份到备份盘，不入库）
└── eval/                      ← 公共评测资产（阶段 1：规范 + schema + harness，见 eval/README.md）
    ├── SPEC.md                    # 评测口径规范（指标/套件/断言/结果格式，唯一真源）
    ├── schema/                    # eval-config / summary / request 三份 JSON Schema
    ├── harness/                   # 标准评测脚本（已实现 smoke/single/ref440257/concurrency/spec_stats/conformance/quality 套件）
    ├── tests/                     # 公共层离线单测（假服务端；7 个 test_*.py，共 142 用例）
    └── results/                   # 标准评测结果库（按 engine/<run-id> 统一存放；已有 vLLM smoke 结果）
```

远端目标机目录（与本地引擎结构对应）：

```
~/ubuntu-amd-ai-setup/
├── rocm-10.2.0/               ← Avalon/Strata 共享的私有 ROCm 依赖
├── engine-llamaccp-avalon/    ← Avalon 部署根（Avalon/ models/ bin/ etc/ env/ cache/ logs/）
├── engine-strata-rdna3/       ← Strata 部署根（src/ models/ downloads/ .venv/ bin/ etc/ run/ logs/ cores/ results/）
└── engine-vllm-rocm/          ← vLLM 部署根（venv/ models/ cache/ patches/ bin/ etc/ run/ logs/）
```

## 三引擎对照

| | **engine-llamaccp-avalon** | **engine-strata-rdna3** | **engine-vllm-rocm** |
|---|---|---|---|
| 引擎 | llama.cpp AMD 分支（Avalon）0.8.0-dev | Strata fork @47f448fa（q4_lite） | vLLM 0.35.0+rocm101（pip 版 ROCm SDK 10.1） |
| 模型 | IQ4K 三分片（~39 GB）+ MTP Q8_0 草稿 | UD-Q4_K_M（~34 GB）+ DFlash2 草稿 | AWQ W4A16（35.4 GB，仅路由专家 INT4）+ MTP BF16 |
| KV 量化 | `-ctk q4_0 -ctv q4_0`（生产建议，F 档） | 引擎内置（profile 决定） | **fp8_e4m3**（2026-12-22 上线） |
| 投机解码 | MTP（`--spec-type draft-mtp`） | DFlash2 / 无投机两套 profile | MTP-3（`num_speculative_tokens=3`） |
| 部署入口 | `bash engine-llamaccp-avalon/scripts/setup-all.sh`（00→05） | `bash engine-strata-rdna3/scripts/setup-all.sh`（00→06） | 远端 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/{start,stop,status}.sh`（搭建步骤见 `engine-vllm-rocm/README.md` §4/§7） |
| 关键文档 | `engine-llamaccp-avalon/BASELINE.md` | `engine-strata-rdna3/README.md` + `CRASH-2026-12-21.md` | `engine-vllm-rocm/README.md` |

## 测试索引

### 按用途

| 用途 | engine-llamaccp-avalon | engine-strata-rdna3 | engine-vllm-rocm |
|---|---|---|---|
| **基准工具** | `scripts/bench-token.{py,sh}`（单流）<br>`bench-multi.{py,sh}`（多槽并发） | `scripts/bench-stream.{sh,py}`（单流，远端 .venv 里跑） | `scripts/bench-conc.ps1`（并发扩展 1/2/4/8/16） |
| **本地单测**（不连远端） | `test-bench-token.{py,sh}`、`test-bench-multi.py` | `test-all.sh`、`test-tools.py`、`test-bench-stream.py` | —（暂无） |
| **精度验收 NIAH** | 无独立脚本（口径在基准档里） | 有（`benchmarks/results/ref440257-*`） | 手工执行；实测记录在 `README.md` §3.1 |
| **基准结果留档** | `benchmarks/A~G*.md` + `机制分析.md` | `benchmarks/results/*.json` | `README.md` §3.1（KV 对照 + 并发扩展表 + MTP 选型）+ `data/bench-*` |
| **运维/服务管理** | `restart-service`、`stop-service`、`start-once`、`emergency-disable`、`collect-usage`、`teardown` | `start.sh`、`stop.sh`、`status.sh` | `start.sh`、`stop.sh`、`status.sh` |

> **公共评测体系（2026-12-24 起，阶段 0→1）**：口径规范 `eval/SPEC.md`、结果 schema `eval/schema/`、
> 各引擎能力配置 `engine-*/config/eval.json`、公共 harness `eval/harness/`（已实现 `smoke`、`single`、`ref440257`、
> `concurrency`、`spec_stats`、`conformance`、`quality` 套件；`conformance` 为独立类别「接口契约」，引擎专属 pass/fail，
> 由早期历史探针收编而来（原 `probes/` 已清理），不进性能套件、不做跨引擎排名；`quality` 为自建确定性任务题库——指令遵循/结构化抽取/
> 数学应用/长上下文理解 4 类 56 题，零外部数据集、无 LLM 裁判，见 `eval/QUALITY-DESIGN.md`）与标准结果库 `eval/results/`（详见 `eval/README.md`）。
> 上表是现有脚本入口；迁移完成前旧命令仍然可用。
> **执行位置（2026-12-25 拆分）**：公共 harness 一律在本地经 LAN 调用目标服务执行 API 类测评（上述 7 个套件），
> 仅临场显存/内存采样与 `deployment_probe` 留在目标机（SSH 注入采集代码、不落盘）；**没有上传到目标机执行的兜底模式**，
> 本地环境缺项时预检只提示安装/配置并退出，以尽量少地影响目标机性能。
> Strata 精确编码需先 `python eval/harness/cli.py sync-encoder --engine engine-strata-rdna3` 并 `pip install jinja2 regex`。

### 按引擎的典型流程

```bash
# Avalon：部署 + 单流基准（Git Bash）
bash engine-llamaccp-avalon/scripts/setup-all.sh                      # 00 预检 → 05 服务
bash engine-llamaccp-avalon/scripts/bench-token.sh --tokens 256000 --runs 3   # 256K 基准

# Strata：部署 + 单流基准
bash engine-strata-rdna3/scripts/setup-all.sh
bash engine-strata-rdna3/scripts/bench-stream.sh            # 结果取回 benchmarks/results/

# vLLM（生产配置，当前停止）：服务管理 + 并发基准（PowerShell）
#   启停：远端执行 ~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/{start,stop,status}.sh
$env:VLLM_API_KEY = '<远端 ~/ubuntu-amd-ai-setup/engine-vllm-rocm/etc/api-key>'
pwsh engine-vllm-rocm/scripts/bench-conc.ps1 -Levels 1,2,4,8,16 -MaxTokens 256
```

## 共享约定

1. **机器连接配置只有一份**：`config/ubuntu.conf`（server）+ `config/secret/ubuntu-private.conf`
   （user/password/api_key）。三个引擎的脚本都在运行时只读引用，绝不打印、绝不入库
   （`.gitignore` 已排除）。Strata 经 `lib.sh` 的 `PARENT_ROOT` 读，Avalon 经 `PROJ_ROOT` 读。
2. **Avalon 专属配置**在 `engine-llamaccp-avalon/config/llm.conf`（改参数后重跑对应步骤即可，无需改脚本）。
3. **大文件一律不入库**：`engine-llamaccp-avalon/data/`、`engine-strata-rdna3/{data,src,downloads}/`、
   `engine-vllm-rocm/data/` 均被 `.gitignore` 排除；小清单（sha256、wheels-urls）保留跟踪。
   **大文件备份根目录**（2026-12-22 起）：工作区磁盘空间吃紧，大文件已迁到
   `<备份根>`（结构同仓库根；配置在 `config/data-backup.local.conf`——本机私有、不入库，
   环境变量 `UBUNTU_AI_DATA_BACKUP` 可覆盖；仓库默认 `config/data-backup.conf` 留空 = 只用工作区）。Avalon / Strata 的部署脚本（prefetch、
   upload-cache、upload-downloads、01-fetch-src 等）在工作区找不到大文件时会**自动回退到
   备份目录查找**，无需拷回工作区；两处都没有时才提示按打印的 URL 重新下载。
   vLLM 为手动部署，源路径指向备份目录即可（见 `engine-vllm-rocm/data/README.md` §0）。
   两个 `00-preflight.sh` 都会报告每个大文件在 工作区/备份/缺失 的哪种状态。
   **目录指向校验（2026-12-26）**：`local_cache_dir` / `backup_dir` 若写成绝对路径且在本机不存在，
   脚本会直接报错并指出该改哪个键（不再只报"文件找不到"）；相对路径按各引擎根解析，
   因此仓库搬到别的机器不用改配置。
4. **公共依赖**：ROCm 10.2.0 不属于某一个引擎，远端统一放在
   `~/ubuntu-amd-ai-setup/rocm-10.2.0`，由 Avalon 与 Strata 的 `rocm_prefix` 共同指向。
   目标机**没有系统级 `/opt/rocm`**，`rocm-smi`/`amd-smi`/`rocminfo`/`hipcc` 默认不在 `$PATH`；
   要用 ROCm 命令先把私有前缀加到 PATH：
   `export PATH="$HOME/ubuntu-amd-ai-setup/rocm-10.2.0/bin:$PATH"`（其中 `rocm-smi` 是软链到
   `../libexec/rocm_smi/rocm_smi.py`，ROCm 10.1 起已弃用，推荐改用同目录的 `amd-smi`）。
   vLLM 另用其 `venv` 内的 pip ROCm SDK 10.1（提供 `amd-smi`、`rocminfo`、`hipcc`，没有 `rocm-smi`），
   与私有前缀互不干扰；只读显存/内存可直接跑 `bash scripts/resource-gate.sh`，不依赖任何 ROCm CLI。
5. **结果留档格式**：Avalon 用 Markdown 报告（`engine-llamaccp-avalon/benchmarks/`），Strata 用 JSON
   （`benchmarks/results/`），vLLM 目前写在 `engine-vllm-rocm/README.md` §3.1（后续可仿 Strata 补 JSON 留档）。
   2026-12-24 起新增公共评测体系（`eval/`，阶段 0 规范 + 阶段 1 已实现 smoke/single/concurrency）：标准结果将统一为
   `eval/results/<engine>/<run-id>/{summary.json,requests.jsonl}`，口径见 `eval/SPEC.md`；
   现有格式在阶段 1-3 迁移完成前保持有效。
6. **历史文档中的旧路径**：2026-12-22 之前 Avalon 资产在根目录（`scripts/`、`benchmarks/`、
   `BASELINE.md`、`config/llm.conf*`、`data/`），基准明细里的 `bash scripts/bench-token.sh`
   等命令是当时口径的**历史记录**；2026-12-23 起目录统一为 `engine-*` 命名，远端统一收敛到
   `~/ubuntu-amd-ai-setup/`，现在的实际路径以本 README 与各引擎目录为准。

## 环境备忘（Windows 侧）

- 本机SSH配置 `~/.ssh/config` ，引擎脚本默认 `SSH_TARGET=ubuntu`，
  在本机运行仓库脚本需先 `export SSH_TARGET=qqjianyue@192.168.31.160`
  原生 OpenSSH 示例：`ssh -i "$env:USERPROFILE\.ssh\id_rsa" qqjianyue@192.168.31.160`。
  注意 Windows 原生 OpenSSH 读不了 Git Bash 风格 `/c/Users/...` 的 `IdentityFile`，要写成 `~/.ssh/id_rsa` 或 `C:\Users\...`。
- 密码始终只在运行时从 `config/secret/ubuntu-private.conf` 读入，通过 askpass 传给 ssh，
  不落盘、不打印、不入库。
- PowerShell 5.1 按 ANSI 读无 BOM 的 UTF-8 脚本，含中文的 `.ps1` 必须带 BOM；
  `Start-Process -ArgumentList` 传数组不会给含空格参数加引号（见 `bench-conc.ps1` 注释）。
