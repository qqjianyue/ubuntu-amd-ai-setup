# Strata-rdna3 服务部署与单流基准（Qwen4-35B-A3B UD-Q4_K_M + DFlash2，W7900D / gfx1100）

本目录是一套**独立**的部署与测试脚本，复现 [ModelScope 440257](https://www.modelscope.cn/posts/440257)
在单卡 W7900D/7900XTX 上运行 Strata-rdna3（[nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) fork；2026-12-30 起默认源码为 `main` `4d3b7d1a`，也可直接用本机 git repo 部署）的
Qwen4-35B-A3B UD-Q4_K_M 服务（无投机 / DFlash2 两套 profile），并测量单流 prefill 与 token generation。
2026-12-29 起默认配置合并自 `engine-strata-rdna3-latest`：**4 slot × 512K + 会话缓存 + 图片输入**
（`config/profiles/prod-dflash2-4slot-512k.conf`，见下文「4 slot × 512K + 图片输入」）。

## 边界（重要）

| 项目 | 约定 |
| --- | --- |
| 新文件位置 | 全部在 `engine-strata-rdna3/` 下；不修改上级 `ubuntu-amd-ai-setup/` 任何文件 |
| 机器连接 | 只读引用上级 `config/ubuntu.conf`（server）与 `config/secret/ubuntu-private.conf`（user/password/api_key），运行中读取，绝不打印 |
| 远端目录 | 全部在 `$HOME/ubuntu-amd-ai-setup/engine-strata-rdna3/` 下，不写 systemd、不用 sudo |
| 远端 ROCm | 只读复用上级项目已装的 `~/ubuntu-amd-ai-setup/rocm-10.2.0`（不写入、不修改） |
| 与 Avalon 互斥 | 服务端口用 **8081**（Avalon 用 8080）。`start.sh` 检测到 Avalon 在跑 / 显存或内存不足时**直接拒绝**并提示你手动停 Avalon；本目录脚本**绝不会**停止或改动 Avalon |
| 本地缓存 | 预下载文件放 `downloads/`（标准布局）；也兼容直接放在 `data/`、`src/`（脚本自动查找，不必搬动） |

## 特别注意事项（必读）

- **并发/流/单 slot 限制（2026-12-27 更新）**：上游 [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) 的
  `main`（`f76a0980`，2026-12-26）**已经支持并发**：两卡 Qwen4 UD-Q4_K_M / UD-IQ4_XS 最多 16 个并发请求
  （每个最多 256K token），并发回复与单发回复**逐字节一致**，并有可复现的并发测试套件
  （`benchmarks/strata_benchmarks/concurrency.py`，含 `same_as_alone` 一致性断言）。
  **但上游明确只调优了两卡**：`docs/rdna3/SUPPORTED.md` 写“Concurrency is tuned for two cards …; it is not tuned yet for
  the other files; there, use one request at a time.”；上游 WIP 表里仍有“一卡长会话更稳(#48)”“并发 + 每请求 256K 以上(#49)”。
  本方案是**单卡**（`gpu: [0]`）+ DFlash2 草稿 + 会话缓存，落在上游已验证口径之外；
  2026-12-27 之前的单流 profile（`prod-dflash2-132k-*` 等）仍按单流部署。
  **2026-12-29 起默认配置改为 4 slot × 512K + vision**（合并自昨天在 `engine-strata-rdna3-latest` 上跑通的配置：
  `--batch 4 --batch-context 524288 --max-context 524288 --vision` + 共享 KV 池 + 会话 SSD 溢出；
  见 `config/profiles/prod-dflash2-4slot-512k.conf`）。按上游说明并发 slot 没有投机解码
  （`--draft dflash2` 只服务独占请求，slot 要投机得改用 MTP 层 `--mtp` + `--batch-mtp`），
  单卡 4 slot 属于上游未调优区间，长会话/并发稳定性以实测为准。
  完整证据与实测口径见 [`UPSTREAM-UPGRADE-ASSESSMENT.md`](UPSTREAM-UPGRADE-ASSESSMENT.md)。
- **会话缓存可能触发显存越界读**：已定位到一类引擎段错误，故障发生在会话 K/V 快照保存路径，
  从越过显存窗口末端的地址复制 4 MiB；截至 2026-12-21 的多份 core 签名一致，
  只在 `conversation_cache_mib>0` 的 256K 配置复现（256K + 8192 MiB），128K 的无缓存配置未复现。
  **上游已在 `cdd3b97a`（2026-12-18，fork #35/#36）修掉同一签名的崩溃**——"SIGSEGV in conversation_kv_save
  (hipMemcpyAsync)"，成因是 K/V 池被裁剪后才 park，修法是先 park 再切换；
  旧的 `47f448fa` pin 不含这个修复，2026-12-30 起源码切到 `4d3b7d1a`（已包含该修复）
  （详见 [`UPSTREAM-UPGRADE-ASSESSMENT.md`](UPSTREAM-UPGRADE-ASSESSMENT.md) §0.2）。
  **2026-12-26 起评测/生产默认改为开缓存**（`prod-dflash2-132k-cache8g.conf`：132K +
  `conversation_cache_mib=8192`、`conversation_cache_slots=2`、`prompt_cache=6`；当日先落过 16 GiB 的
  `prod-dflash2-132k-cache16g.conf`，为给主机内存让出 8 GiB 已降为 8 GiB，16g 保留作历史口径），
  理由是提升真实多轮使用性能；132K + 缓存开启属未实测区间，若出现同类崩溃**立即把两个开关同时置 0 回退**
  （等价于 `prod-dflash2-128k.conf`）。互锁：`conversation_cache_mib>0` 而 `prompt_cache=0` 会告警并禁用 parking，
  所以两者要同时开、同时关。注意 `--prompt-cache N` 是**保留检查点数**（默认 6），不是容量；
  "8 GiB" 说的是 `conversation_cache_mib`（host RAM 预算，按需增长）。
  slots 必须与预算匹配：单会话（132K）≈ 2.7 GiB，8 GiB 只能装 2 个，填 4 只会让 LRU 反复驱逐。
  完整证据链、崩溃寄存器/映射和处置建议见 [`CRASH-2026-12-21.md`](CRASH-2026-12-21.md)。

## 目录结构

```
engine-strata-rdna3/
├── README.md / BASELINE.md / CRASH-2026-12-21.md   # CRASH=2026-12-21 段错误取证（core dump 分析）
│                                                  # UPSTREAM-UPGRADE-ASSESSMENT.md = 上游升级兼容性 + 并发能力核实（2026-12-27）
├── config/
│   ├── strata.conf                       # 默认共享配置入口（全部非私密参数）
│   ├── eval.json                         # 评测能力配置（套件可做/不可做+原因+参数；口径见 eval/SPEC.md）
│   ├── profiles/
│   │   ├── prod-dflash2-4slot-512k.conf  # 2026-12-29 起生产默认：4 slot × 512K + 会话缓存 + 图片输入（vision CPU）
│   │   ├── prod-dflash2-128k.conf        # 历史：生产（吞吐优先，DFlash2 投机，128K，无缓存）
│   │   ├── prod-dflash2-132k-cache8g.conf / prod-dflash2-132k-cache16g.conf  # 历史：132K + 缓存
│   │   ├── prod-dflash2-256k.conf        # 历史：256K 长上下文生产（DFlash2，缓存开，1 slot）
│   │   └── baseline-nospec-128k.conf     # 使用目标=无投机基线对照（128K）
│   ├── run-qwen4-q4km-dflash2.json       # 运行配置模板（06 渲染到远端 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/run/）
│   └── run-qwen4-q4km-nospec.json
├── scripts/
│   ├── lib.sh                            # 独立公共库（不 source 上级）
│   ├── 00-preflight.sh ~ 06-install-service.sh   # 部署流水线
│   ├── setup-all.sh                      # 一键 00→06（不启动服务）
│   ├── upload-downloads.sh               # 本地预下载 -> 远端 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/downloads/
│   ├── start.sh / stop.sh / status.sh    # 服务管理（dflash2 | nospec）
│   ├── core-dump.sh / analyze-core.py    # core dump 取证（status/collect/gc/analyze，不依赖 gdb）
│   ├── bench-stream.sh / bench-stream.py # 单流基准（HTTP 客户端，在远端 .venv 里跑）
│   ├── gen_profile.py / gen_draft_vocab.py / gen_vision_vocab.py  # 引擎侧二进制/元数据小工具（05 自动上传调用）
│   ├── test-tools.py / test-bench-stream.py / test-all.sh  # 本地单测（不连远端）
├── data/                                 # 本机预下载文件（模型 + 源码 tarball 同居，2026-12-26 起单层）
├── src/                                  # 可选：若启用"源码单独一层"才需要；当前不存在
└── benchmarks/results/<tag>/             # bench-stream.sh 取回的远端结果
```

## 预先下载清单（迅雷等）

模型/草稿/源码 tarball 共 7 个文件（2026-12-26 口径，合计约 34.7 GB），2026-12-29 起另加视觉投影器
`mmproj-Qwen4-35B-A3B-Q8_0.gguf`（614 MB，见上表最后一行）。**2026-12-26 核对：7/7 可用**（4 个模型文件 + 3 个 `*.sha256ok` 标记
在备份盘 `<备份根>/engine-strata-rdna3/data/`（备份根见仓库根 `config/data-backup.local.conf`），`config.json` 在工作区 `data/` 也有一份且 2072 B；
源码 tarball 中 `Strata-rdna3`、`llama.cpp` 也在备份盘 `.../engine-strata-rdna3/data/`
（备份盘的 `src/` 已于 2026-12-26 并入 `data/`，工作区 `src/` 也不存在），`rocWMMA` 在工作区 `data/`、
备份盘暂无副本（远端 `downloads/src/` 另有一份）；
`upload-downloads.sh` / `01-fetch-src.sh` 会自动在工作区与备份盘查找）。

> 目录语义（2026-12-26 起按"方案 B"收敛为单层）：预下载文件统一放 `data/`，源码包与模型文件同居，
> 靠 basename 区分即可。`scripts/lib.sh` 的 `resolve_local_cached()` 依次查
> `downloads/src` → `data/<basename>` → `src/<basename>` → 根/rel → 备份盘 `<backup>/engine-strata-rdna3/{data,src}/<basename>`，
> 所以无论放 `data/` 还是 `src/` 都能被 `01-fetch-src.sh` / `upload-downloads.sh` 命中（不报错、不重复下载）；
> 将来若要恢复"模型进 `data/`、源码进 `src/`"的分层，只需要把 tar 挪回 `src/`，脚本无需改。

| 文件 | 放在本目录 | 大小 (B) | sha256 | 下载地址 |
| --- | --- | --- | --- | --- |
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | `data/` 或 `downloads/model/` | 23664328800 | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` | `https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | `data/` 或 `downloads/model/` | 11520258240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | `https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` |
| `model.safetensors`（DFlash2 草稿） | `data/` 或 `downloads/dflash2/` | 790326352 | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` | `https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors` |
| `config.json`（DFlash2 配置） | `data/` 或 `downloads/dflash2/` | 2072 | （按大小校验） | `https://hf-mirror.com/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json` |
| `Strata-rdna3-4d3b7d1a.tar.gz`（tarball 兜底；本地 repo 模式不需要） | `src/` 或 `downloads/src/` | — | — | `https://codeload.github.com/nicejunjie/Strata-rdna3/tar.gz/4d3b7d1a` |
| `llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d.tar.gz` | `src/` 或 `downloads/src/` | 37513049 | — | `https://codeload.github.com/ggml-org/llama.cpp/tar.gz/3cf03257f219afbe7334045ff7c6a06ac68c627d` |
| `rocWMMA-1ab208f49945c38626b79e3f0c284d65ac44a781.tar.gz` | `src/` 或 `downloads/src/`（现放在 `data/`，兜底可查） | 3346773 | — | `https://codeload.github.com/ROCm/rocWMMA/tar.gz/1ab208f49945c38626b79e3f0c284d65ac44a781` |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（视觉投影器） | `downloads/model/`（可选；缺失时远端从 hf-mirror 下载） | 614194208 | `a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491` | `https://hf-mirror.com/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf` |

说明：
- 三个源码 tarball 是可选的：缺了 `01-fetch-src.sh` 会在本机从 codeload 自动下载（远端 github 不通时用 `git_mirror_prefix` 兜底）；
  **远端 `downloads/src/` 已有同名非空 tarball 时直接复用远端那份，不再要求本机有文件或能联网下载**（llama.cpp / rocWMMA 属于这种情况）。
- `qwen4-35b-a3b-vision-vocab.gguf` 不是下载文件：由 `05-prepare-pack.sh` 调 `gen_vision_vocab.py` 从 shard1 元数据生成（见「视觉组件」）。
- 本机备份盘（`config/data-backup.local.conf` 的 `backup_dir`）未挂载时，目录指向校验会直接报错；临时 `export UBUNTU_AI_DATA_BACKUP=<已存在目录>` 可绕过（不改父项目配置）。
- `upload-downloads.sh` 上传前会核对大小与 sha256（结果写 `<file>.sha256ok`，只算一次；要重验删掉该标记）。
  23 GB 的 shard1 首次校验要几分钟，属正常。
- 缺失的必需文件不会让 upload 失败；`04-download-model.sh` 会在远端从 `hf-mirror.com` 续传兜底。

## 快速开始

前提：确认 Avalon 已**由你手动停止**（本套脚本不会去停它）。先在本机做静态检查（不连远端）：

```bash
cd engine-strata-rdna3
bash scripts/test-all.sh            # bash -n + 两个 Python 单测
```

部署（在 `engine-strata-rdna3/` 下执行；SSH 默认走 `ubuntu` alias，可用 `SSH_TARGET=xxx` 覆盖；本机当前无 `ubuntu` 别名，需 `export SSH_TARGET=qqjianyue@192.168.31.160`，见根 README 环境备忘）：

```bash
export SSH_TARGET=qqjianyue@192.168.31.160
# 可选：改用本地 Strata-rdna3 git repo 作源码（不设则按 strata_commit 从 codeload 拉 tarball）
export STRATA_LOCAL_REPO=D:/workspace/git/Strata-rdna3
export STRATA_LOCAL_REF=main
bash scripts/00-preflight.sh        # 只读检查：GPU/显存/ROCm/工具链/端口/内存/Avalon 是否在跑
bash scripts/setup-all.sh           # 00 → upload → 01 → 02 → 03 → 04 → 05 → 06（不启动服务）
```

源码有三种选法（优先级从高到低）：① 环境变量 `STRATA_LOCAL_REPO` + `STRATA_LOCAL_REF`；
② `config/strata.conf` 的 `strata_local_repo=` + `strata_local_ref=`；③ 都留空 = 按 `strata_commit` 从 codeload 拉 tarball。
本地 repo 模式用 `git archive` 只导出已提交树（有 tracked 未提交修改会警告但不打包），
远端 `src/Strata-rdna3/.strata-src-commit` 写解析后的完整 commit；更新源码时 `01` 保留
`build-q4lite/`、`build-vision/` 构建目录，`02` 按 commit 标记决定增量编译或重建。

也可以按需单步跑（每步幂等，可重复执行）：

| 脚本 | 作用 | 主要产物（远端 `~/ubuntu-amd-ai-setup/engine-strata-rdna3/`） |
| --- | --- | --- |
| `00-preflight.sh` | 只读体检（不写任何东西） | — |
| `upload-downloads.sh` | 本机预下载文件校验并 scp（同大小跳过） | `downloads/{model,dflash2,src}/...` |
| `01-fetch-src.sh` | 本地 repo `git archive` 或 tarball，远端解包并核对 fork 文件（保留构建目录） | `src/Strata-rdna3/`、`src/Strata-rdna3/third_party/{llama.cpp,rocwmma}` |
| `02-build.sh [--rebuild]` | 用私有 ROCm 10.2 自编译 q4_lite 引擎 + CPU 版 `strata-vision`（`-G Ninja`，失败重试一次；构建目录源路径不匹配时自动清缓存重建） | `src/Strata-rdna3/build-q4lite/strata`、`src/Strata-rdna3/build-vision/bin/strata-vision` → `bin/strata-vision` |
| `03-setup-python.sh` | 建 `.venv` 并装 `requirements.txt`（清华源，退化为等价包集） | `.venv/` |
| `04-download-model.sh` | 先调 `upload-downloads.sh`，再校验模型文件（含 mmproj），缺的从 hf-mirror 续传 | `downloads/model/...`、`downloads/dflash2/...` |
| `05-prepare-pack.sh` | 7 步打包：trunk → expert pack → tokenizer → DFlash2 pack → draft vocab → expert profile → 视觉权重 | `models/qwen4-35b-a3b/{qwen4-35b-a3b-trunk40.gguf,pack-trunk40/,dflash2-pack/,expert-profile.bin,mmproj-*.gguf,qwen4-35b-a3b-vision-vocab.gguf}` |
| `06-install-service.sh` | 生成 api-key、wrapper `bin/strata-serve.sh`、渲染两份 run 配置（batch/vision 参数与 env 按配置生成）并做最终校验 | `etc/api-key`、`bin/strata-serve.sh`、`run/qwen4-q4km-{dflash2,nospec}.json` |

`05-prepare-pack.sh` 的 7 步（全部幂等，已完成的产物直接跳过）：

1. `tools/qwen4_split_gguf.py --gguf shard1 --out trunk40.gguf`：从 shard1 抽出 40 层 trunk + 内嵌 MTP 层。
2. `tools/iq_pack.py --gguf <trunk40.gguf> --out pack-trunk40 --experts-bin --compat-bf16`：生成 `index.txt / dense.bin / native_experts.txt / experts.bin / conversions.json` 等。**必须对 `trunk40.gguf` 打包**（不是原始 shard1），否则 `native_experts.txt` 会包含内嵌 MTP 层 `blk.40`（41 层），引擎按 q4_lite 40 层解析直接报 `malformed line`；`05` 会检查层数并自动重打。
3. `tools/strata_tokenizer.py`（若 tokenizer 缺失）并断言词表大小 = 248320。
4. `tools/dflash2_pack.py model.safetensors config.json ...pack`：生成 `DF2P` v1 草稿 pack。
5. `gen_draft_vocab.py`：生成全词表 248320 个 int32 恒等映射 `draft_vocab_full.bin`（不能用 zh60k）。
6. `gen_profile.py`：生成 `STRP` v1 `expert-profile.bin`（40 层 × 256 专家，大小 `24 + 8*40*256 = 81944` B）。
   上游 `tools/make_profile.py` 写死 48 层 × 512 专家且改不了层数，故自带生成器。
7. 视觉权重（`vision_mode=cpu` 时）：`downloads/model/mmproj-Qwen4-35B-A3B-Q8_0.gguf` 硬链接/复制到
   `models/qwen4-35b-a3b/`；`gen_vision_vocab.py` 从 shard1 头部生成 0 张量的
   `qwen4-35b-a3b-vision-vocab.gguf`（`tokenizer.ggml.pre=qwen35`，见「视觉组件」）。

## 启动、测试、停止

```bash
# 先确认 Avalon 已停（start.sh 会再检查一次：Avalon 在跑 / 端口 8081 被占 / 显存<26GiB / 可用内存<20GiB 都会拒绝）
bash scripts/start.sh dflash2          # 默认就是 dflash2；等价于 bash scripts/start.sh
bash scripts/status.sh                 # pid、/health、VRAM、日志尾
bash scripts/bench-stream.sh --tag dflash2      # 4K/16K/32K × 3 轮，结果取回 benchmarks/results/dflash2/
bash scripts/stop.sh

bash scripts/start.sh nospec
bash scripts/bench-stream.sh --tag nospec
bash scripts/stop.sh
```

`bench-stream.sh` 选项：`--tag <名>`、`--suite audit|ref440257`、`--lengths 4096,16384,32768`（仅 audit）、
`--repeats <N>`、`--npredict <N>`、`--quick`（audit=4K×1；ref440257=全部任务×1 轮）。

- `--suite audit`（默认）：4K/16K/32K 精确 token 合成负载 + 3 暗号检索，每档 3 轮。
- `--suite ref440257`：**440257 同款负载**——`english_tech` / `code_hip` / `chinese_reasoning` 三类短文本
  + 三档 NIAH（精确 3,090 / 12,298 / 24,574 tokens，校验串 `RDNA3-W7900D-<CTX>` 埋在文档中段），
  每项 2 轮，共 12 请求（`bash scripts/bench-stream.sh --suite ref440257 --tag ref440257-dflash2`）。

它读远端 `run/active-profile` 自动选用当前 profile 的 run 配置里的 tokenizer / model_name，并校验
`/health` 已 `loaded: true`、`max(prompt)+npredict <= max_context`。

服务日志：`~/ubuntu-amd-ai-setup/engine-strata-rdna3/logs/strata-server.log`（每次启动把旧日志备份为 `.bak.<时间戳>`，启动失败自动打印尾部 50 行）。
就绪判据是 `/health` 返回 `"loaded": true`（加载 35B trunk + ~20 GB 专家缓存需要几分钟；`service_start_timeout=1800`）。
`stop.sh` 只按本部署路径 `/proc/<pid>/cmdline` 匹配进程（含 pidfile 与引擎子进程），不会误杀 Avalon。

## core dump 与崩溃取证

引擎（`build-q4lite/strata`）是 `server.py` 的子进程，`RLIMIT_CORE` 从 wrapper 继承。本项目把它做成**可控**的能力：

| 环节 | 做法 | 位置 |
| --- | --- | --- |
| 产生 core | wrapper 里显式 `ulimit -c`（`core_dump_limit`，默认 `unlimited`） | `bin/strata-serve.sh`（由 `06-install-service.sh` 生成，勿手改） |
| 落地 | 内核 `core_pattern` 指向 apport → `/var/lib/apport/coredump/`（属主即本用户，0400 可读） | 内核设置，本项目不改（不动系统全局配置） |
| 收集 | `core-gc.sh` 把引擎 core 收进 `core_dir`，只保留最近 `core_keep` 个（防止崩溃循环撑爆磁盘） | `~/ubuntu-amd-ai-setup/engine-strata-rdna3/bin/core-gc.sh`，由 `start.sh` 拉起（`stop.sh` 停） |
| 分析 | `analyze-core.py`：自研 ELF core 解析器，**不需要 gdb** | `scripts/analyze-core.py`（`core-dump.sh analyze` 自动同步到远端） |

为什么在 wrapper 里显式设置：引擎启动时**自己**会把软限抬到 8 GiB（`src/program/generate.cpp`，
`rl.rlim_cur = min(8 GiB, rlim_max)`）——前提是**硬限允许**。普通 SSH 会话是软限 0 / 硬限 unlimited，
引擎能抬上去；但如果启动环境给了 `DefaultLimitCORE=0`（软硬限都是 0）就抬不上去，崩溃将不留 core。
wrapper 里显式 `ulimit -c unlimited` 等于**保证硬限为 unlimited**，让 core 产出与启动方式无关。

顺带一提：上游把 arena、pinned 块和**驻留的会话**都标成了 `MADV_DONTDUMP`，所以我们的 core 只有
1.2–1.7 GB（而不是引擎 RSS 的 33 GB）——这既让 core 落盘更快，也说明 core 里**不包含**会话快照的内存。

```bash
bash scripts/core-dump.sh status      # core_pattern / 引擎 RLIMIT_CORE / 已收集的 core / 近 24h 崩溃记录
bash scripts/core-dump.sh collect     # 收集（= core-gc.sh once）
bash scripts/core-dump.sh gc          # 收集 + 清理
bash scripts/core-dump.sh analyze     # 分析最新 core（寄存器 + 映射 + 符号化回溯）
```

配置项（`config/strata.conf` 与各 profile）：`core_dump_limit`、`core_dir`、`core_keep`。
实测引擎 core 约 **1.2–1.7 GB/份**（引擎 RSS 33 GB，其中大部分是显存映射，不进 core），
`core_keep=2` 即约 3 GB 常驻。

**2026-12-21 的段错误已用它定位**（详见 [`CRASH-2026-12-21.md`](CRASH-2026-12-21.md)）：
崩溃在会话 K/V 快照保存路径（`conversation_snapshot_save` → `conversation_kv_save` →
`transfer` → libc memcpy），一次 4 MiB 拷贝从越过显存窗口末端的地址读取；
4 份 core 签名完全一致，且只出现在开启会话缓存的 256K 配置上。

## 两套 profile 与运行配置

两份模板 `config/run-qwen4-q4km-{dflash2,nospec}.json` 除投机部分外完全相同，由 `06-install-service.sh`
把 `@EXE@ @ROCM@ @MODEL@ @DOWNLOADS@ ...` 占位符以及三个扩展标记替换后写到远端 `~/ubuntu-amd-ai-setup/engine-strata-rdna3/run/`：

- `@EXTRA_ARGS@`：`batch_slots > 1` 时追加 `--batch N --batch-context M`（默认 `4` / `524288`），
  `vision_mode != off` 时追加 `--vision`；**batch 模式不写 `--conversation-cache-slots` 与 `--prompt-cache`**
  （与 `engine-strata-rdna3-latest` 的 run JSON 一致：引擎在 `--batch 4` 下自动取 `max(4,16*4)=64` 个停放位、`prompt_cache` 默认 6）。
  旧 profile（`batch_slots` 缺省/为 1）仍写 `--conversation-cache-slots 4 --prompt-cache 6`。
- `@EXTRA_ENV@`：`GPU_MAX_HW_QUEUES=6`、`STRATA_CONVERSATION_SSD=~/.cache/strata`、
  `STRATA_CONVERSATION_SSD_MIB=16384`、`STRATA_KV_POOL=1`、`STRATA_KV_VIEWS=1`、
  `STRATA_KV_POOL_CELLS=1585152`、`STRATA_KV_POOL_HOST_CELLS=532480`、`STRATA_BATCH_SHARE=0`（旧 profile 这些键为空 = 不写）。
- `@VISION_FIELD@`：写入 `vision` 段（`exe=bin/strata-vision`、`mmproj`、`model=vision-vocab.gguf`、`gpu=false`、`threads=16`、`max_tokens=1024`）。
- `@LOG_FILE@`：`logs/engine.log`（与 latest 相同）。

默认（`strata.conf` / `prod-dflash2-4slot-512k.conf`）公共引擎参数：`--pack pack-trunk40 --native/--native-dense-gguf trunk40.gguf
--ple-gguf <shard2> --ple-io ram --expert-profile expert-profile.bin --expert-cache auto --prefill 8192
--max-context 524288 --kv int8 --kv-grow --vram-reserve-mib 512 --conversation-cache-mib 8192
--mtp-draft-vocab dflash2-pack/draft_vocab_full.bin --batch 4 --batch-context 524288 --vision`

| | `dflash2`（复现 440257） | `nospec`（无投机基线） |
| --- | --- | --- |
| `user_args` | `--spec 8 --draft-conf 0.35` | `--spec 2`（显式，走 prompt-lookup） |
| `drafting` / `dflash2` | `"dflash2"` + `{"pack": "...dflash2-q8_0.pack","family":"qwen4","tap":"block-input"}` | 无（不加载 drafter） |
| server 组装 | 按 `apply_custom` 加 `--draft dflash2 --draft-model <pack> --draft-fallback none --draft-tap block-input` | 无 `--draft*` |

公共环境变量：`STRATA_HIP_WMMA=1 STRATA_SELECT_WMMA=1 STRATA_NO_ARENA_THP=1`（默认配置另加上面的
KV 池 / SSD / HW 队列变量），`lib_dirs` 前置 `@ROCM@/lib`、`@ROCM@/lib/llvm/lib`。
Qwen4 聊天模板由 `server.py` 的 `qwen4_dialect.is_qwen4_template` 自动识别。

改参数只需改 `config/strata.conf` 或模板，再重跑对应步骤（`02-build` / `06-install-service` 等）。

## 按使用目标固化的配置（`config/profiles/`）

按 Avalon `config/llm.conf.baseline-*` 的做法，把当前的配置各固化成一份**自包含**的配置文件（含全部非私密参数，不依赖 `strata.conf`），文件名按使用目标命名：`{目标}-{引擎 profile}-{上下文}.conf`。

| 使用目标 | 配置文件 | `run_profile` | 投机设置（在 run 模板里） | 实测 decode（audit 4K/16K/32K） | 适用场景 |
| --- | --- | --- | --- | --- | --- |
| **生产默认（2026-12-29 起）** | `config/profiles/prod-dflash2-4slot-512k.conf` | `dflash2` | DFlash2 草稿：`--spec 8 --draft-conf 0.35` + `drafting: dflash2` | 未测（合并自 `engine-strata-rdna3-latest` 的已部署配置） | 4 slot × 512K + 会话缓存 8 GiB + 共享 KV 池 + 会话 SSD 溢出 + 图片输入（vision CPU 编码器） |
| 生产（2026-12-26 起，已被上一行取代） | `config/profiles/prod-dflash2-132k-cache8g.conf` | `dflash2` | DFlash2 草稿：`--spec 8 --draft-conf 0.35` + `drafting: dflash2` | 待实测（原 128K 无缓存口径 173.7 / 182.9 / 175.6 t/s 供参考） | 日常对话 + 多轮/agent 会话复用（132K、**缓存 8 GiB**、2 slot、`prompt_cache=6`） |
| 生产（16 GiB 缓存口径，历史） | `config/profiles/prod-dflash2-132k-cache16g.conf` | `dflash2` | 同 DFlash2 | 未实测 | 2026-12-26 早间的 16 GiB 档，保留用于复现当日口径 |
| 生产（无缓存口径，历史） | `config/profiles/prod-dflash2-128k.conf` | `dflash2` | 同 DFlash2 | 173.7 / 182.9 / 175.6 t/s | 基准对照口径（缓存全关，便于验 `cache_n==0`） |
| 256K 生产（长上下文/多轮） | `config/profiles/prod-dflash2-256k.conf` | `dflash2` | 同 DFlash2 | 待实测（128K 口径见上一行） | 256K 上下文、多轮/agent 会话复用（缓存 8192 MiB、1 slot、`prompt_cache=6`）⚠️ 会话缓存路径会触发引擎段错误，见 [`CRASH-2026-12-21.md`](CRASH-2026-12-21.md) |
| 无投机基线对照 | `config/profiles/baseline-nospec-128k.conf` | `nospec` | 无 drafter：`--spec 2`（prompt-lookup） | 139.3 / 138.4 / 137.1 t/s | 基准对照 / 复现 440257 无投机口径 |

- 两份 128K 配置只有 `run_profile` 不同：128K、KV int8、会话缓存关闭（`conversation_cache_mib=0`、`conversation_cache_slots=4`、`prompt_cache=0`）完全相同。引擎参数的差异由各自 run 模板承载，`run_profile` 决定 06 渲染后启动/基准使用哪一份模板。
- `prod-dflash2-132k-cache8g.conf` 从 `prod-dflash2-132k-cache16g.conf` 派生，只改 2 个键：`conversation_cache_mib=8192`、`conversation_cache_slots=2`。预算依据：`--kv int8` 约 14.9 KiB/token → 132K KV ≈ 1.96 GiB；单会话快照 ≈ 2.7 GiB（KV + `(live + 6 检查点) × ~118 MB`），**2 slot ≈ 5.4 GiB < 8 GiB**（4 slot 要 10.8 GiB，会超预算反复驱逐）；显存与 128K 只差约 0.06 GiB。**注意 `conversation_cache_mib` 是按需增长的 host RAM 预算，不是预占**。
- `prod-dflash2-132k-cache16g.conf`（历史）：从 `prod-dflash2-128k.conf` 派生，改 4 个键 —— `max_context=135168`、`conversation_cache_mib=16384`、`prompt_cache=6`、`bench_lengths=2048,4096,16384,32768,131072`；4 slot ≈ 10.8 GiB < 16 GiB。保留用于复现 2026-12-26 早间的口径，别再改它的值。
- `prod-dflash2-256k.conf` 从 `prod-dflash2-128k.conf` 派生，仅改 4 个键：`max_context=262144`、`conversation_cache_mib=8192`、`conversation_cache_slots=1`、`prompt_cache=6`。预算依据（源码几何推算）：`--kv int8` 约 14.9 KiB/token → 256K KV 约 3.8 GiB；单会话快照 ≈ 3.8 GiB + `(live + 6 检查点) × ~118 MB` ≈ 4.6 GiB，小于 8192 MiB 预算；显存峰值估算约 27 GiB（48 GiB 卡安全）。
- **256K 生产已部署验证（2026-12-21）**：`/health` 返回 `max_context=262144, loaded=true`；198,031 token prompt prefill 5820.8 t/s（34.19 s），VRAM 24,389 MiB；同一对话追加一轮（198,051 token）`cached_tokens=198,032`、`prompt_n=19`、耗时 0.21 s，长对话缓存复用生效。
- 用 `STRATA_CONF_PROFILE=<名字>` 选择配置（名字带不带 `.conf` 均可），所有脚本（00~06 / `setup-all.sh` / `start.sh` / `bench-stream.sh` / `status.sh`）通用：

```bash
STRATA_CONF_PROFILE=prod-dflash2-128k bash scripts/06-install-service.sh   # 按该配置重新渲染 run json
STRATA_CONF_PROFILE=prod-dflash2-128k bash scripts/start.sh                # 未给参数时按 run_profile 启动（dflash2）
STRATA_CONF_PROFILE=prod-dflash2-256k bash scripts/06-install-service.sh   # 256K 生产（一样先 06 再 start）
STRATA_CONF_PROFILE=prod-dflash2-256k bash scripts/start.sh
STRATA_CONF_PROFILE=baseline-nospec-128k bash scripts/start.sh             # 自动切 nospec
STRATA_CONF_PROFILE=prod-dflash2-128k bash scripts/bench-stream.sh --tag prod-dflash2-128k --suite ref440257
STRATA_CONF_PROFILE=prod-dflash2-256k bash scripts/bench-stream.sh --tag prod-dflash2-256k --lengths 261888
```

- 不设 `STRATA_CONF_PROFILE` 时仍用 `config/strata.conf`（默认入口，`run_profile=dflash2`），行为与之前一致；`start.sh` 的命令行参数（`dflash2|nospec`）仍可覆盖 `run_profile`。
- 基准注意：`bench-stream.py` 要求 `prompt + npredict <= max_context`，`max_context=262144` 时 262144 prompt + 256 输出会超限；测 256K 档用 `--lengths 261888`（=262144−256），或把 `max_context` 抬到 262400。另外 `bench-stream.py` 每条断言 `cache_n == 0`（为无缓存基线设计），在开启缓存的 256K 生产服务上会因前缀复用报 FAIL——要测 256K 基准需临时改用无缓存配置（如 `prod-dflash2-128k` 改 max_context 或在 256K 配置里把缓存置 0）或调整断言。
- 以后新增/调整配置：复制一份 `config/profiles/<目标>-<profile>-<上下文>.conf` 改参数，重跑 `06` 再 `start`。`scripts/test-tools.py` 对已登记的 `prod-dflash2-4slot-512k`、`prod-dflash2-128k`、`baseline-nospec-128k`、`prod-dflash2-256k` 等校验必填键、`run_profile`、上下文与缓存口径、派生差异仅限预期键；新增 profile 时在 `test_profiles()` 的 `expected` 表里登记。

## 视觉组件（图片输入）

做法与 `engine-strata-rdna3-latest`（2026-12-29）一致，由本目录脚本复现：

| 组成 | 来源 / 做法 | 位置 |
| --- | --- | --- |
| 投影器权重 `mmproj-Qwen4-35B-A3B-Q8_0.gguf` | 上游发布文件：`ggml-org/Qwen4-35B-A3B-GGUF`（不是本地生成）。614,194,208 B，sha256 `a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491`；远端 `engine-llamaccp-avalon/models/Qwen4-35B-A3B-Avalon-GGUF/` 早已有同名同 sha 副本（2026-12-19），latest 里是独立副本。`04` 按 sha/大小校验，缺了从 hf-mirror 下载 | `downloads/model/`，`05` 硬链接/复制到 `models/qwen4-35b-a3b/` |
| 视觉词表 `qwen4-35b-a3b-vision-vocab.gguf` | `05` 调 `gen_vision_vocab.py` 只读 shard1 头部（约 11 MB）逐字节拷贝 70 个元 KV，输出 0 张量 GGUF，仅把 `tokenizer.ggml.pre` 由 `qwen4` 改成 `qwen35`（本 fork 的 `third_party/llama.cpp` `llama-vocab.cpp` 只认 `qwen35`）；保留 `split.*` 键。长度 6→7 字节，文件比 shard1 元数据段多 1 字节（latest 实测 10,948,109 B，sha256 `cffd06e75a3d197a5b69fe9be600f469aec75b4234009a198e40b60be8c41d78`） | `models/qwen4-35b-a3b/` |
| 视觉编码器 `bin/strata-vision` | `02` 用 `tools/vision` 的 CMake 工程另建 CPU 版：`cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF -DLLAMA_DIR=third_party/llama.cpp`，`--target strata-vision`；ldd 无 ROCm 依赖（latest 实测 8,034,256 B） | `src/Strata-rdna3/build-vision/bin/strata-vision` → `bin/strata-vision` |
| run 配置 `vision` 段 | `06` 按 `vision_mode=cpu` 渲染：`{"exe": bin/strata-vision, "mmproj": models/.../mmproj-...gguf, "model": models/.../vision-vocab.gguf, "gpu": false, "max_tokens": 1024, "threads": 16}`，args 追加 `--vision` | `run/qwen4-q4km-{dflash2,nospec}.json` |

- **GPU 版 `strata-vision-hip` 当前不可用**：`-DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx1100` 用 ROCm 10.2 的 clang 24
  编译 llama.cpp `ggml-hip` 的 `fattn-mma-f16-instance-ncols1_8-ncols2_*.cu` 时 clang 崩溃（`Aborted (core dumped)`，2026-12-29 实测），
  所以 `vision_mode=gpu` 在 `02`/`06` 中直接报错，只支持 `cpu` / `off`（`strata.conf` 默认 `cpu`）。
- latest 的启动日志能看到 `loading the vision encoder ...` 与 `ready: ... context 524288 tokens, images on`，
  但日志里没有发送图片请求的证据——已验证到“加载并启用图片输入”，未验证具体图片推理质量。
- **2026-12-30 部署实测**（目标机 `engine-strata-rdna3`，源码 `4d3b7d1a`，ROCm 10.2 / gfx1100）：
  `02` 编出的 CPU `strata-vision` 8,034,256 B（与 latest 同大小）、`ldd` 无 ROCm 依赖；引擎 `strata 0.1.49.1`；
  `05` 生成的 `qwen4-35b-a3b-vision-vocab.gguf` 10,948,109 B、sha256 `cffd06e7...`，与 latest 文件 `cmp` 逐字节相同；
  `strata-vision --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf --model qwen4-35b-a3b-vision-vocab.gguf --threads 16 --max-tokens 1024`
  加载 0.8 s 后输出 `READY 2048`（只验证加载，未编码图片）。
- `gen_vision_vocab.py` 也可单独运行：
  `python scripts/gen_vision_vocab.py --gguf <shard1> --out <out.gguf> [--pre qwen35]`。

## 单流基准协议（`bench-stream.py`）

- **精确 token 的 prompt**：按远端服务同一套 tokenizer + Qwen4 chat template（`serve.frontend.openai_to_messages`、
  `Service.encode_prompt`）离线编码，二分记录条数 + 填充，使服务端收到的 prompt token 数严格等于目标长度。
  三档：4K / 16K / 32K（`bench_lengths`），每档 3 轮（`bench_repeats`），`max_tokens=256`（`bench_npredict`）。
- **无缓存**：请求 `cache_prompt:false`，服务端以 `--conversation-cache-mib 0 --prompt-cache 0` 启动；
  每条断言 `usage.prompt_tokens == prompt_n == 目标长度` 且 `cache_n == 0`。
- **生成与检索**：`temperature=0, seed=42, enable_thinking=false`，流式；prompt 中有三条醒目的
  `SPECIAL STOCK TAKE NOTICE - batch id <id>`（首/中/末记录各一条，暗号为 `ALPHA-7391` / `BRAVO-2846` / `CHARLIE-6158`），
  断言输出开头按顺序出现全部三个 id，且 `completion_tokens == npredict`。（措辞避免 `secret codes` 之类触发模型拒答的字样。）
- **440257 同款套件（`--suite ref440257`）**：原帖只公开了任务类别 / 长度 / 轮数（未附
  `benchmark_suite.py` 原文），提示词按类别复原：
  - 短文本 3 类：`english_tech`（英文 GPU/ROCm 技术问答）、`code_hip`（HIP 分块矩阵乘代码生成）、
    `chinese_reasoning`（中文显存容量推理题），各 2 轮，`max_tokens=256`，断言非空与精确输入；
  - NIAH 3 档：精确构造 3,090 / 12,298 / 24,574 tokens 的文档（对应帖子约 4K/16K/32K），
    中段埋校验串 `RDNA3-W7900D-4K|16K|32K`，各 2 轮，断言回复包含该校验串。
  - 结果 cells：`english_tech`、`code_hip`、`chinese_reasoning`、`niah_4K`、`niah_16K`、`niah_32K`。
- **口径**：`prefill_tps = prompt_tokens / prompt_per_second`（服务端 `timings.prompt_per_second`，即含 prefill 全段）；
  `decode_tps = predicted_n / predicted_per_second`；另记 `true_decode_steps = max(predicted_n - draft_n_accepted, 0)`、
  `decode_tps_true_model_steps = true_decode_steps / predicted_ms`、`draft_accept_rate = draft_n_accepted / draft_n`、
  `ttft_s`（首个 delta 到达时间）、`wall_s`。每秒采样一次 `/sys/class/drm/card*/device/mem_info_vram_used`（取最大卡）与 `/proc/meminfo MemAvailable`。
- **结果**：每档取中位数（min/max 同时记录）；产出 `results.jsonl`、`n<len>-r<k>.json`（含 content）、`summary.json`
  （cells + `passed` + `failed`）。任一断言失败 → 该请求记入 `failed`，脚本退出码 1。结果从远端 `~/ubuntu-amd-ai-setup/engine-strata-rdna3/results/<tag>/`
  取回到 `benchmarks/results/<tag>/`。

440257 实测参考（单卡 W7900D/7900XTX，UD-Q4_K_M，max-context 131072；prefill / decode tokens/s）：

| 配置 | 4K prefill | 16K prefill | 32K prefill | 4K decode | 16K decode | 32K decode | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 无投机 | 5482 | 6685 | 6688 | 155.6 | 165.7 | 158.8 | 23.2 GiB |
| +DFlash2 | 5304 | 6203 | 6386 | 282.9 | 192.6 | 210.2 | 23.8 GiB |

本机 `--suite ref440257` 实测（dflash2，12/12 通过）：短文本 decode `english_tech` 190.5 / `code_hip` 263.5 /
`chinese_reasoning` 325.6 t/s（草稿接受率 58.1% / 65.8% / 79.7%）；NIAH prefill 4K/16K/32K =
5668.6 / 6391.2 / 6497.2 t/s，decode 205.1 / 208.9 / 213.1 t/s（接受率 59.8% / 65.4% / 65.0%），
校验串 100% 命中；nospec 同负载 decode 约 138–146 t/s。完整数据与对照见 [`BASELINE.md`](BASELINE.md) §3.3/§4。

## 常见问题

- **引擎段错误（服务日志 `engine stopped unexpectedly (exit code -11)`）**：先取 core 再定位：
  `bash scripts/core-dump.sh status` 看是否有新 core，`bash scripts/core-dump.sh analyze` 直接出调用链。
  已知一类：会话 K/V 快照拷贝越界（只出现在 `conversation_cache_mib>0` 的 256K 配置），
  规避办法是关掉会话缓存（`conversation_cache_mib=0` + `prompt_cache=0`，两者必须同开同关）
  或退回 `prod-dflash2-128k`。详见 [`CRASH-2026-12-21.md`](CRASH-2026-12-21.md)。

- **`start.sh` 报 Avalon 在跑 / VRAM 或 RAM 不足**：这是有意的闸门。请手动停 Avalon（本套脚本不会碰它），
  等 `mem_info_vram_used` 降下来再跑 `start.sh`。`--ple-io ram` 需要 ~12 GB 内存加载 PLE 表，`min_free_ram_gib=20`。
- **`02-build.sh` 很慢/内存高**：HIP 模板编译吃内存，`build_jobs=8` 在 60 GiB 上可用；Avalon 在跑且内存不足时脚本会拒绝编译。
  编译完成后重跑会按 `CMakeLists.txt / cmake / src / include / ggml` 的时间戳判断是否跳过；要强制重编加 `--rebuild`。
- **github 不通**：`01-fetch-src.sh` 本机优先 codeload 直连，失败自动加 `git_mirror_prefix`（`gh-proxy.org/`）。
- **ROCm**：`strata.conf` 的 `rocm_prefix=ubuntu-amd-ai-setup/rocm-10.2.0` 相对 `$HOME`；`02-build.sh` 会校验 `hipcc`、`libhipblas.so*`、
  `hip-lang-config.cmake`、`hip_runtime.h`、`rocm_version.h`（≥7）与 `amdgcn/bitcode`。
- **磁盘预算**：远端 `~/ubuntu-amd-ai-setup/engine-strata-rdna3` 约需 90–120 GB（downloads 35 GB + src/构建 ~15 GB + models/pack ~25 GB + 日志结果），2026-12-23 实测占用约 79 GB；
  远端家目录当前约剩 234 GB（三引擎+ROCm 合计已占约 191 GB），注意不要和 Avalon/vLLM 的大缓存叠加。
- **耗时估算**：上传 34.7 GB 取决于内网带宽；编译约 20–50 分钟；05 打包（GGUF 扫描 + 20 GB experts.bin）约 10–30 分钟；
  首次加载 3–10 分钟；每档 3 轮基准（4K/16K/32K × 256 tokens）约 10–20 分钟/套。

## 本地自测

`bash scripts/test-all.sh` 覆盖：
- `test-tools.py`：`gen_profile.py`（STRP 格式/槽位表/校验规则/CLI）、`gen_draft_vocab.py`（恒等映射/大小端/`--expect`）、
  `gen_vision_vocab.py`（合成 GGUF：0 张量、pre=qwen35、其余 KV 字节不变、无 `.part` 残留、缺 pre 报错）、
  两份 run 模板（两种渲染模式：batch+vision 模式写 `--batch 4 --batch-context 524288 --vision`、extra env、vision 段；
  单流模式写 `--conversation-cache-slots/--prompt-cache`、无 vision 段；占位符齐全、渲染后无残留、投机差异）、
  `strata.conf`（sha256 前缀/端口/40×256/q4_lite/524288/4slot/vision 键/pin）与 `REQUIRED_KEYS` 完整性、
  各 profile（含 `prod-dflash2-4slot-512k`）的必填键与差异断言。
- `test-bench-stream.py`：本地假 OpenAI 服务端，验证精确 token prompt / NIAH 文档构造、`audit` 套件、
  `ref440257` 套件（3 短任务 + 3 档 NIAH，缺校验串判失败）、`cache_n != 0` 判失败、缺暗号判检索失败、
  `loaded:false` 与超 `max_context` 的退出码、summary 统计与中位数、Authorization 头来自 key 文件。
