# vLLM ROCm（W7900D / gfx1100）模型服务部署方案

> 目标：在与 `~/ubuntu-amd-ai-setup/engine-llamaccp-avalon`（Avalon/ROCm 10.2）、`~/ubuntu-amd-ai-setup/engine-strata-rdna3` 完全隔离的
> `~/ubuntu-amd-ai-setup/engine-vllm-rocm` 中，用 vLLM 跑起 `Qwen4-35B-A3B-AWQ-W4A16`（含 NVFP4 PLE 表
> 主机卸载、MTP-2 投机解码、307200 上下文（300K，BF16 KV）），并接入本仓库的配置/脚本体系。

## 0. 结论

**可行，且不需要 root、不需要系统装 ROCm、不需要 Docker。**

| 项 | 结论 |
|---|---|
| 引擎 | `vllm 0.35.0+rocm101`（cp314 wheel，commit `4cc0dd4c` = tag `v0.35.0`） |
| 运行时 | 复用系统 `python3.14`（远端 3.14.4）建独立 venv；wheel 自带 TheRock **pip 版 ROCm SDK 10.1**（`rocm-sdk-core/libraries/device-gfx1100` + `amd-torch-device-gfx1100`），**与 `~/ubuntu-amd-ai-setup/rocm-10.2.0`（Avalon/Strata 共享）互不干扰** |
| 模型 | ModelScope `chuanSir/Qwen4-35B-A3B-AWQ-W4A16`（HF `Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16` 的镜像），**37,987,065,021 字节（35.38 GiB，30 个文件）** |
| 量化 | `compressed-tensors` 混合精度：仅 256 个路由专家 + 共享专家 W4A16（INT4 `group_size=32`），其余 BF16；**PLE n-gram 表是 NVFP4**（config `ple_embedding_dtype=nvfp4`），MTP 头 BF16 |
| 补丁 | 5 个补丁（已生成并针对 v0.35.0 原文件 `git apply --check` 通过）：<br>`patches/0001-ple-nvfp4-rocm.patch`、`patches/0002-qwen4moe-alias.patch`、`patches/0003-qwen4moe-config-alias.patch`、`patches/0004-openai-reasoning-effort.patch`、`patches/0005-reasoning-content-compat.patch`。<br>应用走 `scripts/apply-patches.sh`（上传+应用一体，缺文件即报错，见 §4 Step 3） |
| 服务 | OpenAI 兼容 `0.0.0.0:8082`（Avalon 8080、Strata 8081），API key 独立于其它服务 |
| 硬件门槛 | 生产配置 `gpu_memory_utilization=0.95`（实测 VRAM 43.5 GiB / 47.98 GiB），主机锁页内存约 10.7 GiB；`max_model_len=307200`、`max_num_seqs=16`、`kv_cache_dtype=auto`（BF16，2026-12-23 起） |
| 落地状态 | **已搭建完成**：venv、vLLM 0.35.0+rocm101、4 个补丁、模型 30 文件、`bin/{start,stop,status}.sh` 与工具调用/reasoning/prompt-tokens-details 配置均已验收（§3.1/§3.2）。投机解码按 2026-12-23 A/B 实测选用 **MTP-2**（82.1 → 101.9 tok/s，见 §「MTP 草稿数选型实测」）；2026-12-23 起生产配置为 **BF16 KV + 300K**（`--kv-cache-dtype auto`、`--max-model-len 307200`，KV 643,705 tokens、满长并发 2.10x，16 路并发 aggregate 498.9 tok/s，见 §3.1）；同日新增 `0004` 补丁修复 OpenAI 客户端发 `reasoning_effort=medium/none` 被 400 拒绝的问题（见 §「reasoning_effort 词汇兼容」）；当前 vLLM 服务运行中（8082，Avalon/Strata 未启动），启动入口为远端 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/start.sh` |

## 1. 调研依据

1. **ModelScope 帖子 440257**：<https://www.modelscope.cn/posts/440257>
   - 环境：`AMD Radeon PRO W7900D 48G (gfx1100)`、Radeon Cloud「PyTorch · 最新版」、`vLLM 0.35.0+rocm101`、ROCm 10.1.0、Python 3.14.4、Linux 7.0。
   - 模型：`chuanSir/Qwen4-35B-A3B-AWQ-W4A16`（37.9 GB）。
   - 关键结论：上游 vLLM 在 ROCm 上会拦截 NVFP4 PLE、且 `load_weights` 漏掉 `.weight_scale` 分片、预取缓冲 dtype 错用打包后的 `uint8`；修好后 4K/16K/32K NIAH 从 0% → **100%**，无投机解码 73 tok/s，**开启 MTP-3 + PLE 补丁后 109.6–118.6 tok/s**，prefill 约 2,050–2,900 tok/s，峰值显存 43.1 GiB / 47.98 GiB，DFlash2 在 vLLM 不可用（上游 AMD 模型未继承 `EagleModelMixin`）。
2. **vLLM v0.35.0 官方 ROCm 10.1 安装文档**（`docs/getting_started/installation/gpu.rocm.inc.md`）与 **`docker/Dockerfile.rocm_base`**：
   - ROCm 10.1 是预编译 wheel，**只提供 Python 3.14**；wheel 自带 pip ROCm SDK（TheRock），不再依赖系统 `/opt/rocm`。
   - 官方索引：`https://wheels.vllm.ai/rocm/`（PEP 503 简单索引，`vllm/`、`torch/`、`triton/`、`rocm-sdk-*/`、`amd-torch-device-gfx1100/`、`amdsmi/`、`flash-attn/`、`amd-aiter/` 等都在同一索引下）。
   - 需要 `--index-strategy unsafe-best-match`（uv）或 `--extra-index-url`（pip）以允许 `+rocm10.1.0` 本地版本号。
3. **vLLM 官方 blog（2026-12-04 Qwen4-35B-A3B Day-0）**：上游官方支持列表是 NVIDIA Blackwell/Hopper 与 AMD MI350X/MI355X（CDNA + AITER），**RDNA3/gfx1100 不在官方矩阵里**，所以 440257 的社区补丁路线是必需的；也确认 PLE n-gram 表放主机内存、QSA 稀疏注意力只占少量 KV、MTP-3 是官方推荐投机方式。
4. **模型仓库实测**（ModelScope API + safetensors 头）：
   - 30 个 blob 共 37,987,065,021 字节，sha256 清单见 `data/qwen4_awq_w4a16.sha256`。
   - `config.json`：`architectures=["Qwen4MoeForConditionalGeneration"]`、`model_type="qwen4_moe"`、`text_config.model_type="qwen4_moe_text"`、`ple_embedding_dtype="nvfp4"`、`mtp=True`、`ngram_vocab_size_base=10,000,000`、`heads_per_ngram=8`、`split_ngram_parts=128`、`ple_embed_dim=2048` → 每个 n-gram 头 `head_dim=128`。
   - PLE 表：`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0..127.{weight,weight_scale}` + `weight_scale_2`：
     - 每片 `weight`：`U8[1250028, 64]`（NVFP4 打包，0.5 byte/值）≈ 80.0 MB；
     - 每片 `weight_scale`：`F8_E4M3[1250028, 8]` ≈ 10.0 MB；
     - `weight_scale_2`：`F32[1]`；
     - 合计 **160,003,584 行 × 128 维**，打包权重 9.54 GiB + scale 1.19 GiB = **10.73 GiB 主机锁页内存**（440257 文中的「20.5B 参数 / 20.5 GB」是 BF16 等价参数量，NVFP4 实际驻留主机内存约 10.7 GiB）。
   - 其余权重：`model-00002`（20.0 GB）+ `model-00003`（4.67 GB）+ `model-mtp.safetensors`（1.72 GB）≈ 24.6 GiB 驻留显存；`model-00001`（11.52 GB）基本就是 PLE 的 128 个分片。
   - 根目录 `tokenizer_config.json` **没有 `chat_template` 字段**，Jinja 兼容模板在 `tokenizer-compat/chat_template.jinja`，启动必须显式 `--chat-template`；tokenizer 是自定义 `Qwen4Tokenizer`（依赖 `tiktoken`），必须 `--trust-remote-code`。

## 2. 与 440257 相比，本方案补齐/修正了什么

帖子只给了测试数据和补丁思路，没给可复现搭建步骤；以下是本次逐项落实的补充：

1. **确定的依赖安装路径**：`vllm 0.35.0+rocm101` 的 wheel 元数据声明了全部固定版本依赖（`torch==2.13.0+rocm10.1.0`、`torchvision==0.28.0+rocm10.1.0`、`triton==3.8.0+git669b31ac.rocm10.1.0`、`flash_attn==2.8.4`、`amd-aiter==0.1.30.post2`、`amdsmi==27.1.0+7da43026`、`rocm[device-gfx1100]` 等），并全部在 `https://wheels.vllm.ai/rocm/` 有对应 cp314 wheel。
   - 440257 用 `.pth` 把系统 python 的 `amdsmi` 挂进 venv；我们直接从 `wheels.vllm.ai/rocm/` 安装 `amdsmi==27.1.0+7da43026`，**不需要 `.pth` hack**。
2. **补丁落到具体代码行**（针对官方 v0.35.0 原文件，非猜测）：
   - `vllm/models/qwen4_exp/amd/ple_layer.py`
     - ① 删除 `Qwen4ExpPLENvFp4EmbeddingMethod` 在 ROCm 上的 `NotImplementedError`（约 258–262 行），改用其自带的 Triton 位运算查表（`nvfp4_emulation_utils` 里的 `_e2m1_inline`/`_e4m3_inline` 是纯 Triton 位操作，无 PTX，可在 gfx1100 编译）。
     - ② `forward()` 中 `embedding.supports_prefetch` 分支：输出缓冲 `dtype=embedding.weight.dtype`（NVFP4 打包后是 `uint8`）→ 改为 `dtype=embedding.embedding_method.lookup_dtype(embedding)`（NVFP4 返回 `params_dtype=bfloat16`，FP8/BF16 分支保持原行为）。否则 `qwen4_exp_amd_ple_ngram_embedding_pinned` 自定义 op 把 BF16 结果拷进 uint8 缓冲，长文本被截断/数值全错（440257 的 NIAH 0% 根因）。
     - ③ `load_weights()` 原来只识别 `ngram_embedding.shard_<i>.weight`；NVFP4 checkpoint 还带 128 个 `ngram_embedding.shard_<i>.weight_scale` 分片。补丁按 `shard_parameters = ("weight", "weight_scale")` 同时加载两种分片，并按 `(expected_rows, *param.shape[1:])` 校验形状；`weight_scale_2` 仍走 `AutoWeightsLoader` 原路径。
   - `Qwen4Moe*` → `Qwen4Exp*` 别名（模型实际 `config.json` 是 `Qwen4MoeForConditionalGeneration` / `qwen4_moe` / `qwen4_moe_text`，而 vLLM 0.35.0 只注册了 `Qwen4Exp*` / `qwen4_exp*`）：
     - `vllm/model_executor/models/registry.py`：`_TEXT_GENERATION_MODELS` 增加 `Qwen4MoeForCausalLM → (vllm.models.qwen4_exp, Qwen4ExpForCausalLM)`；`_MULTIMODAL_MODELS` 增加 `Qwen4MoeForConditionalGeneration → (vllm.models.qwen4_exp, Qwen4ExpForConditionalGeneration)`；
     - `vllm/config/engram.py` `_NGRAM_LAYER_FIELDS` 增加两个 `Qwen4Moe*` → `ple_layer_ids`（否则 `--engram-config '{"cpu_offload": true}'` 校验报 `ValueError: EngramConfig requires ...`）；
     - `vllm/config/speculative.py` 的 MTP 草稿配置转换：`{"qwen4_exp", "qwen4_exp_text"}` 扩为再加 `"qwen4_moe", "qwen4_moe_text"`（否则 `--speculative-config '{"method":"mtp"}'` 不会把主配置转成 `qwen4_exp_mtp`）。
   - `patches/0003-qwen4moe-config-alias.patch`：在 `vllm/transformers_utils/config.py` 注册 `qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_vision` 的 `AutoConfig` 别名（继承 `Qwen4Exp*Config`），解决 transformers 只自带 `Qwen4Exp*` 名称而 checkpoint 声明 `qwen4_moe*` 时的配置解析问题。
3. **运行环境变量**：`VLLM_ROCM_USE_AITER=0`（AITER 面向 CDNA gfx942/950，RDNA3 必须关）、`FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`（RDNA3 用 Triton FA）、`PYTORCH_ROCM_ARCH=gfx1100`、`HIP_VISIBLE_DEVICES=0`。
4. **MTP 而不是 DFlash2**：vLLM 0.35.0 的 Qwen4 模型不支持 DFlash2/EAGLE 草稿（未继承 `EagleModelMixin`），用官方 `--speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'`（草稿数由 2026-12-23 实测选定为 2，见 §「MTP 草稿数选型实测」；440257 配方为 3）；MTP 权重在 `model-mtp.safetensors`（1.72 GB）。
5. **可复现校验**：补丁用 `git apply`；模型有逐文件 sha256；提供启停/状态脚本（当前 `start.sh` 未内置资源闸门，启动前需人工确认空闲显存/内存/端口）；提供了验收测试（/health、/v1/models、chat completion、NIAH、吞吐）。

## 3. 远端目录布局（全部在 `~/ubuntu-amd-ai-setup/engine-vllm-rocm` 下）

```
~/ubuntu-amd-ai-setup/engine-vllm-rocm/
├── venv/                 # python3.14 -m venv + uv；vllm 0.35.0+rocm101 及依赖全部装在这里
├── models/
│   └── qwen4_awq_w4a16/  # ModelScope 30 个文件（35.38 GiB）
├── patches/              # 0001–0005（逐个应用）
├── requirements-rocm101-gfx1100.txt  # gfx1100 精简依赖清单
├── qwen4_awq_w4a16.sha256            # 模型 30 文件校验清单
├── cache/                # uv / triton / vllm / inductor / huggingface / comgr / pydev 缓存
├── logs/                 # serve.log、uv-resolve.log、bench 结果
├── run/                  # vllm.pid 运行态
├── etc/                  # api-key（chmod 600，独立生成）
└── bin/                  # start.sh / stop.sh / status.sh / resource-gate.sh（部署自本地 scripts/）
```

- **只读复用**：`config/secret/ubuntu-private.conf` 的 `ssh_host`/`ssh_user`/`ssh_key`（本仓库脚本层）；远程不读不写 `~/ubuntu-amd-ai-setup/engine-llamaccp-avalon`、`~/ubuntu-amd-ai-setup/engine-strata-rdna3` 的任何文件；`config/engine-vllm-rocm.conf` 的显存/内存检查阈值（`min_free_vram_gib=44` / `min_free_ram_gib=32`）由 `scripts/start.sh` 在启动前执行（闸门逻辑为仓库根 `scripts/resource-gate.sh`，随 start.sh 一起部署到远端 `bin/`；阈值改动须两处同步：conf 与 start.sh 调用参数）。
- **端口**：Avalon `8080`、Strata `8081`、vLLM `8082`。
- **API key**：默认首次启动 `openssl rand -hex 24` 写到 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/etc/api-key`（chmod 600），与其它服务互不复用（也可在 `engine-vllm-rocm.conf` 改 `api_key_source=private` 复用上级 key）。

### 3.1 MiniMax Code（BYOK）接入要点

MiniMax Code 的「自定义模型 / BYOK」把 `custom_provider.vllm` 指向本服务时，有三点必须对齐，否则表现就是「地址和 key 都配对了，但每轮都报错」：

1. **服务端必须开自动工具调用**：`--enable-auto-tool-choice --tool-call-parser qwen3_coder`。
   MiniMax Code 每一轮都会带上全部工具 schema 且 `tool_choice: "auto"`；
   不开这两个开关时，vLLM 对**任何**带 `tools` 的请求一律返回 400
   `"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`。
2. **客户端声明的上下文档位必须 ≤ 服务端真实值**：2026-12-23 起服务端改为 `--max-model-len 307200`，MiniMax Code 侧
   `custom_provider.vllm.models.qwen4-35b-a3b.limit` 的 `context` 必须同步从 `512000` 改为 **`307200`**、`output: 128000` 保持不变。
   写大了会触发 `max_tokens=64000 cannot be greater than max_model_len=...`；context 写大还会让
   MiniMax Code 迟迟不做压缩，最终把超过服务端上限的 prompt 发过去（400）。
   ⚠️ 在「模型设置」界面保存会整块覆写 `config.yaml`，改完记得回填这两个值。

   **并发与上下文的真实关系（2026-12-22 实测，不是推算）**：这个 hybrid 模型的 KV 预算是
   **固定块数**（572 块 / 13.47 GiB，块尺寸 1088，`kv cache group sizes (1088×5, 8)`），
   不是固定 token 数。所以 `max_model_len` 越大，单请求占的块越多，能并发的**满长**请求越少；
   而"总容量 token 数"反而随 `max_model_len` 上升：

   | max_model_len | KV dtype | gpu_memory_utilization / max_num_seqs | KV cache | 总容量 | 满长并发 |
   |---|---|---|---|---|---|
   | 40,960 | BF16 | 0.90 / 16 | 14.83 GiB | 371,890 tokens | 9.08x |
   | 262,144 | BF16 | 0.90 / 16 | 14.83 GiB | 563,708 tokens | 2.15x |
   | 512,000 | BF16 | 0.90 / 16 | 14.83 GiB | 587,354 tokens | 1.15x |
   | 512,000 | BF16 | 0.95 / 8 | 17.23 GiB | 662,709 tokens | 1.29x |
   | 512,000 | FP8（旧配置，2026-12-22~23） | 0.95 / 16 | 17.23 GiB | 1,212,321 tokens | 2.37x |
   | **307,200** | **BF16（当前，2026-12-23 起）** | **0.95 / 16** | **17.23 GiB** | **643,705 tokens** | **2.10x** |

   注意「满长并发」是**每个请求都吃满 max_model_len** 的极端情况。常规规模请求（MCode 实测约
   19k token/请求）16/24/32 路并发实测全部成功——超过 `--max-num-seqs 8` 的请求是**排队**而不是失败，
   真正的并发上限是 `--max-num-seqs`，不是 KV。
   固定开销 30.52 GiB（权重 26.87 + 激活 1.49 + CUDAGraph 2.16）；把 `max_num_seqs` 从 16 降到 8 会让
   CUDAGraph 捕获变小（2.16 → 1.43 GiB），反而给 KV 多腾了空间。

#### 并发扩展性实测（2026-12-22，FP8 KV + MTP-3）

> 注：这一组并发实测测量于 MTP-3 时期；2026-12-23 已将投机草稿数改为 MTP-2（单流 decode +24.1%），并发趋势结论仍适用，见下节「MTP 草稿数选型实测」。

工具：`scripts/bench-conc.ps1`（本地跑，同时发起 N 路请求；每路 prompt 插唯一标记避免前缀缓存命中）。

**场景 A：短 prompt（~50 token）+ 每路生成 256 token**（纯 decode 扩展性）

| N | max_num_seqs=8 平均每流 | =8 总和 | max_num_seqs=16 平均每流 | =16 总和 |
|---|---|---|---|---|
| 1 | 87.4 tok/s | 87.4 | 85.5 / 88.5 / 92.6 / 92.3 / 95.1（5 次，均值 **90.8**） | 90.8 |
| 2 | 65.7 tok/s（75%） | 131.3 | 69.7 tok/s | **139.4** |
| 4 | 48.9 tok/s（56%） | 195.7 | 44.3 tok/s | 177.1 |
| 8 | 35.9 tok/s（41%） | 287.4 | 34.0 tok/s | 271.7 |
| 16 | 10.3 tok/s（12%） | **164.7** | 24.8 tok/s | **396.2** |

**`max_num_seqs=8` 时 N=16 崩塌的根因是排队，不是 KV 或算力**：16 路负载下采样 `/metrics`，
`vllm:num_requests_running` **全程恒为 8.0**，`vllm:num_requests_waiting` 从 8 排到 0，
`num_requests_swapped` 为空。16 路总吞吐（164.7）反而**低于** 8 路（287.4）——排队只增加延迟，不增加吞吐。
**把 `max_num_seqs` 提到 16 后，N=16 总和吞吐 164.7 → 396.2 tok/s（2.4×），批次墙钟 24.9s → 10.3s，
而 KV 容量只掉 1.4%（1,229,977 → 1,212,321 tokens），单流速度不变。** 当前已定为 16。

**场景 B：33.7K token prompt + 短回答**（纯 prefill 扩展性）

| N | 批次墙钟 | 预填充总和吞吐 | 平均每请求延迟 |
|---|---|---|---|
| 1 | 19.9 s | 1,692 tok/s | 19.7 s |
| 2 | 20.5 s | **3,287 tok/s** | 12.4 s |
| 4 | 40.3 s | 3,338 tok/s | 21.4 s |
| 8 | 80.1 s | 3,362 tok/s | 36.0 s |

**预填充吞吐在 2 路就基本饱和（~3,350 tok/s）**，再往上加并发只是排队等同一块算力。

**场景 C：19K token prompt + 每路生成 256 token**（MiniMax Code 的真实形态）

| N | 批次墙钟 | 平均每请求延迟 | 总和 completion tok/s |
|---|---|---|---|
| 1 | 13.9 s | 13.7 s | 18.4 |
| 2 | 15.9 s | 15.7 s | 32.2 |
| 4 | 29.5 s | 29.1 s | 34.7 |
| 8 | 54.5 s | 53.3 s | 37.6 |

**结论**：prefill 阶段是**算力瓶颈**（吞吐封顶 ~3,350 tok/s），decode 阶段是**显存带宽瓶颈**
（并发越高每流越慢、但总和还在涨）。对 MCode 这种"长上下文 + 少量输出"的形态，
**并发收益主要来自摊薄单请求延迟，而不是提高总吞吐**；真正想让总吞吐上去，得靠 KV 容量换长上下文，
或者把 `max_num_seqs` 往上抬（本卡实测到 16 是划算的）。

3. **附件能力：MiniMax Code 侧只选「图片」+「视频」，不要选「PDF」/「音频」**（2026-12-23 实测）。
   - 模型侧：checkpoint 含 BF16 视觉塔（`vision_config.depth=27`、`language_model_only=false`，333 个 `model.visual.*` 权重），vLLM 以 `Qwen3VLMultiModalProcessor` 注册 `{"image","video"}`；无音频塔（`audio_config=null`）。
   - 实发 `/v1/chat/completions`：图片（PNG data URL）200、`multimodal_tokens.image=72`，正确识别左红右蓝；视频（MP4 data URL）200、`multimodal_tokens.video=48`，正确描述帧顺序；音频返回 400 `At most 0 audio(s) may be provided in one prompt`；`type:"file"`（PDF）返回 400 `Unsupported chat content part type: 'file'`。
   - 因此 `modalities.input` 写 `[text, image, video]`，`output: [text]`；`attachment: true`（界面有“支持附件/附件”开关则打开）。PDF 需要模型读时，走 Agent 的 `read` 工具提取文本，或先把页面转成图片再作为图片附件发送；不要声明原生 `pdf`。带音轨的视频可发，MiniMax Code 对未声明音频的模型会自动去音轨。
   - MiniMax Code 官方文档列出的 `modalities.input` 可选值正是 `image` / `pdf` / `video` / `audio`，但明确要求只追加已实测确认的能力；`pdf` 原文仅支持 Gemini 原生协议直传，OpenAI 兼容协议不应勾选。

#### KV 量化：FP8 实测对照（2026-12-22，已上线）


#### 配置变更：回退 BF16 KV + 缩短到 300K（2026-12-23，当前生效）

2026-12-23 起生产配置从「FP8 KV + 512K」改为 **BF16 KV + 300K**：
- `engine-vllm-rocm/scripts/start.sh`：`--kv-cache-dtype auto`（BF16，**不是** `float16`）、`--max-model-len 307200`；MTP-2 不变。
- `engine-vllm-rocm/config/engine-vllm-rocm.conf`：`kv_cache_dtype=auto`、`max_model_len=307200`。
- **动机**：gfx1100 无原生 FP8 指令，FP8 KV 的软件转换使 prefill 掉 ~30%（2,426 → 1,702 tok/s，19K prompt 首 token ~7.8s → ~11.2s）；decode 仅差 3.4%。回退 BF16 拿回 prefill 速度，同时把 max_model_len 降到 300K 以压住 KV 容量减半带来的长请求并发损失。
- **启动实测**：`Available KV cache memory: 17.23 GiB`、`kv cache group sizes (1088, 1088, 1088, 1088, 8, 1088)`、`GPU KV cache size: 643,705 tokens`、`Maximum concurrency for 307,200 tokens per request: 2.10x`；health 就绪约 140s（热缓存），VRAM used ≈ 43.5 GiB（与 FP8 的 44.20 GiB 基本相同）。
- **多流吞吐实测**（`scripts/bench-conc.ps1 -Levels 1,2,4,8,16 -MaxTokens 256 -PromptTokens 0`，短 prompt ~50 + 每路 256 生成，热身后第二轮；原始记录 `data/bench-bf16-300k-conc-20261223.txt`）：

  | N | 墙钟 | 总 completion | aggregate | per-stream | 延迟 mean/max | 对照：旧 FP8+512K+MTP-3 per-stream |
  |---:|---:|---:|---:|---:|---:|---:|
  | 1 | 2.66 s | 256 | 96.4 tok/s | 96.4 | 2.45 / 2.45 s | 90.8 |
  | 2 | 3.48 s | 512 | 147.0 | 73.5 | 3.41 / 3.48 s | 69.7 |
  | 4 | 3.94 s | 1,024 | 260.1 | 65.0 | 3.73 / 3.93 s | 44.3 |
  | 8 | 5.74 s | 2,048 | 356.7 | 44.6 | 5.25 / 5.74 s | 34.0 |
  | 16 | 8.21 s | 4,096 | **498.9** | 31.2 | 7.55 / 7.89 s | 24.8（aggregate 396.2） |

  N=16 总和吞吐 **498.9 tok/s**（旧配置 396.2，+26%；旧配置为 MTP-3，MTP-2 自身也有增益）；N=1 96.4 tok/s 口径为含 prefill/HTTP 的整请求端到端，与 §MTP 选型（3 条 prompt × 300 tok）的 101.9 不完全同口径。**注意**：健康后首轮请求会触发 QSA/GQA/fused_moe 等 Triton JIT 编译（日志 `jit_monitor.py` 警告），首轮冷测 N=1 仅 52.5 tok/s、N=8 退化到 24.0，属于未热身现象；正式口径需热身一轮后重测。
  - **单流复测（2026-12-23，同 BF16+300K+MTP-2 运行态）**：按 MTP 选型同一协议（3 prompts × 300 tok × 4 轮 = 3,600 tokens，先 warmup）为 **106.2 tok/s**（各轮 108.3/103.5/104.0/109.2，总墙钟 33.91 s；mean acceptance length 2.076，位置接受率 72.0%/35.6%），较旧 FP8+512K+MTP-2 的 101.9 **+4.2%**，decode 的 MTP-2 优化仍在且接受率一致。`bench-conc.ps1` 单流（256 tok，短 prompt 53 token）连测为 85.6/101.8/107.4 tok/s：首条被该 prompt 较低的草稿接受率（47.0%，日志 mean 1.94）拖低，后两条 101.8/107.4；表内 N=1 96.4 是不同协议的单次小样本，不代表 decode 退化。原始数据 `data/bench-bf16-300k-mtp2-20261223.json`。
  - **256K 无缓存 prefill 实测（2026-12-23，当前 BF16+300K+MTP-2 运行态）**：`/v1/completions` 直接传 **262,144 个随机 token id**（跳过 tokenizer/chat template），请求带唯一 `cache_salt`，`max_tokens=1`；`usage.prompt_tokens=262144`、`cached_tokens=0`、`request_prefill_kv_computed_tokens=262144`（确认全程无前缀缓存命中）。服务端 metrics：prefill 时间 **115.028 s**、TTFT **115.047 s** → **prefill = 2,279.0 tok/s**（按 TTFT 2,278.6 tok/s，客户端端到端 2,277.9 tok/s）。相比 36K 口径 ~2,426 tok/s 仅 **−6.1%**，长上下文 prefill 吞吐只是缓降；单次请求 256K 占满 307,200 的 85.3%，占 KV 池 643,705 tokens 的 40.7%。原始记录 `data/bench-prefill-256k-20261223.json`（远端 `logs/bench-prefill-256k.json`）。
    - **缓存开关说明**：本版 vLLM 的 OpenAI 请求体没有 `cache: false` 字段；**无需重启**即可做无缓存测量——① 传唯一 `cache_salt`（prefix-cache key 从 block 0 起混淆，`cached_tokens` 必为 0）；② 或换全新随机前缀。真正全局关 prefix caching 才需 `--no-enable-prefix-caching` 并重启；本次服务配置保持 `enable_prefix_caching=True` 不变。
- **副作用**：单请求上限 512K → 300K，**MiniMax Code 侧 `context` 必须同步改为 `307200`**（否则 prompt 超过 300K 会被 400，且客户端不触发压缩）；旧配置备份：本地 `.workbuddy/tmp/fp8-512k-mtp2/{start.sh,engine-vllm-rocm.conf}`、远端 `bin/start.sh.bak-fp8-512k`，回滚即 `--kv-cache-dtype fp8` + `--max-model-len 512000`。

#### KV 量化：FP8 实测对照（2026-12-22，已上线；2026-12-23 起回退为 BF16，以下为对照依据）

2026-12-22 曾把生产配置切到 `--kv-cache-dtype fp8`（`scripts/start.sh` 第 51 行）。**同一台机器、同一批 prompt、
同一口径**的 BF16 / FP8 对照：

| 指标 | BF16 | FP8 | 变化 |
|---|---|---|---|
| Available KV cache memory | 17.23 GiB | 17.23 GiB | 不变 |
| 块尺寸 | 1088 | **2176** | ×2 |
| `kv cache group sizes` | `(1088,1088,1088,1088,8,1088)` | `(2176,2176,2176,2176,8,2176)` | — |
| **GPU KV cache size** | 662,709 tokens | **1,229,977 tokens** | **×1.86** |
| 满长并发（512K/请求） | 1.29x | **2.40x** | +86% |
| **decode**（256 tok ×4） | 92.7 tok/s | **89.6 tok/s** | **−3.4%**（接近噪声） |
| **prefill**（36K tok ×3，内容各异） | ~2,426 tok/s | **~1,702 tok/s** | **−29.9%** |
| 显存 used | 44.42 GiB | 44.20 GiB | −0.22 GiB |
| RAM used / available | 28,912 / 33,237 MiB | 28,847 / 33,302 MiB | ≈0 |

**机制**：KV 的**显存预算不变**（17.23 GiB），变的是**每个 token 的成本**。主全注意力 KV
（10 层 × 2 KV head × 256 dim × K+V）每 token 20 KiB → 10 KiB；于是同样字节预算下块数不变、
**每块能装的 token 数翻倍**（1088 → 2176），总容量随之 ×1.86。indexer 压缩键缓存仍为 BF16、
GDN 循环状态仍为 FP32（按 HF config `mamba_ssm_dtype`），两者都不随本参数缩小。

**代价**：gfx1100 没有原生 FP8 指令（`platforms/rocm.py` 的 `supports_fp8()` 对 RDNA 返回 True 只代表
dtype 可用，不代表有硬件加速），写侧每 token 都要在 Triton 里做 bf16→e4m3 软件转换 →
**prefill 掉约 30%**；读侧因为 QSA 只取 top-2048，转换量被摊薄 → decode 只掉 3.4%。
按 MCode 典型请求（~19k token）折算单轮延迟：BF16 ≈ 13.2s，FP8 ≈ 16.8s。

**正确性**：NIAH（~9K / ~10K token）**PASS**，答案精确命中；输出 reasoning 连贯、无 NaN；
无 `requires unit scales`、无 `No valid attention backend`、无 OOM；
`init engine ... compilation: 0.16 s`（Triton 在 gfx1100 上成功编译 fp8 转换）。

**约束（改参数前必读）**：

- 只能 `fp8` / `fp8_e4m3`（gfx1100 → OCP `float8_e4m3fn`，非 FNUZ）。**禁用 `fp8_e5m2`**：
  `platforms/rocm.py` 会把后端切回 ROCM_ATTN，而 gfx1100 上的 TRITON 系后端拒绝 fp8 query。
- **禁用 `--calculate-kv-scales`**：0.35.0+rocm101 **没有这个参数**（全源码树只有
  `models/kimi_k3/nvidia/mla.py` 的一句注释提到它）；而且 AMD QSA 路径要求 **unit scales**
  （`models/qwen4_exp/amd/qsa.py`），scale≠1.0 会直接 `NotImplementedError`。
  本 checkpoint 是 weight-only（`kv_cache_scheme: null`），scale 恒为 1.0，天然满足。
- **禁用 `--dtype float16`**：`amd/qsa.py` 与 `amd/qsa_indexer.py` 双重硬校验
  `model_config.dtype != torch.bfloat16 → NotImplementedError("Qwen4Exp QSA currently requires BF16")`。
- **勿动 `--mamba-ssm-cache-dtype`**：Qwen4Exp 继承 Qwen3.5 的 config 钩子，会把 HF config 的
  `mamba_ssm_dtype=float32` 写进去；改成 float16 只省约 240 MiB 却降低长程记忆精度。
- **回滚**：改前版本当时备份在旧目录 `~/vllm-romc/bin/start.sh.bak-20261222-020143-fp8`（md5 `c90514d2…`）；
  2026-12-23 目录重构后旧 `bin/` 已按本地仓库重新生成、旧备份未迁移。回滚只需把
  `config/engine-vllm-rocm.conf` 的 `kv_cache_dtype` 与 `scripts/start.sh` 的 `--kv-cache-dtype`
  在 `auto`（BF16，当前）与 `fp8` 之间切换（当前 2026-12-23 为 `auto`；保留原文说明的切换方法：改回 `fp8` 即重新启用 FP8 KV），再重新部署脚本。

   **关键参数语义**（`vllm/config/cache.py`，0.35.0）：
   `gpu_memory_utilization` 默认 `None`，extensible KV cache 下解析为 **1.0**（按 warmup 后实测空闲显存定尺寸），
   否则 0.92。显式设 0.90 会把空闲显存挡在 KV 之外（启动日志原文：
   *"gpu_memory_utilization=0.9 caps this instance at 43.19 GiB, keeping 1.49 GiB of free device memory
   out of the KV cache"*）。官方建议：除非有别的进程要占卡，就**别设它**。
   要精确指定用 `--kv-cache-memory-bytes`（字节；设了它就忽略 `gpu_memory_utilization`）。
   模型 `config.json` 的 `max_position_embeddings=1048576`，架构本身不构成限制。
   真实上限以 `curl -H "Authorization: Bearer $KEY" http://<host>:8082/v1/models` 返回的 `max_model_len` 为准。
3. **配 `--reasoning-parser qwen3`**（可选但建议）：聊天模板在 generation prompt 末尾预填
   `<think>`，模型以 `</think>` 收尾；不配 reasoning parser 时整段思考会混进 `content`，
   MiniMax Code 会把它当正文显示并写进历史。配了之后思考进入 `reasoning_content` 字段。

#### MTP 草稿数选型实测：MTP-1 / MTP-2 / MTP-3（2026-12-23，最终采用 MTP-2）

**背景**：440257 配方用 `num_speculative_tokens=3`。但本机 `/metrics` 显示第 3 个草稿位置
（`position="2"`）接受率只有约 8%，vLLM 对 `num_speculative_tokens > 1` 会重复跑同一 MTP 层前向，
多出的第 3 个草稿 token 可能只是纯开销。于是先对 MTP-3 与 MTP-2 做同口径 A/B，随后又把 MTP-1
按完全相同协议补测一轮，三档一起定最终值；结论是 **MTP-2 最优**。

**方法**：
- 同一台机器、同一服务，仅 `num_speculative_tokens` 不同；其余参数固定（FP8 KV、`max_num_seqs=16`、
  `max_model_len=512000`、`gpu_memory_utilization=0.95`、`--enable-prompt-tokens-details` 等）。
- 固定 **3 条 prompt**（英文“约 200 词解释/说明”类：paged attention KV cache、speculative decoding、
  ROCm/HIP on AMD GPU），每条 `max_tokens=300`、`temperature=0`、非流式；每个配置跑 **4 轮**
  （共 12 请求 / **3,600 completion tokens**）。测试前先发一条 `max_tokens=8` 的短请求并丢弃（warmup），
  开始前记录 `/metrics` 基线。
- 吞吐口径：`总 completion_tokens / 端到端墙钟（含预填与 HTTP）`；本题 prompt 很短、300 tokens 生成为主，
  近似 decode 吞吐。接受率取测试前后 `/metrics` 增量：
  `vllm:spec_decode_num_drafts_total`、`num_draft_tokens_total`、`num_accepted_tokens_total`、
  `num_accepted_tokens_per_pos_total{position="0..2"}`。
- 平均接受长度 = `1 + accepted / drafts`（含目标模型每步必出的 1 个 token）；
  草稿 token 接受率 = `accepted / draft_tokens`。

**结果**：

| 指标 | MTP-1 | MTP-2（最终采用） | MTP-3（原配置） |
|---|---|---|---|
| **平均吞吐（端到端）** | **97.1 tok/s** | **101.9 tok/s** | **82.1 tok/s** |
| 相对基准 | −4.7% vs MTP-2 | **+24.1% vs MTP-3** | 基准 |
| 4 轮总墙钟 / 总生成 | 37.09 s / 3,600 tok | 35.35 s / 3,600 tok | 43.88 s / 3,600 tok |
| 各轮吞吐（4 轮） | 97.3 / 96.4 / 96.6 / 98.0 | 103.5 / 100.7 / 103.7 / 99.6 | 83.6 / 82.3 / 78.9 / 83.6 |
| 草稿步数（drafts） | 2,076 | 1,728 | 1,670 |
| 草稿步速 | **56.0 步/s** | 48.9 步/s | 38.1 步/s |
| 平均每步耗时 | 17.9 ms | 20.5 ms | 26.3 ms |
| 草稿 token 数 | 2,076（每步 1） | 3,456（每步 2） | 5,010（每步 3） |
| 接受数（accepted） | 1,518 | 1,862 | 1,927 |
| **平均接受长度** | **1.731 tok/步** | **2.077 tok/步** | **2.154 tok/步** |
| 草稿 token 总接受率 | 73.1% | 53.9% | 38.5%（分母/构成不同，仅参考） |
| 位置 0 接受率 | 73.1% | 72.0% | 72.7% |
| 位置 1 接受率 | —（不草拟） | 35.8% | 34.9% |
| 位置 2 接受率 | —（不草拟） | —（不草拟） | **7.8%** |

分轮墙钟与吞吐原始数据：
- MTP-1：`[9.25s→97.3, 9.34s→96.4, 9.32s→96.6, 9.19s→98.0]`（每轮 900 completion tokens）
- MTP-2：`[8.70s→103.5, 8.93s→100.7, 8.68s→103.7, 9.03s→99.6]`（每轮 900 completion tokens）
- MTP-3：`[10.77s→83.6, 10.94s→82.3, 11.40s→78.9, 10.77s→83.6]`（每轮 900 completion tokens）
- 原始 JSON 保存在本仓库 `engine-vllm-rocm/data/bench-mtp1-20261223.json`、
  `data/bench-mtp2-20261223.json`、`data/bench-mtp3-20261223.json`（远端同步副本：
  `~/ubuntu-amd-ai-setup/engine-vllm-rocm/logs/bench-mtp{1,2,3}.json`）；测试服务日志为 `logs/serve.log`。

**分析**：
1. **MTP-2 是三者最优，MTP-1 反而低 4.7%**：MTP-1 少一个草稿位，步速虽快（56.0 步/s vs 48.9），
   但每步只产 1.731 tokens，吞吐 97.1；MTP-2 每步产 2.077 tokens（+20.0%），步耗时只从 17.9 ms
   增到 20.5 ms（+14.5%），净收益 +4.7%。边际成本：**加第 2 个草稿位 = +2.6 ms 换 +0.346 token/步，划算**。
2. **第 3 个草稿位几乎只花时间不产出**：位置 2 接受率仅 7.8%，加它每步只多约 0.077 token（+3.7%），
   但步耗时 20.5 → 26.3 ms（+28.4%），去它后吞吐 82.1 → 101.9（+24.1%），边际成本明显不划算。
3. **接受率本身没有被调坏**：位置 0 三档都在 72%–73% 噪声带内，位置 1 在 35%–36%，说明草稿质量
   不随 k 改变；差异完全来自“多草稿位的前向成本 vs 其产出增量”的取舍，不改变模型输出分布。
4. **此前按固定边际成本外推 MTP-1 ~118 tok/s 不成立**：当时用 MTP-2/3 差分估算每次 MTP 前向约
   5.8 ms，但实际第 1→2 个草稿的步耗时增量只有约 2.6 ms，第 2→3 才是 5.8 ms，并非线性。
   MTP-1 步数更多（2,076 vs 1,728），每步固定调度/前向开销被摊到的 token 更少，因此没有出现外推值。
5. 该对比是 **FP8 KV** 口径；BF16 KV 相对 FP8 只再带来约 +3.4% decode（92.7 vs 89.6，§KV 量化），
   不影响 MTP-2 的排序结论。MTP-2 单流 decode 已达 **101.9 tok/s**，接近 440257 参考的 110–118.6 tok/s。
6. 以上均为**单流** 3 条固定写作 prompt × greedy 的结果；多并发下 MTP 前向可跨请求批量摊薄，
   真实 agent 流量的接受率与最优 k 可能不同，建议用生产 `/metrics` 的 `spec_decode_*` 复核。

**选型结论**：采用 **`num_speculative_tokens=2`**（MTP-2：101.9 tok/s，优于 MTP-1 的 97.1 tok/s
与 MTP-3 的 82.1 tok/s），写入：
- `engine-vllm-rocm/scripts/start.sh` 第 53 行：`--speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'`
- `engine-vllm-rocm/config/engine-vllm-rocm.conf`：`speculative_config={"method": "mtp", "num_speculative_tokens": 2}`

**切换到其它档**：将上述两处的 `num_speculative_tokens` 改为 `1` 或 `3`，远端同步 `start.sh` 后执行
`bin/stop.sh && bin/start.sh`（Triton 缓存已热时重启约 2~3 分钟就绪）。备份：
- MTP-3 原配置：本地 `.workbuddy/tmp/mtp3/{start.sh,engine-vllm-rocm.conf}`、远端 `bin/start.sh.mtp3.bak`；
- MTP-2 配置：本地 `.workbuddy/tmp/mtp2/{start.sh,engine-vllm-rocm.conf}`、远端 `bin/start.sh.mtp2.bak`；
- MTP-1 测试脚本临时副本：本地 `.workbuddy/tmp/start-mtp1.sh`（未作为正式配置提交）。

#### 3.2 Prompt 缓存（APC）：客户端显示「命中 0」的根因与修复（2026-12-22，已上线）

**结论：缓存一直是开着的，命中也一直是真的；「0」纯粹是 usage 上报字段缺失。**

vLLM 里有**两个彼此独立**的开关，初学者最容易把它们混为一谈：

| 开关 | 位置 | 默认 | 作用 | 本机状态 |
|---|---|---|---|---|
| `enable_prefix_caching` | `CacheConfig`（引擎侧 APC） | V1 引擎下 **True** | 真的把 KV 块留在显存里复用 | **True**（`/metrics` 的 `cache_config_info` 里可见） |
| `enable_prompt_tokens_details` | `FrontendArgs`（`entrypoints/common/cli_args.py:157`） | **False** | 在**响应体**里写 `usage.prompt_tokens_details.cached_tokens` | **已改为 True** |

第二个开关才是客户端能看见的那个数字。关着它时，引擎照样命中，但响应里**根本没有**
`prompt_tokens_details` 这个 key；而 MiniMax Code 读的正是
`rawUsage.prompt_tokens_details?.cached_tokens || 0`（`app.asar` 的 `parseUsage` /
`parseChunkUsage`），可选链拿到 `undefined` → 兜底成 `0` → **界面永远显示缓存命中 0**。

**修复**：`vllm serve` 加 `--enable-prompt-tokens-details`（`scripts/start.sh` 第 57 行；
`config/engine-vllm-rocm.conf` 的 `enable_prompt_tokens_details=true`）。流式与非流式共用同一个
`_make_prompt_tokens_details()`（`entrypoints/openai/chat_completion/serving.py:100`），
**一个开关同时覆盖两条路径**，无需再配 `--enable-force-include-usage`（MCode 客户端自身会带
`stream_options: {include_usage: true}`）。

**修复前后实测**（同机、同 prompt，2026-12-22）：

| 场景 | 修复前 | 修复后 |
|---|---|---|
| 冷启动首请求（7038 tok） | 无 `prompt_tokens_details` 字段 | `cached_tokens=0`，`created_cache_tokens=6528` |
| 同 prompt 第二次 | 同上（字段缺失） | **`cached_tokens=6528`** |
| 多轮追加历史（7055 tok） | 同上（字段缺失） | **`cached_tokens=6528`** |
| 带 8 个 tools 的第 1 轮（7800 tok） | 同上（字段缺失） | `cached_tokens=0`，`created_cache_tokens=6528` |
| 带 8 个 tools 的第 2/3 轮 | 同上（字段缺失） | **`cached_tokens=6528`** |
| 流式（`include_usage=true`） | 同上（字段缺失） | **`cached_tokens=6528`** |

**读数预期（别当成 bug）**：

- `cached_tokens` **不会等于 `prompt_tokens`**。它按 **1088 token 的块**对齐（当前 BF16 配置的
  `block_size`，`kv cache group sizes` 为 `(1088,1088,1088,1088,8,1088)`；FP8 期是 2176，
  那时 7038 tok 只能命中 3 × 2176 = 6528）。切 KV dtype 会对齐值跟着变，所以这个不等是常态。
- **2026-12-26 起多了一层主机内存**：`--kv-offloading-size 8`（`kv_offloading_backend=native`）把显存里
  被驱逐的 KV 块留在锁页内存，命中同样计入 `cached_tokens` —— 客户端看不出这次命中来自显存还是内存。
  要证明内存层生效：先用几条长 prompt 把显存池压满，再看 `/metrics` 的 `vllm:kv_offload_config_info`
  与同一 prompt 二次请求的 TTFT；只跑一次短 prompt 会命中的是 GPU 那份。
- vLLM 0.35 还会在**冷请求**上填 `created_cache_tokens`（本次写入缓存的量），并在命中时置 0。
  客户端只读 `cached_tokens`，`created_cache_tokens` 会被忽略。
- **首轮必然是 0**：会话第一条消息没有任何可复用的前缀。命中率应从**第二轮**开始才有意义。

**与本机无关的一条干扰项**：启动日志里有
`The chat template requires system-first ordering, so inline system messages in /v1/messages
requests ... are merged into the leading system prompt. Each new one changes the prompt prefix`。
它来自 `entrypoints/anthropic/serving.py:337`，**只针对 Anthropic 协议的 `/v1/messages`**。
本机 MCode 走的是 OpenAI 协议的 `/v1/chat/completions`（`serve.log` 里 177 次 `POST /v1/chat/completions`，
`POST /v1/messages` 出现 **0** 次），所以这条警告与本场景无关，不必改 chat template。

**回滚**：改前版本当时备份在旧目录 `~/vllm-romc/bin/start.sh.bak-20261222-112629-details`；2026-12-23 目录重构后旧 `bin/` 已按本地仓库重新生成、旧备份未迁移。

**重启后复核**（2026-12-22 11:26 重启，约 110 s 就绪）：`kv_cache_size_tokens=1214283`、
`kv_cache_max_concurrency=2.3716`、`kv cache group sizes (2176,2176,2176,2176,8,2176)`、
`GPU KV cache size: 1,214,283 tokens` —— **与重启前逐项一致**，说明加这个开关不影响显存/KV 布局
（它只改 HTTP 响应体，不碰引擎）。重启窗口内 4xx/5xx 计数为 0。

### 3.3 reasoning_effort 词汇兼容（2026-12-23，补丁 0004）

**现象**：Qoder 等 OpenAI 兼容客户端调用本服务时返回 400：

```
{"error":{"message":"unsupported reasoning_effort value: 'medium', expected one of ('xhigh', 'high', 'low', 'off')",
          "type":"BadRequestError","code":400}}
```

`serve.log` 里对应 4 条 WARNING（`hf.py:953`，2026-12-23 21:16:55 / 21:16:56 / 21:17:01 / 21:20:02
北京时间，UTC 13:16–13:20），全部来自客户端 IP `192.168.31.57`：
`reasoning_effort` 依次为 `medium` → `none` → `medium` → `medium`。

**根因（容易误判，务必注意）**：**校验点不在 `--chat-template` 指定的 Jinja 模板里，
而在模型自带的自定义 tokenizer（`encoding_qwen4.py`）中**。三条证据：

1. 报错文案与 `encoding_qwen4.py:187` 逐字吻合：
   `f"unsupported reasoning_effort value: {reasoning_effort!r}, expected one of {cls.SUPPORTED_REASONING_EFFORTS}"`，
   而 `SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")`（Qwen4 原生词汇）。
2. 该 Jinja 模板**根本没有被使用**：`tokenization_qwen4.py:319-321` 对模板参数只打
   `Ignoring unsupported apply_chat_template arguments: chat_template` 就忽略，实际渲染走
   `Qwen4ChatEncoder`（`encoding_qwen4.py`）。**改 Jinja 模板不会生效**（本仓库
   `tokenizer-compat/chat_template.jinja` 保持原样、sha256 清单不变）。
3. vLLM 请求层是**放行**的：`vllm/renderers/params.py` 的
   `ReasoningEffort = Literal["none","minimal","low","medium","high","xhigh","max"]`
   就是 OpenAI 词汇，请求能进来；被拒发生在渲染阶段，vLLM 把异常转成
   `VLLMValidationError` → HTTP 400。

**修复**（`patches/0004-openai-reasoning-effort.patch`，改 vLLM 而非模型文件）：

| 文件 | 改动 |
|---|---|
| `vllm/renderers/params.py` | 新增 `_OPENAI_REASONING_EFFORT_ALIASES`（`none→off`、`minimal→low`、`medium→high`、`max→xhigh`）、`is_thinking_disabled()`、`normalize_reasoning_effort()`；**原 `map_reasoning_effort()` 保持不变**（Harmony/gpt-oss 路径仍在用它） |
| `vllm/renderers/__init__.py` | 导出 `normalize_reasoning_effort` / `is_thinking_disabled` |
| `vllm/entrypoints/openai/chat_completion/protocol.py`、`openai/responses/protocol.py`、`serve/tokenize/protocol.py` | `build_chat_params()` 改用 `normalize_reasoning_effort()`；`enable_thinking` 派生改用 `not is_thinking_disabled(...)`（否则 `none→off` 映射后会误判为"开思考"，撞上模板的冲突检查） |

三条设计约束：

- **用户映射优先**：显式配置的 `--reasoning-effort-map` 用原始请求值查表，结果原样透传，
  不被内置别名覆盖（`medium + {medium:low}` → `low`）。
- **非法值仍报错**：不在 OpenAI 规范内的值（如 `off`、`ultra`）由 pydantic 在请求层拒绝，
  **不做静默兜底**。
- **只影响模板渲染路径**：Harmony（gpt-oss）仍走原 `map_reasoning_effort()`，语义不变。

**验收**（2026-12-23 21:47 重启后，PID 26688）：

| `reasoning_effort` | 修复前 | 修复后 |
|---|---|---|
| `none` | ❌ 400 | ✅ 200 |
| `minimal` | ❌ 400 | ✅ 200 |
| `low` | ✅ 200 | ✅ 200 |
| `medium` | ❌ 400 | ✅ 200 |
| `high` | ✅ 200 | ✅ 200 |
| `xhigh` | ✅ 200 | ✅ 200 |
| `max` | ❌ 400 | ✅ 200 |
| `off` / `ultra` | 400 | 400（pydantic 请求层拒绝，属预期） |

同时复核：无 `reasoning_effort` 的普通请求 200、`chat_template_kwargs.enable_thinking=false`
（关闭思考变体）200、工具调用仍返回 `tool_calls`（`get_weather` / `{"city":"Beijing"}`）、
`/tokenize` 端点 200、单流吞吐 100.6 tok/s（修复前基线 101.9 / 106.2 tok/s，无性能回退）、
重启后日志 `reasoning_effort` 相关 WARNING 计数为 0（仅剩的 2 条 400 是验证脚本故意发的
`off` / `ultra`）。

**回滚**：远端 venv 内原文件备份在
`site-packages/.backup-0004-20261223-1343/`（按原目录结构保存），`cp` 回去后重启服务即可。

### 3.3 `reasoning_content` 兼容补丁（`patches/0005-reasoning-content-compat.patch`）

vLLM 0.35 把思考输出字段从 `reasoning_content` 改名为 `reasoning`，且**只在请求方向做兼容**
（`ChatCompletionRequest._normalize_messages_before` 把入参 `reasoning_content` 静默改成
`reasoning`），响应方向没有 legacy 开关。结果是：服务端确实产生了思考 token（`reasoning` 有值），
但按 OpenAI 惯例读 `reasoning_content` 的客户端（DeepSeek/MiniMax 风格 SDK、多数 agent
harness、MiniMax Code 等）拿到的是空思考流——与本仓库
`reports/minimax-code-bug-report-first-token-newline.md` 属同类互操作问题。

**修复**（改 vLLM 协议层，响应镜像输出两份字段，`reasoning` 保持不动）：

| 文件 | 改动 |
|---|---|
| `vllm/entrypoints/openai/chat_completion/protocol.py` | 新增模块级 `_mirror_reasoning_content()`；`ChatMessage._serialize()` 内调用（覆盖非流式 `message`） |
| `vllm/entrypoints/generate/base/protocol.py` | 同名 helper；`DeltaMessage._serialize()` 内调用（覆盖流式 SSE 每个 `delta`） |

设计要点：

- **只在非空时镜像**（`isinstance(reasoning, str) and reasoning`）：关思考的请求不会多出一个空
  `reasoning_content`，老客户端不会误判"有思考内容"。
- **两份都发**：新客户端读 `reasoning`、老客户端读 `reasoning_content`，同一条代码路径兼容；
  代价是思考内容在 JSON 里出现两次（思考量级远小于正文，可接受）。
- **不动请求方向**：入参兼容是上游已有行为，无需重复实现。

**验收**（2026-12-25 21:23 应用、21:27 重启后）：

| 项 | 结果 |
|---|---|
| 非流式 `message` 键 | `reasoning` 与 `reasoning_content` 同时存在，长度一致（329 = 329，内容 identical） |
| 流式 `delta` 字段计数 | `reasoning` 100 块 / `reasoning_content` 100 块 / `content` 109 块，顺序仍是 role → 思考 → 正文 |
| `conformance` 套件 | 6/8 → **8/8**（`reasoning_content_split`、`reasoning_stream_order` 由 FAIL 转 PASS，`eval/results/engine-vllm-rocm/20261225-2127-v-conformance-p5`） |
| `smoke` 回归 | 10/10（`20261225-2128-v-smoke-p5`） |

**回滚**：远端 venv 内原文件备份为 `protocol.py.bak-0005-20261225-132318`（两个文件各一份，
与源文件同目录），`cp` 回去后重启服务即可。

**注意**：补丁只有 0001–0005 五个独立文件，需按顺序逐个 `git apply`（没有合并版 all.patch）。
推荐直接用 `scripts/apply-patches.sh`（见 §4 Step 3），它把 0001–0005 逐个上传并应用，
本地缺失、远端未收到、应用失败三种情况都会直接报错，不会静默跳过。

## 4. 分步搭建记录（已完成，用于重装/复现）

> 远端所有命令经 `ssh ubuntu`（或 `ssh -i ~/.ssh/id_rsa qqjianyue@192.168.31.160`）执行。
> 以下 Steps 1–6 已于 2026-12-22 全部执行并验收；2026-12-23 完成目录重构（远端根为 `~/ubuntu-amd-ai-setup/engine-vllm-rocm`，本地/远端/备份盘统一 `engine-*` 命名），当前服务停止，日常启停直接用远端 `bin/{start,stop,status}.sh`（源文件在本地 `scripts/`）。

### Step 0 — 预检（不改任何状态）

```bash
# 显存/内存/磁盘/占用进程（只读）
for f in /sys/class/drm/card*/device/mem_info_vram_used /sys/class/drm/card*/device/mem_info_vram_total; do echo "$f: $(cat $f)"; done
free -g; df -h ~ | tail -1
ps -eo pid,user,rss,etime,args --sort=-rss | head -12
# 确认 gfx1100、Python 3.14、glibc、工具
rocminfo 2>/dev/null | grep -m1 gfx || true
python3 --version; ldd --version | head -1; command -v git patch openssl ss
```

启动前资源检查（`scripts/start.sh` 已内置闸门：source 仓库根 `scripts/resource-gate.sh` 的共享逻辑，阈值取 `config/engine-vllm-rocm.conf` 的预留值；**闸门只拒绝启动、不会自动停其它服务**，失败时按提示手动停掉占资源的服务后重跑）：
- 空闲显存 ≥ `min_free_vram_gib=44`（W7900D 总 47.98 GiB，Strata 在跑时只剩 ~23 GiB，必须先手动停掉）；
- `MemAvailable` ≥ `min_free_ram_gib=32`（2026-12-26 由 24 抬高：8 GiB KV offload 缓冲是锁页预分配，闸门必须先扣掉；60 GiB 总内存，Strata 在跑时只剩 ~24 GiB 且波动，建议停掉后再启）；
- 端口 `8082` 未被占用。

> **部署注意**：`resource-gate.sh` 必须与 `start.sh` 一起部署到远端 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/`（start.sh 以自身所在目录定位它，缺失则拒绝启动）。阈值是引擎专属判断值，闸门脚本本身不带默认值——改动阈值时须同步 `config/engine-vllm-rocm.conf` 与 `scripts/start.sh` 的调用参数两处。

### Step 1 — 安装 vLLM 0.35.0+rocm101（自包含 ROCm 10.1，只装 gfx1100）

> **重要发现**：`vllm-0.35.0+rocm101` 的 METADATA 把 9 个架构的
> `torch[device-gfx90a..gfx1151]` / `torchvision[device-*]` / `rocm[device-*]`
> 全部写成**无条件** `Requires-Dist`。直接 `uv pip install vllm==0.35.0+rocm101`
> 会连带下载 9 套设备 wheel（仅 `rocm-sdk-device-gfx942` 就 1.83 GB、`gfx950` 704 MB……，
> 合计多下 7 GB+，且 uv 因源站不支持 Range 会逐个大 wheel 流式读元数据，非常慢）。
> 因此本方案改为：**过滤出只用 gfx1100 的 90 个基础依赖安装，再 `--no-deps` 装 vllm wheel**。
> 过滤后的清单已生成在 `requirements/rocm101-gfx1100.txt`（并已上传到
> `~/ubuntu-amd-ai-setup/engine-vllm-rocm/requirements-rocm101-gfx1100.txt`）。

```bash
# 1.1 创建 venv（已创建：~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv，Python 3.14.4 + uv 0.14.0）
python3 -m venv ~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python -m pip install -U pip uv

# 1.2 只装 gfx1100 的 ROCm 10.1 运行时 + torch/triton + 90 个基础 Python 依赖
export UV_CACHE_DIR=$HOME/ubuntu-amd-ai-setup/engine-vllm-rocm/cache/uv
export UV_HTTP_TIMEOUT=120
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/uv pip install \
  --python ~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
  --index-strategy unsafe-best-match \
  --extra-index-url https://wheels.vllm.ai/rocm/ \
  -r ~/ubuntu-amd-ai-setup/engine-vllm-rocm/requirements-rocm101-gfx1100.txt

# 1.3 单独装 vllm wheel 本体（--no-deps，避免再次拉 9 套架构）
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/uv pip install --no-deps \
  --python ~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python \
  --index-strategy unsafe-best-match \
  --extra-index-url https://wheels.vllm.ai/rocm/ \
  "vllm==0.35.0+rocm101"
```

说明：
- `requirements-rocm101-gfx1100.txt` 首行显式钉 `rocm[libraries,devel,device-gfx1100]==10.1.0`
  （`rocm-sdk-core` 419 MB + `libraries` 261 MB + `devel` 698 MB + `device-gfx1100` 233 MB），
  并保留 `torch==2.13.0+rocm10.1.0`、`torchvision==0.28.0+rocm10.1.0`、
  `triton==3.8.0+git669b31ac.rocm10.1.0`、`flash_attn==2.8.4`、`amd-aiter==0.1.30.post2`、
  `amdsmi==27.1.0+7da43026`、`torch[device-gfx1100]`、`torchvision[device-gfx1100]`、`rocm[device-gfx1100]`。
- 总下载量约 **2.1–2.5 GB**（关键 wheel：vllm 318 MB + torch 193 MB + triton 408 MB +
  rocm-sdk 1.61 GB + amd-torch-device-gfx1100 47 MB + pypi 纯 Python 依赖若干）。
- **不要**用 `pip install` 默认解析 vllm wheel：它会拉全部 9 个 gfx 的 `rocm-sdk-device-*`
  与 `amd-torch-device-*`（gfx942 1.83 GB、gfx950 704 MB、gfx90a 474 MB、gfx1200 405 MB……）。
- 如果某个源慢，可把 `--default-index` 换回 `https://pypi.org/simple`（或加 `--index-url`）；
  `wheels.vllm.ai/rocm/` 必须保留在 `--extra-index-url` 且 `--index-strategy unsafe-best-match`。
- `rocm-sdk` 只装进 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv`，不触碰 `~/ubuntu-amd-ai-setup/rocm-10.2.0`（Avalon/Strata 共享）。
- 安装后自检：
  ```bash
  ~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/vllm --version                         # 期望: 0.35.0+rocm101
  ~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python -c "import vllm, amdsmi; print(vllm.__file__, amdsmi.__version__)"
  ```

### Step 2 — 下载模型（35.38 GiB）

```bash
# 方式 A（推荐）：远端直接拉 ModelScope 镜像
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python -m pip install -U modelscope   # 或单独的 tools venv
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/modelscope download \
  --model chuanSir/Qwen4-35B-A3B-AWQ-W4A16 \
  --local_dir ~/ubuntu-amd-ai-setup/engine-vllm-rocm/models/qwen4_awq_w4a16

# 方式 B：本地先下好再上传（见第 5 节预下载清单；Git Bash 或 PowerShell 7 均可）
#   注意：本地大文件可能已迁到备份盘（备份根见仓库根 config/data-backup.local.conf 的
#   backup_dir，或环境变量 UBUNTU_AI_DATA_BACKUP）。工作区里没有时，把下面 rsync 的
#   源路径换成 <备份根>/engine-vllm-rocm/data/qwen4_awq_w4a16/ 即可，无需拷回工作区。
#   （下面的源路径是相对仓库根的，在仓库根执行即可；搬到别的机器不用改。）
rsync -avhP --partial -e "ssh -i $HOME/.ssh/id_rsa" \
  engine-vllm-rocm/data/qwen4_awq_w4a16/ \
  qqjianyue@192.168.31.160:~/ubuntu-amd-ai-setup/engine-vllm-rocm/models/qwen4_awq_w4a16/
```

校验（30 个 blob，sha256 清单在 `data/qwen4_awq_w4a16.sha256`）：

```bash
cd ~/ubuntu-amd-ai-setup/engine-vllm-rocm/models/qwen4_awq_w4a16 && sha256sum -c /path/to/qwen4_awq_w4a16.sha256
# 关键文件必须存在：model-0000{1,2,3}-of-00003.safetensors、model-mtp.safetensors、
# model.safetensors.index.json、config.json、tokenizer.json、tiktoken.model、tokenizer-compat/chat_template.jinja
```

### Step 3 — 打补丁

**推荐用脚本**（上传 + 应用一体，任何一步缺失都会直接报错）：

```bash
# 在仓库根执行（路径全部相对仓库根，搬到哪台机器都不用改）：
bash engine-vllm-rocm/scripts/apply-patches.sh --check     # 只查本地 5 个补丁齐不齐
bash engine-vllm-rocm/scripts/apply-patches.sh --dry-run   # 只打印将要做什么，不连远端
bash engine-vllm-rocm/scripts/apply-patches.sh             # 上传到远端并逐个应用
```

脚本做四件事，每一步都是硬失败（不会再出现"补丁没传过去却当成功"）：

1. 本地 `engine-vllm-rocm/patches/` 里 0001–0005 必须齐全，缺哪个直接列出来退出；
2. 逐个 `scp` 到远端 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/patches/`；
3. **回查远端**：确认 5 个补丁都在（这一步就是历史上漏掉的那一关）；
4. 在远端 venv 的 `site-packages` 下逐个 `git apply --check` → 应用；
   已经打过的补丁识别为 `SKIPPED`，打不上的打印原始报错并以非 0 退出。

目标机与密钥：默认取 `config/secret/ubuntu-private.conf` 的 `user` + `config/ubuntu.conf` 的 `server`
拼成 `user@server`；也可用 `SSH_TARGET=...` 覆盖。私钥默认 `~/.ssh/id_rsa`，可用
`UBUNTU_AI_SSH_KEY=...` 覆盖。

**手工等价做法**（脚本不可用时；注意补丁清单不要漏 0005）：

```bash
# 从本地上传补丁（在仓库根执行；PowerShell 用 -i "$HOME\.ssh\id_rsa"）
scp -i "$HOME/.ssh/id_rsa" \
    engine-vllm-rocm/patches/0001-ple-nvfp4-rocm.patch \
    engine-vllm-rocm/patches/0002-qwen4moe-alias.patch \
    engine-vllm-rocm/patches/0003-qwen4moe-config-alias.patch \
    engine-vllm-rocm/patches/0004-openai-reasoning-effort.patch \
    engine-vllm-rocm/patches/0005-reasoning-content-compat.patch \
    qqjianyue@192.168.31.160:~/ubuntu-amd-ai-setup/engine-vllm-rocm/patches/
# 远端：定位 venv 里的 vllm 包根目录
VLLM_ROOT=$(~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python -c "import vllm, os; print(os.path.dirname(vllm.__file__))")
cd "$VLLM_ROOT/.."   # 使 a/vllm/... 路径相对当前目录成立
PATCH_DIR=~/ubuntu-amd-ai-setup/engine-vllm-rocm/patches
# 先确认 5 个都在，缺一个就停（不要让 git apply 的失败被 && 静默吞掉）
for p in 0001-ple-nvfp4-rocm.patch 0002-qwen4moe-alias.patch 0003-qwen4moe-config-alias.patch 0004-openai-reasoning-effort.patch 0005-reasoning-content-compat.patch; do
  [ -f "$PATCH_DIR/$p" ] || { echo "ERROR: 远端缺少 $p" >&2; break; }
done
for p in 0001-ple-nvfp4-rocm.patch 0002-qwen4moe-alias.patch 0003-qwen4moe-config-alias.patch 0004-openai-reasoning-effort.patch 0005-reasoning-content-compat.patch; do
  git apply --check "$PATCH_DIR/$p" && git apply "$PATCH_DIR/$p" || echo "FAILED: $p" >&2
done
# 若 vllm 目录不是 git 仓库，用 patch -p1 按序逐个打 0001–0005：
# for p in "$PATCH_DIR"/000*.patch; do patch -p1 < "$p"; done
```

> **注意（2026-12-23 新增 0004）**：`0004` 改的是 `vllm/renderers/` 与三个协议文件
> （`openai/chat_completion/protocol.py`、`openai/responses/protocol.py`、
> `serve/tokenize/protocol.py`），补丁里的路径前缀是 `a/vllm/...`，
> 因此 `cd` 到的目录必须让 `vllm/` 就在其下（即 `site-packages/`，
> 即 `VLLM_ROOT/..`）。
>
> **注意（2026-12-26 修正）**：0003/0004/0005 必须单独应用（无合并版 all.patch）。
> 历史故障：手写 `scp` 清单漏了 0005，而 apply 循环里 `git apply --check`
> 因文件不存在失败后被 `&&` 静默跳过——补丁没打上却没有任何报错。
> 改用 `scripts/apply-patches.sh` 可彻底避免这一类漏传。

校验补丁已生效：

```bash
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python - <<'PY'
import inspect, vllm
from vllm.models.qwen4_exp.amd import ple_layer
src = inspect.getsource(ple_layer)
assert "shard_parameters = (\"weight\", \"weight_scale\")" in src
assert "lookup_dtype(embedding)" in src
assert "are not supported on ROCm yet" not in src
from vllm.model_executor.models import registry
assert "Qwen4MoeForConditionalGeneration" in registry._MULTIMODAL_MODELS
from vllm.config import engram, speculative
assert "Qwen4MoeForConditionalGeneration" in engram._NGRAM_LAYER_FIELDS
print("patches OK")
PY
```

### Step 4 — 启动与首次验收（当前统一用脚本）

正式启停（远端执行；脚本由本地 `scripts/` 部署到远端 `bin/`）：

```bash
~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/start.sh    # 后台启动，日志 logs/serve.log，PID run/vllm.pid
~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/status.sh   # PID / health / models / VRAM / 内存 / 日志尾
~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/stop.sh     # 只按 pidfile 停止
```

当前正式参数以 `scripts/start.sh` 为准：`--max-model-len 307200`、`--max-num-seqs 16`、`--gpu-memory-utilization 0.95`、
`--kv-cache-dtype auto`（BF16）、`--enable-auto-tool-choice --tool-call-parser qwen3_coder`、`--reasoning-parser qwen3`、
`--enable-prompt-tokens-details`、`--engram-config '{"cpu_offload": true}'`、
`--speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'`、`--disable-log-requests`（草稿数选型依据见 §「MTP 草稿数选型实测」）。

> `--kv-cache-dtype`：2026-12-22~23 首版为 `fp8`，**2026-12-23 起改为 `auto`（BF16）**，`--max-model-len` 同步 512000 → 307200；变更原因、启动实测与多流并发数据见 [§3.1 配置变更](#配置变更回退-bf16-kv--缩短到-300k2026-12-23当前生效)，FP8 对照依据见 [§3.1 KV 量化](#kv-量化fp8-实测对照2026-12-22已上线2026-12-23-起回退为-bf16以下为对照依据)。
> 若需前台最小排障，可在 SSH 会话中直接运行 `scripts/start.sh` 里同一组环境变量 + `vllm serve` 命令（去掉 `setsid nohup ... &` 与日志重定向）。

- 首次启动 Triton 会 JIT 编译 PLE NVFP4 查表、Qwen4 算子等内核，可能有数分钟编译缓存生成（缓存在 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/cache/triton`，二次启动会快很多；旧的路径缓存已在 2026-12-23 清理，首次启动需重新编译）。
- 成功标志：日志出现 Uvicorn running on `http://0.0.0.0:8082`、`Loading model weights took ...`、`Application startup complete`，且 KV/state 池分配成功（当前 `gpu_memory_utilization=0.95` 下 KV 预算 17.23 GiB）。
- 若日志出现 `NotImplementedError: NVFP4 Qwen4Exp PLE tables are not supported on ROCm yet` → 补丁没应用到 venv 实际导入路径；出现 `ValueError: EngramConfig requires ...` → `engram.py` 别名没打上；出现 `model type qwen4_moe not supported` / `mtp` 相关断言 → `registry.py`/`speculative.py` 别名没打上。

### Step 5 — 验收与基准

```bash
KEY=$(cat ~/ubuntu-amd-ai-setup/engine-vllm-rocm/etc/api-key)
curl -fsS http://127.0.0.1:8082/health
curl -fsS -H "Authorization: Bearer $KEY" http://127.0.0.1:8082/v1/models
# 基本生成
curl -fsS http://127.0.0.1:8082/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"用一句话说明什么是 MTP。"}],"max_tokens":128}'
# 吞吐（MTP 生效时可在日志/指标看 accepted tokens）
curl -fsS http://127.0.0.1:8082/v1/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","prompt":"请详细介绍一下 RDNA3 架构的 WMMA 指令：","max_tokens":256,"temperature":0}'
```

验收标准与本机实测（440257 初始参考 → 本机 2026-12-22 实测，详见 §3.1）：
- NIAH 检索准确率 **100%**（本机验证时 ~9K / ~10K token PASS；未打 PLE 补丁前该值为 0%，这是判断 PLE 补丁是否真正生效最直接的方法）；
- 单流解码：本机实测 BF16 ~92.7 tok/s、FP8 ~89.6 tok/s（上述为 2026-12-22 **MTP-3** 口径；2026-12-23 改 MTP-2 后同条件 FP8 端到端约 **101.9 tok/s**，+24.1%，见 §「MTP 草稿数选型实测」；440257 原帖参考约 110–119 tok/s）；prefill 本机 BF16 ~2,426 tok/s（36K 口径）/ **2,279 tok/s（256K 无缓存口径，115.0 s）**、FP8 ~1,702 tok/s（440257 参考约 2,000–2,900 tok/s）；
- 当前 `--gpu-memory-utilization 0.95` 下显存 used 约 44.20 GiB（总 47.98 GiB）；`VmRSS` 约 11–15 GiB 量级（PLE 锁页表约 10.7 GiB 占大头）；
- `curl /v1/models` 返回 `qwen4-35b-a3b`；聊天接口正常返回中文，不出现乱码/截断；工具调用/推理分离/缓存字段见 §3.1/§3.2。

### Step 6 — 常驻化与服务管理（已完成）

已按 Strata 风格封装并部署到远端 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/`（源文件在本地 `engine-vllm-rocm/scripts/`）：

- `start.sh`：先检查 `run/vllm.pid` 是否仍存活；不存在 `etc/api-key` 时用 `openssl rand -hex 24` 生成（chmod 600）；设置 `HIP/PYTORCH/TRITON/INDUCTOR/XDG/HF` 缓存与 `CPATH` 环境变量后 `setsid nohup vllm serve ... > logs/serve.log 2>&1 &`，把 PID 写入 `run/vllm.pid`。
  - 注意：当前 `start.sh` 尚未读取 `config/engine-vllm-rocm.conf`（参数硬编码在脚本中），也未实现显存/内存/端口闸门，只检查自身进程是否在跑，不会停止其它服务。
- `status.sh`：查看 PID/存活、`/health`、`/v1/models`、VRAM、内存与日志尾 5 行。
- `stop.sh`：只按 `run/vllm.pid` 发送 SIGTERM，60 s 后未退出再 SIGKILL，不做全局 `pkill`。

## 5. 可提前下载的文件清单（预下载）

### 5.1 必需：模型（35.38 GiB，30 个文件）

- 仓库：`https://www.modelscope.cn/models/chuanSir/Qwen4-35B-A3B-AWQ-W4A16`
- 建议本地目录：`engine-vllm-rocm/data/qwen4_awq_w4a16/`（相对仓库根）
  （**只放在 `engine-vllm-rocm` 内**，不碰上级其它目录；2026-12-23 本机 D: 约剩 134 GB，模型大文件当前实际在备份盘 `<备份根>/engine-vllm-rocm/data`（备份根见仓库根 `config/data-backup.local.conf`），重新下载建议预留 ≥ 40 GB）
- 校验清单：`data/qwen4_awq_w4a16.sha256`（30 行，`sha256sum -c` 可直接用）
- 核心大文件（缺一不可）：

| 文件 | 大小 | 内容 |
|---|---:|---|
| `model-00001-of-00003.safetensors` | 11,520,299,548 B (10.73 GiB) | PLE 128 分片（NVFP4 packed weight + F8_E4M3 scale） |
| `model-00002-of-00003.safetensors` | 20,010,675,904 B (18.64 GiB) | 路由/共享专家等主体 W4A16 权重 |
| `model-00003-of-00003.safetensors` | 4,666,101,600 B (4.35 GiB) | 稠密层、嵌入、LM head、PLE key/value_proj 等 |
| `model-mtp.safetensors` | 1,717,253,280 B (1.60 GiB) | MTP 草稿头（BF16） |
| `model.safetensors.index.json` | 10.5 MB | tensor → shard 映射（加载必需） |
| `tokenizer.json` | 33.1 MB | Qwen4 BPE 词表（tiktoken 用） |
| `tokenizer_config.json` / `config.json` / `generation_config.json` | KB 级 | 模型与 tokenizer 配置 |
| `tokenizer-compat/chat_template.jinja` | 小 | 兼容 Jinja 聊天模板（启动 `--chat-template` 必需） |
| `encoding_qwen4.py` / `processing_qwen4.py` / `tokenization_qwen4.py` / `qwen4_detector.py` | 小 | `--trust-remote-code` 自定义代码 |
| `tiktoken.model` | 小 | tiktoken 词表文件（Qwen4Tokenizer 需要） |

其余为 `README*.md`、`assets/*.png`、`LICENSE`、`recipe.yaml`、`preprocessor_config.json`、`processor_config.json`、`video_preprocessor_config.json`、`tokenizer-compat/*` 等小文件；完整列表见 `data/qwen4_awq_w4a16.sha256`。

### 5.2 可选：Python wheel 预下载（gfx1100 精简集约 2.1–2.5 GB）

**不要**按 vllm wheel 默认元数据直接解析：它无条件声明了 9 个架构的 `torch[device-*]`/`torchvision[device-*]`/`rocm[device-*]`，会多下 7 GB+ 的其它架构设备包（gfx942 1.83 GB、gfx950 704 MB、gfx90a 474 MB……），且 `stable.repo.amd.com` 不支持 Range，uv 会逐个大 wheel 流式读元数据，非常慢。本方案已把依赖过滤成 gfx1100 版本：`requirements/rocm101-gfx1100.txt`（90 个基础依赖 + `rocm[libraries,devel,device-gfx1100]==10.1.0`）。

如果要从能联网的机器预下（本机 Windows 不能装 linux wheel，只能 download；命令见 `data/README.md`）：

```bash
uv pip download --python-version 3.14 --platform manylinux_2_34_x86_64 --only-binary=:all: \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
  --index-strategy unsafe-best-match \
  --extra-index-url https://wheels.vllm.ai/rocm/ \
  -d engine-vllm-rocm/data/wheel -r engine-vllm-rocm/requirements/rocm101-gfx1100.txt
uv pip download --no-deps --python-version 3.14 --platform manylinux_2_34_x86_64 --only-binary=:all: \
  --index-strategy unsafe-best-match --extra-index-url https://wheels.vllm.ai/rocm/ \
  -d engine-vllm-rocm/data/wheel "vllm==0.35.0+rocm101"
```

关键大 wheel（在 `https://wheels.vllm.ai/rocm/` 对应包名索引页里，最终指向 `stable.repo.amd.com`）：

| 包 | 版本 | 大小 |
|---|---|---:|
| vllm | `0.35.0+rocm101` cp314 manylinux_2_34 x86_64 | 333,906,984 B (318 MiB) |
| torch | `2.13.0+rocm10.1.0` cp314 | ~193 MiB |
| triton | `3.8.0+git669b31ac.rocm10.1.0` cp314 | ~408 MiB |
| rocm-sdk-core | `10.1.0` py3-none linux x86_64 | 419,364,838 B (400 MiB) |
| rocm-sdk-libraries | `10.1.0` py3-none linux x86_64 | 260,814,462 B (249 MiB) |
| rocm-sdk-devel | `10.1.0` py3-none linux x86_64 | 697,514,177 B (665 MiB) |
| rocm-sdk-device-gfx1100 | `10.1.0` py3-none linux x86_64 | 233,374,792 B (223 MiB) |
| amd-torch-device-gfx1100 | `2.13.0+rocm10.1.0` cp314 | 49,274,605 B (47 MiB) |
| flash_attn | `2.8.4` cp314 | 见索引 |
| amd_aiter | `0.1.30.post2` cp314 | 见索引（VLLM_ROCM_USE_AITER=0，仅安装不启用） |
| amdsmi | `27.1.0+7da43026` py3-none-any | 小 |

> 不要手动 `pip install` 这些散装 wheel（会漏 `fastapi`、`transformers>=5.16.1,<5.26.0`、`compressed-tensors==0.20.1`、`xgrammar==0.2.9`、`tiktoken` 等 90 个基础依赖）；预下载只当缓存，真正安装走 Step 1 的 `uv pip install -r requirements/rocm101-gfx1100.txt` + `uv pip install --no-deps vllm==0.35.0+rocm101`。

### 5.3 不需要提前下载的

- 补丁：已在本仓库 `engine-vllm-rocm/patches/` 生成并校验通过；
- 模型权重不需要转格式/合并：直接 `vllm serve` 目录即可（vllm 自动读 `model.safetensors.index.json` + `model-mtp.safetensors`）。

## 6. 风险与实测结论（含仍有效约束）

| 风险/已验证项 | 说明与对策 |
|---|---|
| PLE 补丁在真实 W7900D 上的数值正确性 | **已复验通过（2026-12-22）**：NIAH（~9K / ~10K token）PASS，输出 reasoning 连贯、无 NaN（§3.1）；若日后复现异常，先查 `lookup_dtype` 分支（BF16 输出）与 128 片 `weight_scale` 是否全部加载。 |
| 上游 0.35.0 源码与 440257 的细微差异 | 帖子把预取路径叫 `start_prefetch`，官方 v0.35.0 实际走 `sync_lookup` + `qwen4_exp_amd_ple_ngram_embedding_pinned` 自定义 op；patch 已按官方源码实际行修正 `forward()` 的 dtype 与 `load_weights()` 的 `weight_scale` 分片。 |
| AITER/FlashAttention/FA 依赖 | gfx1100 必须 `VLLM_ROCM_USE_AITER=0` + `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`；`amd_aiter` wheel 仍在依赖里但不会启用。 |
| 首次启动编译耗时/失败 | Triton 首次 JIT 可能数分钟；失败时看 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/logs/serve.log` 的第一处 traceback，多为 Triton 内核编译或 PLE dtype/shape 断言。 |
| 主机内存/显存不足 | 三个引擎共用一张卡（48 GiB 显存），同一时间只能运行一个；Strata 运行时约占 25 GiB VRAM + ~31 GiB RAM。当前 `start.sh` 不检查资源、也不会自动停其它服务——启动 vLLM 前必须先手动停掉 Strata/Avalon，并确认 `MemAvailable` ≥ 32 GiB（含 8 GiB KV offload 锁页缓冲）、空闲显存 ≥ 44 GiB。 |
| 显存预算与并发配置 | 当前生产配置（2026-12-23 起）`--max-model-len 307200 --gpu-memory-utilization 0.95 --max-num-seqs 16 --kv-cache-dtype auto（BF16） --speculative-config MTP-2`：KV 预算 17.23 GiB、块尺寸 1088、总容量 **643,705 tokens**、满长并发 **2.10x**，VRAM used ≈ 43.5 GiB；`bench-conc.ps1` 实测 N=1 96.4、N=16 总和 **498.9 tok/s**（`data/bench-bf16-300k-conc-20261223.txt`）。旧配置 FP8+512K：容量 1,212,321 tokens、满长并发 2.37x，代价是 prefill −29.9%（~2,426 → ~1,702 tok/s）、decode −3.4%（92.7 → 89.6 tok/s，MTP-3 口径），且客户端 `context` 需设 512000；改 BF16+300K 后客户端 `context` 必须改 307200。 |
| 投机解码 MTP 草稿数 | 2026-12-23 三档 A/B 实测（同 3 prompts × 300 tok × 4 轮）：MTP-1 = 97.1 tok/s（接受长度 1.731，位置 0 接受率 73.1%）、**MTP-2 = 101.9 tok/s（最优）**（2.077，72.0%/35.8%）、MTP-3 = 82.1 tok/s（2.154，72.7%/34.9%/7.8%）。第 3 草稿位仅 7.8% 接受率却多跑一次 MTP 前向，去掉后步速 +28.4%；MTP-1 步数多、固定开销摊薄差，低 4.7%。**当前采用 `num_speculative_tokens=2`**；原始数据在本地 `data/bench-mtp{1,2,3}-20261223.json`（远端 `logs/bench-mtp{1,2,3}.json`），详见 §「MTP 草稿数选型实测」。 |
| 聊天模板/工具调用 | 根 `tokenizer_config.json` 无 `chat_template`，已显式 `--chat-template tokenizer-compat/chat_template.jinja`。工具调用已实测：本机 vLLM 0.35.0+rocm101 的注册表里**没有** `qwen4` 解析器（只有 `qwen3_coder` / `qwen3_xml` / `qwen3_json`），必须加 `--enable-auto-tool-choice --tool-call-parser qwen3_coder`；否则任何带 `tools` 的请求都会被 vLLM 以 400 `"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set` 拒绝（模型仓库里的 `qwen4_detector.py` 是 SGLang 的解析器，vLLM 用不了）。思考内容分离用 `--reasoning-parser qwen3`（该版本也没有 `qwen4` 专用 reasoning parser，只有 `qwen3`）。 |
| 视觉塔 | 模型是多模态配置但 `language_model_only=true`；我们只做文本/OpenAI 接口验收，`--limit-mm-per-prompt` 等视觉参数不动。 |
| 版权/仓库变动 | 模型仓库是个人镜像，若后续被删/改动，可换 HF 原仓库 `Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16`（文件清单/sha256 应与本清单一致，需重新核对）。 |

## 7. 实施状态（2026-12-23 更新）

- 已完成并验收：
  - 依赖与补丁：远端 venv 已装 `vllm==0.35.0+rocm101`（`vllm --version`、`torch`/`vllm`/`amdsmi` 导入自检通过），3 个补丁（`0001-ple-nvfp4-rocm.patch`、`0002-qwen4moe-alias.patch`、`0003-qwen4moe-config-alias.patch`）已应用；
  - 模型：35.38 GiB / 30 个文件已下载并校验（本地大文件在备份盘 `<备份根>/engine-vllm-rocm/data`，备份根见仓库根 `config/data-backup.local.conf`；远端在 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/models/qwen4_awq_w4a16/`）；
  - 配置与服务：`scripts/{start,stop,status}.sh`、`scripts/bench-conc.ps1` 已部署到远端 `bin/`；BF16 KV（`--kv-cache-dtype auto`）、`max_num_seqs=16`、`max_model_len=307200`（300K）、MTP-2（2026-12-23 选型，82.1 → 101.9 tok/s，见 §「MTP 草稿数选型实测」）、工具调用、reasoning parser、prompt tokens details 均已实测/配置（§3.1/§3.2）；
  - 2026-12-23 目录重构：本地/远端/备份盘统一为 `engine-*` 命名（旧目录名回退逻辑已移除）；远端 venv 内旧绝对路径已修复，旧 `cache/triton` 与 `cache/vllm` 已清理；
  - 2026-12-23 服务状态：vLLM 服务运行中（8082，MTP-2；Avalon/Strata 未启动）。
- 启动方式：远端执行 `~/ubuntu-amd-ai-setup/engine-vllm-rocm/bin/start.sh`（参数与注意事项见 §4 Step 4 / Step 6）。
- 评测配置：`config/eval.json`（评测能力/套件声明，口径见 `eval/SPEC.md`；2026-12-24 新增，公共 harness 已实现 `smoke` 与流式 `single`，见 `eval/harness/README.md`）。
- 历史备注：搭建早期曾用 `uv pip install --dry-run` 直接解析 `vllm==0.35.0+rocm101`，发现它会流式读取 9 套 gfx 设备 wheel（gfx942 1.83 GB 等）且耗时很长，遂改用 `requirements/rocm101-gfx1100.txt` 精简清单 + `--no-deps vllm` 方案（已在 Step 1 完成）。