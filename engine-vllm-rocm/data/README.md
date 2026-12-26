# data — 预下载目录（仅在 engine-vllm-rocm 内）

真正搭建时需要两类文件，**都不是必须提前下**（远端 `wheels.vllm.ai`、`modelscope.cn` 实测直连可用），
但提前下好可以省掉搭建时的等待时间。

## 0. 大文件备份根目录（2026-12-22 起）

工作区所在磁盘空间吃紧，本子目录的大文件（模型权重 ~36 GB、wheel ~2.5 GB）已整体备份到独立磁盘：

- 备份根目录：见仓库根 `config/data-backup.local.conf` 的 `backup_dir`（本机私有、不入库）；
  也可用环境变量 `UBUNTU_AI_DATA_BACKUP` 覆盖。仓库默认 `config/data-backup.conf` 留空
  （= 只用工作区），这样仓库搬到别的机器不会带着失效的盘符路径。
- 备份盘已随 2026-12-23 目录重构同步重命名（`avalon/`→`engine-llamaccp-avalon/`、
  `Strata-rdna3/`→`engine-strata-rdna3/`、`vllm-romc/`→`engine-vllm-rocm/`），因此本文所有
  `<备份根>/engine-vllm-rocm/data/...` 即备份盘上的对应目录。
- 重新部署时：rsync / sha256 校验的**源路径直接指向备份目录即可**，无需拷回工作区；
  下文命令里的路径都是**相对仓库根**的（在仓库根执行即可），在备份还在时都可等价替换为
  备份目录下的 data 路径。
- 备份也不可用时：按 §1 / §2 重新下载（ModelScope、wheels.vllm.ai 均可直连），
  下好后建议同步一份到备份根，避免再次占用工作区磁盘。

## 1. 模型（必需，35.38 GiB，30 个文件）

- ModelScope：<https://www.modelscope.cn/models/chuanSir/Qwen4-35B-A3B-AWQ-W4A16>
- 建议本地目录：`engine-vllm-rocm/data/qwen4_awq_w4a16/`（相对仓库根）
- 清单：`qwen4_awq_w4a16.sha256`（与目录内文件同级，`sha256sum -c qwen4_awq_w4a16.sha256` 全 OK 才算完整）

### 本地 Windows 预下载（推荐给本机执行）

```powershell
# 1) 安装 modelscope CLI（任意 Python 环境，或单独建个小 venv）
python -m pip install -U modelscope

# 2) 下载到 engine-vllm-rocm/data 内（不要放上级其它目录）
modelscope download `
  --model chuanSir/Qwen4-35B-A3B-AWQ-W4A16 `
  --local_dir engine-vllm-rocm/data/qwen4_awq_w4a16

# 3) 校验（PowerShell；git bash 里可直接 sha256sum -c）
Get-Content .\qwen4_awq_w4a16.sha256 | ForEach-Object {
  $h, $p = $_ -split '  ', 2
  $f = Join-Path .\qwen4_awq_w4a16 $p
  if (-not (Test-Path $f)) { "MISSING $p"; return }
  if ((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -ne $h) { "BAD $p" }
}
# 没有输出即全部通过
```

> 2026-12-23 本机 D: 约剩 134 GB；模型大文件当前实际在备份盘 `<备份根>/engine-vllm-rocm/data`
> （备份根见仓库根 `config/data-backup.local.conf`），重新下载到工作区建议预留 ≥ 40 GB。

### 上传到远端（或在远端直接下）

```powershell
# 方式 A：本地下好后 rsync 上去（远端 2026-12-23 家目录约剩 234 GB）
rsync -avhP --partial engine-vllm-rocm/data/qwen4_awq_w4a16/ `
  qqjianyue@192.168.31.160:~/ubuntu-amd-ai-setup/engine-vllm-rocm/models/qwen4_awq_w4a16/

# 方式 B：远端一次性下完（在 ssh ubuntu 里）
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python -m pip install -U modelscope
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/modelscope download \
  --model chuanSir/Qwen4-35B-A3B-AWQ-W4A16 \
  --local_dir ~/ubuntu-amd-ai-setup/engine-vllm-rocm/models/qwen4_awq_w4a16
```

传完/下完后在远端校验：

```bash
cd ~/ubuntu-amd-ai-setup/engine-vllm-rocm/models/qwen4_awq_w4a16
sha256sum -c /path/to/qwen4_awq_w4a16.sha256
```

> 说明：`qwen4_awq_w4a16.sha256` 覆盖仓库全部 30 个 blob（含 README、assets 小图）；
> 若只手工拖入核心权重文件，至少保证下面这些存在且哈希一致：
> `model-00001/00002/00003-of-00003.safetensors`、`model-mtp.safetensors`、`model.safetensors.index.json`、
> `config.json`、`tokenizer.json`、`tokenizer_config.json`、`tiktoken.model`、
> `encoding_qwen4.py`、`processing_qwen4.py`、`tokenization_qwen4.py`、`qwen4_detector.py`、
> `tokenizer-compat/chat_template.jinja`（以及 tokenizer-compat 下其它文件）。

## 2. Python wheels（可选，gfx1100 精简集约 2.1–2.5 GB）

> 重要：`vllm-0.35.0+rocm101` 的 wheel 元数据无条件声明了 **9 个架构**的
> `torch[device-gfx90a..gfx1151]` / `torchvision[device-*]` / `rocm[device-*]`。
> 直接 `uv pip install vllm==0.35.0+rocm101` 会多下 7 GB+ 的其它架构设备包
> （仅 gfx942 就 1.83 GB），且 `stable.repo.amd.com` 不支持 Range，uv 要逐个大 wheel
> 流式读元数据，非常慢。正确做法是用 `requirements/rocm101-gfx1100.txt`（90 个基础依赖，
> 设备 extra 只保留 gfx1100），再 `--no-deps` 装 vllm 本体：

```bash
# 已在远端：~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv（Python 3.14 + uv）、~/ubuntu-amd-ai-setup/engine-vllm-rocm/requirements-rocm101-gfx1100.txt
export UV_CACHE_DIR=$HOME/ubuntu-amd-ai-setup/engine-vllm-rocm/cache/uv
export UV_HTTP_TIMEOUT=120
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/uv pip install \
  --python ~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
  --index-strategy unsafe-best-match \
  --extra-index-url https://wheels.vllm.ai/rocm/ \
  -r ~/ubuntu-amd-ai-setup/engine-vllm-rocm/requirements-rocm101-gfx1100.txt
~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/uv pip install --no-deps \
  --python ~/ubuntu-amd-ai-setup/engine-vllm-rocm/venv/bin/python \
  --index-strategy unsafe-best-match \
  --extra-index-url https://wheels.vllm.ai/rocm/ \
  "vllm==0.35.0+rocm101"
```

如果要从“能装 cpu 版 uv 的机器”（如本机 Windows，不能装 linux wheel，只能 download）预下：

```bash
python -m pip install -U uv
uv pip download --python-version 3.14 --platform manylinux_2_34_x86_64 --only-binary=:all: \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
  --index-strategy unsafe-best-match \
  --extra-index-url https://wheels.vllm.ai/rocm/ \
  -d engine-vllm-rocm/data/wheel \
  -r engine-vllm-rocm/requirements/rocm101-gfx1100.txt
# vllm 本体单独下（--no-deps）
uv pip download --no-deps --python-version 3.14 --platform manylinux_2_34_x86_64 --only-binary=:all: \
  --index-strategy unsafe-best-match --extra-index-url https://wheels.vllm.ai/rocm/ \
  -d engine-vllm-rocm/data/wheel "vllm==0.35.0+rocm101"
```

关键大 wheel（在 `https://wheels.vllm.ai/rocm/` 下对应包名的小索引页里，最终指向 `stable.repo.amd.com`）：

- `vllm-0.35.0+rocm101-cp314-cp314-manylinux_2_34_x86_64.whl`（318 MB，334 MB 十进制）
- `torch-2.13.0+rocm10.1.0-cp314-cp314-manylinux_2_34_x86_64.whl`（193 MB）
- `triton-3.8.0+git669b31ac.rocm10.1.0-cp314-cp314-manylinux_2_27_x86_64.whl`（408 MB）
- `rocm_sdk_core-10.1.0-py3-none-linux_x86_64.whl`（419,364,838 B = 400 MiB）
- `rocm_sdk_libraries-10.1.0-py3-none-linux_x86_64.whl`（260,814,462 B = 249 MiB）
- `rocm_sdk_devel-10.1.0-py3-none-linux_x86_64.whl`（697,514,177 B = 665 MiB）
- `rocm_sdk_device_gfx1100-10.1.0-py3-none-linux_x86_64.whl`（233,374,792 B = 223 MiB）
- `amd_torch_device_gfx1100-2.13.0+rocm10.1.0-cp314-cp314-linux_x86_64.whl`（49,274,605 B = 47 MiB）
- `flash_attn-2.8.4-cp314-cp314-manylinux_2_34_x86_64.whl`
- `amd_aiter-0.1.30.post2-cp314-cp314-manylinux_2_34_x86_64.whl`（VLLM_ROCM_USE_AITER=0，仅安装不启用）
- `amdsmi-27.1.0+7da43026-py3-none-any.whl`

> 不建议把这些散装 wheel 单独 `pip install`，容易漏掉 `transformers>=5.16.1,<5.26.0`、
> `compressed-tensors==0.20.1`、`xgrammar==0.2.9`、`tiktoken` 等约 90 个纯 Python 依赖；
> 预下载只当缓存，正式安装仍用上面的 `uv pip install -r` + `--no-deps vllm` 两条命令。