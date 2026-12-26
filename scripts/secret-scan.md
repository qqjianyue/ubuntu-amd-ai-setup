# 密钥扫描（gitleaks）

整棵树（三个引擎工程 + `config/` + `eval/` + `scripts/`）用一个规则文件扫一遍，
命中的凭据按"密钥"处理：先轮换，再清理，最后才决定要不要加白名单。

| 文件 | 作用 |
| --- | --- |
| `.gitleaks.toml`（仓库根） | 规则与白名单。默认规则集全留，另加两条本项目自有凭据形状的规则。 |
| `scripts/secret-scan.ps1` | Windows 侧入口（本机工作副本）。 |
| `scripts/secret-scan.sh` | Linux / 目标机入口（`~/ubuntu-amd-ai-setup`），并可给树内 git 仓库装钩子。 |

两侧用同一个 gitleaks 版本（8.28.0）、同一份 `.gitleaks.toml`、同一种报告格式。两边结论不一致时，
先查版本号和规则文件是不是同一份，而不是先怀疑某一侧。

## 怎么跑

```powershell
# Windows（默认扫本仓库根目录，命中或闸门失败时退出码 1）
pwsh -File scripts\secret-scan.ps1

# 只看报告，不拦人
pwsh -File scripts\secret-scan.ps1 -NoFail
```

```sh
# 目标机 / 任意 Linux
bash scripts/secret-scan.sh
bash scripts/secret-scan.sh --no-fail
bash scripts/secret-scan.sh --root /path/to/ubuntu-amd-ai-setup

# 给树内的 git 仓库装 pre-commit 钩子（只查本次提交的暂存内容，很快）
bash scripts/secret-scan.sh --install-hook
```

gitleaks 二进制不在仓库里：按版本下到 `%LOCALAPPDATA%\gitleaks\<版本>\`（Windows）或
`~/.cache/gitleaks/<版本>/`（Linux），下载后先比对官方 SHA-256 再用。二进制留在仓库里会被同步到远端、
被自己扫到、也可能被提交——三条都是不想要的。

## 三项检查

1. **密钥扫描**：`gitleaks dir` + `--redact`，命中的值在终端和报告里都是 `REDACTED`，所以
   `reports/secrets/*.json` 可以留着做记录，不必急着删。单文件超过 10 MB 跳过（模型索引、权重不是文本）。
2. **`.gitignore` 闸门**：确认 `config/secret/ubuntu-private.conf` 仍在忽略列表里。这一行是"私密配置
   不进版本库、不随同步带走"的唯一控制，扫描器不报它也不能替代它。
3. **私密配置状态**：只报 `user`/`password`/`api_key` 是"已填 / 仍是占位值 / 空 / 缺失"，**从不打印值**。
   判断"是否已填"时脚本自己解析那一行并只输出状态，值的生命周期不超出脚本进程。

## 规则为什么长这样

默认规则集原样保留（AWS、GitHub、Hugging Face、SSH 私钥块、通用高熵串……）。本项目的自有凭据
默认规则抓不到，因此补了两条：

- `ubuntu-private-value`：`password=` / `api_key=` 后跟 8 位以上裸值。形状刻意写死成"键=裸值"
  （`=` 两侧不留空格，值不含引号、`$`、括号、点号）——本项目的读取代码全是
  `user="$(conf_get ...)"`、`api_key=key`、`user=request.user` 这类**引用**写法，真值只会以
  `config/secret/ubuntu-private.conf` 里那种裸值形式出现。这样正常读配置的行不误报，被复制出去的真值会。
  `user` 键刻意不抓：它是账号名不是密钥，而且 README、记忆文件里本来就要出现。
- `ssh-password-inline`：`sshpass -p '<值>'`、`sudo -S <<< '<值>'`。本项目约定密码只在运行时从
  私密文件读取，命令里出现密码就是违反约定。

白名单一共五项，各自都写明是哪一个文件、为什么：

| 白名单 | 挡掉的 | 理由 |
| --- | --- | --- |
| 占位值（正则） | `dummy-user` / `dummy-password` / `dummy-api-key` | `ubuntu-private-sample.conf` 与文档里的模板必须能被扫过 |
| `^config/secret/ubuntu-private\.conf$` | 私密配置本身 | 这里本来就该有真值；它不进版本库靠 `.gitignore` + 闸门保证 |
| `^reports/secrets/` | 扫描器上一轮的报告 | 自我引用，扫它没有意义 |
| `^eval/tests/test_probe\.py$` | 脱敏工具的单测输入 | 那两个假 key 正是用来验证 `redact_args()` 会打码，删了等于删测试 |
| 生成物与二进制（多条路径） | `__pycache__`/`*.pyc`、`*.whl`、`*.tar.gz`、`*.gguf`、`logs/`、`build*/`、`pack(s)/`、`models/`、`.venv/`、`third_party/{llama.cpp,rocwmma}`、`engine-vllm-rocm/data/{qwen4_awq_w4a16,wheel}/`、`engine-strata-rdna3/{data,src,downloads}/` | 工具产物、预下载模型与 tokenizer 镜像，不可能含本项目凭据，但会被当文本读（实测约 24 MB）；扫它们只放大误报面 |

原则：白名单是一条永久的盲区，所以只挡"确定不是密钥"的东西，并且每条都写清理由。绝不为了让扫描
变绿而放宽正则——宁可变红，再决定是加白名单还是删掉那个值。

## 与 `.gitignore` 的分工

**gitleaks 不读 `.gitignore`。**它扫的是工作目录里实到的东西，所以两份清单必须各自维护、互相审核：
`.gitignore` 决定"进不进版本库"，gitleaks 决定"值有没有出现在不该出现的地方"。同一条 `.gitignore`
条目对本项目的风险含义正好分三类，处理方式完全不同：

| `.gitignore` 条目 | gitleaks 怎么处理 | 为什么 |
| --- | --- | --- |
| `__pycache__/`、`*.pyc`、`*.whl`、`*.tar.gz`、`*.gguf`、`*.nsys-rep`、`*.sqlite`、`*.npz`、`logs/`、`build*/`、`pack/`、`.venv/`、`models/`、`packs/`、`third_party/{llama.cpp,rocwmma}/`、`engine-vllm-rocm/data/{qwen4_awq_w4a16,wheel}/`、`engine-strata-rdna3/{data,src,downloads}/` | **跳过**（白名单） | 工具产物与预下载的模型/tokenizer，含不了本项目凭据；扫描只是浪费（实测占 31 MB 里的 25 MB） |
| `config/secret/ubuntu-private.conf` | **扫**，但命中走白名单 + 由脚本做两道闸门（`.gitignore` 这一行是否还在、`user`/`password` 是否已填） | 这里必须有真值；"它没进库"这件事要靠闸门来证明，而不是靠报警 |
| `strata-*.json`、`run-*.sh`、`run-*.bat` | **扫，且绝不白名单** | 本地运行配置里就是 `api_key` 本身，生成的启动脚本可能内联 `--api-key`；这类文件"被忽略"恰恰是它们被手滑复制出去的前提 |
| `.tmp/`、`.workbuddy/` | **扫** | `.tmp/` 是本项目自己的探针脚本与运行日志（日志可能回显密钥），`.workbuddy/` 是记忆与 patchwork 副本——都是"值被粘错地方"的现场 |
| `reports/secrets/` | 跳过（两边一致） | 扫描器自己的输出 |

改动这份配置时按这个表核对：新增一条 `.gitignore` 规则，就要回答"它属于三类里的哪一类"；
新增一条 gitleaks 白名单，就要回答"它对应 `.gitignore` 的哪一条，以及为什么这里确定不含凭据"。


## 命中之后

顺序不能换：**值一旦被提交/被同步出去就已经暴露**，改文件名、删掉那行都不算完。

1. **轮换凭据**。改密码 / 让远端 `05-install-service.sh` 重新生成 `api_key`。这是唯一真正止血的动作。
2. **看是不是真的**。测试夹具、文档占位值走白名单；真值走下一步。
3. **从工作副本里清掉**：改成从 `config/secret/` 运行时读取（这是本项目已有的写法）。
4. **历史要不要改写看提交了没有**：本机仓库已于 2026-12-26 `git init`（分支 `main`，已忽略
   `.tmp/`、`.workbuddy/`、`reports/secrets/`）。只要这份值还没进入任何提交，清掉工作副本就够了；
   一旦进了提交，先轮换，再决定是否 `git filter-repo` 重写历史——重写会让所有克隆失效，先和使用方对齐。
5. 仓库装过钩子的话，同样的值第二次提交会被直接挡下（见 `--install-hook`）。

## 升级 gitleaks

版本号与 SHA-256 写在两个脚本里（各两处哈希：Windows 一个、Linux 两个架构各一个），
官方清单是 `gitleaks_<版本>_checksums.txt`。升级步骤：改版本号 → 改哈希 → 先跑一次
`--no-fail` 看新增命中（新规则可能翻出旧问题）→ 确认无新增后合并。

## 已知边界

- 只扫文本。超过 10 MB 的文件跳过；模型权重、`.gguf`、wheel 之类本来也不该扫（已在白名单里再挡一层）。
- `dir` 模式只扫工作目录，`git` 历史要单跑 `gitleaks git . --config .gitleaks.toml --redact`
  （本机仓库尚无提交，历史为空；目标机仓库有提交时才需要）。`.git/` 目录本身不扫。
- 扫描器管的是"值有没有出现在不该出现的地方"，不替代远端权限、文件 `600`、日志脱敏这些控制。
