#Requires -Version 7.0
<#
.SYNOPSIS
  ubuntu-amd-ai-setup 全树密钥扫描（Windows 侧入口）。

.DESCRIPTION
  扫整棵树（三个引擎工程 + config/ + eval/ + scripts/），规则见仓库根 .gitleaks.toml，
  说明见 scripts/secret-scan.md。三件事依次做：

    1. 密钥扫描：gitleaks dir，命中即失败；报告写在 reports/secrets/，其中密钥已被打码。
    2. .gitignore 闸门：确认 config/secret/ubuntu-private.conf 仍在忽略列表里——
       这是唯一防止私密配置被同步/提交出去的控制，扫描器报不报它都不能取代这一行。
    3. 私密配置状态：只报 user/password/api_key 三个键是"已填/仍是占位/空/缺"，绝不打印值。

  gitleaks 二进制按版本号下载到 %LOCALAPPDATA%\gitleaks\<版本>\，先校验官方 SHA-256 再解压；
  不在仓库里留二进制（否则它会被同步到远端、被扫、被提交）。版本升级时同时改版本号与哈希。

.PARAMETER Root
  扫描根目录，默认本脚本的上级目录（仓库根）。

.PARAMETER GitleaksPath
  已有 gitleaks.exe 的路径。给了就不下载。

.PARAMETER NoFail
  只报告，不以退出码 1 结束（默认有命中或闸门失败就返回 1，便于接到 git hook / 计划任务）。

.EXAMPLE
  pwsh -File scripts\secret-scan.ps1

.EXAMPLE
  pwsh -File scripts\secret-scan.ps1 -NoFail      # 只看报告，不在 CI 里拦人
#>
[CmdletBinding()]
param(
  [string]$Root,
  [string]$GitleaksPath,
  [switch]$NoFail
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$GitleaksVersion = '8.28.0'
# 官方 gitleaks_8.28.0_checksums.txt 中的 windows_x64 条目；换版本必须换这里。
$GitleaksZipSha256 = 'da6458e8864af553807de1c46a7a8eac0880bd6b99ba56288e87e86a45af884f'
$MaxTargetMegabytes = 10

if (-not $Root) { $Root = Split-Path -Parent $PSScriptRoot }
$Root = (Resolve-Path -LiteralPath $Root).Path
$ConfigPath = Join-Path $Root '.gitleaks.toml'
$ReportDir = Join-Path $Root 'reports\secrets'
$PrivateConf = Join-Path $Root 'config\secret\ubuntu-private.conf'

function Write-Section([string]$text) { Write-Host ''; Write-Host "== $text" -ForegroundColor Cyan }
function Write-Fail([string]$text) { Write-Host "  [失败] $text" -ForegroundColor Red }
function Write-Ok([string]$text) { Write-Host "  [通过] $text" -ForegroundColor Green }

if (-not (Test-Path -LiteralPath $ConfigPath)) {
  Write-Fail "缺少规则文件: $ConfigPath"
  exit 2
}

# ---------------------------------------------------------------------------
# gitleaks 二进制：按版本缓存到用户目录，校验后再用
# ---------------------------------------------------------------------------
function Resolve-Gitleaks {
  if ($GitleaksPath) {
    if (-not (Test-Path -LiteralPath $GitleaksPath)) { throw "指定的 gitleaks 不存在: $GitleaksPath" }
    return (Resolve-Path -LiteralPath $GitleaksPath).Path
  }
  $cache = Join-Path $env:LOCALAPPDATA "gitleaks\$GitleaksVersion"
  $exe = Join-Path $cache 'gitleaks.exe'
  if (Test-Path -LiteralPath $exe) { return $exe }

  New-Item -ItemType Directory -Force -Path $cache | Out-Null
  $zip = Join-Path $cache "gitleaks_${GitleaksVersion}_windows_x64.zip"
  $url = "https://github.com/gitleaks/gitleaks/releases/download/v$GitleaksVersion/gitleaks_${GitleaksVersion}_windows_x64.zip"
  Write-Host "  下载 gitleaks $GitleaksVersion ..."
  Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing

  $actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actual -ne $GitleaksZipSha256) {
    Remove-Item -LiteralPath $zip -Force
    throw "gitleaks 压缩包校验失败（期望 $GitleaksZipSha256，实际 $actual），已删除，不执行未校验的二进制"
  }
  Expand-Archive -LiteralPath $zip -DestinationPath $cache -Force
  Remove-Item -LiteralPath $zip -Force
  return $exe
}

Write-Section "密钥扫描（gitleaks $GitleaksVersion）"
$gitleaks = Resolve-Gitleaks
New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$report = Join-Path $ReportDir "gitleaks-$stamp.json"

# --redact：报告与终端输出里的密钥一律替换为 REDACTED，报告因此可以留在仓库里也不必急着删。
# 必须相对根目录扫描：.gitleaks.toml 的 allowlist 是按 config/... 这种相对路径写的，
# 传绝对路径时 gitleaks 回报的 File 也变成绝对路径，allowlist 就匹配不上了。
Push-Location -LiteralPath $Root
try {
  & $gitleaks dir '.' `
    --config '.gitleaks.toml' `
    --redact `
    --no-banner `
    --max-target-megabytes $MaxTargetMegabytes `
    --report-format json `
    --report-path $report 2>&1 | ForEach-Object { Write-Host "  $_" }
  $scanExit = $LASTEXITCODE
} finally {
  Pop-Location
}

if ($scanExit -notin 0, 1) {
  Write-Fail "gitleaks 运行失败（退出码 $scanExit），未完成扫描"
  exit 2
}

$findings = @()
if (Test-Path -LiteralPath $report) {
  $raw = Get-Content -LiteralPath $report -Raw
  if ($raw.Trim()) { $findings = @($raw | ConvertFrom-Json) }
}

if ($findings.Count -eq 0) {
  Write-Ok "未发现密钥"
} else {
  Write-Fail "发现 $($findings.Count) 处疑似密钥："
  $findings | Group-Object RuleID | Sort-Object Count -Descending | ForEach-Object {
    Write-Host ("    {0,-24} {1}" -f $_.Name, $_.Count)
  }
  Write-Host '  位置（值已打码，报告见下）：'
  $findings | ForEach-Object {
    Write-Host ("    {0}:{1}  {2}" -f $_.File, $_.StartLine, $_.RuleID)
  }
  Write-Host "  报告: $report"
}

# ---------------------------------------------------------------------------
# .gitignore 闸门：私密配置必须仍在忽略列表里
# ---------------------------------------------------------------------------
Write-Section ".gitignore 闸门"
$needle = 'config/secret/ubuntu-private.conf'
$gitignore = Join-Path $Root '.gitignore'
$ignoreOk = (Test-Path -LiteralPath $gitignore) -and
            [bool](Select-String -LiteralPath $gitignore -SimpleMatch $needle -Quiet)
if ($ignoreOk) {
  Write-Ok "$needle 仍在 .gitignore 中"
} else {
  Write-Fail "$needle 不在 .gitignore 中——私密配置可能被提交或随同步带到远端"
}

# ---------------------------------------------------------------------------
# 私密配置状态：只报状态，不报值
# ---------------------------------------------------------------------------
Write-Section "私密配置状态（不打印值）"
if (-not (Test-Path -LiteralPath $PrivateConf)) {
  Write-Fail "config/secret/ubuntu-private.conf 不存在（首次部署前用 -sample 复制一份）"
  $storeOk = $false
} else {
  $storeOk = $true
  $status = [ordered]@{ user = '缺失'; password = '缺失'; api_key = '缺失' }
  foreach ($line in Get-Content -LiteralPath $PrivateConf) {
    if ($line -match '^\s*(user|password|api_key)\s*=\s*(.*)$') {
      $value = $Matches[2].Trim()
      $status[$Matches[1]] = if ($value -eq '') { '空' }
        elseif ($value -match '^(?i)dummy') { '仍是占位值' }
        else { '已填' }
    }
  }
  foreach ($k in $status.Keys) {
    $state = $status[$k]
    if ($state -eq '已填') { Write-Ok "$k`: $state" } else { Write-Host "  [状态] $k`: $state" }
  }
  Write-Host '  说明：user/password 必须为"已填"才能登录；api_key 为空是允许的，由远端 05-install-service.sh 首次生成。'
}

# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
Write-Section "结果"
$bad = ($findings.Count -gt 0) -or (-not $ignoreOk) -or (-not $storeOk)
if (-not $bad) {
  Write-Host '  全部检查通过' -ForegroundColor Green
  exit 0
}
if ($NoFail) {
  Write-Host '  存在问题（-NoFail：不以此退出）' -ForegroundColor Yellow
  exit 0
}
exit 1
