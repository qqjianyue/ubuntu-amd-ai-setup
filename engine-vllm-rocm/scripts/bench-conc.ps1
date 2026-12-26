<#
.SYNOPSIS
    vLLM (8082) 服务并发吞吐基准：测各并发档的平均每流速度与总和速度。

.DESCRIPTION
    对每个并发档 N 同时发起 N 个 /v1/chat/completions 请求，测三组指标：
      * 总和速度 (aggregate)  = N 路总 completion token / 批次墙钟
      * 平均每流速度 (per-stream) = 总和速度 / N
      * 每请求延迟 (latency)  = curl 的 time_total（单流端到端）
    用 Start-Process 并发拉起 curl.exe（不用 Start-Job），避免 PowerShell
    子进程启动开销把前几路请求错开，污染短请求的延迟统计。
    每路用**不同**的 prompt（填充词里插唯一标记），避免前缀缓存命中把
    prefill 变成近似 0，测出假的扩展性。

.PARAMETER Levels
    并发档位列表，默认 1,2,4,8,16。

.PARAMETER MaxTokens
    每路生成的 token 数，默认 256（decode 扩展性）。

.PARAMETER PromptTokens
    目标 prompt token 数；0 表示短 prompt（~50 token，只看 decode 扩展）。

.PARAMETER ApiKey
    服务 API key。缺省读环境变量 VLLM_API_KEY。

.EXAMPLE
    $env:VLLM_API_KEY = '...'
    pwsh -File bench-conc.ps1
    pwsh -File bench-conc.ps1 -Levels 1,2,4,8 -PromptTokens 19000
#>
[CmdletBinding()]
param(
    [int[]] $Levels = @(1, 2, 4, 8, 16),
    [int]    $MaxTokens = 256,
    [int]    $PromptTokens = 0,
    [string] $Url = 'http://192.168.31.160:8082/v1/chat/completions',
    [string] $ApiKey = '',
    [string] $Model = 'qwen4-35b-a3b',
    [ValidateSet('short', 'ok', 'longgen')]
    [string] $Tail = 'short'
)

$ErrorActionPreference = 'Stop'

if (-not $ApiKey) { $ApiKey = $env:VLLM_API_KEY }
if (-not $ApiKey) { throw 'need -ApiKey or env VLLM_API_KEY' }

$tmp = Join-Path $env:TEMP ('vllm-conc-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$enc = New-Object System.Text.UTF8Encoding($false)

# 填充文本：每路插入唯一标记，避免跨路前缀缓存命中
$sentence = 'the quick brown fox jumps over the lazy dog while the sun sets slowly behind distant mountains '

function New-Prompt([int] $stream) {
    $uniq = 'qz' + $stream.ToString('x4')
    if ($PromptTokens -le 0) {
        return ("Summarize in about 200 words how a paged attention KV cache works in an LLM inference engine. $uniq")
    }
    # 每句约 23 token（实测 33664 token / 1462 句），按目标 token 数估算重复次数
    $reps = [math]::Max(1, [int]($PromptTokens / 23))
    $filler = (($sentence + $uniq + ' ') * $reps)
    switch ($Tail) {
        'ok'      { return ("$filler`n`nQuestion: reply with the single word OK. $uniq") }
        'longgen' { return ("$filler`n`nQuestion: write a detailed 300-word explanation of how a paged attention KV cache works. $uniq") }
        default   { return ("$filler`n`nQuestion: write a detailed 300-word explanation of how a paged attention KV cache works. $uniq") }
    }
}

function Invoke-Level([int] $n) {
    $dir = Join-Path $tmp ("c" + $n)
    New-Item -ItemType Directory -Force -Path $dir | Out-Null

    $runs = @()
    $sw = [Diagnostics.Stopwatch]::StartNew()
    for ($i = 0; $i -lt $n; $i++) {
        $reqFile = Join-Path $dir "req_$i.json"
        $bodyFile = Join-Path $dir "body_$i.json"
        $timeFile = Join-Path $dir "time_$i.txt"
        $payload = @{
            model = $Model
            messages = @(@{ role = 'user'; content = (New-Prompt $i) })
            max_tokens = $MaxTokens
            temperature = 0
            stream = $false
        }
        [System.IO.File]::WriteAllText($reqFile, ($payload | ConvertTo-Json -Depth 8 -Compress), $enc)

        # 注意：Start-Process -ArgumentList 传数组时**不会**给含空格的元素加引号，
        # "Authorization: Bearer <key>" 会被拆成三个参数导致 401。必须手工拼引号化命令行。
        $argLine = '-s -o "' + $bodyFile + '" -w "%{http_code} %{time_total}"' +
                   ' -X POST "' + $Url + '"' +
                   ' -H "Authorization: Bearer ' + $ApiKey + '"' +
                   ' -H "Content-Type: application/json"' +
                   ' --data-binary "@' + $reqFile + '"'
        $p = Start-Process -FilePath 'curl.exe' -ArgumentList $argLine `
                -RedirectStandardOutput $timeFile -NoNewWindow -PassThru
        $runs += [pscustomobject]@{ proc = $p; body = $bodyFile; time = $timeFile }
    }
    $runs | ForEach-Object { $_.proc.WaitForExit() }
    $sw.Stop()

    $wall = $sw.Elapsed.TotalSeconds
    $comp = 0; $prompt = 0; $ok = 0; $lat = @()
    foreach ($r in $runs) {
        $raw = (Get-Content $r.time -Raw).Trim()
        $parts = $raw -split '\s+'
        $code = if ($parts.Count -ge 1) { $parts[0] } else { '?' }
        $tt = if ($parts.Count -ge 2) { [double]$parts[1] } else { 0 }
        if ($code -eq '200') {
            $ok++
            $lat += $tt
            try {
                $j = Get-Content $r.body -Raw -Encoding UTF8 | ConvertFrom-Json
                $comp += [int]$j.usage.completion_tokens
                $prompt += [int]$j.usage.prompt_tokens
            } catch { }
        }
    }
    $agg = if ($wall -gt 0) { $comp / $wall } else { 0 }
    $pf = if ($wall -gt 0) { $prompt / $wall } else { 0 }
    [pscustomobject]@{
        Concurrency = $n
        Ok = "$ok/$n"
        WallSec = [math]::Round($wall, 2)
        CompletionTok = $comp
        PromptTok = $prompt
        AggregateTokPerSec = [math]::Round($agg, 1)
        PerStreamTokPerSec = [math]::Round($agg / $n, 1)
        PromptTokPerSec = [math]::Round($pf, 0)
        MeanLatency = if ($lat.Count) { [math]::Round((($lat | Measure-Object -Average).Average), 2) } else { 0 }
        MaxLatency = if ($lat.Count) { [math]::Round((($lat | Measure-Object -Maximum).Maximum), 2) } else { 0 }
    }
}

Write-Output "service : $Url"
Write-Output "levels  : $($Levels -join ', ')"
Write-Output "max_tok : $MaxTokens    prompt_target: $(if($PromptTokens -gt 0){"$PromptTokens tok"}else{'~50 tok'})"
Write-Output ''

$results = @()
foreach ($lv in $Levels) {
    $r = Invoke-Level $lv
    $results += $r
    Write-Output ("N={0,-3} ok={1,-6} wall={2,7}s  prompt={3,7} (prefill {4,6} tok/s)  completion={5,6}  aggregate={6,7} tok/s  per-stream={7,6} tok/s  latency(mean/max)={8}s/{9}s" -f `
        $r.Concurrency, $r.Ok, $r.WallSec, $r.PromptTok, $r.PromptTokPerSec, $r.CompletionTok,
        $r.AggregateTokPerSec, $r.PerStreamTokPerSec, $r.MeanLatency, $r.MaxLatency)
}

Write-Output ''
Write-Output '--- summary (aggregate vs single-stream) ---'
$base = $results | Where-Object { $_.Concurrency -eq $results[0].Concurrency } | Select-Object -First 1
if ($base -and $base.AggregateTokPerSec -gt 0) {
    foreach ($r in $results) {
        $scale = [math]::Round($r.AggregateTokPerSec / $base.AggregateTokPerSec, 2)
        Write-Output ("N={0,-3} per-stream {1,6} tok/s ({2,6}%)   aggregate {3,7} tok/s ({4}x)" -f `
            $r.Concurrency, $r.PerStreamTokPerSec, [math]::Round(100 * $r.PerStreamTokPerSec / $base.PerStreamTokPerSec, 1),
            $r.AggregateTokPerSec, $scale)
    }
}

Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
