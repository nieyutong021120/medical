# Batch 4 冒烟：Redis 会话缓存 + run_id 幂等键（步骤 6/7；-WithDegrade 追加步骤 8 降级）
# 用法（运行机 PowerShell，conda HR-system，项目根目录）：
#   powershell -ExecutionPolicy Bypass -File backend\scripts\smoke_batch4.ps1                 # 步骤 6+7
#   powershell -ExecutionPolicy Bypass -File backend\scripts\smoke_batch4.ps1 -WithDegrade    # 追加步骤 8（会短暂停掉 medical-redis）
# 前提：后端已启动（python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000）
#       且 medical-redis 容器在运行（docker ps 可见）
param(
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [switch]$WithDegrade
)

# 中文经 curl 传给后端：统一按 UTF-8 编码，避免 PowerShell 默认 ANSI 导致乱码
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$results = @()
function Pass($name) {
    $script:results += [pscustomobject]@{ Item = $name; Ok = $true }
    Write-Host "  PASS $name" -ForegroundColor Green
}
function Fail($name, $detail = "") {
    $script:results += [pscustomobject]@{ Item = $name; Ok = $false }
    Write-Host "  FAIL $name $detail" -ForegroundColor Red
}
function Tail([string]$s, [int]$n = 300) {
    $t = $s.Trim()
    if ($t.Length -gt $n) { return $t.Substring($t.Length - $n) } else { return $t }
}
function ToInt([string]$s) {
    if ($s -match '^-?\d+') { return [int]($s.Trim()) }
    return -9999
}
# PowerShell 5.1 把含引号的 JSON 当命令行参数传给 curl.exe 时引号会被剥掉（后端 422），
# 因此所有 JSON 请求体一律落临时文件，用 --data-binary @文件 传给 curl。
function JsonBodyFile([object]$body) {
    $tmp = Join-Path $env:TEMP ("smoke_b4_" + [guid]::NewGuid().ToString("N") + ".json")
    [System.IO.File]::WriteAllText($tmp, ($body | ConvertTo-Json -Compress), (New-Object System.Text.UTF8Encoding($false)))
    return $tmp
}
function Ask([string]$token, [object]$body, [int]$maxSec = 300) {
    $f = JsonBodyFile $body
    try {
        return curl.exe -s -N --max-time $maxSec -X POST "$BaseUrl/api/ask/stream" `
            -H "Authorization: Bearer $token" -H "Content-Type: application/json" `
            --data-binary "@$f" 2>&1 | Out-String
    } finally { Remove-Item $f -ErrorAction SilentlyContinue }
}

Write-Host "== 前置检查 =="
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { Fail "未找到 docker 命令（需 Docker Desktop 且已启动）"; exit 1 }
$running = docker ps --format "{{.Names}}" 2>$null | Out-String
if ($running -notmatch "medical-redis") { Fail "medical-redis 容器未运行（先执行步骤5起 Redis）"; exit 1 }
Pass "medical-redis 容器运行中"

$h = curl.exe -s --max-time 5 "$BaseUrl/api/health" 2>$null
if (-not $h) { Fail "后端不可达 $BaseUrl（先起 uvicorn）"; exit 1 }
Pass "后端健康检查通过"

Write-Host "`n== 步骤6：会话最近消息缓存 =="
$user = "smoke_b4_" + (Get-Random -Maximum 99999)
$regF = JsonBodyFile @{username = $user; password = "pass1234"}
try {
    $reg = curl.exe -s -X POST "$BaseUrl/api/auth/register" -H "Content-Type: application/json" `
        --data-binary "@$regF" 2>&1 | Out-String
} finally { Remove-Item $regF -ErrorAction SilentlyContinue }
try {
    $j = $reg | ConvertFrom-Json
    $token = $j.token; $uid = $j.user.id
} catch { Fail "注册失败"; Write-Host (Tail $reg); exit 1 }
if (-not $token) { Fail "注册失败（响应无 token）"; Write-Host (Tail $reg); exit 1 }
Pass "注册成功：$user"

$convF = JsonBodyFile @{title = "batch4冒烟"}
try {
    $conv = curl.exe -s -X POST "$BaseUrl/api/conversations" -H "Authorization: Bearer $token" `
        -H "Content-Type: application/json" --data-binary "@$convF" 2>&1 | Out-String
} finally { Remove-Item $convF -ErrorAction SilentlyContinue }
try { $convId = ($conv | ConvertFrom-Json).id } catch { $convId = $null }
if (-not $convId) { Fail "会话创建失败"; Write-Host (Tail $conv); exit 1 }
Pass "会话创建：$convId"

foreach ($m in @(
        @{role = "user"; text = "高血压饮食要注意什么"},
        @{role = "assistant"; text = "建议低盐低脂饮食，定期监测血压。"})) {
    $mf = JsonBodyFile $m
    try {
        $mr = curl.exe -s -X POST "$BaseUrl/api/conversations/$convId/messages" `
            -H "Authorization: Bearer $token" -H "Content-Type: application/json" `
            --data-binary "@$mf" 2>&1 | Out-String
    } finally { Remove-Item $mf -ErrorAction SilentlyContinue }
    if ($mr -notmatch '"id"') { Fail "追加消息失败"; Write-Host (Tail $mr 300); exit 1 }
}
Pass "已向会话追加 2 条消息"

$out1 = Ask $token @{question = "那我平时饮食还要注意什么"; conversation_id = $convId}
if ($out1 -match "event: done") { Pass "第 1 轮问答完成（build_history 触发缓存写入）" }
else { Fail "第 1 轮问答未完成"; Write-Host (Tail $out1 500) }

$convKey = "medical:conv:${convId}:recent"
$keys = docker exec medical-redis redis-cli KEYS "medical:conv:*" 2>&1 | Out-String
if ($keys -match [regex]::Escape($convKey)) { Pass "缓存键存在" } else { Fail "缓存键缺失"; Write-Host (Tail $keys 500) }
$get = docker exec medical-redis redis-cli GET $convKey 2>&1 | Out-String
if ($get -match "低盐低脂") { Pass "缓存内容含第 1 轮历史消息" } else { Fail "缓存内容异常"; Write-Host (Tail $get 500) }
$ttlVal = ToInt (docker exec medical-redis redis-cli TTL $convKey 2>&1 | Out-String)
if ($ttlVal -gt 0 -and $ttlVal -le 1800) { Pass "TTL 正常：$ttlVal 秒" } else { Fail "TTL 异常：$ttlVal" }

# 写路径失效自检：追加消息后缓存应失效并回填新内容
$mf2 = JsonBodyFile @{role = "user"; text = "有糖尿病能吃水果吗"}
try {
    $mr2 = curl.exe -s -X POST "$BaseUrl/api/conversations/$convId/messages" -H "Authorization: Bearer $token" `
        -H "Content-Type: application/json" --data-binary "@$mf2" 2>&1 | Out-String
} finally { Remove-Item $mf2 -ErrorAction SilentlyContinue }
if ($mr2 -notmatch '"id"') { Fail "追加第 3 条消息失败"; Write-Host (Tail $mr2 300) }
$out2 = Ask $token @{question = "那我还能吃米饭吗"; conversation_id = $convId}
if ($out2 -match "event: done") { Pass "第 2 轮问答完成" } else { Fail "第 2 轮问答未完成"; Write-Host (Tail $out2 500) }
$get2 = docker exec medical-redis redis-cli GET $convKey 2>&1 | Out-String
if ($get2 -match "有糖尿病能吃水果吗") { Pass "追加消息后缓存已失效并回填（含新消息）" }
else { Fail "缓存未随追加失效"; Write-Host (Tail $get2 500) }

Write-Host "`n== 步骤7：run_id 幂等键 =="
$runId = "smoke-idem-" + (Get-Random -Maximum 99999)
$idemBody = @{question = "感冒了怎么办"; run_id = $runId}
$o1 = Ask $token $idemBody
if ($o1 -match "event: done") { Pass "首次 run_id 请求正常完成" }
else {
    Fail "首次 run_id 请求未完成（若后端失败会释放键，后续 409 验证不成立）"
    Write-Host (Tail $o1 500)
}
$idemF = JsonBodyFile $idemBody
try {
    $o2 = curl.exe -s -i -X POST "$BaseUrl/api/ask/stream" -H "Authorization: Bearer $token" `
        -H "Content-Type: application/json" --data-binary "@$idemF" 2>&1 | Out-String
} finally { Remove-Item $idemF -ErrorAction SilentlyContinue }
if ($o2 -match "409") { Pass "重复 run_id 返回 409" } else { Fail "重复 run_id 未返回 409"; Write-Host (Tail $o2 400) }
if ($o2 -match "run_id") { Pass "409 提示语正确" } else { Fail "409 提示语异常" }

$idemKey = "medical:idem:${uid}:${runId}"
$gotKey = (docker exec medical-redis redis-cli KEYS $idemKey 2>&1 | Out-String).Trim()
if ($gotKey -eq $idemKey) { Pass "幂等键已写入" } else { Fail "幂等键缺失"; Write-Host (Tail $gotKey 200) }
$idemTtl = ToInt (docker exec medical-redis redis-cli TTL $idemKey 2>&1 | Out-String)
if ($idemTtl -gt 86000 -and $idemTtl -le 86400) { Pass "幂等键 TTL ≈ 24h：$idemTtl 秒" } else { Fail "幂等键 TTL 异常：$idemTtl" }

$o3 = Ask $token @{question = "感冒了怎么办"}
if ($o3 -match "event: done") { Pass "不传 run_id 正常执行（每次服务端新 run_id，不受幂等限制）" }
else { Fail "不传 run_id 执行异常"; Write-Host (Tail $o3 500) }

if ($WithDegrade) {
    Write-Host "`n== 步骤8：Redis 缺席降级 =="
    docker stop medical-redis | Out-Null
    try {
        Start-Sleep -Seconds 1
        $o4 = Ask $token @{question = "头疼怎么办"; conversation_id = $convId}
        if ($o4 -match "event: done") { Pass "停 Redis 后问答仍正常（缓存回源 DB / 幂等锁放行）" }
        else { Fail "停 Redis 后问答异常"; Write-Host (Tail $o4 500) }
    } finally {
        docker start medical-redis | Out-Null
    }
    Pass "已恢复 medical-redis 容器"
    Write-Host "  （提示：若后端是在 Redis 停机状态下启动的，需重启后端缓存才重新生效）"
}

Write-Host ""
$fails = @($results | Where-Object { -not $_.Ok })
if ($fails.Count -eq 0) { Write-Host "全部通过：$($results.Count) 项" -ForegroundColor Green; exit 0 }
else {
    Write-Host "失败 $($fails.Count) 项：" -ForegroundColor Red
    $fails | ForEach-Object { Write-Host "  - $($_.Item)" -ForegroundColor Red }
    Write-Host "（把 FAIL 项及上方输出贴给助手）"
    exit 1
}
