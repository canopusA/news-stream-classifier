[CmdletBinding()]
param(
    [ValidateSet('demo','live','start','stop','status','logs','lag')]
    [string]$Action = 'demo',
    [ValidateSet('auto','tfidf','word2vec','distilbert')]
    [string]$Model = 'auto',
    [ValidateRange(1,3)][int]$Workers = 1,
    [ValidateRange(1,1000000)][int]$Count = 20,
    [ValidateRange(1,10000)][int]$Rate = 5,
    [ValidateRange(10,86400)][int]$TimeoutSeconds = 300,
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$PreviousModel = $env:NLP_MODEL
function Invoke-NewsCompose {
    & docker compose -f docker-compose.yml -f docker-compose.stage4.yml @args
    if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed (exit $LASTEXITCODE). Check Docker Desktop and -Action logs." }
}

function Test-NewsModel([string]$Name) {
    $Expected = @{
        tfidf = @('model.joblib')
        word2vec = @('mlp.pt','vectors.kv')
        distilbert = @('config.json','model.safetensors','tokenizer_config.json','tokenizer.json')
    }
    foreach ($File in $Expected[$Name]) {
        $Path = Join-Path $Root "models/nlp-v2/$Name/$File"
        if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
        if ((Get-Item -LiteralPath $Path).Length -lt 1) { return $false }
    }
    return $true
}

Push-Location $Root
try {
    foreach ($File in @('docker-compose.yml','docker-compose.stage4.yml','.env')) {
        if (!(Test-Path -LiteralPath $File)) { throw "Missing $File in $Root. Extract the add-on into the existing project root." }
    }
    if ($Action -eq 'stop') { Invoke-NewsCompose stop consumer dashboard writer; return }
    if ($Action -eq 'status') { Invoke-NewsCompose ps -a; return }
    if ($Action -eq 'logs') { Invoke-NewsCompose logs --tail 70 consumer writer dashboard; return }
    if ($Action -eq 'lag') {
        foreach ($Group in @('news-nlp-v1','news-db-v1')) {
            Invoke-NewsCompose exec -T kafka /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server kafka:19092 --describe --group $Group
        }
        return
    }
    foreach ($File in @('ml/inference.py','ml/requirements.txt','streaming/Dockerfile','producer/main.py')) {
        if (!(Test-Path -LiteralPath $File)) { throw "Missing $File. Check stage 2, stage 3 v2 and this add-on." }
    }
    $Model = $Model.ToLowerInvariant()
    if ($Model -eq 'auto') {
        foreach ($Candidate in @('tfidf','word2vec','distilbert')) {
            if (Test-NewsModel $Candidate) { $Model = $Candidate; break }
        }
    }
    if (($Model -eq 'auto') -or !(Test-NewsModel $Model)) {
        throw "No complete $Model model found in models/nlp-v2. Check saved weights. See STAGE4.md."
    }
    $env:NLP_MODEL = $Model
    Write-Host "Model: $Model | Consumers: $Workers" -ForegroundColor Cyan
    Invoke-NewsCompose config --quiet
    if ($Rebuild) { Invoke-NewsCompose build writer consumer dashboard }
    Invoke-NewsCompose up -d --scale "consumer=$Workers" consumer dashboard writer
    $Deadline = (Get-Date).AddSeconds(240)
    do {
        $Ids = @(Invoke-NewsCompose ps -q consumer writer dashboard)
        $Healthy = $false
        if ($Ids.Count -eq ($Workers + 2)) {
            $States = @(& docker inspect --format '{{.State.Health.Status}}' @Ids)
            if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect Docker health.' }
            $Healthy = ($States.Count -eq $Ids.Count) -and (@($States | Where-Object { $_ -ne 'healthy' }).Count -eq 0)
        }
        if ($Healthy) { break }
        if ((Get-Date) -ge $Deadline) {
            Invoke-NewsCompose logs --tail 35 consumer writer dashboard
            throw 'Timeout while waiting for workers and UI.'
        }
        Start-Sleep -Seconds 2
    } while ($true)
    $WebAddress = Invoke-NewsCompose port dashboard 8501
    Write-Host "Dashboard: http://$WebAddress" -ForegroundColor Cyan
    if ($Action -eq 'start') { return }
    if ($Action -eq 'live') { Write-Host 'Press Ctrl+C to stop the feed.' }
    if ($Action -eq 'live') {
        Invoke-NewsCompose run --rm --no-deps writer python -m streaming.feed --model $Model --workers $Workers --count 0 --rate $Rate
    } else {
        Invoke-NewsCompose run --rm --no-deps -T writer python -m streaming.feed --model $Model --workers $Workers --count $Count --rate $Rate --timeout $TimeoutSeconds
    }
} finally {
    $env:NLP_MODEL = $PreviousModel
    Pop-Location
}
