[CmdletBinding()]
param(
    [ValidateRange(1,1000000)][int]$Count = 300,
    [ValidateRange(1,10000)][int]$Rate = 100,
    [ValidateRange(1,3)][int]$MaxWorkers = 3,
    [ValidateRange(10,86400)][int]$TimeoutSeconds = 600
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Runner = Join-Path $PSScriptRoot 'stream.ps1'
if (!(Test-Path (Join-Path $Root 'data/test.csv'))) { throw 'Comparison requires data/test.csv.' }
foreach ($Item in @('tfidf/model.joblib','word2vec/mlp.pt','word2vec/vectors.kv','distilbert/model.safetensors')) {
    if (!(Test-Path (Join-Path $Root "models/nlp-v2/$Item"))) { throw "Missing $Item" }
}
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$Results = Join-Path $Root "data/comparison-$Stamp.csv"
foreach ($Name in @('tfidf','word2vec','distilbert')) {
    for ($Number = 1; $Number -le $MaxWorkers; $Number++) {
        Write-Host "Testing $Name with $Number consumer(s)" -ForegroundColor Cyan
        & $Runner -Action demo -Model $Name -Workers $Number -Count $Count -Rate $Rate -TimeoutSeconds $TimeoutSeconds | Tee-Object -Variable CurrentOutput | Out-Host
        $Line = $CurrentOutput | Where-Object { $_ -like 'RESULT_JSON *' } | Select-Object -Last 1
        if (!$Line) { throw 'No completed measurement.' }
        $Measurement = $Line.Substring(12) | ConvertFrom-Json
        $Measurement | Export-Csv -Path $Results -NoTypeInformation -Encoding UTF8 -Append
        if ($Measurement.active_workers -ne $Number) {
            Write-Warning 'Not every configured worker processed a record. Repeat with a larger count.'
        }
    }
}
Write-Host "Report: $Results" -ForegroundColor Green
