$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Compose {
    & docker compose @args
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Compose command failed: $args (exit $LASTEXITCODE)"
    }
}

Invoke-Compose config --quiet
Invoke-Compose ps -a
Invoke-Compose up -d --wait kafka postgres
Invoke-Compose run --rm --no-deps -T kafka-init

foreach ($topic in @('raw_news', 'classified_news')) {
    $description = Invoke-Compose exec -T kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server kafka:19092 --describe --topic $topic
    $description | Write-Output
    if (($description -join "`n") -notmatch 'PartitionCount:\s*3\b') {
        throw "Expected 3 partitions for $topic"
    }
}
Invoke-Compose exec -T postgres sh -ec 'PGPASSWORD="$POSTGRES_PASSWORD" psql -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -c "SELECT 1 AS health;"'
Write-Host 'Infrastructure checks passed.' -ForegroundColor Green
