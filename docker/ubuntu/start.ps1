$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) {
        throw "Docker returned exit code $LASTEXITCODE."
    }
}

foreach ($folder in 'material', 'footage', 'models') {
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
}

if (-not (Test-Path -LiteralPath .env)) {
    $random = [Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $bytes = New-Object byte[] 24
        $random.GetBytes($bytes)
    } finally {
        $random.Dispose()
    }
    $password = [BitConverter]::ToString($bytes).Replace('-', '').ToLowerInvariant()
    @("CLIPFLOW_DB_PASSWORD=$password", 'CLIPFLOW_E5_MODEL_DIR=/app/models/multilingual-e5-large') |
        Set-Content -LiteralPath .env -Encoding ascii
}

Invoke-Docker image load -i clipflow-postgres.tar
Invoke-Docker image load -i clipflow-ubuntu-app.tar
Invoke-Docker compose -p clipflow-ubuntu up -d --wait

$url = 'http://127.0.0.1:18118/api/v1/library/products'
for ($attempt = 0; $attempt -lt 45; $attempt++) {
    try {
        $products = Invoke-RestMethod -Uri $url -TimeoutSec 3
        Write-Host "Clipflow is available at http://127.0.0.1:18118/ ($($products.Count) products)"
        exit 0
    } catch {
        Start-Sleep -Seconds 2
    }
}
Invoke-Docker compose -p clipflow-ubuntu ps -a
throw "The library API did not become ready at $url."
