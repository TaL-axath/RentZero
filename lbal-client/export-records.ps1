$ErrorActionPreference = 'Stop'
$config = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'client-config.json') -Raw | ConvertFrom-Json
& $config.python_exe (Join-Path $PSScriptRoot 'export_records.py')
if ($LASTEXITCODE -ne 0) { throw 'Decision report export failed.' }
Start-Process (Join-Path $PSScriptRoot 'decision-report/report.html')
