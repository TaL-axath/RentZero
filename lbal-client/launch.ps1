param([switch]$CheckOnly, [int]$GamePid = 0)
$ErrorActionPreference = 'Stop'
$clientRoot = $PSScriptRoot
$config = Get-Content -LiteralPath (Join-Path $clientRoot 'client-config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$manifest = Get-Content -LiteralPath (Join-Path $clientRoot 'model/manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not (Test-Path -LiteralPath $config.game_exe)) { throw 'Game executable not found. Check client-config.json.' }
if (-not (Test-Path -LiteralPath $config.python_exe)) { throw 'Python executable not found. Check client-config.json.' }
if (-not $CheckOnly -and (Get-Process -Name 'Luck be a Landlord' -ErrorAction SilentlyContinue)) { throw 'Please close the existing game before launching RentZero.' }
$healthUrl = "http://127.0.0.1:$($config.port)/health"
$health = $null
try { $health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 } catch {}
if (-not $health) {
    $serverArgs = @('server.py', '--port', $config.port)
    if ($GamePid -gt 0) {
        if (-not (Get-Process -Id $GamePid -ErrorAction SilentlyContinue)) { return }
        $serverArgs += @('--game-pid', $GamePid)
    }
    $service = Start-Process -FilePath $config.python_exe -ArgumentList $serverArgs -WorkingDirectory $clientRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $clientRoot 'server.log') -RedirectStandardError (Join-Path $clientRoot 'server-error.log') -PassThru
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Milliseconds 500
        if ($GamePid -gt 0 -and -not (Get-Process -Id $GamePid -ErrorAction SilentlyContinue)) { return }
        try { $health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 1; break } catch {}
    }
}
if (-not $health) { throw 'Inference service failed to start. See server-error.log.' }
if ($health.sha256 -ne $manifest.sha256 -or $health.policy -ne 'fixed') { throw 'Running service has a different model. Close it before switching versions.' }
Write-Host "RentZero ready: fixed u$($health.update), CPU inference, port $($config.port)."
if ($CheckOnly) { return }
$saveRoot = Join-Path $env:APPDATA 'Godot/app_userdata/Luck be a Landlord'
if (Test-Path -LiteralPath $saveRoot) {
    $backupRoot = Join-Path $clientRoot ('backups/' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
    New-Item -ItemType Directory -Path $backupRoot -Force | Out-Null
    Get-ChildItem -LiteralPath $saveRoot -File | Where-Object { $_.Extension -in '.save','.bak' } | Copy-Item -Destination $backupRoot
}
$advisorPath = Join-Path $clientRoot 'advisor.gd'
Start-Process -FilePath $config.game_exe -ArgumentList @('--script', ('"' + $advisorPath + '"'), "--advisor-port=$($config.port)") -WorkingDirectory (Split-Path -Parent $config.game_exe)
