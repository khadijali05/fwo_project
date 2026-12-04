$appRoot = $PSScriptRoot
$python = "$appRoot\.venv310\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "$appRoot\.venv\Scripts\python.exe" }
Set-Location -LiteralPath $appRoot
& $python "$appRoot\change_login.py"
if ($LASTEXITCODE -eq 0) {
    $listeners = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
    foreach ($listener in $listeners) {
        $listenerProcessId = $listener.OwningProcess
        $server = Get-CimInstance Win32_Process -Filter "ProcessId=$listenerProcessId"
        if ($server.CommandLine -match 'streamlit.*run.*dashboard.py') {
            Stop-Process -Id $listenerProcessId -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Seconds 2
    New-Item -ItemType Directory -Force "$appRoot\logs" | Out-Null
    Start-Process -FilePath $python -ArgumentList 'run_dashboard.py' -WorkingDirectory $appRoot -WindowStyle Hidden -RedirectStandardOutput "$appRoot\logs\dashboard-stdout.log" -RedirectStandardError "$appRoot\logs\dashboard-stderr.log"
    Write-Host 'Dashboard restarted. Sign in with your new username and password.'
}
Read-Host 'Press Enter to close'
