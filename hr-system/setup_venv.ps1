# Создание виртуального окружения и установка зависимостей
# Запуск: .\setup_venv.ps1

$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".venv")) {
    Write-Host "Создание виртуального окружения..."
    python -m venv .venv
}

Write-Host "Установка зависимостей..."
& ".venv\Scripts\pip.exe" install -r requirements.txt

Write-Host "`nГотово! Выберите интерпретатор в Cursor/VSCode:"
Write-Host "  .venv\Scripts\python.exe"
Write-Host "`nИли активируйте вручную: .venv\Scripts\Activate.ps1"
Write-Host ""
