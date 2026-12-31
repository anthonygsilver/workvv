# Build dist\WorkVerifier\WorkVerifier.exe (one folder; the localwiki export is copied next to the exe).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& .\.venv\Scripts\pyinstaller.exe --noconfirm --clean --windowed --onedir --name WorkVerifier `
    --add-data "verifier/assets;verifier/assets" `
    --collect-submodules sympy.parsing.latex `
    --collect-data sympy.parsing.latex `
    --collect-data pint `
    --hidden-import antlr4 `
    --exclude-module tkinter --exclude-module matplotlib --exclude-module torch --exclude-module pytest `
    run_app.py
if (Test-Path data\localwiki\manifest.json) {
    $dst = "dist\WorkVerifier\data\localwiki"
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item data\localwiki\* $dst -Force
}
Write-Output "built dist\WorkVerifier\WorkVerifier.exe"
