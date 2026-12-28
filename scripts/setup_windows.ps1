# Set up NSA on native Windows. Creates .venv-win in the repository.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -AmdGpu
#
# -AmdGpu installs AMD's PyTorch build. It needs Python 3.12, Windows 11, a GPU on
# AMD's list and the graphics driver AMD names for that release.
param([switch]$AmdGpu, [string]$Python = "")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Invoke-Checked([string]$Command, [string[]]$Arguments) {
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $Command $($Arguments -join ' ')" }
}

if (-not $Python) { $Python = "python" }
$version = & $Python -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ($LASTEXITCODE -ne 0) { throw "Python was not found. Install it or pass -Python <path to python.exe>." }
if ($AmdGpu -and $version -ne "3.12") {
    throw "AMD's PyTorch build needs Python 3.12, found $version. Install 3.12 and pass -Python <path to python.exe>."
}
if ([version]$version -lt [version]"3.10") { throw "NSA needs Python 3.10 or newer, found $version." }

$venv = ".venv-win"
if (-not (Test-Path $venv)) { Invoke-Checked $Python @("-m", "venv", $venv) }
$py = Join-Path $venv "Scripts\python.exe"
$found = & $py -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ($found -ne $version) { throw "$venv uses Python $found, not $version. Rename or remove it, then run this again." }

if ($AmdGpu) {
    $base = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
    Invoke-Checked $py @("-m", "pip", "install", "--no-cache-dir",
        "$base/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
        "$base/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
        "$base/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
        "$base/rocm-7.2.1.tar.gz")
    Invoke-Checked $py @("-m", "pip", "install", "--no-cache-dir",
        "$base/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl")
} else {
    Invoke-Checked $py @("-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu")
}
Invoke-Checked $py @("-m", "pip", "install", "-e", ".[dev,research,ml]")
Invoke-Checked $py @("-c", "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none, using the CPU')")
Write-Host "Ready. Run the tests with: $py -m pytest -q tests"
