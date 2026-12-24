# Launch in PowerShell from PJ3. Existing group weights are evaluated by default.
param(
    [ValidateSet("Group","Reproduce","Benchmark","Audit")][string]$Mode = "Group",
    [ValidateSet("auto","cpu","xpu")][string]$Device = "auto",
    [string]$RawRoot = "",
    [string]$Python = ""
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (!$RawRoot) {
    $RawRoot = Join-Path $PSScriptRoot "data\raw"
    if (!(Test-Path -LiteralPath $RawRoot)) {
        $RawRoot = Join-Path $PSScriptRoot "..\..\PJ2\PJ2-Image-Classification\code\data\raw"
    }
}
$RawRoot = (Resolve-Path -LiteralPath $RawRoot).Path
if ($Mode -eq "Group") {
    foreach ($ds in "food101","imagenette") {
        foreach ($method in "scratch","transfer") {
            $pt = Join-Path $PSScriptRoot ("runs\{0}_{1}_best.pt" -f $ds,$method)
            if (!(Test-Path -LiteralPath $pt)) {throw "Missing $pt. Use -Mode Reproduce to train independently."}
        }
    }
}
if (!$Python) {
    $Python = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
    if (!(Test-Path -LiteralPath $Python)) { $Python = (Get-Command python -ErrorAction Stop).Source }
}
if ($Mode -eq "Group" -and $Device -eq "auto") { $Device = "cpu" }
$variant = if ($Device -eq "cpu" -or $Mode -eq "Audit") {"cpu"} else {"xpu"}
$venv = Join-Path $PSScriptRoot "runs\env-$variant"
$exe = Join-Path $venv "Scripts\python.exe"
if (!(Test-Path -LiteralPath $exe)) {
    & $Python -m venv $venv
    if ($LASTEXITCODE) { throw "Python environment creation failed." }
}
function Invoke-ChapterPython {
    & $exe @args
    if ($LASTEXITCODE) { throw "Chapter 5 failed. See the preceding Python output." }
}
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
if ($Mode -eq "Audit") {
    Invoke-ChapterPython -m pip install numpy pillow scikit-learn
    Invoke-ChapterPython code/evaluate.py --audit-only --raw-root $RawRoot
    exit 0
}
Invoke-ChapterPython -m pip install "torch>=2.5,<3" "torchvision>=0.20,<1" --index-url "https://download.pytorch.org/whl/$variant"
Invoke-ChapterPython -m pip install -r requirements.txt "python-docx>=1.1,<2"
if ($Mode -eq "Group") {
    Invoke-ChapterPython code/evaluate.py --raw-root $RawRoot --device $Device
    Invoke-ChapterPython code/chapter5.py
} elseif ($Mode -eq "Benchmark") {
    Invoke-ChapterPython code/reproduce.py --device $Device --raw-root $RawRoot --benchmark-only
} else {
    Invoke-ChapterPython code/reproduce.py --device $Device --raw-root $RawRoot
}
