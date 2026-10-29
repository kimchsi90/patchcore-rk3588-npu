# Fill in the machine specific values of this checkout (paths, board address, python interpreters).
# Usage:
#   pwsh tools/configure.ps1 -Board <user>@<board-ip> -PcPython <patchcore venv python.exe> -PcPythonNew <anomalib venv python.exe> `
#        -WslRknnPython </home/<wsl user>/venvs/rknn/bin/python>
# Optional: -Root (default: this checkout), -WslRoot (default: converted from -Root), -BoardHome (default: /home/<user>).
# The scripts of this repository contain @@TOKEN@@ placeholders. This script replaces them once. To run it again, restore the files first
# (git checkout -- .) because the placeholders are gone after the first run. Do not commit the configured files.
param(
  [Parameter(Mandatory)][string]$Board,
  [Parameter(Mandatory)][string]$PcPython,
  [Parameter(Mandatory)][string]$PcPythonNew,
  [Parameter(Mandatory)][string]$WslRknnPython,
  [string]$Root = (Split-Path -Parent $PSScriptRoot),
  [string]$WslRoot = '',
  [string]$BoardHome = ''
)
$ErrorActionPreference = 'Stop'
$bs = [string][char]92          # one backslash, written this way to avoid escaping mistakes in regular expressions
$bs2 = $bs + $bs
if ($Board -notmatch '^[^@\s]+@[^@\s]+$') { throw "-Board must look like user@ip, got '$Board'" }
$Root = (Resolve-Path -LiteralPath $Root).Path.TrimEnd($bs)
foreach ($p in @($PcPython, $PcPythonNew)) { if (-not (Test-Path -LiteralPath $p)) { throw "python interpreter not found: $p" } }
$boardUser, $boardIp = $Board -split '@', 2
if (-not $BoardHome) { $BoardHome = "/home/$boardUser" }
if (-not $WslRoot) {
  $drive = $Root.Substring(0, 1).ToLower()
  if ($Root.Length -lt 3 -or $Root[1] -ne ':' -or $Root[2] -ne $bs[0]) { throw "cannot convert '$Root' to a WSL path, pass -WslRoot" }
  $WslRoot = '/mnt/' + $drive + '/' + $Root.Substring(3).Replace($bs, '/')
}
$map = [ordered]@{
  '@@PC_PYTHON_ESC@@'   = $PcPython.Replace($bs, $bs2)
  '@@PC_PYTHON_NEW@@'   = $PcPythonNew
  '@@PC_PYTHON@@'       = $PcPython
  '@@WSL_RKNN_PYTHON@@' = $WslRknnPython
  '@@BOARD@@'           = $Board
  '@@BOARD_HOME@@'      = $BoardHome
  '@@BOARD_IP@@'        = $boardIp
  '@@BOARD_USER@@'      = $boardUser
  '@@ROOT_WIN_ESC@@'    = $Root.Replace($bs, $bs2)
  '@@ROOT_WIN_FWD@@'    = $Root.Replace($bs, '/')
  '@@ROOT_WIN@@'        = $Root
  '@@ROOT_WSL@@'        = $WslRoot
}
$ext = '.py', '.ps1', '.sh', '.c', '.h', '.md'
$top = Split-Path -Parent $PSScriptRoot
$changed = 0
Get-ChildItem -LiteralPath $top -Recurse -File |
  Where-Object { $ext -contains $_.Extension.ToLower() -and -not $_.FullName.Contains($bs + '.git' + $bs) -and 'configure.ps1', 'check_config.ps1' -notcontains $_.Name } | ForEach-Object {
  $bytes = [IO.File]::ReadAllBytes($_.FullName)
  $skip = 0
  if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) { $skip = 3 }
  $text = [Text.Encoding]::UTF8.GetString($bytes, $skip, $bytes.Length - $skip)
  $new = $text
  foreach ($k in $map.Keys) { $new = $new.Replace($k, $map[$k]) }
  if ($new -ne $text) {
    $out = [Text.Encoding]::UTF8.GetBytes($new)
    if ($skip -gt 0) { $out = [byte[]](0xEF, 0xBB, 0xBF) + $out }
    [IO.File]::WriteAllBytes($_.FullName, $out)
    $changed++
  }
}
Write-Output "configured $changed files (root $Root, wsl $WslRoot, board $Board)"
$left = & (Join-Path $PSScriptRoot 'check_config.ps1') -Quiet
if ($left) { Write-Warning "placeholders left in: $($left -join ', ')" }
