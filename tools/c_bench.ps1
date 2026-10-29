# Throughput benchmark of a converted model with the C pipeline on the board (after tools/deploy_board.ps1).
# Usage: pwsh tools/c_bench.ps1 -Model work\bottle_224\fused_random384_c0.01_rmax_pf_c420r_int8_mmse.rknn `
#                               -Image datasets\mvtec_ad\bottle\test\good\000.png [-Frames 1500] [-Board <user>@<board-ip>]
# Converts the image to raw RGB, copies model and frame to ~/npu_test/bench on the board, runs patchcore_rt bench and prints the result line.
# Speed conditions (fan, NPU/DDR governor, CPU governor) are the caller's responsibility, see README, section "Speed measurement".
param(
  [Parameter(Mandatory)][string]$Model,
  [Parameter(Mandatory)][string]$Image,
  [int]$Frames = 1500,
  [string]$Board = '@@BOARD@@'
)
$ErrorActionPreference = 'Stop'
$top = Split-Path -Parent $PSScriptRoot
$o = '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15'
foreach ($p in $Model, $Image) { if (-not (Test-Path -LiteralPath $p)) { throw "file not found: $p" } }
$py = '@@PC_PYTHON@@'
$rgb = Join-Path ([IO.Path]::GetTempPath()) 'npu_bench_frame.rgb'
$wh = (& $py -I (Join-Path $top 'tools/png_to_rgb.py') $Image $rgb).Trim()
if ($LASTEXITCODE -ne 0 -or $wh -notmatch '^\d+ \d+$') { throw "image conversion failed: $wh" }
$w, $h = $wh -split ' '
ssh @o $Board 'mkdir -p ~/npu_test/bench' | Out-Null
scp @o $Model "${Board}:npu_test/bench/model.rknn" | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'scp of the model failed' }
scp @o $rgb "${Board}:npu_test/bench/frame.rgb" | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'scp of the frame failed' }
$out = ssh @o $Board "cd ~/npu_test/c_api && ./patchcore_rt bench ../bench/model.rknn ../bench/frame.rgb $w $h 224 2 $Frames share 2>&1"
if ($LASTEXITCODE -ne 0) { throw "bench failed: $($out -join ' ')" }
$out | ForEach-Object { "$_" }
