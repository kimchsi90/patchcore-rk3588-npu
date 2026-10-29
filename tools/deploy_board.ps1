# Copy the board side scripts to ~/npu_test on the board (the measurement scripts of this repository expect them there) and build the C pipeline.
# Usage (PowerShell 7, after tools/configure.ps1):  pwsh tools/deploy_board.ps1 [-Board <user>@<board-ip>]
# Needs: key based ssh login, gcc, librknnrt 2.5.0 and the RKNN repository clone ~/RKNN (rknn_api.h) on the board (both from board/setup_board.sh),
# sudo without password for the frequency and fan scripts.
param([string]$Board = '@@BOARD@@')
$ErrorActionPreference = 'Stop'
$top = Split-Path -Parent $PSScriptRoot
$o = '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15'
function Invoke-Board([string]$cmd) {
  $out = ssh @o $Board $cmd 2>&1
  if ($LASTEXITCODE -ne 0) { throw "board command failed ($LASTEXITCODE): $cmd`n$($out -join "`n")" }
  $out
}
Invoke-Board 'mkdir -p ~/npu_test/c_api ~/npu_test/fused_224 ~/npu_test/raw' | Out-Null
$scripts = 'npu_perf.sh', 'fan.sh', 'fan_session.sh', 'speed_session.sh', 'cpu_load.sh', 'setup_board.sh'
foreach ($s in $scripts) { scp @o (Join-Path $top "board/$s") "${Board}:npu_test/" | Out-Null; if ($LASTEXITCODE -ne 0) { throw "scp failed: $s" } }
foreach ($s in 'patchcore_rt.c', 'rknn_dupbench.c', 'rknn_bench.c') {
  $p = Join-Path $top "board/c_api/$s"
  if (Test-Path $p) { scp @o $p "${Board}:npu_test/c_api/" | Out-Null; if ($LASTEXITCODE -ne 0) { throw "scp failed: $s" } }
}
scp @o (Join-Path $top 'board/bench_stream.py') "${Board}:npu_test/fused_224/" | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'scp failed: bench_stream.py' }
Invoke-Board 'chmod +x ~/npu_test/*.sh' | Out-Null
Write-Output '== build patchcore_rt'
Invoke-Board 'cd ~/npu_test/c_api && gcc -O3 -Wall -o patchcore_rt patchcore_rt.c -I$HOME/RKNN/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include -L/usr/lib -lrknnrt -lpthread -lm' | ForEach-Object { "$_" }
Write-Output 'deployed to ~/npu_test on the board'
