# Quick runtime test on the board: build the C pipeline and run the throughput benchmark with the bundled bottle model.
# Usage (PowerShell 7, after tools/configure.ps1 and board/setup_board.sh):  pwsh tools/quick_test.ps1 [-Board <user>@<board-ip>] [-Frames 1500]
# Needs: key based ssh login to the board, gcc, librknnrt 2.5.0 and the RKNN repository clone ~/RKNN (rknn_api.h) on the board (both from board/setup_board.sh).
# Copies board/c_api, assets/bottle_final_int8.rknn and assets/bottle_900x900.rgb to ~/npu_quick on the board, compiles patchcore_rt.c
# and prints the throughput (FPS), NPU clock and temperature. Runs a few seconds, so the fan is not required.
param(
  [string]$Board = '@@BOARD@@',
  [int]$Frames = 1500
)
$ErrorActionPreference = 'Stop'
$top = Split-Path -Parent $PSScriptRoot
$o = '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15'
function Invoke-Board([string]$cmd) {
  $out = ssh @o $Board $cmd 2>&1
  if ($LASTEXITCODE -ne 0) { throw "board command failed ($LASTEXITCODE): $cmd`n$($out -join "`n")" }
  $out
}
Invoke-Board 'mkdir -p ~/npu_quick/c_api' | Out-Null
scp @o (Join-Path $top 'board/c_api/patchcore_rt.c') "${Board}:npu_quick/c_api/" | Out-Null
scp @o (Join-Path $top 'assets/bottle_final_int8.rknn') (Join-Path $top 'assets/bottle_900x900.rgb') "${Board}:npu_quick/" | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'scp failed' }
Write-Output '== build'
Invoke-Board 'cd ~/npu_quick/c_api && gcc -O3 -Wall -o patchcore_rt patchcore_rt.c -I$HOME/RKNN/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include -L/usr/lib -lrknnrt -lpthread -lm' | ForEach-Object { "$_" }
Write-Output '== runtime version and NPU clock'
Invoke-Board '(sudo -n dmesg 2>/dev/null | grep -i "Initialized rknpu" | tail -1) || echo "(driver version: sudo without password is needed to read dmesg)"; echo "npu_freq=$(cat /sys/class/devfreq/fdab0000.npu/cur_freq) npu_governor=$(cat /sys/class/devfreq/fdab0000.npu/governor)"; echo "cpu_governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) temp=$(( $(cat /sys/class/thermal/thermal_zone0/temp) / 1000 ))C"' | ForEach-Object { "$_" }
Write-Output "== bench: bottle, 900x900 frame, input 224, 6 threads, $Frames frames"
Invoke-Board "cd ~/npu_quick/c_api && ./patchcore_rt bench ../bottle_final_int8.rknn ../bottle_900x900.rgb 900 900 224 2 $Frames share" | ForEach-Object { "$_" }
