# Waits for the baseline chain to finish, then runs board\npu_time_exps.sh on the board (NPU per-frame time experiments, bottle 224).
# Output: results\npu_time_exps_bottle224.txt
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$w = '@@ROOT_WIN@@\work\bottle_224'
$t0 = Get-Date
while (Get-CimInstance Win32_Process -Filter "Name='pwsh.exe'" | Where-Object { $_.CommandLine -match 'run_baseline_chain|run_full_default' }) {
  if (((Get-Date) - $t0).TotalHours -gt 8) { Write-Output 'TIMEOUT waiting for the baseline chain'; break }
  Start-Sleep -Seconds 60
}
$files = 'rmax_b2', 'rmax_pf_b2', 'rmax_rr_b2', 'rmax_cw_b2', 'rmax_co_depth_b2', 'rmax_ms_size_b2', 'rmax_ms_life_b2', 'rmax_ms_peak_b2', 'rmax_ms_best2_b2'
foreach ($f in $files) {
  $src = "$w\fused_random384_c0.01_${f}_int8_normal.rknn"
  if (-not (Test-Path $src)) { Write-Output "missing model: $src"; continue }
  scp @o $src "${b}:npu_test/fused_224/bottle/" 2>&1 | Out-Null
}
scp @o @@ROOT_WIN@@\board\c_api\rknn_bench.c "${b}:npu_test/c_api/" 2>&1 | Out-Null
scp @o @@ROOT_WIN@@\board\npu_time_exps.sh "${b}:npu_test/npu_time_exps.sh" 2>&1 | Out-Null
ssh @o $b 'cd ~/npu_test/c_api && gcc -O2 -Wall -o rknn_bench2 rknn_bench.c -I~/RKNN/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include -L/usr/lib -lrknnrt -lpthread -lm 2>&1 | head -5' 2>&1 | Where-Object { $_ -notmatch 'pending' }
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/fan.sh on" 2>&1 | Out-Null
$r = ssh @o $b 'sed -i "s/\r$//" ~/npu_test/npu_time_exps.sh; bash ~/npu_test/npu_time_exps.sh < /dev/null' 2>&1 | Where-Object { $_ -notmatch 'pending' }
$r | Set-Content @@ROOT_WIN@@\results\npu_time_exps_bottle224.txt
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
Write-Output "done: $(@($r).Count) lines in results\npu_time_exps_bottle224.txt"
