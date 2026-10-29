# Waits for the baseline chain to finish, then runs board\npu_time_exps_b1.sh on the board (NPU per-frame time experiments, bottle 224).
# Output: results\npu_time_exps_bottle224_b1.txt
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$w = '@@ROOT_WIN@@\work\bottle_224'
$t0 = Get-Date
while (Get-CimInstance Win32_Process -Filter "Name='pwsh.exe'" | Where-Object { $_.CommandLine -match 'run_npu_time_exps.ps1' }) {
  if (((Get-Date) - $t0).TotalHours -gt 8) { Write-Output 'TIMEOUT waiting for the batch 2 experiments'; break }
  Start-Sleep -Seconds 60
}
$files = 'rmax', 'rmax_pf', 'rmax_rr'
foreach ($f in $files) {
  $src = "$w\fused_random384_c0.01_${f}_int8_normal.rknn"
  if (-not (Test-Path $src)) { Write-Output "missing model: $src"; continue }
  scp @o $src "${b}:npu_test/fused_224/bottle/" 2>&1 | Out-Null
}
scp @o @@ROOT_WIN@@\board\c_api\rknn_bench.c "${b}:npu_test/c_api/" 2>&1 | Out-Null
scp @o @@ROOT_WIN@@\board\npu_time_exps_b1.sh "${b}:npu_test/npu_time_exps_b1.sh" 2>&1 | Out-Null
ssh @o $b 'cd ~/npu_test/c_api && gcc -O2 -Wall -o rknn_bench2 rknn_bench.c -I~/RKNN/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include -L/usr/lib -lrknnrt -lpthread -lm 2>&1 | head -5' 2>&1 | Where-Object { $_ -notmatch 'pending' }
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/fan.sh on" 2>&1 | Out-Null
$r = ssh @o $b 'sed -i "s/\r$//" ~/npu_test/npu_time_exps_b1.sh; bash ~/npu_test/npu_time_exps_b1.sh < /dev/null' 2>&1 | Where-Object { $_ -notmatch 'pending' }
$r | Set-Content @@ROOT_WIN@@\results\npu_time_exps_bottle224_b1.txt
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
Write-Output "done: $(@($r).Count) lines in results\npu_time_exps_bottle224_b1.txt"
