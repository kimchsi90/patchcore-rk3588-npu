# Third sequence: does replacing Reshape/Transpose/MaxPool by one ReduceMax (channel axis) speed up the NPU graph? (bottle 224)
# Waits for run_overnight2.ps1 (SECOND SEQUENCE DONE in results\overnight.log). Alternating runs A B A B with the C benchmark.
$log = '@@ROOT_WIN@@\results\overnight.log'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
function Log([string]$m) { "$(Get-Date -f 'MM-dd HH:mm:ss') $m" | Add-Content $log; Write-Output $m }
$t0 = Get-Date
while (-not (Select-String -Path $log -Pattern 'SECOND SEQUENCE DONE' -Quiet)) {
  if (((Get-Date) - $t0).TotalHours -gt 8) { Log 'TIMEOUT waiting for the second sequence'; break }
  Start-Sleep -Seconds 120
}
Log 'START E1 ReduceMax vs Reshape/Transpose/MaxPool (bottle 224, C API std, 2 procs per core)'
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
$ref = '../fused_224/bottle/fused_random384_c0.01_int8_normal.rknn'
$rmax = '../fused_224/bottle/fused_random384_c0.01_rmax_int8_normal.rknn'
$out = foreach ($i in 1..3) {
  foreach ($pair in @(@('ref', $ref), @('rmax', $rmax))) {
    $r = ssh @o $b "cd ~/npu_test/c_api && timeout 300 ./rknn_bench $($pair[1]) std 224 2 300 2>&1 | grep -E '^mode=|failed|unexpected'" 2>&1
    $r | Where-Object { "$_" -notmatch 'IO is still pending' } | ForEach-Object { "$($pair[0]) $_" }
  }
}
$out | Set-Content @@ROOT_WIN@@\results\c_api_knn_reduce_bottle224.txt
$out | ForEach-Object { Log "  $_" }
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
Log 'END E1 (fan still on)'
