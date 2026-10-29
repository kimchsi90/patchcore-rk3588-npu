# Fifth sequence (bottle 224): Python vs C runtime without resize, and ReduceMax combined with 3 processes per core and batch 2/4.
# Waits for run_overnight4.ps1 (FOURTH SEQUENCE DONE). Output: results\runtime_compare_bottle224.txt and results\overnight.log.
$log = '@@ROOT_WIN@@\results\overnight.log'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
function Log([string]$m) { "$(Get-Date -f 'MM-dd HH:mm:ss') $m" | Add-Content $log; Write-Output $m }
$t0 = Get-Date
while (-not (Select-String -Path $log -Pattern 'FOURTH SEQUENCE DONE' -Quiet)) {
  if (((Get-Date) - $t0).TotalHours -gt 14) { Log 'TIMEOUT waiting for the fourth sequence'; break }
  Start-Sleep -Seconds 180
}
Log 'START E2 runtime comparison and rmax + batch / 3 procs per core (bottle 224)'
foreach ($f in 'rmax_b2', 'rmax_b4') {
  scp @o "@@ROOT_WIN@@\work\bottle_224\fused_random384_c0.01_${f}_int8_normal.rknn" "${b}:npu_test/fused_224/bottle/" 2>&1 | Out-Null
}
scp @o @@ROOT_WIN@@\board\bench_stream.py "${b}:npu_test/fused_224/" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
$cases = @(
  @{ n = 'py-noresize-ref';   m = 'fused_random384_c0.01_int8_normal.rknn';         img = 'bottle/test/good_000.png';      env = 'NORESIZE=1 BATCH=1'; w = 2 },
  @{ n = 'py-noresize-rmax';  m = 'fused_random384_c0.01_rmax_int8_normal.rknn';    img = 'bottle/test/good_000.png';      env = 'NORESIZE=1 BATCH=1'; w = 2 },
  @{ n = 'py-resize-rmax';    m = 'fused_random384_c0.01_rmax_int8_normal.rknn';    img = 'bottle/orig_good_000.png';      env = 'BATCH=1';            w = 2 },
  @{ n = 'py-resize-rmax-3pc'; m = 'fused_random384_c0.01_rmax_int8_normal.rknn';   img = 'bottle/orig_good_000.png';      env = 'BATCH=1';            w = 3 },
  @{ n = 'py-resize-rmax-b2'; m = 'fused_random384_c0.01_rmax_b2_int8_normal.rknn'; img = 'bottle/orig_good_000.png';      env = 'BATCH=2';            w = 2 },
  @{ n = 'py-resize-rmax-b4'; m = 'fused_random384_c0.01_rmax_b4_int8_normal.rknn'; img = 'bottle/orig_good_000.png';      env = 'BATCH=4';            w = 2 }
)
$out = foreach ($round in 1..2) {
  foreach ($c in $cases) {
    $r = ssh @o $b "cd ~/npu_test/fused_224 && $($c.env) timeout 600 python3 bench_stream.py bottle/$($c.m) $($c.img) 224 $($c.w) 2>&1 | grep -E '^procs=|ABORT|ERROR|Traceback'" 2>&1
    $line = $r | Where-Object { "$_" -match 'procs=|ABORT|ERROR|Traceback' } | Select-Object -First 1
    "round$round $($c.n) $line"
  }
}
$out | Set-Content @@ROOT_WIN@@\results\runtime_compare_bottle224.txt
$out | ForEach-Object { Log "  $_" }
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
Log 'END E2 (fan still on)'
Log 'FIFTH SEQUENCE DONE'
