# Sixth sequence: the C runtime (board/c_api/rknn_bench.c) with an original 900x900 frame resized for every frame (area average).
# Cases on bottle 224, 2 rounds interleaved: ReduceMax vs reference, zero-copy, batch 2/4, 3 processes per core, single_core_mode.
# Waits for run_overnight5.ps1 (FIFTH SEQUENCE DONE). Output: results\c_runtime_bottle224.txt.
$log = '@@ROOT_WIN@@\results\overnight.log'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
function Log([string]$m) { "$(Get-Date -f 'MM-dd HH:mm:ss') $m" | Add-Content $log; Write-Output $m }
$t0 = Get-Date
while (-not (Select-String -Path $log -Pattern 'FIFTH SEQUENCE DONE' -Quiet)) {
  if (((Get-Date) - $t0).TotalHours -gt 16) { Log 'TIMEOUT waiting for the fifth sequence'; break }
  Start-Sleep -Seconds 180
}
Log 'START E3 C runtime with resize (bottle 224)'
scp @o @@ROOT_WIN@@\board\c_api\rknn_bench.c "${b}:npu_test/c_api/" 2>&1 | Out-Null
foreach ($f in 'rmax_sc') { scp @o "@@ROOT_WIN@@\work\bottle_224\fused_random384_c0.01_${f}_int8_normal.rknn" "${b}:npu_test/fused_224/bottle/" 2>&1 | Out-Null }
ssh @o $b 'cd ~/npu_test/c_api && gcc -O2 -Wall -o rknn_bench2 rknn_bench.c -I~/RKNN/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/include -L/usr/lib -lrknnrt -lpthread -lm 2>&1 | head -5' 2>&1 | ForEach-Object { Log "  gcc: $_" }
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
$d = '../fused_224/bottle/fused_random384_c0.01'
$cases = @(
  @{ n = 'c-ref-std';       m = "$d`_int8_normal.rknn";          mode = 'std'; pc = 2 },
  @{ n = 'c-rmax-std';      m = "$d`_rmax_int8_normal.rknn";     mode = 'std'; pc = 2 },
  @{ n = 'c-rmax-zc';       m = "$d`_rmax_int8_normal.rknn";     mode = 'zc';  pc = 2 },
  @{ n = 'c-rmax-3pc-std';  m = "$d`_rmax_int8_normal.rknn";     mode = 'std'; pc = 3 },
  @{ n = 'c-rmax-3pc-zc';   m = "$d`_rmax_int8_normal.rknn";     mode = 'zc';  pc = 3 },
  @{ n = 'c-rmax-b2-std';   m = "$d`_rmax_b2_int8_normal.rknn";  mode = 'std'; pc = 2 },
  @{ n = 'c-rmax-b2-zc';    m = "$d`_rmax_b2_int8_normal.rknn";  mode = 'zc';  pc = 2 },
  @{ n = 'c-rmax-b4-std';   m = "$d`_rmax_b4_int8_normal.rknn";  mode = 'std'; pc = 2 },
  @{ n = 'c-rmax-b4-zc';    m = "$d`_rmax_b4_int8_normal.rknn";  mode = 'zc';  pc = 2 },
  @{ n = 'c-rmax-sc-std';   m = "$d`_rmax_sc_int8_normal.rknn";  mode = 'std'; pc = 2 }
)
$out = foreach ($round in 1..2) {
  foreach ($c in $cases) {
    $r = ssh @o $b "cd ~/npu_test/c_api && RAW=bottle_orig.rgb:900:900 timeout 300 ./rknn_bench2 $($c.m) $($c.mode) 224 $($c.pc) 300 2>&1 | grep -E '^mode=|failed|unexpected|mismatch|not supported|RAW'" 2>&1
    $line = $r | Where-Object { "$_" -notmatch 'IO is still pending' } | Select-Object -First 2
    "round$round $($c.n) $($line -join ' | ')"
  }
}
$out | Set-Content @@ROOT_WIN@@\results\c_runtime_bottle224.txt
$out | ForEach-Object { Log "  $_" }
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
Log 'END E3 (fan still on)'
Log 'SIXTH SEQUENCE DONE'
