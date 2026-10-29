# Second unattended sequence: C API tests (S2 layer profile, S4 zero-copy) and the MVTec LOCO (structural) board measurements.
# Waits for run_overnight.ps1 to finish first (ALL STEPS DONE in results\overnight.log). Log: results\overnight.log.
$log = '@@ROOT_WIN@@\results\overnight.log'
$s = '@@ROOT_WIN@@\board'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$py = '@@PC_PYTHON@@'
$loco = 'juice_bottle,screw_bag,splicing_connectors'
$locoRoot = '@@ROOT_WIN@@\datasets\mvtec_loco'
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
function Log([string]$m) { "$(Get-Date -f 'MM-dd HH:mm:ss') $m" | Add-Content $log; Write-Output $m }
function Step([string]$name, [scriptblock]$body) {
  Log "START $name"
  try { & $body 2>&1 | ForEach-Object { Log "  $_" } } catch { Log "ERROR in ${name}: $($_.Exception.Message)" }
  Log "END $name"
}
function Wait-Models([string]$glob, [int]$count, [int]$maxMin) {
  $t0 = Get-Date
  while ((Get-ChildItem $glob -ErrorAction SilentlyContinue).Count -lt $count) {
    if (((Get-Date) - $t0).TotalMinutes -gt $maxMin) { Log "TIMEOUT waiting for $count files of $glob (have $((Get-ChildItem $glob -ErrorAction SilentlyContinue).Count))"; return $false }
    Start-Sleep -Seconds 60
  }
  return $true
}

# wait for the first sequence
$t0 = Get-Date
while (-not (Select-String -Path $log -Pattern 'ALL STEPS DONE' -Quiet)) {
  if (((Get-Date) - $t0).TotalHours -gt 6) { Log 'TIMEOUT waiting for the first overnight sequence'; break }
  Start-Sleep -Seconds 120
}

Step 'S2 per-layer profile with the C API (bottle 224 reference model)' {
  "unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
  $r = ssh @o $b "cd ~/npu_test/c_api && timeout 300 ./rknn_bench ../fused_224/bottle/fused_random384_c0.01_int8_normal.rknn perf 224 2>&1" 2>&1
  $r | Where-Object { "$_" -notmatch 'IO is still pending' } | Set-Content @@ROOT_WIN@@\results\perf_layers_bottle224.txt
  "profile lines: $(($r | Measure-Object).Count)"
}

Step 'S4 C API std vs zero-copy (bottle 224, 2 processes per core, A B A B)' {
  $m = '../fused_224/bottle/fused_random384_c0.01_int8_normal.rknn'
  $out = foreach ($i in 1..2) {
    foreach ($mode in 'std', 'zc') {
      $r = ssh @o $b "cd ~/npu_test/c_api && timeout 300 ./rknn_bench $m $mode 224 2 300 2>&1 | grep -E '^(mode=|input|output|native)|failed|unexpected|cannot'" 2>&1
      $r | Where-Object { "$_" -notmatch 'IO is still pending' }
    }
  }
  $out | Set-Content @@ROOT_WIN@@\results\c_api_bottle224.txt
  $out | Where-Object { $_ -match '^mode=' }
}

Step 'LOCO baseline fp16: accuracy and speed' {
  $ready = 0
  foreach ($c in $loco -split ',') { if (Wait-Models "@@ROOT_WIN@@\work\${c}_256\memory_bank.npy" 1 120) { $ready++ } }
  if ($ready -eq 3) {
    pwsh -NoProfile -File $s\run_baseline_fp16.ps1 -CategoryList $loco
    pwsh -NoProfile -File $s\run_baseline_speed.ps1 -CategoryList $loco -DataRoot $locoRoot
  }
}

Step 'LOCO optimized: INT8 normal accuracy and stream' {
  if (Wait-Models '@@ROOT_WIN@@\work\juice_bottle_224\fused_*_int8_normal.rknn' 1 120) {
    pwsh -NoProfile -File $s\run_board_eval3.ps1 -Suffix _int8_normal.rknn -Label wrn50-224-r384-normal -CategoryList $loco -SeedCsv $seeds -DefaultTag random384_c0.01 -DirSuffix _224
    pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix _int8_normal.rknn -Label wrn50-224-r384-normal -SeedCsv $seeds -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList $loco -DataRoot $locoRoot
  }
}

Step 'LOCO optimized: INT8 mmse accuracy and stream' {
  $n = 0
  foreach ($c in $loco -split ',') { if (Wait-Models "@@ROOT_WIN@@\work\${c}_224\fused_*_int8_mmse.rknn" 1 300) { $n++ } }
  if ($n -gt 0) {
    pwsh -NoProfile -File $s\run_board_eval3.ps1 -Suffix _int8_mmse.rknn -Label wrn50-224-r384-mmse -CategoryList $loco -SeedCsv $seeds -DefaultTag random384_c0.01 -DirSuffix _224
    pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix _int8_mmse.rknn -Label wrn50-224-r384-mmse -SeedCsv $seeds -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList $loco -DataRoot $locoRoot
  }
}

Step 'LOCO threshold metrics' {
  $base = $loco -split ',' | ForEach-Object { "@@ROOT_WIN@@\work\${_}_256\board_base-fp16_emb_scores.csv" }
  & $py -I @@ROOT_WIN@@\rknn\threshold_metrics.py base-fp16 @@ROOT_WIN@@\results\mvtec_threshold.csv @base | Select-Object -Last 1
  foreach ($l in 'wrn50-224-r384-normal', 'wrn50-224-r384-mmse') {
    $f = $loco -split ',' | ForEach-Object { "@@ROOT_WIN@@\work\${_}_224\board_${l}_scores.csv" }
    & $py -I @@ROOT_WIN@@\rknn\threshold_metrics.py $l @@ROOT_WIN@@\results\mvtec_threshold.csv @f | Select-Object -Last 1
  }
}
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
Log 'SECOND SEQUENCE DONE (fan still on, switch off after the report is written)'
