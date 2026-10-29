# Fourth sequence: board accuracy and stream FPS of the ReduceMax models (15 AD + 3 LOCO categories), INT8 normal then mmse.
# Waits for rknn/run_rmax.ps1 to produce the files. Log: results\overnight.log.
$log = '@@ROOT_WIN@@\results\overnight.log'
$s = '@@ROOT_WIN@@\board'
$py = '@@PC_PYTHON@@'
$ad = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper'
$loco = 'juice_bottle,screw_bag,splicing_connectors'
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
$locoRoot = '@@ROOT_WIN@@\datasets\mvtec_loco'
function Log([string]$m) { "$(Get-Date -f 'MM-dd HH:mm:ss') $m" | Add-Content $log; Write-Output $m }
function Wait-Count([string]$algo, [int]$count, [int]$maxMin) {
  $t0 = Get-Date
  while ((Get-ChildItem "@@ROOT_WIN@@\work\*_224\fused_*_rmax_int8_$algo.rknn" -ErrorAction SilentlyContinue).Count -lt $count) {
    if (((Get-Date) - $t0).TotalMinutes -gt $maxMin) { Log "TIMEOUT waiting for $count rmax $algo models"; return $false }
    Start-Sleep -Seconds 120
  }
  return $true
}
function Run-Algo([string]$algo, [string]$label) {
  $suffix = "_rmax_int8_$algo.rknn"
  pwsh -NoProfile -File $s\run_board_eval3.ps1 -Suffix $suffix -Label $label -CategoryList "$ad,$loco" -SeedCsv $seeds -DefaultTag random384_c0.01 -DirSuffix _224
  pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix $suffix -Label $label -SeedCsv $seeds -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList $ad
  pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix $suffix -Label $label -SeedCsv $seeds -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList $loco -DataRoot $locoRoot
}
function Step([string]$name, [scriptblock]$body) {
  Log "START $name"
  try { & $body 2>&1 | ForEach-Object { Log "  $_" } } catch { Log "ERROR in ${name}: $($_.Exception.Message)" }
  Log "END $name"
}

Step 'RMAX INT8 normal: accuracy and stream (15 AD + 3 LOCO)' {
  if (Wait-Count 'normal' 18 120) {
    "unused" | ssh -o BatchMode=yes -o ConnectTimeout=15 @@BOARD@@ "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
    Run-Algo 'normal' 'rmax-normal'
  }
}
Step 'RMAX INT8 mmse: accuracy and stream (15 AD + 3 LOCO)' {
  if (Wait-Count 'mmse' 18 600) { Run-Algo 'mmse' 'rmax-mmse' }
}
Step 'RMAX threshold metrics' {
  foreach ($l in 'rmax-normal', 'rmax-mmse') {
    foreach ($grp in @(@('AD', $ad), @('LOCO', $loco))) {
      $f = $grp[1] -split ',' | ForEach-Object { "@@ROOT_WIN@@\work\${_}_224\board_${l}_scores.csv" } | Where-Object { Test-Path $_ }
      if ($f) { & $py -I @@ROOT_WIN@@\rknn\threshold_metrics.py $l @@ROOT_WIN@@\results\mvtec_threshold.csv @f | Select-Object -Last 1 }
    }
  }
}
Log 'FOURTH SEQUENCE DONE (fan still on)'
