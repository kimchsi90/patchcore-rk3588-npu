# Unattended sequence of the optimized-pipeline speed experiments (S2, S5, S7, S8). Each step logs and continues on failure.
# Usage: pwsh run_overnight.ps1
# Log: results\overnight.log. Results go to the usual CSVs (mvtec_stream.csv, mvtec_board.csv) and results\perf_layers_bottle224.txt.
$log = '@@ROOT_WIN@@\results\overnight.log'
$s = '@@ROOT_WIN@@\board'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$cats = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper'
function Log([string]$m) { "$(Get-Date -f 'MM-dd HH:mm:ss') $m" | Add-Content $log; Write-Output $m }
function Wait-Models([string]$glob, [int]$count, [int]$maxMin) {
  $t0 = Get-Date
  while ((Get-ChildItem $glob -ErrorAction SilentlyContinue).Count -lt $count) {
    if (((Get-Date) - $t0).TotalMinutes -gt $maxMin) { Log "TIMEOUT waiting for $count files of $glob (have $((Get-ChildItem $glob -ErrorAction SilentlyContinue).Count))"; return $false }
    Start-Sleep -Seconds 60
  }
  return $true
}
function Step([string]$name, [scriptblock]$body) {
  Log "START $name"
  try { & $body 2>&1 | ForEach-Object { Log "  $_" } } catch { Log "ERROR in ${name}: $($_.Exception.Message)" }
  Log "END $name"
}

Step 'S7/S8 bottle variants (batch, optimization_level, pruning)' {
  foreach ($f in 'b2', 'b4', 'o0', 'o1', 'o2', 'pr') {
    scp @o "@@ROOT_WIN@@\work\bottle_224\fused_random384_c0.01_int8_normal_$f.rknn" "${b}:npu_test/fused_224/bottle/" 2>&1 | Out-Null
  }
  $c = @{ Suffix = ''; DirSuffix = '_224'; Size = 224; DefaultTag = 'random384_c0.01'; CategoryList = 'bottle' }
  pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix _int8_normal.rknn -Label s-ref3 -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList bottle
  pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix _int8_normal_b2.rknn -Label s7-batch2 -Batch 2 -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList bottle
  pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix _int8_normal_b4.rknn -Label s7-batch4 -Batch 4 -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList bottle
  foreach ($f in 'o0', 'o1', 'o2', 'pr') {
    pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix "_int8_normal_$f.rknn" -Label "s8-$f" -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList bottle
  }
  pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix _int8_normal.rknn -Label s-ref4 -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -CategoryList bottle
}

Step 'S2 per-layer NPU profile (bottle 224 reference model)' {
  scp @o $s\perf_layers.py "${b}:npu_test/fused_224/" 2>&1 | Out-Null
  $r = ssh @o $b "cd ~/npu_test/fused_224 && timeout 600 python3 perf_layers.py bottle/fused_random384_c0.01_int8_normal.rknn bottle/test/good_000.png 2>&1" 2>&1
  $r | Where-Object { "$_" -notmatch 'IO is still pending' } | Set-Content @@ROOT_WIN@@\results\perf_layers_bottle224.txt
  "profile lines: $(($r | Measure-Object).Count)"
}

Step 'S5-A accuracy and stream (384 ch, bank 0.5%)' {
  if (Wait-Models '@@ROOT_WIN@@\work\*_224\fused_random384_c0.005*_int8_normal.rknn' 15 180) {
    $seed = '@@ROOT_WIN@@\results\head_seeds_random384_224_r0.005.csv'
    pwsh -NoProfile -File $s\run_board_eval3.ps1 -Suffix _int8_normal.rknn -Label s5a-bank0.5 -CategoryList $cats -SeedCsv $seed -DefaultTag random384_c0.005 -DirSuffix _224
    pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix _int8_normal.rknn -Label s5a-bank0.5 -SeedCsv $seed -DirSuffix _224 -Size 224 -DefaultTag random384_c0.005 -CategoryList $cats
  }
}

Step 'S5-B accuracy and stream (192 ch, bank 1%)' {
  if (Wait-Models '@@ROOT_WIN@@\work\*_224\fused_random192*_int8_normal.rknn' 15 180) {
    $seed = '@@ROOT_WIN@@\results\head_seeds_random192_224.csv'
    pwsh -NoProfile -File $s\run_board_eval3.ps1 -Suffix _int8_normal.rknn -Label s5b-dim192 -CategoryList $cats -SeedCsv $seed -DefaultTag random192_c0.01 -DirSuffix _224
    pwsh -NoProfile -File $s\run_stream_all.ps1 -Suffix _int8_normal.rknn -Label s5b-dim192 -SeedCsv $seed -DirSuffix _224 -Size 224 -DefaultTag random192_c0.01 -CategoryList $cats
  }
}
Log 'ALL STEPS DONE'
