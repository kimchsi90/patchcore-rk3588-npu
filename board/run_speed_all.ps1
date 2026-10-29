# Per-category speed of the fused INT8 models on the board (short runs, frequencies pinned, temperature guard in bench_full.py).
# Usage: pwsh run_speed_all.ps1 "<suffix after the tag, e.g. _int8_normal.rknn>" "<label>"
param([string]$Suffix, [string]$Label)
$b = '@@BOARD@@'
$cats = 'bottle','cable','capsule','carpet','grid','hazelnut','leather','metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper'
$seed1 = 'bottle','cable','capsule','carpet','screw'
$csv = '@@ROOT_WIN@@\results\mvtec_speed.csv'
if (-not (Test-Path $csv)) { 'category,label,bank_m,core,npu_ms,post_ms,total_ms,fps,temp_end' | Set-Content $csv }
scp -o BatchMode=yes @@ROOT_WIN@@\board\bench_full.py "${b}:npu_test/fused/" 2>&1 | Out-Null
"unused" | ssh -o BatchMode=yes $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
foreach ($c in $cats) {
  $tag = if ($seed1 -contains $c) { 'random768_c0.01' } else { 'random768_c0.01_s2' }
  $model = "fused_${tag}${Suffix}"
  foreach ($core in '0_1_2') {
    $o = ssh -o BatchMode=yes $b "cd ~/npu_test/fused && python3 bench_full.py $c/$model $c/test/good_000.png $core 40 2>&1 | grep -E '^(npu_ms|post_ms|total_ms)|ABORT|failed|bad outputs'" 2>&1
    $npu = [regex]::Match(($o | Out-String), 'npu_ms\s+mean=\s*([\d.]+)').Groups[1].Value
    $post = [regex]::Match(($o | Out-String), 'post_ms\s+mean=\s*([\d.]+)').Groups[1].Value
    $tot = [regex]::Match(($o | Out-String), 'total_ms\s+mean=\s*([\d.]+)').Groups[1].Value
    $fps = [regex]::Match(($o | Out-String), 'fps=([\d.]+)').Groups[1].Value
    $temp = [regex]::Match(($o | Out-String), 'temp_end=([\d.]+)').Groups[1].Value
    if ($fps) { "$c,$Label,,$core,$npu,$post,$tot,$fps,$temp" | Add-Content $csv; Write-Output "${c}: npu=${npu}ms post=${post}ms total=${tot}ms fps=${fps} temp=${temp}C" }
    else { Write-Output "${c}: FAILED -> $(($o | Out-String).Trim())" }
  }
}
"unused" | ssh -o BatchMode=yes $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
