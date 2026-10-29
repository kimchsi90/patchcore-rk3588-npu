# Baseline speed on the board: default fp16 backbone on the NPU (core_mask auto, one process) + CPU kNN against the original 10% bank.
# Frequencies are pinned during the run, same as the optimized measurements. One image per category, no resize.
# Usage: pwsh run_baseline_speed.ps1 -CategoryList "bottle,cable" [-Label base-fp16] [-Runs 20]
# Appends to results\mvtec_speed.csv.
param([string]$CategoryList, [string]$Label = 'base-fp16-resize', [int]$Runs = 20, [string]$DataRoot = '@@ROOT_WIN@@\datasets\mvtec_ad')
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$csv = '@@ROOT_WIN@@\results\mvtec_speed.csv'
if (-not (Test-Path $csv)) { 'category,label,bank_m,core,npu_ms,post_ms,total_ms,fps,temp_end' | Set-Content $csv }
scp @o @@ROOT_WIN@@\board\bench_npu.py "${b}:npu_test/base/" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  if (Select-String -Path $csv -Pattern "^$c,$Label," -Quiet) { Write-Output "${c}: $Label already measured"; continue }
  $w = "@@ROOT_WIN@@\work\${c}_256"
  ssh @o $b "mkdir -p ~/npu_test/base/$c" 2>&1 | Out-Null
  scp @o "$w\memory_bank.npy" "${b}:npu_test/base/$c/" 2>&1 | Out-Null
  scp @o "$DataRoot\$c\test\good\000.png" "${b}:npu_test/base/$c/orig.png" 2>&1 | Out-Null
  $r = ssh @o $b "cd ~/npu_test/base && timeout 600 ~/venvs/py312/bin/python bench_npu.py npu_256_fp16.rknn $c/memory_bank.npy $c/orig.png auto $Runs 256 2>&1 | grep -E '^(model|pre_ms|npu_ms|reshape|knn_ms|total_ms)|failed|mismatch|bad|cannot'; echo temp=`$((`$(cat /sys/class/thermal/thermal_zone0/temp)/1000))" 2>&1
  $t = $r | Out-String
  $npu = [regex]::Match($t, 'npu_ms\s+mean=([\d.]+)').Groups[1].Value
  $pre = [regex]::Match($t, 'pre_ms\s+mean=([\d.]+)').Groups[1].Value
  $rs = [regex]::Match($t, 'reshape\s+mean=([\d.]+)').Groups[1].Value
  $knn = [regex]::Match($t, 'knn_ms\s+mean=([\d.]+)').Groups[1].Value
  $tot = [regex]::Match($t, 'total_ms\s+mean=([\d.]+)').Groups[1].Value
  $fps = [regex]::Match($t, 'fps_total=([\d.]+)').Groups[1].Value
  $bank = [regex]::Match($t, 'bank=\((\d+),').Groups[1].Value
  $temp = [regex]::Match($t, 'temp=(\d+)').Groups[1].Value
  if ($fps) {
    $post = [math]::Round([double]$pre + [double]$rs + [double]$knn, 2)
    "$c,$Label,$bank,auto,$npu,$post,$tot,$fps,$temp" | Add-Content $csv
    Write-Output "${c}: bank=$bank npu=${npu}ms pre+reshape+knn=${post}ms total=${tot}ms fps=${fps} temp=${temp}C"
  } else { Write-Output "${c}: FAILED -> $($t.Trim())" }
  ssh @o $b "rm -f ~/npu_test/base/$c/memory_bank.npy" 2>&1 | Out-Null
}
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
