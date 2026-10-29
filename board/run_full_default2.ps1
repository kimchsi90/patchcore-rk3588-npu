# Baseline: anomalib's default ONNX export + RKNN-Toolkit2 default conversion (fp16) on the board NPU, batch of 2, float [0,1] input.
# Per category: accuracy on the test set (anomalib AUROC class), then per-image latency with torchvision resize of the original frame.
# Usage: pwsh run_full_default2.ps1 -CategoryList "a,b" [-Label anomalib-default-fp16] [-DataRoot <dataset root>]
# Appends to results\mvtec_board.csv (accuracy) and results\mvtec_speed.csv (speed). Frequencies pinned and fan on like every FPS measurement.
# -ModelName: file name of the RKNN model in work\<cat>_256, so that a re-conversion of the same ONNX can be measured under another -Label
# -AccuracyOnly: no frequency pinning, no fan, no speed measurement (the fan state is left as it is)
param([string]$CategoryList, [string]$Label = 'anomalib-default-fp16', [string]$DataRoot = '@@ROOT_WIN@@\datasets\mvtec_ad', [string]$ModelName = 'anomalib_default_fp16.rknn', [switch]$AccuracyOnly)
$py = '@@PC_PYTHON@@'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$bcsv = '@@ROOT_WIN@@\results\mvtec_board.csv'; $scsv = '@@ROOT_WIN@@\results\mvtec_speed.csv'
if (-not (Test-Path $bcsv)) { 'category,label,image_auroc,pixel_auroc,board_temp_end' | Set-Content $bcsv }
if (-not (Test-Path $scsv)) { 'category,label,bank_m,core,npu_ms,post_ms,total_ms,fps,temp_end' | Set-Content $scsv }
$bp = '~/venvs/py312/bin/python'
ssh @o $b 'mkdir -p ~/npu_test/full2' 2>&1 | Out-Null
scp @o @@ROOT_WIN@@\board\dump_anomalib2.py @@ROOT_WIN@@\board\bench_full_model2.py "${b}:npu_test/full2/" 2>&1 | Out-Null
if (-not $AccuracyOnly) {
  "unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
  "unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/fan.sh on" 2>&1 | Out-Null
}
foreach ($c in ($CategoryList -split ',')) {
  if (Select-String -Path $bcsv -Pattern "^$c,$Label," -Quiet) { Write-Output "${c}: already measured"; continue }
  $w = "@@ROOT_WIN@@\work\${c}_256"; $rknn = "$w\$ModelName"
  if (-not (Test-Path $rknn)) { Write-Output "${c}: model missing ($rknn)"; continue }
  ssh @o $b "mkdir -p ~/npu_test/full2/$c" 2>&1 | Out-Null
  scp @o $rknn "$w\test_labels.csv" "${b}:npu_test/full2/$c/" 2>&1 | Out-Null
  scp @o -r "$w\test" "${b}:npu_test/full2/$c/" 2>&1 | Out-Null
  $r = ssh @o $b "cd ~/npu_test/full2 && timeout 3000 nice -n 19 $bp dump_anomalib2.py $c/$ModelName $c/test $c/test_labels.csv $c/out 2>&1 | grep -E 'done:|ABORT|cannot|bad|Traceback|Error'" 2>&1
  $done = $r | Where-Object { "$_" -match 'done:|ABORT|cannot|bad outputs|Traceback|Error' } | Select-Object -First 1
  if (-not ("$done" -match 'done:')) { Write-Output "${c}: board run FAILED -> $done"; continue }
  $temp = [regex]::Match("$done", 'temp_now=([\d.]+)C').Groups[1].Value
  scp @o "${b}:npu_test/full2/$c/out_score.npy" "${b}:npu_test/full2/$c/out_map.npy" "$w\" 2>&1 | Out-Null
  Move-Item "$w\out_score.npy" "$w\board_${Label}_score.npy" -Force; Move-Item "$w\out_map.npy" "$w\board_${Label}_map.npy" -Force
  $res = & $py -I -W ignore @@ROOT_WIN@@\rknn\eval_anomalib.py $w "$w\board_$Label" 2>&1 | Select-String 'RESULT' | Select-Object -First 1
  $m = [regex]::Match("$res", 'image_AUROC=([\d.]+) pixel_AUROC=([\d.]+)')
  if ($m.Success) { "$c,$Label,$($m.Groups[1].Value),$($m.Groups[2].Value),$temp" | Add-Content $bcsv; Write-Output "${c}: image=$($m.Groups[1].Value) pixel=$($m.Groups[2].Value)" }
  else { Write-Output "${c}: evaluation FAILED -> $res" }
  if ($AccuracyOnly) { ssh @o $b "rm -rf ~/npu_test/full2/$c" 2>&1 | Out-Null; continue }
  scp @o "$DataRoot\$c\test\good\000.png" "${b}:npu_test/full2/$c/orig.png" 2>&1 | Out-Null
  $sp = ssh @o $b "cd ~/npu_test/full2 && timeout 900 $bp bench_full_model2.py $c/$ModelName $c/orig.png 256 20 2>&1 | grep -E 'pre_ms='" 2>&1 | Where-Object { "$_" -match 'pre_ms=' } | Select-Object -First 1
  $sm = [regex]::Match("$sp", 'pre_ms=([\d.]+) infer_ms=([\d.]+) total_ms=([\d.]+) fps=([\d.]+)')
  if ($sm.Success) { "$c,$Label,,auto,$($sm.Groups[2].Value),$($sm.Groups[1].Value),$($sm.Groups[3].Value),$($sm.Groups[4].Value),$temp" | Add-Content $scsv; Write-Output "${c}: speed per image total=$($sm.Groups[3].Value) ms fps=$($sm.Groups[4].Value)" }
  else { Write-Output "${c}: speed FAILED -> $sp" }
  ssh @o $b "rm -rf ~/npu_test/full2/$c" 2>&1 | Out-Null
}
if (-not $AccuracyOnly) { "unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null }
