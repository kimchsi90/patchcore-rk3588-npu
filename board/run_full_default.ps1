# Default toolkit conversion (fp16, no quantization) of the COMPLETE anomalib PatchCore model, measured on the board.
# Per category: export the full ONNX, convert with rknn/convert.py fp16, run on the test set (accuracy), then one-frame latency with resize.
# Usage: pwsh run_full_default.ps1 -CategoryList "a,b" [-Label full-default-fp16]
# Appends to results\mvtec_board.csv (accuracy) and results\mvtec_speed.csv (speed).
param([string]$CategoryList, [string]$Label = 'full-default-fp16-v25', [string]$DataRoot = '@@ROOT_WIN@@\datasets\mvtec_ad')
$py = '@@PC_PYTHON@@'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$bcsv = '@@ROOT_WIN@@\results\mvtec_board.csv'; $scsv = '@@ROOT_WIN@@\results\mvtec_speed.csv'
$env:MSYS_NO_PATHCONV = '1'
ssh @o $b 'mkdir -p ~/npu_test/full' 2>&1 | Out-Null
# same conditions as the other FPS measurements: NPU and DDR frequencies pinned, fan on
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/fan.sh on" 2>&1 | Out-Null
scp @o @@ROOT_WIN@@\board\dump_anomalib.py @@ROOT_WIN@@\board\bench_full_model.py "${b}:npu_test/full/" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  if (Select-String -Path $bcsv -Pattern "^$c,$Label," -Quiet) { Write-Output "${c}: already measured"; continue }
  $w = "@@ROOT_WIN@@\work\${c}_256"
  $onnx = "$w\patchcore_full_256.onnx"; $rknn = "$w\patchcore_full_256_fp16.rknn"
  if (-not (Test-Path $onnx)) { & $py -I -W ignore @@ROOT_WIN@@\export\export_full_onnx.py $c 256 12 2>&1 | Out-Null }
  if (-not (Test-Path $onnx)) { Write-Output "${c}: ONNX export failed"; continue }
  if (-not (Test-Path $rknn)) {
    wsl -d Ubuntu -e bash -c "@@WSL_RKNN_PYTHON@@ -I @@ROOT_WSL@@/rknn/convert.py @@ROOT_WSL@@/work/${c}_256/patchcore_full_256.onnx @@ROOT_WSL@@/work/${c}_256/patchcore_full_256_fp16.rknn fp16 2>&1 | tail -1" | Out-Null
  }
  if (-not (Test-Path $rknn)) { Write-Output "${c}: RKNN conversion failed"; continue }
  ssh @o $b "mkdir -p ~/npu_test/full/$c" 2>&1 | Out-Null
  scp @o $rknn "$w\test_labels.csv" "${b}:npu_test/full/$c/" 2>&1 | Out-Null
  scp @o -r "$w\test" "${b}:npu_test/full/$c/" 2>&1 | Out-Null
  $r = ssh @o $b "cd ~/npu_test/full && timeout 3000 nice -n 19 ~/venvs/py312/bin/python dump_anomalib.py $c/patchcore_full_256_fp16.rknn $c/test $c/test_labels.csv $c/out auto 2>&1 | grep -E 'done|ABORT|cannot|bad'" 2>&1
  $done = $r | Where-Object { "$_" -match 'done:|ABORT|cannot|bad' } | Select-Object -First 1
  if (-not ("$done" -match 'done:')) { Write-Output "${c}: board run FAILED -> $done"; continue }
  scp @o "${b}:npu_test/full/$c/out_score.npy" "${b}:npu_test/full/$c/out_map.npy" "$w\" 2>&1 | Out-Null
  Move-Item "$w\out_score.npy" "$w\board_${Label}_score.npy" -Force; Move-Item "$w\out_map.npy" "$w\board_${Label}_map.npy" -Force
  $res = & $py -I -W ignore @@ROOT_WIN@@\rknn\eval_anomalib.py $w "$w\board_$Label" 2>&1 | Select-String 'RESULT' | Select-Object -First 1
  $m = [regex]::Match("$res", 'image_AUROC=([\d.]+) pixel_AUROC=([\d.]+)')
  $temp = [regex]::Match("$done", 'temp_now=([\d.]+)C').Groups[1].Value
  if ($m.Success) { "$c,$Label,$($m.Groups[1].Value),$($m.Groups[2].Value),$temp" | Add-Content $bcsv; Write-Output "${c}: image=$($m.Groups[1].Value) pixel=$($m.Groups[2].Value)" }
  else { Write-Output "${c}: evaluation FAILED -> $res" }
  scp @o "$DataRoot\$c\test\good\000.png" "${b}:npu_test/full/$c/orig.png" 2>&1 | Out-Null
  $sp = ssh @o $b "cd ~/npu_test/full && timeout 900 ~/venvs/py312/bin/python bench_full_model.py $c/patchcore_full_256_fp16.rknn $c/orig.png 256 20 2>&1 | grep -E 'pre_ms='" 2>&1 | Where-Object { "$_" -match 'pre_ms=' } | Select-Object -First 1
  $sm = [regex]::Match("$sp", 'pre_ms=([\d.]+) infer_ms=([\d.]+) total_ms=([\d.]+) fps=([\d.]+)')
  if ($sm.Success) { "$c,$Label,,auto,$($sm.Groups[2].Value),$($sm.Groups[1].Value),$($sm.Groups[3].Value),$($sm.Groups[4].Value),$temp" | Add-Content $scsv; Write-Output "${c}: speed total=$($sm.Groups[3].Value) ms fps=$($sm.Groups[4].Value)" }
  else { Write-Output "${c}: speed FAILED -> $sp" }
  ssh @o $b "rm -rf ~/npu_test/full/$c" 2>&1 | Out-Null
}
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
