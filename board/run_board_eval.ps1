# Evaluate fused RKNN models on the board NPU (low load) and score the outputs on the PC.
# Usage: pwsh run_board_eval.ps1 "<model_file_name>" "<label>" "cat1,cat2,..."
#   model_file_name e.g. fused_random768_c0.01_s2_int8_normal.rknn (looked up in work\<cat>_256)
# Appends category,label,image_auroc,pixel_auroc,board_temp_end to results\mvtec_board.csv
param([string]$ModelFile, [string]$Label, [string]$CategoryList)
$b = '@@BOARD@@'
$py = '@@PC_PYTHON@@'
$csv = '@@ROOT_WIN@@\results\mvtec_board.csv'
if (-not (Test-Path $csv)) { 'category,label,image_auroc,pixel_auroc,board_temp_end' | Set-Content $csv }
ssh -o BatchMode=yes $b "mkdir -p ~/npu_test/fused" 2>&1 | Out-Null
scp -o BatchMode=yes @@ROOT_WIN@@\board\dump_full.py "${b}:npu_test/fused/" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  $w = "@@ROOT_WIN@@\work\${c}_256"
  if (-not (Test-Path "$w\$ModelFile")) { Write-Output "${c}: model missing ($ModelFile)"; continue }
  if (Select-String -Path $csv -Pattern "^$c,$Label," -Quiet) { Write-Output "${c}: $Label already measured"; continue }
  ssh -o BatchMode=yes $b "mkdir -p ~/npu_test/fused/$c" 2>&1 | Out-Null
  $has = ssh -o BatchMode=yes $b "[ -d ~/npu_test/fused/$c/test ] && echo yes || echo no" 2>&1 | Select-Object -Last 1
  if ($has -ne 'yes') { scp -o BatchMode=yes -r "$w\test" "$w\test_labels.csv" "${b}:npu_test/fused/$c/" 2>&1 | Out-Null }
  scp -o BatchMode=yes "$w\$ModelFile" "${b}:npu_test/fused/$c/" 2>&1 | Out-Null
  $out = ssh -o BatchMode=yes $b "cd ~/npu_test/fused && nice -n 19 python3 dump_full.py $c/$ModelFile $c/test $c/test_labels.csv $c/dump_$Label 2>&1 | grep -E 'done|ABORT|failed|bad|cannot'" 2>&1
  $done = $out | Select-String 'done:' | Select-Object -First 1
  if (-not $done) { Write-Output "${c}: board run FAILED -> $($out -join ' ')"; continue }
  $temp = ([regex]::Match($done.Line, 'temp_now=([\d.]+)C')).Groups[1].Value
  scp -o BatchMode=yes "${b}:npu_test/fused/$c/dump_${Label}_m.npy" "${b}:npu_test/fused/$c/dump_${Label}_x.npy" "$w\" 2>&1 | Out-Null
  Move-Item "$w\dump_${Label}_m.npy" "$w\board_${Label}_m.npy" -Force
  Move-Item "$w\dump_${Label}_x.npy" "$w\board_${Label}_x.npy" -Force
  $res = & $py -I -W ignore @@ROOT_WIN@@\rknn\eval_full_dump.py "$w\board_$Label" $w 2>&1 | Select-String 'RESULT' | Select-Object -First 1
  $m = [regex]::Match($res.Line, 'image_AUROC=([\d.]+) pixel_AUROC=([\d.]+)')
  if ($m.Success) { "$c,$Label,$($m.Groups[1].Value),$($m.Groups[2].Value),$temp" | Add-Content $csv; Write-Output "${c}: image=$($m.Groups[1].Value) pixel=$($m.Groups[2].Value) temp_end=${temp}C" }
  else { Write-Output "${c}: evaluation FAILED -> $($res.Line)" }
}
