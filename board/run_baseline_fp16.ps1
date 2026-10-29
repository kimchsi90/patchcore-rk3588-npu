# Baseline = default RKNN conversion (fp16, no quantization) of the original PatchCore backbone (1536 ch) on the board NPU,
# kNN against the original 10% memory bank on the PC. Low board load (core 0, sleeps between images).
# Usage: pwsh run_baseline_fp16.ps1 -CategoryList "bottle,cable" [-Label base-fp16]
# Appends to results\mvtec_board.csv.
param([string]$CategoryList, [string]$Label = 'base-fp16', [switch]$Rescore)
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$py = '@@PC_PYTHON@@'
$csv = '@@ROOT_WIN@@\results\mvtec_board.csv'
$model = '@@ROOT_WIN@@\work\bottle_256\npu_256_fp16.rknn'
function Board-YesNo([string]$cmd) { $r = ssh @o $b $cmd 2>&1 | Where-Object { "$_" -match '^(yes|no)$' } | Select-Object -Last 1; "$r" }
if (-not (Test-Path $model)) { Write-Output "model missing: $model"; exit 1 }
ssh @o $b "mkdir -p ~/npu_test/base" 2>&1 | Out-Null
scp @o @@ROOT_WIN@@\board\dump_embeddings.py $model "${b}:npu_test/base/" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  if (-not $Rescore -and (Select-String -Path $csv -Pattern "^$c,$Label," -Quiet)) { Write-Output "${c}: $Label already measured"; continue }
  $w = "@@ROOT_WIN@@\work\${c}_256"
  ssh @o $b "mkdir -p ~/npu_test/base/$c" 2>&1 | Out-Null
  if ((Board-YesNo "[ -d ~/npu_test/base/$c/test ] && echo yes || echo no") -ne 'yes') {
    scp @o -r "$w\test" "$w\test_labels.csv" "${b}:npu_test/base/$c/" 2>&1 | Out-Null
  }
  $out = ssh @o $b "cd ~/npu_test/base && timeout 1800 nice -n 19 ~/venvs/py312/bin/python dump_embeddings.py npu_256_fp16.rknn $c/test $c/test_labels.csv $c/emb_fp16.npy 2>&1 | grep -E 'done|ABORT|failed|None|cannot'" 2>&1
  $done = $out | Select-String 'done:' | Select-Object -First 1
  if (-not $done) { Write-Output "${c}: board run FAILED -> $($out -join ' ')"; continue }
  $temp = ([regex]::Match($done.Line, 'max_temp_now=([\d.]+)C')).Groups[1].Value
  $local = "$w\board_${Label}_emb.npy"
  scp @o "${b}:npu_test/base/$c/emb_fp16.npy" $local 2>&1 | Out-Null
  $res = & $py -I -W ignore @@ROOT_WIN@@\rknn\eval_emb.py $local $w 2>&1 | Select-String 'RESULT|mismatch|missing|cannot' | Select-Object -First 1
  $m = [regex]::Match("$res", 'image_AUROC=([\d.]+) pixel_AUROC=([\d.]+)')
  if ($m.Success) { if (-not $Rescore) { "$c,$Label,$($m.Groups[1].Value),$($m.Groups[2].Value),$temp" | Add-Content $csv }; Write-Output "${c}: image=$($m.Groups[1].Value) pixel=$($m.Groups[2].Value) temp_end=${temp}C" }
  else { Write-Output "${c}: evaluation FAILED -> $res" }
  Remove-Item $local -Force -ErrorAction SilentlyContinue
  ssh @o $b "rm -f ~/npu_test/base/$c/emb_fp16.npy" 2>&1 | Out-Null
}
