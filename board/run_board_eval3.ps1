# Evaluate fused RKNN models on the board NPU (low load) and score on the PC; seed tags come from a CSV.
# Usage: pwsh run_board_eval3.ps1 -Suffix _int8_normal.rknn -Label name -CategoryList "a,b" [-SeedCsv path] [-DefaultTag random768_c0.01] [-DirSuffix _256]
# Model file = work\<cat><DirSuffix>\fused_<tag><Suffix>. Board folder: fused for _256, fused<DirSuffix> otherwise (test images differ per size).
# Appends to results\mvtec_board.csv.
param([string]$Suffix, [string]$Label, [string]$CategoryList, [string]$SeedCsv = '', [string]$DefaultTag = 'random768_c0.01', [string]$DirSuffix = '_256', [switch]$RawMax)
# -RawMax: the model returns [t_0 .. t_n, xproj] (export/rewrite_raw_out.py) and the host takes the channel maximum
$bd = if ($DirSuffix -eq '_256') { 'fused' } else { "fused$DirSuffix" }
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$py = '@@PC_PYTHON@@'
$csv = '@@ROOT_WIN@@\results\mvtec_board.csv'
if (-not (Test-Path $csv)) { 'category,label,image_auroc,pixel_auroc,board_temp_end' | Set-Content $csv }
$tags = @{}
if ($SeedCsv -and (Test-Path $SeedCsv)) { Get-Content $SeedCsv | Select-Object -Skip 1 | ForEach-Object { $p = $_ -split ','; $tags[$p[0]] = $p[2] } }
# OpenSSH on Windows prints a noise line after the output, so only a real yes/no line counts
function Board-YesNo([string]$cmd) { $r = ssh @o $b $cmd 2>&1 | Where-Object { "$_" -match '^(yes|no)$' } | Select-Object -Last 1; "$r" }
ssh @o $b "mkdir -p ~/npu_test/$bd" 2>&1 | Out-Null
scp @o @@ROOT_WIN@@\board\dump_full.py "${b}:npu_test/$bd/" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  $tag = if ($tags.ContainsKey($c)) { $tags[$c] } else { $DefaultTag }
  $file = "fused_${tag}${Suffix}"
  $w = "@@ROOT_WIN@@\work\${c}${DirSuffix}"
  if (-not (Test-Path "$w\$file")) { Write-Output "${c}: model missing ($file)"; continue }
  if (Select-String -Path $csv -Pattern "^$c,$Label," -Quiet) { Write-Output "${c}: $Label already measured"; continue }
  ssh @o $b "mkdir -p ~/npu_test/$bd/$c" 2>&1 | Out-Null
  if ((Board-YesNo "[ -d ~/npu_test/$bd/$c/test ] && echo yes || echo no") -ne 'yes') {
    scp @o -r "$w\test" "$w\test_labels.csv" "${b}:npu_test/$bd/$c/" 2>&1 | Out-Null
  }
  scp @o "$w\$file" "${b}:npu_test/$bd/$c/" 2>&1 | Out-Null
  $rawEnv = if ($RawMax) { 'RAWMAX=1 ' } else { '' }
  $out = ssh @o $b "cd ~/npu_test/$bd && ${rawEnv}nice -n 19 timeout 1800 ~/venvs/py312/bin/python dump_full.py $c/$file $c/test $c/test_labels.csv $c/dump_$Label 2>&1 | grep -E 'done|ABORT|failed|bad|cannot'" 2>&1
  $done = $out | Select-String 'done:' | Select-Object -First 1
  if (-not $done) { Write-Output "${c}: board run FAILED -> $($out -join ' ')"; continue }
  $temp = ([regex]::Match($done.Line, 'temp_now=([\d.]+)C')).Groups[1].Value
  scp @o "${b}:npu_test/$bd/$c/dump_${Label}_m.npy" "${b}:npu_test/$bd/$c/dump_${Label}_x.npy" "$w\" 2>&1 | Out-Null
  Move-Item "$w\dump_${Label}_m.npy" "$w\board_${Label}_m.npy" -Force
  Move-Item "$w\dump_${Label}_x.npy" "$w\board_${Label}_x.npy" -Force
  $res = & $py -I -W ignore @@ROOT_WIN@@\rknn\eval_full_dump.py "$w\board_$Label" $w 2>&1 | Select-String 'RESULT' | Select-Object -First 1
  $m = [regex]::Match($res.Line, 'image_AUROC=([\d.]+) pixel_AUROC=([\d.]+)')
  if ($m.Success) { "$c,$Label,$($m.Groups[1].Value),$($m.Groups[2].Value),$temp" | Add-Content $csv; Write-Output "${c}: image=$($m.Groups[1].Value) pixel=$($m.Groups[2].Value) temp_end=${temp}C" }
  else { Write-Output "${c}: evaluation FAILED -> $($res.Line)" }
  # the dumps of this run are scored and copied to the PC, drop them from the board (its disk was at 95%)
  if ($m.Success) { ssh @o $b "rm -f ~/npu_test/$bd/$c/dump_${Label}_m.npy ~/npu_test/$bd/$c/dump_${Label}_x.npy" 2>&1 | Out-Null }
}
