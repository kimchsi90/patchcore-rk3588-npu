# Convert the fused (backbone + head) graph of each category to RKNN with category-specific calibration.
# Usage: pwsh convert_fused_all.ps1 "<tag>" "<mode>" "<algo>" "cat1,cat2,..."   (algo: normal|mmse, mode: int8|fp16)
param([string]$Tag, [string]$Mode, [string]$Algo, [string]$CategoryList)
$py = '@@WSL_RKNN_PYTHON@@'
foreach ($c in ($CategoryList -split ',')) {
  $w = "@@ROOT_WSL@@/work/${c}_256"
  $out = "$w/fused_${Tag}_${Mode}_${Algo}.rknn"
  $localOut = "@@ROOT_WIN@@\work\${c}_256\fused_${Tag}_${Mode}_${Algo}.rknn"
  if (Test-Path $localOut) { Write-Output "${c}: already exists"; continue }
  $t0 = Get-Date
  $log = wsl -d Ubuntu -e env RKNN_ALGO=$Algo $py -I @@ROOT_WSL@@/rknn/convert_algo.py "$w/fused_$Tag.onnx" $out $Mode "$w/calib.txt" $Algo 2>&1
  if (Test-Path $localOut) { "${c}: ok ({0:N0} s, {1:N1} MB)" -f ((Get-Date) - $t0).TotalSeconds, ((Get-Item $localOut).Length / 1MB) }
  else { "${c}: FAILED -> " + (($log | Where-Object { $_ -and $_ -notmatch 'onnxruntime|device_discovery' } | Select-Object -Last 3) -join ' | ') }
}
