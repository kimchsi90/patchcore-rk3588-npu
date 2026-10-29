# Batch-size variants (rknn_batch_size) of the rmax / rmax_pf models, INT8 normal, for the batch scan (speed does not depend on the quantization algorithm).
# Usage: pwsh run_batch_conv.ps1 -CategoryList "bottle,screw" -Batches "2,4"
# Output: work\<cat>_224\fused_<tag>_<variant>_b<N>_int8_normal.rknn   (variant: rmax | rmax_pf)
param([string]$CategoryList, [string]$Batches = '2,4', [string]$DirSuffix = '_224')
$rp = '@@WSL_RKNN_PYTHON@@'
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
foreach ($c in ($CategoryList -split ',')) {
  $tag = 'random384_c0.01'
  $row = Select-String -Path $seeds -Pattern "^$c," | Select-Object -First 1
  if ($row) { $tag = ($row.Line -split ',')[2] }
  $w = "@@ROOT_WIN@@\work\${c}${DirSuffix}"; $wsl = "@@ROOT_WSL@@/work/${c}${DirSuffix}"
  foreach ($v in 'rmax', 'rmax_pf') {
    foreach ($b in ($Batches -split ',')) {
      $out = "$w\fused_${tag}_${v}_b${b}_int8_normal.rknn"
      if (Test-Path $out) { Write-Output "${c} ${v} b${b}: already converted"; continue }
      if (-not (Test-Path "$w\fused_${tag}_${v}.onnx")) { Write-Output "${c} ${v}: source onnx missing"; continue }
      $t0 = Get-Date
      $env:RKNN_BATCH = $b
      $log = wsl -d Ubuntu -e env RKNN_BATCH=$b $rp -I @@ROOT_WSL@@/rknn/convert_algo.py "$wsl/fused_${tag}_${v}.onnx" "$wsl/fused_${tag}_${v}_b${b}_int8_normal.rknn" int8 "$wsl/calib.txt" normal 2>&1
      Remove-Item Env:\RKNN_BATCH -ErrorAction SilentlyContinue
      if (Test-Path $out) { "${c} ${v} b${b}: converted ({0:N0} s)" -f ((Get-Date) - $t0).TotalSeconds }
      else { "${c} ${v} b${b}: CONVERSION FAILED -> " + (($log | Where-Object { $_ -and $_ -notmatch 'onnxruntime|device_discovery' } | Select-Object -Last 3) -join ' | ') }
    }
  }
}
