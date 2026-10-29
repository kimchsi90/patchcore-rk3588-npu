# anomalib's own ONNX export (ExportMixin.to_onnx defaults) and the RKNN-Toolkit2 default conversion (fp16) for several categories.
# Usage: pwsh run_export_default.ps1 -CategoryList "bottle,cable,..."
# Output: work\<cat>_256\weights\onnx\anomalib_default.onnx (+ .data) and work\<cat>_256\anomalib_default_fp16.rknn
param([string]$CategoryList)
$py = '@@PC_PYTHON_NEW@@'
$env:PYTHONUTF8 = '1'
$env:MSYS_NO_PATHCONV = '1'
foreach ($c in ($CategoryList -split ',')) {
  $w = "@@ROOT_WIN@@\work\${c}_256"
  $onnx = "$w\weights\onnx\anomalib_default.onnx"
  $rknn = "$w\anomalib_default_fp16.rknn"
  if (-not (Test-Path $onnx)) {
    $log = & $py -I -W ignore @@ROOT_WIN@@\export\export_anomalib_default.py $c 256 2>&1 | Where-Object { $_ -notmatch 'Missing annotation|_schemas|torch.onnx\]' }
    if (-not (Test-Path $onnx)) { Write-Output "${c}: export FAILED -> $(($log | Select-Object -Last 2) -join ' | ')"; continue }
  }
  if (-not (Test-Path $rknn)) {
    wsl -d Ubuntu -e bash -c "@@WSL_RKNN_PYTHON@@ -I @@ROOT_WSL@@/rknn/convert_default.py @@ROOT_WSL@@/work/${c}_256/weights/onnx/anomalib_default.onnx @@ROOT_WSL@@/work/${c}_256/anomalib_default_fp16.rknn 2>&1 | tail -1" | Out-Null
  }
  if (Test-Path $rknn) { Write-Output ("{0}: onnx + rknn ready ({1:N0} MB)" -f $c, ((Get-Item $rknn).Length / 1MB)) }
  else { Write-Output "${c}: RKNN conversion FAILED" }
}
