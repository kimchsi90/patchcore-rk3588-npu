# Quantization variants of the final graph of one category (same ONNX, so the speed is unchanged): other algorithm and more calibration images.
# Usage: pwsh run_quant_variants.ps1 -Category grid -K 550 -Variants "kl,n_all,kl_all" [-DirSuffix _224]
#   kl      kl_divergence, the 100 calibration images of the final model
#   n_all   normal, all training images as calibration images
#   kl_all  kl_divergence, all training images
#   m_all   mmse, all training images (slow)
# Output: work\<cat><DirSuffix>\fused_<tag>_rmax_pf_c<K>r_int8_<variant>.rknn
param([string]$Category, [int]$K = 550, [string]$Variants = 'kl,n_all,kl_all', [string]$DirSuffix = '_224')
$py = '@@PC_PYTHON@@'
$rp = '@@WSL_RKNN_PYTHON@@'
$tag = 'random384_c0.01'
$row = Select-String -Path '@@ROOT_WIN@@\results\head_seeds_random384_224.csv' -Pattern "^$Category," | Select-Object -First 1
if ($row) { $tag = ($row.Line -split ',')[2] }
$w = "@@ROOT_WSL@@/work/${Category}${DirSuffix}"
$onnx = "$w/fused_${tag}_rmax_pf_c${K}r.onnx"
# all training images as calibration images: prep_data.py picks every N-th image, so N_CALIB above the image count picks all of them
$all = "@@ROOT_WIN@@\work\_calib_all_$Category"
if (-not (Test-Path "$all\calib.txt")) {
  $root = if ($Category -in 'breakfast_box', 'juice_bottle', 'pushpins', 'screw_bag', 'splicing_connectors') { $null } else { 'ad' }
  if ($root) { & $py -I -W ignore @@ROOT_WIN@@\export\prep_data.py $Category $all 224 1000 2>&1 | Select-Object -Last 1 }
  else { & $py -I -W ignore @@ROOT_WIN@@\export\prep_loco.py $Category $all 224 1000 2>&1 | Select-Object -Last 1 }
}
$allWsl = "@@ROOT_WSL@@/work/_calib_all_$Category/calib.txt"
foreach ($v in ($Variants -split ',')) {
  $algo, $calib = switch ($v) {
    'kl'     { 'kl_divergence', "$w/calib.txt" }
    'n_all'  { 'normal', $allWsl }
    'kl_all' { 'kl_divergence', $allWsl }
    'm_all'  { 'mmse', $allWsl }
    default  { $null }
  }
  if (-not $algo) { Write-Output "unknown variant $v"; continue }
  $out = "@@ROOT_WIN@@\work\${Category}${DirSuffix}\fused_${tag}_rmax_pf_c${K}r_int8_$v.rknn"
  if (Test-Path $out) { Write-Output "${Category} ${v}: already converted"; continue }
  $t0 = Get-Date
  $log = wsl -d Ubuntu -e $rp -I @@ROOT_WSL@@/rknn/convert_algo.py $onnx "$w/fused_${tag}_rmax_pf_c${K}r_int8_$v.rknn" int8 $calib $algo 2>&1
  if (Test-Path $out) { "${Category} ${v}: converted ({0:N0} s)" -f ((Get-Date) - $t0).TotalSeconds }
  else { "${Category} ${v}: CONVERSION FAILED -> " + (($log | Where-Object { $_ -and $_ -notmatch 'onnxruntime|device_discovery' } | Select-Object -Last 3) -join ' | ') }
}
