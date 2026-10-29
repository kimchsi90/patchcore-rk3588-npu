# Build the optimized model of the final design for MVTec categories: input 224, 384 ch projection (dimension reduction), projection moved in front
# of the layer3 upsample, kNN Conv split into 2^L Convs + Max tree, CPU-side channel maximum, INT8 with the chosen quantization algorithm.
# Usage: pwsh build_category_model.ps1 -Ratio 0.01 -CategoryList "bottle,cable" [-K 420] [-Algo mmse|normal|kl_divergence] [-Size 224] [-Dim 384] [-MaxParallel 4]
# -K is the largest channel count the NPU hands to the CPU (smaller = more Max levels on the NPU). -K 0 builds the plain graph without the Conv split.
# -Size is the model input size (224 is the final design, 256 is the baseline size) and -Dim the number of channels after the projection (384 is the final design).
# Needs: work\<cat>_<Size> from export\prep_data.py (or prep_loco.py), the backbone ONNX (exported here when missing), a GPU for the coreset (k-center greedy).
# -Algo normal converts in about 35 s, mmse takes about 40 to 55 minutes per category (final results use mmse).
# Output: work\<cat>_<Size>\fused_random<Dim>_c<Ratio>[_sN]_rmax_pf_c<K>r_int8_<Algo>.rknn (-K 0: ..._rmax_pf_int8_<Algo>.rknn) ;
#   the seeds that converted are listed in results\head_seeds_random<Dim>_<Size>_r<Ratio>.csv
# A seed is retried with the next one when the RKNN compiler fails (SIGFPE on some weight combinations), as in rknn\run_variant.ps1.
param([double]$Ratio, [string]$CategoryList, [int]$K = 420, [int]$MaxParallel = 4, [ValidateSet('normal', 'mmse', 'kl_divergence')][string]$Algo = 'mmse',
      [int]$Size = 224, [int]$Dim = 384, [switch]$Child)
$py = '@@PC_PYTHON@@'
$rp = '@@WSL_RKNN_PYTHON@@'
$bb = "@@ROOT_WIN@@\work\backbones\wide_resnet50_2_$Size.onnx"
if (-not (Test-Path $bb)) {
  New-Item -ItemType Directory -Force (Split-Path $bb) | Out-Null
  & $py -I -W ignore @@ROOT_WIN@@\export\export_backbone.py wide_resnet50_2 $Size $bb 2>&1 | Out-Null
  if (-not (Test-Path $bb)) { throw "backbone export failed: $bb" }
}
$csv = "@@ROOT_WIN@@\results\head_seeds_random${Dim}_${Size}_r$Ratio.csv"
$loco = 'breakfast_box', 'juice_bottle', 'pushpins', 'screw_bag', 'splicing_connectors'
$cats = $CategoryList -split ','
if (-not $Child -and $cats.Count -gt 1) {
  $running = @()
  foreach ($c in $cats) {
    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $MaxParallel) { Start-Sleep -Seconds 30 }
    $running += Start-Process pwsh -ArgumentList '-NoProfile', '-File', $PSCommandPath, '-Ratio', $Ratio, '-CategoryList', $c, '-K', $K, '-Algo', $Algo, '-Size', $Size, '-Dim', $Dim, '-Child' -WindowStyle Hidden -PassThru -RedirectStandardOutput "@@ROOT_WIN@@\work\build_${Size}_${Dim}_${Ratio}_$c.log"
    Write-Output "$(Get-Date -f T) started size $Size dim $Dim ratio $Ratio $c"
    Start-Sleep -Seconds 20
  }
  $running | Wait-Process
  return
}
if (-not (Test-Path $csv)) { 'category,seed,tag' | Set-Content $csv }
$env:NPU_SIZE = "$Size"; $env:NPU_DIR_SUFFIX = "_$Size"; $env:NPU_BACKBONE_ONNX = $bb
foreach ($c in $cats) {
  $env:DATASET_ROOT = if ($loco -contains $c) { '@@ROOT_WIN@@\datasets\mvtec_loco' } else { '@@ROOT_WIN@@\datasets\mvtec_ad' }
  $w = "@@ROOT_WIN@@\work\${c}_$Size"; $wsl = "@@ROOT_WSL@@/work/${c}_$Size"
  $done = $false
  foreach ($seed in 1..6) {
    $suffix = if ($seed -eq 1) { '' } else { "_s$seed" }
    $tag = "random${Dim}_c${Ratio}$suffix"
    $stem = if ($K -eq 0) { "fused_${tag}_rmax_pf" } else { "fused_${tag}_rmax_pf_c${K}r" }
    $out = "$w\${stem}_int8_${Algo}.rknn"
    if (Test-Path $out) { Write-Output "${c}: already converted ($tag)"; $done = $true; break }
    $fused = "$w\fused_$tag.onnx"
    if (-not (Test-Path $fused)) {
      $env:HEAD_SEED = "$seed"
      & $py -W ignore @@ROOT_WIN@@\export\make_knn_head.py $Dim $Ratio random $c 2>&1 | Out-Null
      Remove-Item Env:\HEAD_SEED
      & $py -I -W ignore @@ROOT_WIN@@\export\make_fused.py $tag $c 2>&1 | Out-Null
    }
    if (-not (Test-Path $fused)) { Write-Output "$c seed ${seed}: fused onnx missing"; continue }
    $rm = "$w\fused_${tag}_rmax.onnx"; $pf = "$w\fused_${tag}_rmax_pf.onnx"; $tree = "$w\fused_${tag}_rmax_pf_c${K}.onnx"; $raw = "$w\fused_${tag}_rmax_pf_c${K}r.onnx"
    if (-not (Test-Path $rm)) { & $py -I -W ignore @@ROOT_WIN@@\export\rewrite_knn_reduce.py $fused $rm 2>&1 | Out-Null }
    if (-not (Test-Path $pf)) { & $py -I -W ignore @@ROOT_WIN@@\export\rewrite_proj_first.py $rm $pf 2>&1 | Out-Null }
    if ($K -eq 0) { $raw = $pf }
    else {
      if (-not (Test-Path $tree)) { & $py -I -W ignore @@ROOT_WIN@@\export\rewrite_max_tree.py $pf $tree $K conv 2>&1 | Out-Null }
      if (-not (Test-Path $raw)) { & $py -I -W ignore @@ROOT_WIN@@\export\rewrite_raw_out.py $tree $raw 2>&1 | Out-Null }
    }
    if (-not (Test-Path $raw)) { Write-Output "$c seed ${seed}: graph rewrite failed"; continue }
    $t0 = Get-Date
    $log = wsl -d Ubuntu -e $rp -I @@ROOT_WSL@@/rknn/convert_algo.py "$wsl/$(Split-Path $raw -Leaf)" "$wsl/${stem}_int8_${Algo}.rknn" int8 "$wsl/calib.txt" $Algo 2>&1
    if (Test-Path $out) { "$c,$seed,$tag" | Add-Content $csv; "${c}: converted ({0:N0} s, {1:N1} MB, tag $tag)" -f ((Get-Date) - $t0).TotalSeconds, ((Get-Item $out).Length / 1MB); $done = $true; break }
    Write-Output "$c seed ${seed}: CONVERSION FAILED -> " + (($log | Where-Object { $_ -and $_ -notmatch 'onnxruntime|device_discovery' } | Select-Object -Last 2) -join ' | ')
  }
  if (-not $done) { Write-Output "${c}: NO CONVERTIBLE SEED" }
}
