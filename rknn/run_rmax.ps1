# Build the ReduceMax variant (export/rewrite_knn_reduce.py) of the fused models and convert it to INT8.
# Usage: pwsh run_rmax.ps1 -Algo normal|mmse -CategoryList "a,b" [-DirSuffix _224] [-MaxParallel 5]
# Input : work\<cat><DirSuffix>\fused_<tag>.onnx   (tag from results\head_seeds_random384_224.csv, default random384_c0.01)
# Output: work\<cat><DirSuffix>\fused_<tag>_rmax_int8_<Algo>.rknn
param([string]$Algo = 'normal', [string]$CategoryList, [string]$DirSuffix = '_224', [int]$MaxParallel = 5, [switch]$Child, [string]$Variant = 'rmax')
# -Variant pf additionally moves the 1x1 projection in front of the layer3 upsample (export/rewrite_proj_first.py), output name ..._rmax_pf_int8_<Algo>.rknn
$py = '@@PC_PYTHON@@'
$rp = '@@WSL_RKNN_PYTHON@@'
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
$cats = $CategoryList -split ','
if ($Algo -eq 'mmse' -and -not $Child -and $cats.Count -gt 1) {
  $running = @()
  foreach ($c in $cats) {
    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $MaxParallel) { Start-Sleep -Seconds 30 }
    $running += Start-Process pwsh -ArgumentList '-NoProfile', '-File', $PSCommandPath, '-Algo', $Algo, '-CategoryList', $c, '-DirSuffix', $DirSuffix, '-Variant', $Variant, '-Child' -WindowStyle Hidden -PassThru -RedirectStandardOutput "@@ROOT_WIN@@\work\rmax_${Algo}_$c.log"
    Write-Output "$(Get-Date -f T) started rmax mmse $c"
    Start-Sleep -Seconds 20
  }
  $running | Wait-Process
  return
}
foreach ($c in $cats) {
  $tag = 'random384_c0.01'
  $row = Select-String -Path $seeds -Pattern "^$c," | Select-Object -First 1
  if ($row) { $tag = ($row.Line -split ',')[2] }
  $w = "@@ROOT_WIN@@\work\${c}${DirSuffix}"
  $src = "$w\fused_$tag.onnx"; $dst = "$w\fused_${tag}_rmax.onnx"
  $sfx = if ($Variant -eq 'pf') { '_pf' } else { '' }
  $out = "$w\fused_${tag}_rmax${sfx}_int8_${Algo}.rknn"
  if (Test-Path $out) { Write-Output "${c}: already converted"; continue }
  if (-not (Test-Path $src)) { Write-Output "${c}: source missing ($src)"; continue }
  if (-not (Test-Path $dst)) { & $py -I -W ignore @@ROOT_WIN@@\export\rewrite_knn_reduce.py $src $dst 2>&1 | Out-Null }
  if (-not (Test-Path $dst)) { Write-Output "${c}: rewrite failed"; continue }
  if ($Variant -eq 'pf') {
    $pf = "$w\fused_${tag}_rmax_pf.onnx"
    if (-not (Test-Path $pf)) { & $py -I -W ignore @@ROOT_WIN@@\export\rewrite_proj_first.py $dst $pf 2>&1 | Out-Null }
    if (-not (Test-Path $pf)) { Write-Output "${c}: projection-first rewrite failed"; continue }
  }
  $wsl = "@@ROOT_WSL@@/work/${c}${DirSuffix}"
  $t0 = Get-Date
  $log = wsl -d Ubuntu -e $rp -I @@ROOT_WSL@@/rknn/convert_algo.py "$wsl/fused_${tag}_rmax${sfx}.onnx" "$wsl/fused_${tag}_rmax${sfx}_int8_${Algo}.rknn" int8 "$wsl/calib.txt" $Algo 2>&1
  if (Test-Path $out) { "${c}: converted ({0:N0} s, tag $tag)" -f ((Get-Date) - $t0).TotalSeconds }
  else { "${c}: CONVERSION FAILED -> " + (($log | Where-Object { $_ -and $_ -notmatch 'onnxruntime|device_discovery' } | Select-Object -Last 3) -join ' | ') }
}
