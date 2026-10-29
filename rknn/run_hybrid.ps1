# Hybrid kNN head: rmax_pf graph with the bank conv split into 2^L convs + Max tree on the NPU (export/rewrite_max_tree.py, conv mode),
# the graph returns the tree end tensors and xproj, the host takes the last channel maximum (export/rewrite_raw_out.py).
# Usage: pwsh run_hybrid.ps1 -Algo normal|mmse -CategoryList "a,b" [-K 420] [-DirSuffix _224] [-MaxParallel 5]
# Input : work\<cat><DirSuffix>\fused_<tag>_rmax_pf.onnx   (made by rknn\run_rmax.ps1 -Variant pf)
# Output: work\<cat><DirSuffix>\fused_<tag>_rmax_pf_c<K>r_int8_<Algo>.rknn
param([string]$Algo = 'normal', [string]$CategoryList, [int]$K = 420, [string]$DirSuffix = '_224', [int]$MaxParallel = 5, [switch]$Child)
$py = '@@PC_PYTHON@@'
$rp = '@@WSL_RKNN_PYTHON@@'
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
$cats = $CategoryList -split ','
if ($Algo -eq 'mmse' -and -not $Child -and $cats.Count -gt 1) {
  $running = @()
  foreach ($c in $cats) {
    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $MaxParallel) { Start-Sleep -Seconds 30 }
    $running += Start-Process pwsh -ArgumentList '-NoProfile', '-File', $PSCommandPath, '-Algo', $Algo, '-CategoryList', $c, '-K', $K, '-DirSuffix', $DirSuffix, '-Child' -WindowStyle Hidden -PassThru -RedirectStandardOutput "@@ROOT_WIN@@\work\hybrid_c${K}_${Algo}_$c.log"
    Write-Output "$(Get-Date -f T) started hybrid c$K mmse $c"
    Start-Sleep -Seconds 20
  }
  $running | Wait-Process
  return
}
foreach ($c in $cats) {
  $tag = 'random384_c0.01'
  $row = Select-String -Path $seeds -Pattern "^$c," | Select-Object -First 1
  if ($row) { $tag = ($row.Line -split ',')[2] }
  $w = "@@ROOT_WIN@@\work\${c}${DirSuffix}"; $wsl = "@@ROOT_WSL@@/work/${c}${DirSuffix}"
  $src = "$w\fused_${tag}_rmax_pf.onnx"
  $tree = "$w\fused_${tag}_rmax_pf_c${K}.onnx"; $raw = "$w\fused_${tag}_rmax_pf_c${K}r.onnx"
  $out = "$w\fused_${tag}_rmax_pf_c${K}r_int8_${Algo}.rknn"
  if (Test-Path $out) { Write-Output "${c}: already converted"; continue }
  if (-not (Test-Path $src)) { Write-Output "${c}: source missing ($src)"; continue }
  if (-not (Test-Path $tree)) { & $py -I -W ignore @@ROOT_WIN@@\export\rewrite_max_tree.py $src $tree $K conv 2>&1 | Out-Null }
  if (-not (Test-Path $tree)) { Write-Output "${c}: max tree rewrite failed"; continue }
  if (-not (Test-Path $raw)) { & $py -I -W ignore @@ROOT_WIN@@\export\rewrite_raw_out.py $tree $raw 2>&1 | Out-Null }
  if (-not (Test-Path $raw)) { Write-Output "${c}: raw output rewrite failed"; continue }
  $t0 = Get-Date
  $log = wsl -d Ubuntu -e $rp -I @@ROOT_WSL@@/rknn/convert_algo.py "$wsl/fused_${tag}_rmax_pf_c${K}r.onnx" "$wsl/fused_${tag}_rmax_pf_c${K}r_int8_${Algo}.rknn" int8 "$wsl/calib.txt" $Algo 2>&1
  if (Test-Path $out) { "${c}: converted ({0:N0} s, tag $tag)" -f ((Get-Date) - $t0).TotalSeconds }
  else { "${c}: CONVERSION FAILED -> " + (($log | Where-Object { $_ -and $_ -notmatch 'onnxruntime|device_discovery' } | Select-Object -Last 3) -join ' | ') }
}
