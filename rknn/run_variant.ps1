# Build, compile-probe and convert the fused graphs of one variant (backbone / input size / head) for several categories.
# Usage: pwsh run_variant.ps1 -Method random -Dim 384 -DirSuffix _224 -Size 224 -BackboneOnnx <path> -Algo normal -CategoryList "a,b,..."
# Seeds that compile are recorded in results\head_seeds_<Method><Dim><DirSuffix>.csv (category,seed,tag).
# Output: work\<cat><DirSuffix>\fused_<tag>_int8_<Algo>.rknn
param([string]$Method, [int]$Dim, [string]$DirSuffix, [int]$Size, [string]$BackboneOnnx, [string]$Algo = 'normal', [string]$CategoryList, [double]$Ratio = 0.01)
$py = '@@PC_PYTHON@@'
$rp = '@@WSL_RKNN_PYTHON@@'
$ratioName = if ($Ratio -eq 0.01) { '' } else { "_r$Ratio" }   # keeps the file names of the default 1% variants unchanged
$csv = "@@ROOT_WIN@@\results\head_seeds_${Method}${Dim}${DirSuffix}${ratioName}.csv"
if (-not (Test-Path $csv)) { 'category,seed,tag' | Set-Content $csv }
$env:NPU_SIZE = "$Size"; $env:NPU_DIR_SUFFIX = $DirSuffix; $env:NPU_BACKBONE_ONNX = $BackboneOnnx
foreach ($c in ($CategoryList -split ',')) {
  $row = Select-String -Path $csv -Pattern "^$c," | Select-Object -First 1
  $tag = $null
  if ($row) { $tag = ($row.Line -split ',')[2] }
  else {
    foreach ($seed in 1..8) {
      $suffix = if ($seed -eq 1) { '' } else { "_s$seed" }
      $t = "${Method}${Dim}_c${Ratio}$suffix"
      $fused = "@@ROOT_WIN@@\work\${c}${DirSuffix}\fused_$t.onnx"
      if (-not (Test-Path $fused)) {
        $env:HEAD_SEED = "$seed"
        & $py -W ignore @@ROOT_WIN@@\export\make_knn_head.py $Dim $Ratio $Method $c 2>&1 | Out-Null
        Remove-Item Env:\HEAD_SEED
        & $py -I -W ignore @@ROOT_WIN@@\export\make_fused.py $t $c 2>&1 | Out-Null
      }
      if (-not (Test-Path $fused)) { Write-Output "$c seed ${seed}: fused onnx missing"; continue }
      $r = wsl -d Ubuntu -e bash @@ROOT_WSL@@/rknn/compile_check.sh "@@ROOT_WSL@@/work/${c}${DirSuffix}/fused_$t.onnx" 2>&1 | Select-String 'OK|FAILED' | Select-Object -First 1
      Write-Output "$c seed ${seed}: $($r.Line.Trim())"
      if ($r.Line -match '^OK') { "$c,$seed,$t" | Add-Content $csv; $tag = $t; break }
    }
  }
  if (-not $tag) { Write-Output "${c}: NO COMPILABLE SEED"; continue }
  $w = "@@ROOT_WSL@@/work/${c}${DirSuffix}"
  $out = "$w/fused_${tag}_int8_${Algo}.rknn"
  $local = "@@ROOT_WIN@@\work\${c}${DirSuffix}\fused_${tag}_int8_${Algo}.rknn"
  if (Test-Path $local) { Write-Output "${c}: already converted"; continue }
  $t0 = Get-Date
  $log = wsl -d Ubuntu -e $rp -I @@ROOT_WSL@@/rknn/convert_algo.py "$w/fused_$tag.onnx" $out int8 "$w/calib.txt" $Algo 2>&1
  if (Test-Path $local) { "${c}: converted ({0:N0} s, {1:N1} MB)" -f ((Get-Date) - $t0).TotalSeconds, ((Get-Item $local).Length / 1MB) }
  else { "${c}: CONVERSION FAILED -> " + (($log | Where-Object { $_ -and $_ -notmatch 'onnxruntime|device_discovery' } | Select-Object -Last 3) -join ' | ') }
}
