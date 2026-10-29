# Build, compile-probe and convert (INT8 normal) the fused graphs of a given projection dimension for several categories.
# Usage: pwsh run_dim_pipeline.ps1 -Dim 384 -CategoryList "bottle,cable,..."
# Writes results\head_seeds_<Dim>.csv (category,seed,tag) and work\<cat>_256\fused_<tag>_int8_normal.rknn
param([int]$Dim, [string]$CategoryList)
$py = '@@PC_PYTHON@@'
$csv = "@@ROOT_WIN@@\results\head_seeds_$Dim.csv"
if (-not (Test-Path $csv)) { 'category,seed,tag' | Set-Content $csv }
foreach ($c in ($CategoryList -split ',')) {
  $row = Select-String -Path $csv -Pattern "^$c," | Select-Object -First 1
  $tag = $null
  if ($row) { $tag = ($row.Line -split ',')[2] }
  else {
    foreach ($seed in 1..8) {
      $suffix = if ($seed -eq 1) { '' } else { "_s$seed" }
      $t = "random${Dim}_c0.01$suffix"
      $fused = "@@ROOT_WIN@@\work\${c}_256\fused_$t.onnx"
      if (-not (Test-Path $fused)) {
        $env:HEAD_SEED = "$seed"
        & $py -W ignore @@ROOT_WIN@@\export\make_knn_head.py $Dim 0.01 random $c 2>&1 | Out-Null
        Remove-Item Env:\HEAD_SEED
        & $py -I -W ignore @@ROOT_WIN@@\export\make_fused.py $t $c 2>&1 | Out-Null
      }
      if (-not (Test-Path $fused)) { Write-Output "$c seed ${seed}: fused onnx missing"; continue }
      $r = wsl -d Ubuntu -e bash @@ROOT_WSL@@/rknn/compile_check.sh "@@ROOT_WSL@@/work/${c}_256/fused_$t.onnx" 2>&1 | Select-String 'OK|FAILED' | Select-Object -First 1
      Write-Output "$c seed ${seed}: $($r.Line.Trim())"
      if ($r.Line -match '^OK') { "$c,$seed,$t" | Add-Content $csv; $tag = $t; break }
    }
  }
  if (-not $tag) { Write-Output "${c}: NO COMPILABLE SEED"; continue }
  pwsh -NoProfile -File @@ROOT_WIN@@\rknn\convert_fused_all.ps1 $tag 'int8' 'normal' $c
}
