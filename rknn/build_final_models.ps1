# Build the final models of the optimized configuration for several categories, each with the Conv split (K) that was fastest for it.
# Usage: pwsh rknn\build_final_models.ps1 [-CategoryList "bottle,cable,..."] [-Algo mmse|normal|kl_divergence] [-MaxParallel 4]
# Default: all 20 categories (MVTec AD and LOCO), algorithm mmse. The K of every category comes from reference_results\autotune_best.csv
# (the result of our own speed measurement); pf means no Conv split (-K 0). Measure your own board and replace the file if it differs.
# -Size 256 -KFile reference_results\autotune_best_256.csv builds the input 256 configuration (report section 8). Default: input 224.
# Needs: work\<cat>_<Size> for every category (export\prep_data.py or prep_loco.py), see README section 5.
# Per category the build takes about 40 to 55 minutes with mmse and about 35 seconds with normal. The models are written to
# work\<cat>_<Size>\ ; the file names are listed at the end.
param(
  [string]$CategoryList = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper,breakfast_box,juice_bottle,pushpins,screw_bag,splicing_connectors',
  [ValidateSet('normal', 'mmse', 'kl_divergence')][string]$Algo = 'mmse',
  [int]$MaxParallel = 4,
  [int]$Size = 224,
  [string]$KFile = (Join-Path (Split-Path -Parent $PSScriptRoot) 'reference_results\autotune_best.csv')
)
$ErrorActionPreference = 'Stop'
$top = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath $KFile)) { throw "K table not found: $KFile" }
$kOf = @{}
foreach ($r in Import-Csv $KFile) {
  if ($r.best -eq 'pf') { $kOf[$r.category] = 0 }
  elseif ($r.best -match '^k(\d+)$') { $kOf[$r.category] = [int]$Matches[1] }
  else { throw "cannot read K for $($r.category): $($r.best)" }
}
$groups = @{}
foreach ($c in ($CategoryList -split ',')) {
  if (-not $kOf.ContainsKey($c)) { throw "no K for category '$c' in $KFile" }
  if (-not $groups.ContainsKey($kOf[$c])) { $groups[$kOf[$c]] = @() }
  $groups[$kOf[$c]] += $c
}
foreach ($k in ($groups.Keys | Sort-Object)) {
  $list = $groups[$k] -join ','
  Write-Output "== K=$k : $list"
  & pwsh -NoProfile -File (Join-Path $PSScriptRoot 'build_category_model.ps1') -Ratio 0.01 -CategoryList $list -K $k -Algo $Algo -Size $Size -MaxParallel $MaxParallel
  if ($LASTEXITCODE -ne 0) { throw "build failed for K=$k" }
}
Write-Output '== models'
foreach ($c in ($CategoryList -split ',')) {
  $k = $kOf[$c]
  $pat = if ($k -eq 0) { "fused_*_rmax_pf_int8_$Algo.rknn" } else { "fused_*_rmax_pf_c${k}r_int8_$Algo.rknn" }
  Get-ChildItem -LiteralPath (Join-Path $top "work\${c}_$Size") -Filter $pat -ErrorAction SilentlyContinue | ForEach-Object { "{0,-22} {1,6:N1} MB  {2}" -f $c, ($_.Length / 1MB), $_.Name }
}
