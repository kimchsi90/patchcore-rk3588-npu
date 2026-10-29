# For each category, find a random-projection seed whose fused graph compiles with the RKNN toolkit (fp16 probe).
# The compiler crashes (SIGFPE) for some weight combinations; a different seed changes the weights, not the accuracy.
# Usage: pwsh find_compilable_seed.ps1 "cat1,cat2,..."   -> appends category,seed to results\head_seeds.csv
param([string]$CategoryList)
$py = '@@PC_PYTHON@@'
$csv = '@@ROOT_WIN@@\results\head_seeds.csv'
if (-not (Test-Path $csv)) { 'category,seed,tag' | Set-Content $csv }
foreach ($c in ($CategoryList -split ',')) {
  if (Select-String -Path $csv -Pattern "^$c," -Quiet) { Write-Output "${c}: already selected"; continue }
  $found = $false
  foreach ($seed in 1..6) {
    $suffix = if ($seed -eq 1) { '' } else { "_s$seed" }
    $tag = "random768_c0.01$suffix"
    $fused = "@@ROOT_WIN@@\work\${c}_256\fused_$tag.onnx"
    if (-not (Test-Path $fused)) {
      $env:HEAD_SEED = "$seed"
      & $py -W ignore @@ROOT_WIN@@\export\make_knn_head.py 768 0.01 random $c 2>&1 | Out-Null
      Remove-Item Env:\HEAD_SEED
      & $py -I -W ignore @@ROOT_WIN@@\export\make_fused.py $tag $c 2>&1 | Out-Null
    }
    if (-not (Test-Path $fused)) { Write-Output "${c} seed ${seed}: fused onnx missing"; continue }
    $r = wsl -d Ubuntu -e bash @@ROOT_WSL@@/rknn/compile_check.sh "@@ROOT_WSL@@/work/${c}_256/fused_$tag.onnx" 2>&1 | Select-String 'OK|FAILED' | Select-Object -First 1
    Write-Output "${c} seed ${seed}: $($r.Line.Trim())"
    if ($r.Line -match '^OK') { "$c,$seed,$tag" | Add-Content $csv; $found = $true; break }
  }
  if (-not $found) { Write-Output "${c}: NO COMPILABLE SEED in 1..6" }
}
