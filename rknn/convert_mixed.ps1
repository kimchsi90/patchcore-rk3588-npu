# Convert fused graphs with the MIXED calibration set (150 images over all categories).
# Usage: pwsh convert_mixed.ps1 -Algo normal -CategoryList "grid,pill" [-SeedCsv path] [-DefaultTag random768_c0.01]
# Output: work\<cat>_256\fused_<tag>_int8_<algo>mix.rknn
param([string]$Algo, [string]$CategoryList, [string]$SeedCsv = '@@ROOT_WIN@@\results\head_seeds.csv', [string]$DefaultTag = 'random768_c0.01')
$py = '@@WSL_RKNN_PYTHON@@'
$tags = @{}
if (Test-Path $SeedCsv) { Get-Content $SeedCsv | Select-Object -Skip 1 | ForEach-Object { $p = $_ -split ','; $tags[$p[0]] = $p[2] } }
foreach ($c in ($CategoryList -split ',')) {
  $tag = if ($tags.ContainsKey($c)) { $tags[$c] } else { $DefaultTag }
  $w = "@@ROOT_WSL@@/work/${c}_256"
  $out = "$w/fused_${tag}_int8_${Algo}mix.rknn"
  $local = "@@ROOT_WIN@@\work\${c}_256\fused_${tag}_int8_${Algo}mix.rknn"
  if (Test-Path $local) { Write-Output "${c}: already exists"; continue }
  $t0 = Get-Date
  $log = wsl -d Ubuntu -e $py -I @@ROOT_WSL@@/rknn/convert_algo.py "$w/fused_$tag.onnx" $out int8 @@ROOT_WSL@@/work/mixed_calib/calib.txt $Algo 2>&1
  if (Test-Path $local) { "${c}: ok ({0:N0} s, {1:N1} MB)" -f ((Get-Date) - $t0).TotalSeconds, ((Get-Item $local).Length / 1MB) }
  else { "${c}: FAILED -> " + (($log | Where-Object { $_ -and $_ -notmatch 'onnxruntime|device_discovery' } | Select-Object -Last 3) -join ' | ') }
}
