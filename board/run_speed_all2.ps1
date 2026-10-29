# Per-category speed on the board (short runs, frequencies pinned, temperature guard); seed tags come from a CSV.
# Usage: pwsh run_speed_all2.ps1 -Suffix _int8_normal.rknn -Label d384-int8-normal [-SeedCsv path] [-DefaultTag random768_c0.01] [-CategoryList "a,b"]
param([string]$Suffix, [string]$Label, [string]$SeedCsv = '', [string]$DefaultTag = 'random768_c0.01',
      [string]$CategoryList = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper')
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$csv = '@@ROOT_WIN@@\results\mvtec_speed.csv'
if (-not (Test-Path $csv)) { 'category,label,bank_m,core,npu_ms,post_ms,total_ms,fps,temp_end' | Set-Content $csv }
$tags = @{}
if ($SeedCsv -and (Test-Path $SeedCsv)) { Get-Content $SeedCsv | Select-Object -Skip 1 | ForEach-Object { $p = $_ -split ','; $tags[$p[0]] = $p[2] } }
# OpenSSH on Windows prints a noise line after the output, so only a real yes/no line counts
function Board-YesNo([string]$cmd) { $r = ssh @o $b $cmd 2>&1 | Where-Object { "$_" -match '^(yes|no)$' } | Select-Object -Last 1; "$r" }
scp @o @@ROOT_WIN@@\board\bench_full.py "${b}:npu_test/fused/" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  $tag = if ($tags.ContainsKey($c)) { $tags[$c] } else { $DefaultTag }
  $file = "fused_${tag}${Suffix}"
  if (Select-String -Path $csv -Pattern "^$c,$Label," -Quiet) { Write-Output "${c}: $Label already measured"; continue }
  if ((Board-YesNo "[ -f ~/npu_test/fused/$c/$file ] && echo yes || echo no") -ne 'yes') {
    if (-not (Test-Path "@@ROOT_WIN@@\work\${c}_256\$file")) { Write-Output "${c}: model missing ($file)"; continue }
    ssh @o $b "mkdir -p ~/npu_test/fused/$c/test" 2>&1 | Out-Null
    scp @o "@@ROOT_WIN@@\work\${c}_256\$file" "${b}:npu_test/fused/$c/" 2>&1 | Out-Null
    if ((Board-YesNo "[ -f ~/npu_test/fused/$c/test/good_000.png ] && echo yes || echo no") -ne 'yes') {
      scp @o "@@ROOT_WIN@@\work\${c}_256\test\good_000.png" "${b}:npu_test/fused/$c/test/" 2>&1 | Out-Null
    }
  }
  $r = ssh @o $b "cd ~/npu_test/fused && timeout 600 ~/venvs/py312/bin/python bench_full.py $c/$file $c/test/good_000.png 0_1_2 40 2>&1 | grep -E '^(npu_ms|post_ms|total_ms)|ABORT|failed|bad outputs'" 2>&1
  $t = $r | Out-String
  $npu = [regex]::Match($t, 'npu_ms\s+mean=\s*([\d.]+)').Groups[1].Value
  $post = [regex]::Match($t, 'post_ms\s+mean=\s*([\d.]+)').Groups[1].Value
  $tot = [regex]::Match($t, 'total_ms\s+mean=\s*([\d.]+)').Groups[1].Value
  $fps = [regex]::Match($t, 'fps=([\d.]+)').Groups[1].Value
  $temp = [regex]::Match($t, 'temp_end=([\d.]+)').Groups[1].Value
  if ($fps) { "$c,$Label,,0_1_2,$npu,$post,$tot,$fps,$temp" | Add-Content $csv; Write-Output "${c}: npu=${npu}ms post=${post}ms total=${tot}ms fps=${fps} temp=${temp}C" }
  else { Write-Output "${c}: FAILED -> $($t.Trim())" }
}
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
