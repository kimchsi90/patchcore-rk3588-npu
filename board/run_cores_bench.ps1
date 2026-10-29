# Throughput of the final fused mmse models: one worker on all cores vs three workers (one per core),
# with the AREA/LINEAR resize of a stored original frame included. Frequencies pinned, temperature guard in bench_cores.py.
# Usage: pwsh run_cores_bench.ps1 -CategoryList "toothbrush,bottle" [-Suffix _int8_mmse.rknn] [-SeedCsv path]
param([string]$CategoryList, [string]$Suffix = '_int8_mmse.rknn', [string]$SeedCsv = '@@ROOT_WIN@@\results\head_seeds.csv', [string]$DefaultTag = 'random768_c0.01')
$ssh = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'
$b = '@@BOARD@@'
$csv = '@@ROOT_WIN@@\results\mvtec_throughput.csv'
if (-not (Test-Path $csv)) { 'category,config,resize,fps,compute_ms_per_frame,temp' | Set-Content $csv }
$tags = @{}
if (Test-Path $SeedCsv) { Get-Content $SeedCsv | Select-Object -Skip 1 | ForEach-Object { $p = $_ -split ','; $tags[$p[0]] = $p[2] } }
Invoke-Expression "scp $ssh @@ROOT_WIN@@\board\bench_cores.py ${b}:npu_test/fused/" 2>&1 | Out-Null
"unused" | ssh $ssh.Split(' ') $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  $tag = if ($tags.ContainsKey($c)) { $tags[$c] } else { $DefaultTag }
  $file = "fused_${tag}${Suffix}"
  $orig = "@@ROOT_WIN@@\datasets\mvtec_ad\$c\test\good\000.png"
  if (-not (Test-Path $orig)) { Write-Output "${c}: original frame missing"; continue }
  scp $ssh.Split(' ') $orig "${b}:npu_test/fused/$c/orig_good_000.png" 2>&1 | Out-Null
  $o = ssh $ssh.Split(' ') $b "cd ~/npu_test/fused && python3 bench_cores.py $c/$file $c/orig_good_000.png 256 2>&1 | grep -E 'fps=|ABORT|failed|cannot|Error'" 2>&1
  foreach ($line in $o) {
    $m = [regex]::Match($line, '^(.*?)\s+resize=(\w+)\s+fps=\s*([\d.]+)\s+compute_ms_per_frame=\s*([\d.]+)\s+temp=([\d.]+)C')
    if ($m.Success) {
      "$c,$($m.Groups[1].Value.Trim()),$($m.Groups[2].Value),$($m.Groups[3].Value),$($m.Groups[4].Value),$($m.Groups[5].Value)" | Add-Content $csv
      Write-Output ("{0,-11} {1,-24} resize={2,-6} fps={3,6} compute={4,5} ms temp={5}C" -f $c, $m.Groups[1].Value.Trim(), $m.Groups[2].Value, $m.Groups[3].Value, $m.Groups[4].Value, $m.Groups[5].Value)
    } elseif ($line -match 'ABORT|failed|cannot|Error') { Write-Output "${c}: $line" }
  }
}
"unused" | ssh $ssh.Split(' ') $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
