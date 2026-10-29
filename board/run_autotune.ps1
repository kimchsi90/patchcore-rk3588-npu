# Per category, measure the stream FPS of the kNN head variants (the rmax_pf graph with the ReduceMax inside, and the hybrid heads with K = 100000 / 1100 / 550 / 275 / 420)
# and write every measurement to results\autotune.csv. The fastest variant per category is chosen from this file (make_autotune_table.py).
# Usage: pwsh run_autotune.ps1 -CategoryList "a,b" [-Rounds 2] [-Variants "pf,k100000,k1100,k550,k275,k420"]
param([string]$CategoryList, [int]$Rounds = 2, [string]$Variants = 'pf,k100000,k1100,k550,k275,k420', [string]$DirSuffix = '_224')
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
$csv = '@@ROOT_WIN@@\results\autotune.csv'
if (-not (Test-Path $csv)) { 'category,variant,round,fps' | Set-Content $csv }
$tags = @{}; Get-Content $seeds | Select-Object -Skip 1 | ForEach-Object { $p = $_ -split ','; $tags[$p[0]] = $p[2] }
$rt = ssh @o $b 'for p in /usr/lib/librknnrt.so /usr/lib/librknn_api.so /usr/lib/aarch64-linux-gnu/librknnrt.so; do readlink -f $p; done | sort -u' 2>&1 | Where-Object { "$_" -match 'librknn' }
if (@($rt).Count -ne 1 -or "$rt" -notmatch '2\.5\.0') { Write-Output "ABORT: runtime links do not resolve to 2.5.0: $($rt -join ' ')"; return }
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/fan.sh on" 2>&1 | Out-Null
scp @o @@ROOT_WIN@@\board\bench_stream.py "${b}:npu_test/fused_224/" 2>&1 | Out-Null
ssh @o $b 'sed -i "s/\r$//" ~/npu_test/fused_224/bench_stream.py' 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  $tag = if ($tags.ContainsKey($c)) { $tags[$c] } else { 'random384_c0.01' }
  $w = "@@ROOT_WIN@@\work\${c}${DirSuffix}"
  # model file of every variant: pf is the graph with the ReduceMax inside, kN the hybrid head with threshold N
  $files = @{}
  foreach ($v in ($Variants -split ',')) {
    $files[$v] = if ($v -eq 'pf') { "fused_${tag}_rmax_pf_int8_normal.rknn" } else { "fused_${tag}_rmax_pf_c$($v.Substring(1))r_int8_normal.rknn" }
    if (-not (Test-Path "$w\$($files[$v])")) { Write-Output "${c} ${v}: model missing"; continue }
    if ((ssh @o $b "[ -f ~/npu_test/fused_224/$c/$($files[$v]) ] && echo yes || echo no" 2>&1 | Where-Object { "$_" -match '^(yes|no)$' } | Select-Object -Last 1) -ne 'yes') {
      scp @o "$w\$($files[$v])" "${b}:npu_test/fused_224/$c/" 2>&1 | Out-Null
    }
  }
  for ($r = 1; $r -le $Rounds; $r++) {
    foreach ($v in ($Variants -split ',')) {
      if (-not (Test-Path "$w\$($files[$v])")) { continue }
      $rawEnv = if ($v -eq 'pf') { '' } else { 'RAWMAX=1 ' }
      $line = ssh @o $b "cd ~/npu_test/fused_224 && ${rawEnv}RESIZE=pillow MAP=cv2 timeout 300 ~/venvs/py312/bin/python bench_stream.py $c/$($files[$v]) $c/orig_good_000.png 224 2 2>&1 | grep -E '^procs=|ABORT|ERROR|Traceback'" 2>&1 | Where-Object { "$_" -match 'procs=|ABORT|ERROR|Traceback' } | Select-Object -First 1
      $m = [regex]::Match("$line", 'fps=\s*([\d.]+)')
      if ($m.Success) { "$c,$v,$r,$($m.Groups[1].Value)" | Add-Content $csv; Write-Output "$c $v r$r fps=$($m.Groups[1].Value)" }
      else { Write-Output "${c} ${v} r${r}: FAILED -> $line" }
    }
  }
}
