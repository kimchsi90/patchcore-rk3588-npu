# Run bench_stream.py for several settings on one model (frequencies pinned, restored at the end).
# Usage: pwsh run_stream_matrix.ps1 -Category bottle -ModelFile fused_random768_c0.01_int8_mmse.rknn [-Size 256] [-Label name]
param([string]$Category, [string]$ModelFile, [int]$Size = 256, [string]$Label = '', [switch]$Quick)
# -Quick: only 2 workers per core (the setting that saturated the NPU), with post-processing
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$b = '@@BOARD@@'
$csv = '@@ROOT_WIN@@\results\mvtec_stream.csv'
if (-not (Test-Path $csv)) { 'category,label,model,workers_per_core,nopost,fps,ms_per_frame,temp' | Set-Content $csv }
scp @o @@ROOT_WIN@@\board\bench_stream.py "${b}:npu_test/fused/" 2>&1 | Out-Null
$orig = "@@ROOT_WIN@@\datasets\mvtec_ad\$Category\test\good\000.png"
scp @o $orig "${b}:npu_test/fused/$Category/orig_good_000.png" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
$cfgs = if ($Quick) { @(,@(2,'')) } else { @(@(1,''), @(2,''), @(3,''), @(1,'nopost'), @(2,'nopost')) }
foreach ($cfg in $cfgs) {
  $k = $cfg[0]; $np = $cfg[1]
  $r = ssh @o $b "cd ~/npu_test/fused && python3 bench_stream.py $Category/$ModelFile $Category/orig_good_000.png $Size $k $np 2>&1 | grep -E '^procs=|ABORT|ERROR|Traceback'" 2>&1
  $line = ($r | Where-Object { $_ -match 'procs=|ABORT|ERROR|Traceback' } | Select-Object -First 1)
  $m = [regex]::Match("$line", 'fps=\s*([\d.]+) ms_per_frame_per_proc=\s*([\d.]+) temp=([\d.]+)C')
  if ($m.Success) {
    "$Category,$Label,$ModelFile,$k,$($np -eq 'nopost'),$($m.Groups[1].Value),$($m.Groups[2].Value),$($m.Groups[3].Value)" | Add-Content $csv
    Write-Output ("{0,-10} {1,-26} per_core={2} {3,-7} fps={4,6} ({5} ms/frame/proc) temp={6}C" -f $Category, $Label, $k, $np, $m.Groups[1].Value, $m.Groups[2].Value, $m.Groups[3].Value)
  } else { Write-Output "$Category per_core=$k ${np}: FAILED -> $line" }
}
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
