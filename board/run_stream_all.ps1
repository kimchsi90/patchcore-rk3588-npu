# Streaming throughput (separate processes, 2 workers per core, original-frame resize included) of a variant for several categories.
# Usage: pwsh run_stream_all.ps1 -Suffix _int8_normal.rknn -Label r18-256-normal -DirSuffix _256 -Size 256 -DefaultTag base384_c0.01 -CategoryList "a,b" [-Workers 2]
# Models must already be on the board (the accuracy run copies them). Appends to results\mvtec_stream.csv.
param([string]$Suffix, [string]$Label, [string]$DirSuffix, [int]$Size, [string]$DefaultTag, [string]$CategoryList, [string]$SeedCsv = '', [int]$Workers = 2, [int]$Batch = 1, [string]$Resize = 'pillow', [string]$Map = 'cv2', [string]$DataRoot = '@@ROOT_WIN@@\datasets\mvtec_ad', [switch]$RawMax)
# -RawMax: the model returns [t_0 .. t_n, xproj] (export/rewrite_raw_out.py) and the host takes the channel maximum
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$b = '@@BOARD@@'
$bd = if ($DirSuffix -eq '_256') { 'fused' } else { "fused$DirSuffix" }
$csv = '@@ROOT_WIN@@\results\mvtec_stream.csv'
if (-not (Test-Path $csv)) { 'category,label,model,workers_per_core,nopost,fps,ms_per_frame,temp' | Set-Content $csv }
$tags = @{}
if ($SeedCsv -and (Test-Path $SeedCsv)) { Get-Content $SeedCsv | Select-Object -Skip 1 | ForEach-Object { $p = $_ -split ','; $tags[$p[0]] = $p[2] } }
# OpenSSH on Windows prints a noise line after the output, so only a real yes/no line counts
function Board-YesNo([string]$cmd) { $r = ssh @o $b $cmd 2>&1 | Where-Object { "$_" -match '^(yes|no)$' } | Select-Object -Last 1; "$r" }
scp @o @@ROOT_WIN@@\board\bench_stream.py "${b}:npu_test/$bd/" 2>&1 | Out-Null
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh perf" 2>&1 | Out-Null
# the fan is part of the measurement environment; do not rely on an earlier script having left it on
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/fan.sh on" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  $tag = if ($tags.ContainsKey($c)) { $tags[$c] } else { $DefaultTag }
  $file = "fused_${tag}${Suffix}"
  if (Select-String -Path $csv -Pattern "^$c,$Label," -Quiet) { Write-Output "${c}: $Label already measured"; continue }
  if ((Board-YesNo "[ -f ~/npu_test/$bd/$c/$file ] && echo yes || echo no") -ne 'yes') { Write-Output "${c}: model not on board ($bd/$c/$file)"; continue }
  scp @o "$DataRoot\$c\test\good\000.png" "${b}:npu_test/$bd/$c/orig_good_000.png" 2>&1 | Out-Null
  $rawEnv = if ($RawMax) { 'RAWMAX=1 ' } else { '' }
  $r = ssh @o $b "cd ~/npu_test/$bd && ${rawEnv}RESIZE=$Resize MAP=$Map BATCH=$Batch timeout 600 ~/venvs/py312/bin/python bench_stream.py $c/$file $c/orig_good_000.png $Size $Workers 2>&1 | grep -E '^procs=|ABORT|ERROR|Traceback'" 2>&1
  $line = ($r | Where-Object { $_ -match 'procs=|ABORT|ERROR|Traceback' } | Select-Object -First 1)
  $m = [regex]::Match("$line", 'fps=\s*([\d.]+) ms_per_frame_per_proc=\s*([\d.]+) temp=([\d.]+)C')
  if ($m.Success) {
    "$c,$Label,$file,$Workers,False,$($m.Groups[1].Value),$($m.Groups[2].Value),$($m.Groups[3].Value)" | Add-Content $csv
    Write-Output ("{0,-11} fps={1,6} ({2} ms/frame/proc) temp={3}C" -f $c, $m.Groups[1].Value, $m.Groups[2].Value, $m.Groups[3].Value)
  } else { Write-Output "${c}: FAILED -> $line" }
}
"unused" | ssh @o $b "sudo -S -p '' bash ~/npu_test/npu_perf.sh restore" 2>&1 | Out-Null
