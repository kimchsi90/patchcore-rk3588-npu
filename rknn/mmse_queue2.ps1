# mmse conversions for several variants/categories without exhausting memory (reuses run_variant.ps1 for each job).
# Usage: pwsh mmse_queue2.ps1 -Jobs "r18:bottle,r18:cable,w224:bottle,..." [-MaxRunning 5] [-MinFreeMB 6000] [-MinWinFreeMB 8000]
param([string]$Jobs, [int]$MaxRunning = 5, [int]$MinFreeMB = 6000, [int]$MinWinFreeMB = 8000)
$variants = @{
  'r18'  = @{ Method = 'base';   Dim = 384; DirSuffix = '_256'; Size = 256; Onnx = '@@ROOT_WIN@@\work\backbones\resnet18_256.onnx' }
  'w224' = @{ Method = 'random'; Dim = 384; DirSuffix = '_224'; Size = 224; Onnx = '@@ROOT_WIN@@\work\backbones\wide_resnet50_2_224.onnx' }
}
# count the real python workers inside WSL (wsl.exe wrapper processes would double count)
function Running-Mmse { [int](wsl -d Ubuntu -e bash -c "pgrep -fc 'bin/python.*convert_algo[.]py.*mmse'") }
function Free-Mb { $l = wsl -d Ubuntu -e cat /proc/meminfo | Select-String '^MemAvailable:'; [int]([regex]::Match($l.Line, '\d+').Value / 1024) }
function Win-Free-Mb { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024) }
foreach ($job in ($Jobs -split ',')) {
  $v, $c = $job -split ':'
  $cfg = $variants[$v]
  if (-not $cfg) { Write-Output "unknown variant '$v'"; continue }
  $seedCsv = "@@ROOT_WIN@@\results\head_seeds_$($cfg.Method)$($cfg.Dim)$($cfg.DirSuffix).csv"
  $tag = "$($cfg.Method)$($cfg.Dim)_c0.01"
  if (Test-Path $seedCsv) { $row = Select-String -Path $seedCsv -Pattern "^$c," | Select-Object -First 1; if ($row) { $tag = ($row.Line -split ',')[2] } }
  $out = "@@ROOT_WIN@@\work\${c}$($cfg.DirSuffix)\fused_${tag}_int8_mmse.rknn"
  if (Test-Path $out) { Write-Output "$(Get-Date -f T) ${job}: already built"; continue }
  while ((Running-Mmse) -ge $MaxRunning -or (Free-Mb) -lt $MinFreeMB -or (Win-Free-Mb) -lt $MinWinFreeMB) { Start-Sleep -Seconds 60 }
  Start-Process pwsh -ArgumentList '-NoProfile', '-File', '@@ROOT_WIN@@\rknn\run_variant.ps1', '-Method', $cfg.Method, '-Dim', $cfg.Dim,
    '-DirSuffix', $cfg.DirSuffix, '-Size', $cfg.Size, '-BackboneOnnx', $cfg.Onnx, '-Algo', 'mmse', '-CategoryList', $c -WindowStyle Hidden `
    -RedirectStandardOutput "@@ROOT_WIN@@\work\mmse_${v}_$c.log"
  Write-Output "$(Get-Date -f T) started mmse $job ($tag); python workers=$(Running-Mmse) free WSL=$(Free-Mb) MB win=$(Win-Free-Mb) MB"
  Start-Sleep -Seconds 120   # the job first runs a compile probe (about 1 min) before the mmse worker appears
}
Write-Output "$(Get-Date -f T) all queued"
