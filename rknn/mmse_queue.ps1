# Start mmse conversions of fused graphs without exhausting WSL memory.
# A job starts when fewer than $MaxRunning mmse conversions are running and at least $MinFreeMB of WSL memory is available.
# Usage: pwsh mmse_queue.ps1 "cat1,cat2,..."   (seed tag is looked up in results\head_seeds.csv, default seed 1)
param([string]$CategoryList, [int]$MaxRunning = 8, [int]$MinFreeMB = 8000, [int]$MinWinFreeMB = 8000)
function Win-Free-Mb { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024) }
$tags = @{}
Get-Content @@ROOT_WIN@@\results\head_seeds.csv | Select-Object -Skip 1 | ForEach-Object { $p = $_ -split ','; $tags[$p[0]] = $p[2] }
# count the real python workers inside WSL (counting wsl.exe processes double counts: wrapper + worker per conversion)
function Running-Mmse { [int](wsl -d Ubuntu -e bash -c "pgrep -fc 'bin/python.*convert_algo[.]py.*mmse'") }
function Free-Mb { $l = wsl -d Ubuntu -e cat /proc/meminfo | Select-String '^MemAvailable:'; [int]([regex]::Match($l.Line, '\d+').Value / 1024) }
foreach ($c in ($CategoryList -split ',')) {
  $tag = if ($tags.ContainsKey($c)) { $tags[$c] } else { 'random768_c0.01' }
  $out = "@@ROOT_WIN@@\work\${c}_256\fused_${tag}_int8_mmse.rknn"
  if (Test-Path $out) { Write-Output "$(Get-Date -f T) ${c}: already built"; continue }
  # the WSL VM takes its memory from Windows, so Windows free memory must stay above the limit too
  while ((Running-Mmse) -ge $MaxRunning -or (Free-Mb) -lt $MinFreeMB -or (Win-Free-Mb) -lt $MinWinFreeMB) { Start-Sleep -Seconds 60 }
  Start-Process pwsh -ArgumentList '-NoProfile', '-File', '@@ROOT_WIN@@\rknn\convert_one.ps1', $tag, 'int8', 'mmse', $c -WindowStyle Hidden `
    -RedirectStandardOutput "@@ROOT_WIN@@\work\mmse_$c.log"
  Write-Output "$(Get-Date -f T) started mmse for $c ($tag); running=$(Running-Mmse) free=$(Free-Mb) MB"
  Start-Sleep -Seconds 90   # let the new process allocate before the next check
}
Write-Output "$(Get-Date -f T) all queued"

