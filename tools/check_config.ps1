# List the files that still contain an @@TOKEN@@ placeholder (tools/configure.ps1 has not been run, or it did not cover them).
param([switch]$Quiet)
$bs = [string][char]92
$top = Split-Path -Parent $PSScriptRoot
$names = 'configure.ps1', 'check_config.ps1'
$hits = Get-ChildItem -LiteralPath $top -Recurse -File |
  Where-Object { '.py', '.ps1', '.sh', '.c', '.h' -contains $_.Extension.ToLower() -and -not $_.FullName.Contains($bs + '.git' + $bs) -and $names -notcontains $_.Name } |
  Where-Object { Select-String -LiteralPath $_.FullName -Pattern '@@[A-Z_]+@@' -Quiet } |
  ForEach-Object { $_.FullName.Substring($top.Length + 1) }
if ($Quiet) { return $hits }
if ($hits) { Write-Output "placeholders left in $($hits.Count) files:"; $hits | ForEach-Object { "  $_" } } else { Write-Output 'no placeholders left' }
