# Terminates orphaned `ssh ... sftp` processes (left behind by scp.exe on Windows) that block the pipeline of the measurement scripts.
# A process counts as orphaned when it is older than 120 s and its parent process no longer exists.
# Usage: pwsh watchdog_ssh.ps1 [-Hours 12]. Log: results\watchdog_ssh.log
param([double]$Hours = 12)
$log = '@@ROOT_WIN@@\results\watchdog_ssh.log'
$end = (Get-Date).AddHours($Hours)
while ((Get-Date) -lt $end) {
  foreach ($p in Get-CimInstance Win32_Process -Filter "Name='ssh.exe'") {
    if ($p.CommandLine -notmatch 'sftp\s*$') { continue }
    $age = ((Get-Date) - $p.CreationDate).TotalSeconds
    if ($age -lt 120) { continue }
    if (Get-Process -Id $p.ParentProcessId -ErrorAction SilentlyContinue) { continue }
    $rc = (Invoke-CimMethod -InputObject $p -MethodName Terminate).ReturnValue
    "$(Get-Date -f 'MM-dd HH:mm:ss') terminated orphan sftp ssh pid=$($p.ProcessId) age=$([int]$age)s rc=$rc" | Add-Content $log
  }
  Start-Sleep -Seconds 30
}
