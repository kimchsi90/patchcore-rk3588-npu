# Sequential GPU chain: wait for the running sweep, then the remaining fp32 sweeps, then the anomalib baselines.
$py = '@@PC_PYTHON@@'
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*mvtec_fp32_sweep.py capsule*' }) { Start-Sleep -Seconds 20 }
Write-Output "chain: sweep 2 start $(Get-Date -Format T)"
& $py -W ignore @@ROOT_WIN@@\patchcore\mvtec_fp32_sweep.py metal_nut pill tile toothbrush transistor wood zipper 2>&1 | Select-String -Pattern 'train=|missing|failed|Error|Traceback|not found'
Write-Output "chain: baseline start $(Get-Date -Format T)"
& pwsh -NoProfile -File @@ROOT_WIN@@\patchcore\mvtec_baseline_all.ps1 "cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,tile,toothbrush,transistor,wood,zipper"
Write-Output "chain: done $(Get-Date -Format T)"
