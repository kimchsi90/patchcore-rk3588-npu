# Baseline (anomalib default export + RKNN default conversion) for all categories: waits for the NPU time experiments to end and for each model file.
# Usage: pwsh run_default_chain.ps1
$ad = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper'
$loco = 'juice_bottle,screw_bag,splicing_connectors'
$t0 = Get-Date
while (Get-CimInstance Win32_Process -Filter "Name='pwsh.exe'" | Where-Object { $_.CommandLine -match 'run_npu_time_exps' }) {
  if (((Get-Date) - $t0).TotalHours -gt 4) { Write-Output 'TIMEOUT waiting for the NPU time experiments'; break }
  Start-Sleep -Seconds 60
}
foreach ($grp in @(@($ad, '@@ROOT_WIN@@\datasets\mvtec_ad'), @($loco, '@@ROOT_WIN@@\datasets\mvtec_loco'))) {
  foreach ($c in ($grp[0] -split ',')) {
    $rknn = "@@ROOT_WIN@@\work\${c}_256\anomalib_default_fp16.rknn"
    $t1 = Get-Date
    while (-not (Test-Path $rknn)) {
      if (((Get-Date) - $t1).TotalMinutes -gt 30) { break }
      Start-Sleep -Seconds 30
    }
    Start-Sleep -Seconds 5   # let the converter finish writing the file
    pwsh -NoProfile -File @@ROOT_WIN@@\board\run_full_default2.ps1 -CategoryList $c -DataRoot $grp[1]
  }
}
