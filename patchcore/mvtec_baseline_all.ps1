# Run the anomalib PatchCore baseline (train.py: WRN50, 256, coreset 10%) on MVTec AD categories, sequentially.
# Appends one row per category to results\mvtec_baseline.csv. Skips categories that already have a row.
param([string]$CategoryList)   # comma-separated
$py = '@@PC_PYTHON@@'
$csv = '@@ROOT_WIN@@\results\mvtec_baseline.csv'
if (-not (Test-Path $csv)) { 'category,image_auroc,pixel_auroc,bank,fit_s' | Set-Content $csv }
foreach ($cat in ($CategoryList -split ',')) {
  if (Select-String -Path $csv -Pattern "^$cat," -Quiet) { Write-Output "${cat}: already done"; continue }
  if (-not (Test-Path "@@ROOT_WIN@@\datasets\mvtec_ad\$cat\train\good")) { Write-Output "${cat}: dataset missing"; continue }
  $img = $pix = $bank = $fit = $null   # never reuse values from the previous category
  $out = & $py -W ignore @@ROOT_WIN@@\patchcore\train.py $cat 0.1 wide_resnet50_2 2>&1
  function Get-First($pattern) { $m = $out | Select-String $pattern | Select-Object -First 1; if ($m) { $m.Matches[0].Groups[1].Value } else { $null } }
  $img = Get-First 'RESULT image_AUROC=([\d.]+)'
  $pix = Get-First 'RESULT pixel_AUROC=([\d.]+)'
  $bank = Get-First 'memory_bank shape=\((\d+),'
  $fit = Get-First 'fit_s=([\d.]+)'
  if ($img -and $pix) { "$cat,$img,$pix,$bank,$fit" | Add-Content $csv; Write-Output "${cat}: image=$img pixel=$pix bank=$bank fit_s=$fit" }
  else { Write-Output "${cat}: FAILED"; $out | Select-Object -Last 5 }
}
