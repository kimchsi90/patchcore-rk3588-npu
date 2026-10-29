# Download MVTec AD categories (png only) from the Hugging Face mirror foersben/mvtec-ad.
# The official mydrive.ch links are dead (404). Usage: pwsh download_mvtec_hf.ps1 cat1 cat2 ...
param([string]$CategoryList)   # comma-separated, e.g. "cable,capsule" (-File binds only one value per parameter)
$Categories = $CategoryList -split ','
$root = '@@ROOT_WIN@@\datasets\mvtec_ad'; $repo = 'foersben/mvtec-ad'
foreach ($cat in $Categories) {
  $tree = curl.exe -sSL --max-time 180 "https://huggingface.co/api/datasets/$repo/tree/main/${cat}?recursive=true&expand=false" | ConvertFrom-Json
  $files = $tree | Where-Object { $_.type -eq 'file' -and $_.path -match '\.png$' }
  Write-Output "${cat}: listed $($files.Count) png files"
  $files | ForEach-Object -ThrottleLimit 8 -Parallel {
    $dst = Join-Path $using:root $_.path
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    if (-not (Test-Path $dst)) {
      curl.exe -fsSL --retry 3 --max-time 180 -o $dst "https://huggingface.co/datasets/$using:repo/resolve/main/$($_.path)"
      if ($LASTEXITCODE -ne 0) { Remove-Item $dst -ErrorAction SilentlyContinue; Write-Output "FAILED $($_.path)" }
    }
  }
  $tg = (Get-ChildItem "$root\$cat\train\good" -Filter *.png -ErrorAction SilentlyContinue).Count
  $te = (Get-ChildItem "$root\$cat\test" -Recurse -Filter *.png -ErrorAction SilentlyContinue).Count
  $gt = (Get-ChildItem "$root\$cat\ground_truth" -Recurse -Filter *.png -ErrorAction SilentlyContinue).Count
  Write-Output "${cat}: train/good=$tg test=$te ground_truth=$gt (listed $($files.Count), got $($tg + $te + $gt))"
}
