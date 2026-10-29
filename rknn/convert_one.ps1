# Convert one fused graph to RKNN in the background-friendly way (one category, one algorithm).
# Usage: pwsh convert_one.ps1 "<tag>" "<mode>" "<algo>" "<category>"
param([string]$Tag, [string]$Mode, [string]$Algo, [string]$Category)
& pwsh -NoProfile -File @@ROOT_WIN@@\rknn\convert_fused_all.ps1 $Tag $Mode $Algo $Category
