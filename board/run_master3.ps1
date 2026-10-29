# Hybrid kNN head (rmax_pf + conv-split Max tree on the NPU + host channel max): accuracy and speed over all 18 categories.
# Usage: pwsh run_master3.ps1 -Suffix _rmax_pf_c420r_int8_normal.rknn -Label hyb-normal
param([string]$Suffix = '_rmax_pf_c420r_int8_normal.rknn', [string]$Label = 'hyb-normal')
$ad = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper'
$loco = 'juice_bottle,screw_bag,splicing_connectors'
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
$dsAd = '@@ROOT_WIN@@\datasets\mvtec_ad'; $dsLoco = '@@ROOT_WIN@@\datasets\mvtec_loco'
$o = '-o BatchMode=yes -o ConnectTimeout=15'.Split(' ')
function Stage([string]$name) { Write-Output "$(Get-Date -f 'MM-dd HH:mm:ss') === $name" }
$rt = ssh @o @@BOARD@@ 'for p in /usr/lib/librknnrt.so /usr/lib/librknn_api.so /usr/lib/aarch64-linux-gnu/librknnrt.so; do readlink -f $p; done | sort -u' 2>&1 | Where-Object { "$_" -match 'librknn' }
if (@($rt).Count -ne 1 -or "$rt" -notmatch '2\.5\.0') { Write-Output "ABORT: runtime links do not resolve to 2.5.0: $($rt -join ' ')"; return }
Stage "accuracy $Label"
pwsh -NoProfile -File @@ROOT_WIN@@\board\run_board_eval3.ps1 -Suffix $Suffix -Label $Label -CategoryList "$ad,$loco" -SeedCsv $seeds -DefaultTag random384_c0.01 -DirSuffix _224 -RawMax
foreach ($g in @(@($ad, $dsAd), @($loco, $dsLoco))) {
  Stage "stream fps $Label $($g[0].Split(',')[0])..."
  pwsh -NoProfile -File @@ROOT_WIN@@\board\run_stream_all.ps1 -Suffix $Suffix -Label $Label -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -SeedCsv $seeds -CategoryList $g[0] -DataRoot $g[1] -RawMax
}
Stage 'master3 finished'
