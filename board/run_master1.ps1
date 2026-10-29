# New environment (Radxa Debian 12, rknpu 0.9.8, runtime 2.5.0): accuracy and speed of rmax / rmax_pf (INT8 normal), then the baseline.
# Every stage skips categories that already have a row in the fresh results CSVs, so the script can be restarted.
$ad = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper'
$loco = 'juice_bottle,screw_bag,splicing_connectors'
$all = "$ad,$loco"
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
$dsAd = '@@ROOT_WIN@@\datasets\mvtec_ad'; $dsLoco = '@@ROOT_WIN@@\datasets\mvtec_loco'
function Stage([string]$name) { Write-Output "$(Get-Date -f 'MM-dd HH:mm:ss') === $name" }

# Guard: every loader path must resolve to the 2.5.0 runtime (a stale 2.3.0 link made earlier results invalid)
$rt = ssh -o BatchMode=yes @@BOARD@@ 'for p in /usr/lib/librknnrt.so /usr/lib/librknn_api.so /usr/lib/aarch64-linux-gnu/librknnrt.so; do readlink -f $p; done | sort -u' 2>&1 | Where-Object { "$_" -match 'librknn' }
if (@($rt).Count -ne 1 -or "$rt" -notmatch '2\.5\.0') { Write-Output "ABORT: runtime links do not resolve to 2.5.0: $($rt -join ' ')"; return }
Write-Output "runtime check ok: $rt"

foreach ($v in @(@('_rmax_int8_normal.rknn', 'rmax-normal'), @('_rmax_pf_int8_normal.rknn', 'rmax-pf-normal'))) {
  Stage "accuracy $($v[1])"
  pwsh -NoProfile -File @@ROOT_WIN@@\board\run_board_eval3.ps1 -Suffix $v[0] -Label $v[1] -CategoryList $all -SeedCsv $seeds -DefaultTag random384_c0.01 -DirSuffix _224
}
foreach ($v in @(@('_rmax_int8_normal.rknn', 'rmax-normal'), @('_rmax_pf_int8_normal.rknn', 'rmax-pf-normal'))) {
  foreach ($g in @(@($ad, $dsAd), @($loco, $dsLoco))) {
    Stage "stream fps $($v[1]) $($g[0].Split(',')[0])..."
    pwsh -NoProfile -File @@ROOT_WIN@@\board\run_stream_all.ps1 -Suffix $v[0] -Label $v[1] -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -SeedCsv $seeds -CategoryList $g[0] -DataRoot $g[1]
  }
}
foreach ($g in @(@($ad, $dsAd), @($loco, $dsLoco))) {
  foreach ($c in ($g[0] -split ',')) {
    Stage "baseline $c"
    pwsh -NoProfile -File @@ROOT_WIN@@\board\run_full_default2.ps1 -CategoryList $c -DataRoot $g[1]
  }
}
Stage 'master1 finished'
