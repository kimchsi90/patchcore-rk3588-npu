# Categories added late (LOCO breakfast_box, pushpins): baseline, rmax_pf normal accuracy and speed, hybrid autotune.
$cats = 'breakfast_box,pushpins'
$ds = '@@ROOT_WIN@@\datasets\mvtec_loco'
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
function Stage([string]$name) { Write-Output "$(Get-Date -f 'MM-dd HH:mm:ss') === $name" }
$o = '-o BatchMode=yes -o ConnectTimeout=15'.Split(' ')
$rt = ssh @o @@BOARD@@ 'for p in /usr/lib/librknnrt.so /usr/lib/librknn_api.so /usr/lib/aarch64-linux-gnu/librknnrt.so; do readlink -f $p; done | sort -u' 2>&1 | Where-Object { "$_" -match 'librknn' }
if (@($rt).Count -ne 1 -or "$rt" -notmatch '2\.5\.0') { Write-Output "ABORT: runtime links do not resolve to 2.5.0: $($rt -join ' ')"; return }
foreach ($c in ($cats -split ',')) {
  Stage "baseline $c"
  pwsh -NoProfile -File @@ROOT_WIN@@\board\run_full_default2.ps1 -CategoryList $c -DataRoot $ds
}
Stage 'accuracy rmax-pf-normal'
pwsh -NoProfile -File @@ROOT_WIN@@\board\run_board_eval3.ps1 -Suffix _rmax_pf_int8_normal.rknn -Label rmax-pf-normal -CategoryList $cats -SeedCsv $seeds -DefaultTag random384_c0.01 -DirSuffix _224
Stage 'stream fps rmax-pf-normal'
pwsh -NoProfile -File @@ROOT_WIN@@\board\run_stream_all.ps1 -Suffix _rmax_pf_int8_normal.rknn -Label rmax-pf-normal -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -SeedCsv $seeds -CategoryList $cats -DataRoot $ds
Stage 'autotune'
pwsh -NoProfile -File @@ROOT_WIN@@\board\run_autotune.ps1 -CategoryList $cats
Stage 'master4 finished'
