# Final configuration (INT8 mmse, per-category hybrid head chosen by the autotune): accuracy and stream FPS, label final-mmse.
# Groups run as soon as their models exist. Categories whose best head is the plain rmax_pf graph reuse the rmax-pf-mmse rows.
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
$dsAd = '@@ROOT_WIN@@\datasets\mvtec_ad'; $dsLoco = '@@ROOT_WIN@@\datasets\mvtec_loco'
$groups = @(
  @{ suffix = '_rmax_pf_c420r_int8_mmse.rknn'; cats = 'bottle,cable' },
  @{ suffix = '_rmax_pf_c275r_int8_mmse.rknn'; cats = 'hazelnut,juice_bottle,screw,screw_bag,splicing_connectors' },
  @{ suffix = '_rmax_pf_c550r_int8_mmse.rknn'; cats = 'capsule,carpet,grid,leather,pill,tile,transistor,wood,zipper' },
  @{ suffix = '_rmax_pf_c275r_int8_mmse.rknn'; cats = 'breakfast_box,pushpins' }
)
function Stage([string]$name) { Write-Output "$(Get-Date -f 'MM-dd HH:mm:ss') === $name" }
$o = '-o BatchMode=yes -o ConnectTimeout=15'.Split(' ')
$rt = ssh @o @@BOARD@@ 'for p in /usr/lib/librknnrt.so /usr/lib/librknn_api.so /usr/lib/aarch64-linux-gnu/librknnrt.so; do readlink -f $p; done | sort -u' 2>&1 | Where-Object { "$_" -match 'librknn' }
if (@($rt).Count -ne 1 -or "$rt" -notmatch '2\.5\.0') { Write-Output "ABORT: runtime links do not resolve to 2.5.0: $($rt -join ' ')"; return }
foreach ($g in $groups) {
  $t0 = Get-Date
  while (@($g.cats -split ',' | Where-Object { -not (Test-Path "@@ROOT_WIN@@\work\${_}_224\fused_random384_c0.01$($g.suffix)") }).Count -gt 0) {
    if (((Get-Date) - $t0).TotalMinutes -gt 300) { Write-Output "TIMEOUT waiting for $($g.suffix)"; break }
    Start-Sleep -Seconds 60
  }
  Stage "accuracy final-mmse $($g.suffix) $($g.cats)"
  pwsh -NoProfile -File @@ROOT_WIN@@\board\run_board_eval3.ps1 -Suffix $g.suffix -Label final-mmse -CategoryList $g.cats -SeedCsv $seeds -DefaultTag random384_c0.01 -DirSuffix _224 -RawMax
  foreach ($c in ($g.cats -split ',')) {
    $ds = if ($c -in 'juice_bottle', 'screw_bag', 'splicing_connectors', 'breakfast_box', 'pushpins') { $dsLoco } else { $dsAd }
    Stage "stream fps final-mmse $c"
    pwsh -NoProfile -File @@ROOT_WIN@@\board\run_stream_all.ps1 -Suffix $g.suffix -Label final-mmse -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -SeedCsv $seeds -CategoryList $c -DataRoot $ds -RawMax
  }
}
Stage 'master5 finished'
