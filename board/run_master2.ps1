# New environment, stage 2: INT8 mmse models (the final candidates), then the batch scan.
# Stages skip categories that already have a row in the results CSVs, so the script can be restarted.
$ad = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper'
$loco = 'juice_bottle,screw_bag,splicing_connectors'
$all = "$ad,$loco"
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
$dsAd = '@@ROOT_WIN@@\datasets\mvtec_ad'; $dsLoco = '@@ROOT_WIN@@\datasets\mvtec_loco'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
function Stage([string]$name) { Write-Output "$(Get-Date -f 'MM-dd HH:mm:ss') === $name" }

# Guard: every loader path must resolve to the 2.5.0 runtime
$rt = ssh @o $b 'for p in /usr/lib/librknnrt.so /usr/lib/librknn_api.so /usr/lib/aarch64-linux-gnu/librknnrt.so; do readlink -f $p; done | sort -u' 2>&1 | Where-Object { "$_" -match 'librknn' }
if (@($rt).Count -ne 1 -or "$rt" -notmatch '2\.5\.0') { Write-Output "ABORT: runtime links do not resolve to 2.5.0: $($rt -join ' ')"; return }
Write-Output "runtime check ok: $rt"

function Measure-Variant([string]$suffix, [string]$label) {
  Stage "accuracy $label"
  pwsh -NoProfile -File @@ROOT_WIN@@\board\run_board_eval3.ps1 -Suffix $suffix -Label $label -CategoryList $all -SeedCsv $seeds -DefaultTag random384_c0.01 -DirSuffix _224
  foreach ($g in @(@($ad, $dsAd), @($loco, $dsLoco))) {
    Stage "stream fps $label $($g[0].Split(',')[0])..."
    pwsh -NoProfile -File @@ROOT_WIN@@\board\run_stream_all.ps1 -Suffix $suffix -Label $label -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -SeedCsv $seeds -CategoryList $g[0] -DataRoot $g[1]
  }
}

Measure-Variant '_rmax_int8_mmse.rknn' 'rmax-mmse'

# wait for the 18 projection-first mmse models from the PC converter
$t0 = Get-Date
while (@(Get-ChildItem '@@ROOT_WIN@@\work\*_224\fused_*_rmax_pf_int8_mmse.rknn' -ErrorAction SilentlyContinue).Count -lt 18) {
  if (((Get-Date) - $t0).TotalMinutes -gt 150) { Write-Output 'TIMEOUT waiting for rmax_pf mmse models'; break }
  Start-Sleep -Seconds 60
}
Start-Sleep -Seconds 10
Measure-Variant '_rmax_pf_int8_mmse.rknn' 'rmax-pf-mmse'

# batch scan on representative categories, both graph variants (normal quantization: speed does not depend on it)
Stage 'batch scan'
$scan = 'bottle,screw,juice_bottle'
$tagOf = @{}; Get-Content $seeds | Select-Object -Skip 1 | ForEach-Object { $p = $_ -split ','; $tagOf[$p[0]] = $p[2] }
foreach ($c in ($scan -split ',')) {
  $tag = if ($tagOf.ContainsKey($c)) { $tagOf[$c] } else { 'random384_c0.01' }
  foreach ($v in 'rmax', 'rmax_pf') {
    foreach ($bs in 2, 4) {
      $f = "@@ROOT_WIN@@\work\${c}_224\fused_${tag}_${v}_b${bs}_int8_normal.rknn"
      if (Test-Path $f) { scp @o $f "${b}:npu_test/fused_224/$c/" 2>&1 | Out-Null } else { Write-Output "${c} ${v} b${bs}: model missing" }
    }
  }
}
foreach ($c in ($scan -split ',')) {
  $ds = if ($c -in ($loco -split ',')) { $dsLoco } else { $dsAd }
  foreach ($v in 'rmax', 'rmax_pf') {
    foreach ($bs in 1, 2, 4) {
      $suf = if ($bs -eq 1) { "_${v}_int8_normal.rknn" } else { "_${v}_b${bs}_int8_normal.rknn" }
      Stage "batch $c $v b$bs"
      pwsh -NoProfile -File @@ROOT_WIN@@\board\run_stream_all.ps1 -Suffix $suf -Label "$v-normal-b$bs" -Batch $bs -DirSuffix _224 -Size 224 -DefaultTag random384_c0.01 -SeedCsv $seeds -CategoryList $c -DataRoot $ds
    }
  }
}
Stage 'master2 finished'
