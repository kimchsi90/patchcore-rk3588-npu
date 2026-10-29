# Dump the INT8 outputs (normal and mmse quantization) of the plain rmax_pf graph on held-out normal images of each category on the board.
# Usage: pwsh run_algo_criterion.ps1 -CategoryList "a,b" [-DirSuffix _224]
# Needs: work\<cat>_224\heldout\*.png and heldout_labels.csv (rknn\prep_heldout.py), the two RKNN models fused_<tag>_rmax_pf_int8_normal.rknn and _mmse.rknn.
# Output: work\<cat>_224\hd_normal_{m,x}.npy and hd_mmse_{m,x}.npy ; rknn\algo_criterion.py then compares them with the fp32 graph.
param([string]$CategoryList, [string]$DirSuffix = '_224')
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3'.Split(' ')
$seeds = '@@ROOT_WIN@@\results\head_seeds_random384_224.csv'
ssh @o $b 'mkdir -p ~/npu_test/fused_224' 2>&1 | Out-Null
scp @o @@ROOT_WIN@@\board\dump_full.py "${b}:npu_test/fused_224/" 2>&1 | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  $tag = 'random384_c0.01'
  $row = Select-String -Path $seeds -Pattern "^$c," | Select-Object -First 1
  if ($row) { $tag = ($row.Line -split ',')[2] }
  $w = "@@ROOT_WIN@@\work\${c}${DirSuffix}"
  if (-not (Test-Path "$w\heldout_labels.csv")) { Write-Output "${c}: held-out images missing"; continue }
  ssh @o $b "mkdir -p ~/npu_test/fused_224/$c" 2>&1 | Out-Null
  scp @o -r "$w\heldout" "$w\heldout_labels.csv" "${b}:npu_test/fused_224/$c/" 2>&1 | Out-Null
  foreach ($algo in 'normal', 'mmse') {
    $model = "fused_${tag}_rmax_pf_int8_${algo}.rknn"
    if (Test-Path "$w\hd_${algo}_m.npy") { Write-Output "${c} ${algo}: already dumped"; continue }
    if (-not (Test-Path "$w\$model")) { Write-Output "${c} ${algo}: model missing ($model)"; continue }
    scp @o "$w\$model" "${b}:npu_test/fused_224/$c/" 2>&1 | Out-Null
    $out = ssh @o $b "cd ~/npu_test/fused_224 && nice -n 19 timeout 1800 ~/venvs/py312/bin/python dump_full.py $c/$model $c/heldout $c/heldout_labels.csv $c/hd_$algo 2>&1 | grep -E 'done|ABORT|failed|bad|cannot'" 2>&1
    if (-not ($out | Select-String 'done:')) { Write-Output "${c} ${algo}: board run FAILED -> $($out -join ' ')"; continue }
    scp @o "${b}:npu_test/fused_224/$c/hd_${algo}_m.npy" "${b}:npu_test/fused_224/$c/hd_${algo}_x.npy" "$w\" 2>&1 | Out-Null
    ssh @o $b "rm -f ~/npu_test/fused_224/$c/hd_${algo}_m.npy ~/npu_test/fused_224/$c/hd_${algo}_x.npy ~/npu_test/fused_224/$c/$model" 2>&1 | Out-Null
    Write-Output "${c} ${algo}: dumped"
  }
  ssh @o $b "rm -rf ~/npu_test/fused_224/$c/heldout" 2>&1 | Out-Null
}
