# Run the C pipeline (patchcore_rt dump) on the test set of every category with its final model and compare with the python path.
# Usage: pwsh run_c_check.ps1 [-CategoryList "a,b"]
param([string]$CategoryList = 'bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut,pill,screw,tile,toothbrush,transistor,wood,zipper,breakfast_box,juice_bottle,pushpins,screw_bag,splicing_connectors')
$py = '@@PC_PYTHON@@'
$b = '@@BOARD@@'
$o = '-o BatchMode=yes -o ConnectTimeout=15'.Split(' ')
$models = @{}; Import-Csv @@ROOT_WIN@@\results\final_models.csv | ForEach-Object { $models[$_.category] = $_ }
$dump = '@@ROOT_WIN@@\work\cdump'; New-Item -ItemType Directory -Force $dump | Out-Null
foreach ($c in ($CategoryList -split ',')) {
  $m = $models[$c]
  $n = [int](& $py -I @@ROOT_WIN@@\export\make_frames_bin.py $c)
  scp @o "@@ROOT_WIN@@\work\${c}_224\frames_224.bin" "${b}:npu_test/fused_224/$c/" 2>&1 | Out-Null
  ssh @o $b "cd ~/npu_test/c_api && ./patchcore_rt dump ../fused_224/$c/$($m.model_file) ../fused_224/$c/frames_224.bin $n 224 /tmp/c_$c >/dev/null && mv /tmp/c_${c}_m.bin /tmp/${c}_m.bin && mv /tmp/c_${c}_x.bin /tmp/${c}_x.bin && mv /tmp/c_${c}_score.bin /tmp/${c}_score.bin" 2>&1 | Out-Null
  scp @o "${b}:/tmp/${c}_m.bin" "${b}:/tmp/${c}_x.bin" "${b}:/tmp/${c}_score.bin" "$dump\" 2>&1 | Out-Null
  ssh @o $b "rm -f /tmp/${c}_m.bin /tmp/${c}_x.bin /tmp/${c}_score.bin" 2>&1 | Out-Null
  $label = if ($m.head -eq 'pf') { 'rmax-pf-mmse' } else { 'final-mmse' }
  & $py -I @@ROOT_WIN@@\rknn\check_c_dump.py $c $dump $label
  Remove-Item "$dump\${c}_x.bin", "$dump\${c}_m.bin", "$dump\${c}_score.bin" -ErrorAction SilentlyContinue
}
