# Convert every kNN ONNX in the study folder to fp16/int8 and print RKNN's post-fusion layer table.
$py = '@@WSL_RKNN_PYTHON@@'
$dir = '@@ROOT_WIN@@\work\knn_study'
Get-ChildItem $dir -Filter 'knn_*.onnx' | Sort-Object Name | ForEach-Object {
  $stem = $_.BaseName
  foreach ($mode in 'fp16', 'int8') {
    $log = Join-Path $dir "${stem}_${mode}.log"
    $w = "@@ROOT_WSL@@/work/knn_study"
    wsl -d Ubuntu -e env RKNN_VERBOSE=1 $py -I @@ROOT_WSL@@/rknn/convert_knn.py "$w/$($_.Name)" "$w/${stem}_${mode}.rknn" $mode > $log 2>&1
    Write-Output "=== $stem $mode"
    $res = Select-String -Path $log -Pattern 'exported:|build failed|load_onnx failed|Error|E RKNN' | Select-Object -First 2
    $res | ForEach-Object { '  ' + $_.Line.Trim().Substring(0, [Math]::Min(150, $_.Line.Trim().Length)) }
    Select-String -Path $log -Pattern 'RKNN: \[[\d:.]+\] \d+\s+\w+\s+\w+\s+(NPU|CPU)\s' | ForEach-Object {
      $t = ($_.Line -replace '^.*RKNN: \[[\d:.]+\] ', '') -replace '\s{2,}', ' '
      '  ' + $t.Substring(0, [Math]::Min(150, $t.Length))
    }
  }
}
