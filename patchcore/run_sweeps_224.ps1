# Wait for the running ResNet18-256 sweep to release the GPU, then run the 224 sweeps one after the other.
$py = '@@PC_PYTHON@@'
$cats = 'bottle','cable','capsule','carpet','grid','hazelnut','leather','metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper'
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*mvtec_sweep2.py r18_256*' }) { Start-Sleep -Seconds 20 }
Write-Output "$(Get-Date -f T) r18_224 start"
& $py -W ignore @@ROOT_WIN@@\patchcore\mvtec_sweep2.py r18_224 @@ROOT_WIN@@\work\backbones\resnet18_224.onnx 224 "base:0:0.01,random:192:0.01,random:384:0.01,base:0:0.005" @cats 2>&1 | Select-String -Pattern 'train=|missing|Error|Traceback'
Write-Output "$(Get-Date -f T) wrn50_224 start"
& $py -W ignore @@ROOT_WIN@@\patchcore\mvtec_sweep2.py wrn50_224 @@ROOT_WIN@@\work\backbones\wide_resnet50_2_224.onnx 224 "random:768:0.01,random:384:0.01,random:192:0.01,random:384:0.005" @cats 2>&1 | Select-String -Pattern 'train=|missing|Error|Traceback'
Write-Output "$(Get-Date -f T) done"
