# PatchCore on the RK3588 NPU: final experiment log (MVTec AD, 15 categories)

## 0. Update 2026-10-28: new environment, library-default baseline, final head (supersedes the numbers in sections 1-5 where they differ)

Environment: Radxa ROCK 5A, Radxa Debian 12 (kernel 6.1.84-8), rknpu 0.9.8, librknnrt 2.5.0 (verified through the library's own version report),
Python 3.12, torch 2.14.1, OpenCV 5.0.0, Pillow 13.0.0. Fan on, NPU and DDR governors `performance`. Old environment results: `results/old_env_ubuntu_d096/`.

Baseline (redefined as library defaults): anomalib's own default ONNX export + RKNN default conversion (fp16), whole model on the NPU, batch 2,
torchvision resize, anomalib AUROC class. The earlier baseline (backbone on the NPU, own CPU kNN) was a self-made configuration and is dropped.

| | MVTec AD (15) | MVTec LOCO structural (5) |
|---|---|---|
| Baseline on the board, image / pixel AUROC | 0.9825 / 0.9797 (grid from a re-conversion, see below) | 0.8634 / 0.9745 |
| Baseline, same ONNX on the CPU (reference) | 0.9824 / 0.9797 | 0.8839 / 0.9745 |
| Baseline time per image | 977 ms (1.02 FPS) | 1,352 ms (0.74 FPS) |
| **Final**, image / pixel AUROC | **0.9795 / 0.9754** | **0.8611 / 0.9645** |
| **Final** time per image (6 processes, 2 per NPU core) | **5.2 ms (191 FPS)** | **5.8 ms (171 FPS)** |
| Speed-up (ratio of mean times) | 186x | 231x |

- Two separate problems with RKNN's default fp16 conversion of the baseline:
  1. grid: the first conversion was broken (every output 1.0, image 0.6140 / pixel 0.4483). Two re-conversions of the same ONNX with the same command give
     0.9900 / 0.9816, equal to the CPU reference. The conversion is not reproducible; the cause is unknown. The baseline uses the re-conversion values for grid.
  2. Memory banks with more than 32,767 rows (the five LOCO categories, hazelnut): the NPU keeps ArgMin/TopK indices as int16, so an index >= 32768 turns negative
     (pushpins: CPU 37043, NPU -28493 = 37043 - 65536). The reweighting factor of the image score is then computed from a wrong bank row and collapses (1.0000 -> 0.0669,
     score 39.96 -> 2.67); patch scores and the anomaly map stay correct, so only image AUROC drops (pixel is unchanged). In pushpins 19 of 218 images have an index >= 32768,
     17 have a collapsed weight, 16 are in both. Baseline image AUROC vs the CPU reference: pushpins -0.048, screw_bag -0.034, juice_bottle -0.010, breakfast_box -0.006,
     splicing_connectors -0.005, hazelnut 0 (AUROC 1.0), screw (exactly 32,768 rows, max index 32,767) -0.0003, all 13 smaller banks within 0.0012. The final design does not use ArgMin/TopK.
- Final design: WRN50 at 224, 384 ch random projection moved in front of the layer3 upsample (`rmax_pf`), 1% coreset, INT8 `mmse`, and a kNN head split into 2^L convolutions
  with a pairwise `Max` tree on the NPU; the host takes the maximum over the remaining 100-500 channels. L (threshold K = 420 / 550 / 275) is chosen per category
  by measurement (`results/autotune_best.csv`); metal_nut and toothbrush keep the plain `rmax_pf` graph. Mean gain over `rmax_pf`: +18.4% (max +39.5%).
- `ReduceMax` is a CPU operator on RK3588 (not in the NPU operator list, profile `Target=CPU`). It cost about 16 ms per frame on bottle. Moving all of the
  reduction to the NPU slows NPU-bound categories down; the host-only maximum slows them down too. Reducing the channels 4-16x on the NPU and finishing on the host is best
  (screw 135 -> 183.5 FPS, bottle 189.6 -> 195.1). See `results/cpu_fallback_audit_KR.md`.
- Runtime 2.5.0 crashes in perf mode (`RKNN_FLAG_COLLECT_PERF_MASK`) on all three driver/kernel combinations tested (0.9.6 on 5.10, 0.9.6 on 6.1, 0.9.8 on 6.1); runtimes
  2.2.0-2.3.2 do not. It is a runtime issue, not a driver one. `RKNN_LOG_LEVEL=4` also crashes `rknn_run` on 2.5.0. Layer profiles come from a 2.3.x runtime via `LD_LIBRARY_PATH`.
- A model converted by toolkit 2.5.0 must not run on a 2.3.x runtime (heap corruption). An earlier set of new-environment results was taken while the loader still picked
  librknnrt 2.3.0 and was discarded (`results/new_env_invalid_runtime230/`).
- Batch 1 is the fastest for the final design in every category tested (b2 -8..-10%, b4 -5..-6%). 28 minutes of continuous operation with the fan on: 194.0-194.5 FPS, max 60.1 C.
- Memory: Python process 136 MB RSS + 29 MB DMA. One C process with 6 contexts: 215 MB independent, 90 MB with `rknn_dup_context` (same 203 FPS).
- Realistic thresholds (half of the normal test images for calibration, 200 splits, 20 categories): baseline F1 0.850 (max score) / 0.898 (95th percentile), final 0.842 / 0.895.
  Oracle best F1: baseline 0.9231, final 0.9215.
- Per-category tables, scripts and caveats: `RESULTS_KR.md`.

The sections below were measured in the old environment (Ubuntu 22.04, kernel 5.10, rknpu 0.9.6, librknnrt 2.3.2 then 2.5.0) against the earlier self-made baseline.

Board (old environment): Radxa ROCK 5A (RK3588), Ubuntu 22.04, kernel 5.10, rknpu driver 0.9.6, librknnrt 2.3.2.
PC side (WSL): rknn-toolkit2 2.5.0. Models built by 2.5.0 run on the 2.3.2 runtime (warning only).
Data: MVTec AD, all 15 categories, from the HF mirror foersben/mvtec-ad (the official mydrive.ch links return 404). CC BY-NC-SA 4.0.
Backbone: WideResNet50, ImageNet pretrained, frozen. Layers 2+3, 3x3 avg pool, bilinear merge: 1536 ch x 32 x 32 at 256x256.
"Training" = building one memory bank per category (k-center greedy coreset). The backbone is not trained.
Image score = max patch score. Anomaly map = nearest upsample + Gaussian blur (sigma 4). AUROC on each category's own test set.
All accuracy numbers marked "board" were computed from outputs of the board NPU. Raw data: results/*.csv.

## 1. Baseline vs the final design

| | Baseline | Final design |
|---|---|---|
| Backbone | WRN50 | same, INT8 on the NPU, quantized with `mmse` |
| Feature reduction | none (1536 ch) | Gaussian random projection to 768 ch (1x1 Conv inside the NPU graph) |
| Memory bank | 10% coreset | 1% coreset |
| kNN distance + min | CPU torch, 8 threads | NPU: Conv(1x1) -> Reshape -> Transpose -> GlobalMaxPool, chunks of 2140 |
| Score | CPU | CPU adds ||x||^2 (1-2.5 ms) |
| Deployment | backbone model + CPU kNN | one fused RKNN graph per category |

## 2. Accuracy, board NPU, image / pixel AUROC (results/mvtec_board.csv)

| Category | anomalib baseline | fp32 same graph | INT8 768 `normal` | INT8 384 `normal` | **INT8 768 `mmse`** |
|---|---|---|---|---|---|
| bottle | 1.0000 / 0.9856 | 1.0000 / 0.9857 | 1.0000 / 0.9853 | 1.0000 / 0.9844 | 1.0000 / 0.9855 |
| cable | 0.9807 / 0.9851 | 0.9771 / 0.9821 | 0.9721 / 0.9815 | 0.9738 / 0.9799 | 0.9784 / 0.9818 |
| capsule | 0.9928 / 0.9902 | 0.9940 / 0.9893 | 0.9513 / 0.9857 | 0.9617 / 0.9861 | 0.9900 / 0.9865 |
| carpet | 0.9856 / 0.9907 | 0.9852 / 0.9902 | 0.9835 / 0.9899 | 0.9823 / 0.9902 | 0.9815 / 0.9906 |
| grid | 0.9900 / 0.9820 | 0.9841 / 0.9774 | 0.9741 / 0.9768 | 0.9708 / 0.9754 | 0.9749 / 0.9775 |
| hazelnut | 1.0000 / 0.9883 | 1.0000 / 0.9876 | 1.0000 / 0.9867 | 1.0000 / 0.9862 | 1.0000 / 0.9878 |
| leather | 1.0000 / 0.9923 | 1.0000 / 0.9919 | 1.0000 / 0.9921 | 1.0000 / 0.9918 | 1.0000 / 0.9922 |
| metal_nut | 0.9990 / 0.9870 | 1.0000 / 0.9864 | 0.9995 / 0.9843 | 0.9995 / 0.9844 | 1.0000 / 0.9867 |
| pill | 0.9422 / 0.9814 | 0.9634 / 0.9811 | 0.9542 / 0.9686 | 0.9454 / 0.9650 | 0.9457 / 0.9735 |
| screw | 0.9711 / 0.9895 | 0.9701 / 0.9797 | 0.9506 / 0.9645 | 0.9289 / 0.9674 | 0.9779 / 0.9794 |
| tile | 0.9996 / 0.9552 | 1.0000 / 0.9569 | 1.0000 / 0.9560 | 1.0000 / 0.9557 | 1.0000 / 0.9578 |
| toothbrush | 0.9194 / 0.9888 | 0.8944 / 0.9882 | 0.8611 / 0.9846 | 0.8639 / 0.9817 | 0.9056 / 0.9875 |
| transistor | 0.9954 / 0.9718 | 0.9950 / 0.9634 | 0.9954 / 0.9644 | 0.9925 / 0.9662 | 0.9946 / 0.9662 |
| wood | 0.9868 / 0.9313 | 0.9886 / 0.9317 | 0.9825 / 0.9311 | 0.9842 / 0.9306 | 0.9825 / 0.9325 |
| zipper | 0.9779 / 0.9813 | 0.9856 / 0.9812 | 0.9824 / 0.9791 | 0.9819 / 0.9784 | 0.9858 / 0.9803 |
| **mean of 15** | **0.9827 / 0.9800** | 0.9825 / 0.9782 | 0.9738 / 0.9754 | 0.9723 / 0.9749 | **0.9811 / 0.9777** |

Loss decomposition (mean of 15, vs the baseline): the reduction itself (random 768, 1% bank) -0.0002 / -0.0018;
INT8 `normal` adds -0.0087 / -0.0028; INT8 `mmse` adds only -0.0014 / -0.0005.
Final design vs baseline: **image -0.0016, pixel -0.0023**. 384 channels cost another -0.0015 image (normal).

Caveats: toothbrush has 12 good test images and grid 7, so their image AUROC moves by about 0.01 with a few swapped pairs.
grid and pill did not recover with `mmse` or with a mixed calibration set; the head alone in INT8 is lossless for both
and the simulator reproduces the board within 0.005, so the remaining gap is treated as noise-level for these small test sets.
The best configuration per category depends on the category (PCA wins on cable and the textures, collapses on screw);
picking per category on the test AUROC is optimistic, so one random-projection setting is used for all.

## 3. Speed, board, 3 cores, frequencies pinned, one image, no resize (results/mvtec_speed.csv)

| Category | bank | 768 `normal`: ms / FPS | 768 `mmse`: ms / FPS | 384 `normal`: ms / FPS |
|---|---|---|---|---|
| bottle | 2140 | 22.6 / 44.3 | 23.4 / 42.8 | 20.4 / 48.9 |
| cable | 2293 | 25.0 / 40.0 | 24.1 / 41.4 | 20.9 / 47.8 |
| capsule | 2242 | 24.9 / 40.1 | 25.0 / 40.0 | 20.7 / 48.2 |
| carpet | 2867 | 27.3 / 36.7 | 27.8 / 36.0 | 22.7 / 44.1 |
| grid | 2703 | 26.6 / 37.6 | 27.1 / 36.8 | 22.3 / 44.9 |
| hazelnut | 4003 | 31.3 / 31.9 | 31.9 / 31.3 | 26.6 / 37.7 |
| leather | 2508 | 25.2 / 39.7 | 24.9 / 40.2 | 21.0 / 47.7 |
| metal_nut | 2252 | 24.6 / 40.6 | 24.8 / 40.3 | 20.9 / 47.9 |
| pill | 2734 | 26.6 / 37.5 | 27.3 / 36.7 | 22.6 / 44.3 |
| screw | 3276 | 26.4 / 37.9 | 26.4 / 38.0 | 22.1 / 45.2 |
| tile | 2355 | 25.5 / 39.3 | 25.4 / 39.3 | 21.4 / 46.8 |
| toothbrush | 614 | 14.1 / 70.8 | 14.4 / 69.6 | 14.8 / 67.6 |
| transistor | 2181 | 25.1 / 39.8 | 24.6 / 40.6 | 20.8 / 48.0 |
| wood | 2529 | 26.0 / 38.4 | 26.0 / 38.5 | 21.8 / 46.0 |
| zipper | 2457 | 25.6 / 39.0 | 25.6 / 39.1 | 21.6 / 46.2 |
| **mean FPS** | | **40.9** (31.9 - 70.8) | **40.7** (31.3 - 69.6) | **47.4** (37.7 - 67.6) |

Baseline: bottle 777 ms = 1.29 FPS (CPU kNN = 97% of the time). Final design on bottle: 23.4 ms = 42.8 FPS (about 33x).
Speed does not depend on the quantization algorithm (measured: `normal` 40.9 vs `mmse` 40.7). About 4-5 ms per 1000 bank entries.
384 channels: +16% FPS for -0.0015 image AUROC.

Throughput of the final design (768 channels, `mmse`), original frame resize (AREA) and score included, 400 frames, results/mvtec_throughput.csv:

| Category (bank) | 1 worker, 3 cores together | 3 workers, one per core | speedup | compute per frame (3 workers) |
|---|---|---|---|---|
| toothbrush (614) | 49.5 FPS | 93.4 FPS | 1.89x | 32.2 ms |
| bottle (2140) | 39.6 FPS | 76.3 FPS | 1.93x | 39.2 ms |
| screw (3276) | 36.6 FPS | 71.2 FPS | 1.95x | 41.9 ms |
| hazelnut (4003) | 31.0 FPS | 60.4 FPS | 1.95x | 49.3 ms |

One worker per core doubles the throughput but each frame takes longer (bottle 25 -> 39 ms). LINEAR resize gives the same throughput as AREA.
Measured on 4 categories only; the other 11 were not run. The 40.7 FPS above is the single-image, 3-core-together case without resize.

Other speed measurements (bottle, earlier design with PCA 192):
- Resize 900x900 -> 256: AREA 5.5 ms, LINEAR 1.0 ms, NEAREST 0.2 ms. AREA gives the best AUROC (pixel 0.9854 vs LINEAR 0.9835).
  In a separate thread the resize is hidden, so throughput does not change.
- One worker on all 3 cores: 53 FPS. Three workers on cores 0/1/2: 97 FPS (WRN50 256), ResNet18 224: 219 FPS (accuracy not measured).
- RKNN already fuses Conv+ReLU / Conv+Add+ReLU (110 -> 55 layers, all on NPU). A constant MatMul is already lowered to a 1x1 Conv.
  ReduceMin runs on the CPU in RKNN, so the reduction uses GlobalMaxPool. Python version does not matter.

## 4. Findings that shaped the design

1. kNN on the CPU is 97% of the original time. Moving projection + distance + min into the NPU graph gives the main speedup.
2. A fused graph is required. Splitting backbone and head into two RKNN models costs 20-40 ms on the host
   (copying the 6.3 MB feature, float32/INT8 conversion) versus about 4 ms of NPU compute.
3. INT8 quantization is not safe by default. `normal` loses up to -0.043 image AUROC (capsule). `mmse` restores near-fp32 accuracy
   but converts in about 100 min per graph (vs about 1 min). Calibrating the head on real backbone embeddings, a mixed-category
   calibration set, or more images helps partly (mixed `normal`: capsule +0.015, screw +0.015) but `mmse` is better.
4. RKNN compiler crash (SIGFPE, also in fp16) on 10 of 15 fused graphs with 768 channels: depends on the weight values, not on shape,
   calibration or quantization. Changing the random-projection seed (1 -> 2) fixes it (results/head_seeds.csv). 384 channels never crashed.
   `onnx.compose.merge_models` also leaves a duplicated opset entry and a value_info that must be removed (export/make_fused.py).
5. Bank reduction is nearly free in accuracy: 1% bank + 768-ch random projection costs -0.0002 image on average;
   PCA is unsafe as a single choice (screw -0.08).
6. Board: the pwm-fan node does not change the fan speed. GPIO44 (active low) switches it. Short runs stayed below 62 C;
   earlier sustained load reached 68 C, and one CPU-kNN run 98 C.

## 5. What was not verified

- Fan: board/fan.sh is deployed and switches the fan through GPIO44 (the user confirmed on and off by eye). The GPIO value read back is not reliable for the real fan state. Sustained operation (hours) and thermal throttling are not measured.
- Throughput with one worker per core was measured for 4 of the 15 categories only.
- Camera, ISP, format conversion, trigger and output I/O; the resize was measured on a stored frame only.
- ResNet18 and 224x224 input: speed measured with random weights, accuracy not measured.
- INT8 `mmse` with 384 channels was not built. MVTec AD 2 / LOCO / 3D and other datasets were not downloaded.
- The threshold for a defect decision is a placeholder; a real one must come from validation scores of the real product.
- A single run per setting: no repeated measurements of AUROC on the board for noise estimates.


## Streaming throughput study (continuous video, 2 workers per core, original-frame resize included)

Board: RK3588, 3 NPU cores, governors pinned to performance during FPS runs. Accuracy is the 15-category mean on the board. Baseline (anomalib WRN50-256): image 0.9827 / pixel 0.9800.

| Variant | Quant | image AUROC | pixel AUROC | Stream FPS (mean of 15) |
|---|---|---|---|---|
| WRN50-256 random768 (earlier final) | mmse | 0.9811 | 0.9777 | ~92 (bottle, measured on 4 categories only) |
| ResNet18-256 base384 | normal | 0.9720 | 0.9706 | 181.4 |
| ResNet18-256 base384 | mmse | 0.9727 | 0.9721 | 179.5 |
| WRN50-224 random384 | normal | 0.9706 | 0.9719 | 131.2 |
| **WRN50-224 random384** | **mmse** | **0.9809** | **0.9753** | **131.6** |

- Recommended when image AUROC matters: WRN50-224 random384 mmse. Same image AUROC as the 768-dim 256 model, about 40% faster.
- Recommended when speed matters most: ResNet18-256 base384 (normal is enough, mmse adds nothing). Costs about 0.01 image AUROC.
- mmse helps WRN50 a lot (+0.010 image) and ResNet18 almost nothing (+0.0007).
- ResNet18 toothbrush shows 281 FPS, far above the other categories (125-188). Cause: its bank has 614 entries, the smallest (hazelnut has 4003).
  Per-frame time vs bank size over 15 categories: correlation 0.94 (ResNet18), 0.79 (WRN50 224). ResNet18 slope is about 7 ms per 1000 entries.
  The fitted line predicts 20.9 ms for toothbrush, measured 21.4 ms. Checked on the existing measurements only, not re-measured on the board.


## Final results after the speedup study (2026-10-27)

Final configuration: WRN50 224 input, random projection to 384 ch, 1% bank, INT8 `mmse`, ReduceMax over channels for the kNN maximum, two processes per NPU core.
Baseline is redefined as the default board setup: default RKNN conversion (fp16), backbone on the NPU, original 1536-ch features and 10% bank, kNN on the CPU (torch), one process.
All numbers are board measurements. Per-category rows: results/summary_final.csv. The Korean summary with all tables is RESULTS_KR.md.

| Set | Config | image AUROC | pixel AUROC | FPS | best F1 |
|---|---|---|---|---|---|
| AD (15) | baseline fp16, kNN on CPU | 0.9825 | 0.9797 | 1.25 | 0.9778 |
| AD (15) | WRN50 224 384 ch mmse | 0.9809 | 0.9753 | 131.6 | 0.9746 |
| AD (15) | + ReduceMax (final) | 0.9806 | 0.9753 | 179.3 | 0.9753 |
| LOCO structural (3) | baseline fp16, kNN on CPU | 0.9113 | 0.9841 | 0.81 | 0.8405 |
| LOCO structural (3) | final | 0.8787 | 0.9766 | 132.9 | 0.7963 |

FPS of the baseline is the mean of per-category FPS, one frame at a time, resize included. FPS of the others is stream throughput with six processes (two per core), original frame resized for every frame.
Best F1 uses the threshold that is best on the test set itself, so it is an optimistic upper bound.

Findings of the speedup study (bottle 224 unless noted):
- Per-layer NPU profile (C API, 18.7 ms per frame): Reshape 1.72 ms and Transpose 1.91 ms after the kNN convolution (0.53 ms) were the largest non-backbone cost.
- Replacing Reshape + Transpose + GlobalMaxPool by one ReduceMax over channels: bottle 152.0 -> 192.8 FPS (+27%, C API), AD mean 131.2 -> 179.7 FPS (+37%), LOCO 115.6 -> 132.1 FPS (+14%). fp32 outputs are identical, INT8 accuracy is unchanged (AD image 0.9706 -> 0.9709 normal, 0.9809 -> 0.9806 mmse).
- No gain: zero-copy buffers (195.9 vs 195.1 FPS), C runtime instead of Python (195.1 vs 192.3 FPS, resize included), three processes per core, single_core_mode, optimization_level 0-2, model_pruning, MatMul instead of Conv, ||x||^2 on the NPU (-3%).
- After ReduceMax, batch 2 and 4 are slower than batch 1 (174.7 and 179.3 vs 192.3 FPS, Python). Before ReduceMax batch 2 gave +7%.
- Accuracy cost: bank 0.5% (+9% FPS, image AUROC -0.0114) and 192 channels (+3% FPS, -0.0095), measured with INT8 normal. Not applied.
- The slow ResNet18 toothbrush case was a memory bank size effect (614 entries, correlation of time with bank size 0.94).
- MVTec AD 2: all official download links return 404, not measured. MVTec LOCO: breakfast_box and pushpins links return 404, only 3 of 5 categories were measured. 3D-AD excluded.
- Unexplained: LOCO screw_bag is worse with mmse (0.8159) than with normal (0.8863). A C benchmark batch-4 run returned a different score once (31.2627 instead of 28.3304).
