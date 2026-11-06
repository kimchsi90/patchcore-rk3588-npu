# TASKS

Plan: C:\Users\kimch\.claude\plans\rockchip-npu-joyful-hartmanis.md

## Approach (final): build + convert on PC, test on board
- Windows venv `c:\dev_venvs\patchcore` (Python 3.10, CUDA): PatchCore fp32, ONNX export
- WSL venv `~/venvs/rknn` (uv, Python 3.10): rknn-toolkit2==2.3.2, INT8 convert, layer-wise accuracy_analysis
- Board (ssh <구 계정>@<보드 IP>): inference only via rknn-toolkit-lite2; no new installs on the board
- MVTec AD stays on the PC; only .rknn + memory bank are copied to ~/npu_test on the board

## Phase A
- [x] A0. Probe environment
- [x] A1b. NPU sanity on board: resnet50 .rknn, 9.85 ms mean (101 FPS). librknnrt 2.3.2, driver 0.9.6, toolkit 2.3.2 all match
- [x] A1. Windows venv (torch 2.6.0+cu124, CUDA ok) and WSL venv (rknn-toolkit2 2.5.0, setuptools<81) installed
- [x] A1c. Toolkit/runtime compat: 2.5.0-built resnet50 INT8 runs on runtime 2.3.2 (warning only) and 2.5.0. Latency is the same within noise
- Benchmark rule: run `sudo bash ~/npu_test/npu_perf.sh perf` first. Without it NPU/DDR ondemand governors give 9.8 vs 14 ms bimodal latency. `restore` resets (also reset on reboot)
- Board has lite2 2.5.0 in ~/npu_test/lite25 and librknnrt 2.5.0 in ~/npu_test/rt-2.5.0. Use runtime 2.5.0 via `unshare -Urm` bind mount (see compare_rt.sh). System files untouched
- [x] A2a. anomalib 2.7.0 installed in patchcore venv. MVTec AD: official mydrive.ch links are all 404, used HF mirror foersben/mvtec-ad (bottle, screw only). File counts match the original; all PNGs open
- [x] A2b. fp32 baseline, bottle, wide_resnet50_2 layer2+3, input 256x256 (anomalib default Resize(256), no center crop; earlier note said 224 by mistake), 1024 patches/image, coreset 10%: image AUROC 1.0000, pixel AUROC 0.9856, memory bank 21401x1536 fp32 = 131.5 MB, fit 84 s (results in E:\npu_test\results)
- [ ] A2c. fp32 baseline for screw; sweep coreset ratio (1%, 10%) and backbone (resnet18)
- [x] A3. ONNX export (NPU part, 256x256, [1,3,256,256] -> [1,1536,32,32], max diff vs torch 1.1e-5): export/export_onnx.py. Data prep: export/prep_data.py. Work files: E:\npu_test\work\bottle_256
- [x] A4a. RKNN convert (rknn/convert.py): int8 25.7 MB, fp16 51.0 MB
- [x] A4b. Simulator AUROC bottle 256 (rknn/sim_eval.py): fp32 / fp16 / int8 all image 1.0000, pixel 0.9854. bottle is too easy to show quantization loss; repeat on screw. Not yet run on the board NPU
- [x] B3a. Board bench (board/bench_npu.py), bottle 256, freq pinned: INT8 3-core NPU 15.0 ms (66.5 FPS), 1-core 25.0 ms, fp16 3-core 29.2 ms; CPU kNN ~758 ms = 97% of total (1.29 FPS end to end)
- [ ] FAN/THERMAL: soc 98C peak during bench. pwm-fan polarity looks inverted (GPIO44 low = on). Do not run heavy board loads until fan test result is known. Abort bench above 90C
- [x] B3b. Board NPU INT8 embeddings for 83 bottle test images (low load: core 0, ondemand governors, 0.5 s sleep, stayed ~48C) -> PC AUROC: image 1.0000, pixel 0.9852 (fp32 0.9854). Scripts: board/dump_embeddings.py, rknn/eval_embeddings.py
- [x] Tried E:\onnx-graph-optimizer (own tool, ORT-latency gated) on the NPU-part ONNX, cpu target, output to work/bottle_256/opt_cpu: nodes 110->101, only canonicalize + DCE applied (graph is already BN-folded, no GELU/MatMul). ORT CPU latency 67.35 -> 68.79 ms, no gain. Its INT8 is QOperator for ORT, not usable for RKNN. Useful later for matmul_to_conv if kNN distance moves to the NPU
- Rule from user: except for FPS measurement, keep board load low (single core, ondemand governors, sleeps, temperature guard)
- [x] kNN reduction study (patchcore/explore_reduction.py, bottle, fp32): PCA 192 + coreset 1% -> 0.42 GMAC/img (80x less), image 1.0000, pixel 0.9858 (base 0.9854). PCA beats random projection and channel avgpool at equal dim
- [x] RKNN graph check (rknn/parse_build_log.py): 110 nodes -> 55 layers, all on NPU, ConvRelu x21, ConvAddRelu x19, no memory-bound layers. Compiler already does BN/ReLU/Add fusion, so graph-level fusion has nothing left
- [x] matmul_to_conv: RKNN already lowers constant-weight MatMul to a 1x1 Conv (same cycles: D192 M2140 int8 411648 both), so the manual rewrite gives no gain. ReduceMin is CPU-only in RKNN; Conv -> Reshape -> Transpose -> GlobalMaxPool (negated bank) runs fully on NPU. M>~2140 channels must be chunked (else CPU fallback)
- [x] Full NPU graph (export/make_full_onnx.py): backbone + PCA192 1x1 Conv + kNN Conv/MaxPool, 1% coreset (2140). CPU only adds ||x||^2. Sim AUROC fp32/fp16/int8 all pixel 0.9858 image 1.0000. Board NPU low-load dump: int8 pixel 0.9855, fp16 0.9858, image 1.0000
- [x] Board FPS, full graph, bottle 256, pinned freq, temp 49-52C: INT8 3-core 18.9 ms = 52.8 FPS (npu 17.9 + cpu post 1.0), INT8 1-core 27.7 ms = 36.2 FPS, fp16 3-core 41.2 ms = 24.3 FPS. Before: 777 ms = 1.29 FPS (CPU kNN)
- [x] Resize impact on AUROC (PC fp32 full graph, bottle, originals 900->256): torchvision antialias pixel 0.9858, cv2 INTER_AREA 0.9854, LINEAR 0.9835, NEAREST 0.9819 (image 1.0 for all). Use INTER_AREA
- [x] Board per-stage timing, bottle original 900x900 frame, INT8 full graph, pinned freq (board/bench_pipeline.py): resize(AREA) 5.5 ms, to_rgb 0.03, NPU 3-core 15.3 ms (1-core 24.4), score 0.25, anomaly map (upsample+blur) 0.6, decision ~0. Total score-only 21.1 ms = 47.5 FPS (1-core 30.2 ms = 33 FPS); with anomaly map 21.7 ms = 46.2 FPS. resize LINEAR would be 1.5 ms. PNG decode 20 ms is not part of a camera pipeline
- [x] Resize on board (900->256): AREA 5.48 ms, LINEAR 0.97, NEAREST 0.18; cv2 thread count has no effect. Threaded pipeline (resize thread + NPU): 1 worker all-cores 53 FPS; 3 workers on cores 0/1/2 = 96-98 FPS (AREA same as LINEAR since resize is hidden). Latency numbers in that test are queue-inflated, not valid. RGA: /dev/rga + librga2 2.2.0 present, no headers/python binding. Python version: irrelevant (native NPU/cv2 dominate)
- [x] Speed-only sweep (export/make_speed_models.py, random weights with non-zero BN; zero-init BN made the compiler delete residual branches in the first try), INT8, pinned freq, NPU+post, no resize: WRN50 256: 3-core 18.0 ms (52.7 FPS), 1-core 26.8; WRN50 224: 13.3 ms (71.6 FPS), 1-core 20.2; ResNet18 256: 11.3 ms (82.6 FPS), 1-core 13.6; ResNet18 224: 7.8 ms (121 FPS), 1-core 9.7. Accuracy of ResNet18 / 224 not checked (needs training)
- [x] Per-core workers (board/bench_cores.py), INT8, original 900x900 frames incl. AREA resize, pinned freq, 400 frames: all-cores 1 worker vs 3 workers on core 0/1/2: WRN50 256 52.8 -> 97.6 FPS; WRN50 224 67.5 -> 121.7; ResNet18 256 81.6 -> 164.6; ResNet18 224 105.5 -> 218.9 (1.8-2.1x). Per-frame compute grows (WRN50 256 ~19 -> 30.7 ms). LINEAR vs AREA no throughput difference. Temp up to 68C in short runs: fan needed for sustained use
- [ ] Not measured yet: camera capture/exposure/transfer, ISP, MJPEG/NV12 conversion, hardware resize (RGA), pipelined throughput (resize thread + NPU thread), real threshold, output I/O
- [ ] Verify on screw (harder, grayscale) and one more category: fp32 vs PCA192/1% vs int8
- [ ] Try bigger bank on NPU (10% = 21401, 10 chunks of 2140, ~4.1M cycles int8) and PCA 384 to see the speed/accuracy trade-off
- [ ] Compare 224 input, resnet18 backbone; throughput with 3 threads pinned to cores 0/1/2
- [ ] A3. Split graph, export NPU part to ONNX
- [ ] A4. RKNN INT8 conversion in WSL, layer analysis

## SoC gate
- [x] SoC confirmed: Radxa ROCK 5A, RK3588 (compatible: radxa,rock-5a rockchip,rk3588)
- [x] SSH key login works: <구 계정>@<보드 IP> (Ubuntu 22.04.5, kernel 5.10.0-1012-rockchip, 7.7 GiB RAM, eMMC rootfs 58 GB)
- [x] rknpu driver 0.9.6, librknnrt 2.3.2 (read from the runtime log)
- [x] NPU works with a real inference; the dmesg "can't request region" line did not block it

## Board facts (read-only probe)
- Board already has rknn-toolkit2 2.3.2 and rknn-toolkit-lite2 2.3.2 (pip), numpy 1.26.4, torch 2.2.0, onnx 1.16.1
- ~/RKNN/rknn-toolkit2 (git, 2025-07-29) and ~/RKNN/rknn_model_zoo exist
- /usr/lib/librknnrt.so -> ~/RKNN/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so

## Phase B (board)
- [ ] B1. Version match (librknnrt / driver / toolkit)
- [ ] B2. Reconvert for real SoC, deploy
- [ ] B3. Latency / FPS / AUROC benchmark

## Final status (2026-10-23)
- [x] 15 MVTec AD categories: fp32 baseline (anomalib), fp32 sweep, fused INT8 normal 768/384, INT8 mmse 768, all measured on the board NPU (accuracy and speed)
- [x] Final design: random-projection 768 + 1% bank, fused graph per category, mmse quantization. Mean image 0.9811 / pixel 0.9777 (baseline 0.9827 / 0.9800), 40.7 FPS mean (baseline bottle 1.29 FPS)
- [x] RESULTS.md rewritten with the final tables. CSVs in results/
- [ ] Fan: deploy and test board/fan.sh, then a sustained-load run
- [ ] Throughput with one worker per core for the final design; camera pipeline; real decision threshold
- [ ] ResNet18 / 224 accuracy; mmse for 384 channels; MVTec AD 2 / LOCO / 3D

- [x] Streaming throughput study: both variants, normal + mmse, all 15 categories measured on the board (see RESULTS.md).

## Optimized-pipeline speedups (started 2026-10-26)
Reference model: WRN50-224 random384, INT8 normal (speed does not depend on the quantization algorithm). Speed on bottle first, then more categories. Metric: bench_stream.py, 2 workers per core.
- [ ] S1. RKNN `single_core_mode=True` reconversion (no accuracy change expected)
- [ ] S2. Per-layer NPU profile (perf_layers.py) to find slow non-Conv layers
- [ ] S3. Compute ||x||^2 inside the NPU graph, drop the `xproj` output (no accuracy change expected)
- [ ] S4. C API with zero-copy buffers (needs rknn_api.h on the board; gcc is installed, headers are not)
- [ ] S5. Smaller bank (0.5%) and projection dim 192: speed and 15-category board accuracy
- [x] S6. Smaller backbone: ResNet18 256 already measured (181.4 FPS, image AUROC -0.011)
- [ ] S7. `rknn_batch_size` 2 and 4 at build (amortize per-run fixed cost, CUDA-graph-like)
- [ ] S8. Compiler options: `optimization_level` 0-3, `memory_plan_strategy`, `compute_order`

## LOCO AD (structural defects only), started 2026-10-26
Categories with working download links: juice_bottle, screw_bag, splicing_connectors. breakfast_box and pushpins returned 404. 3D-AD excluded. AD 2 links are 404 (MVTec side), waiting for new links.
- [x] L1. Download, integrity check (xz -t), extract to datasets/mvtec_loco
- [x] L2. Defect size check at 256 (export/defect_size.py): median 275-471 px, larger than AD screw (192 px), so all 3 are kept
- [x] L3. prep_loco.py: test sets at 256 and 224 (good + structural), memory banks for the baseline (make_baseline_bank.py)
- [ ] L4. Optimized models: WRN50 224 random384 INT8 normal + mmse (run_variant.ps1 with DATASET_ROOT)
- [ ] L5. Board: baseline fp16 accuracy + speed, optimized accuracy + stream FPS, threshold metrics
- [ ] L6. Update RESULTS_KR.md, RESULTS.md and TASKS.md; turn the board fan off when everything is measured

## Overnight run (board/run_overnight.ps1, log: results/overnight.log)
Order: S7/S8 bottle variants, S2 layer profile, S5-A, S5-B. LOCO board runs (L5) follow after it.

## Decision rule (user, 2026-10-26)
Optimizations with no accuracy loss and no other downside are applied. Items with a downside are measured and the downside is reported.
- [x] S1 single_core_mode: no gain, not applied. S3 ||x||^2 on the NPU: -3%, not applied. S8 optimization_level / model_pruning: no gain, not applied
- [x] S4 zero-copy: no gain (152.2 / 150.3 vs 150.9 / 151.1 FPS), implemented in board/c_api, usable if a C runtime is deployed
- [x] S2 layer profile: Reshape + Transpose = 3.6 ms of 18.7 ms
- [x] S9 ReduceMax over channels instead of Reshape/Transpose/MaxPool: bottle 152.0 -> 192.8 FPS (+27%), fp32 outputs identical
- [ ] S9 all 15 AD + 3 LOCO: INT8 normal and mmse conversion (rknn/run_rmax.ps1), board accuracy + FPS (board/run_overnight4.ps1)
- [ ] S10 Python vs C runtime without resize, ReduceMax + 3 procs per core + batch 2/4 (board/run_overnight5.ps1)
- [x] S5 bank 0.5% / dim 192: image AUROC -0.011 / -0.010 for +9% / +3% FPS, not applied
- [ ] S7 batch: +7% on bottle (before ReduceMax); latency cost, pending the S10 numbers

## Final status (2026-10-27)
- [x] S1-S10 and L1-L5 done, see RESULTS_KR.md / RESULTS.md / results/summary_final.csv
- [x] ReduceMax models (INT8 normal and mmse) for 15 AD + 3 LOCO categories measured on the board (accuracy, stream FPS, best-threshold metrics)
- [x] Python vs C runtime, zero-copy, batch, 3 processes per core, compiler options: no gain except ReduceMax
- [ ] MVTec AD 2 (links 404), LOCO breakfast_box / pushpins (links 404): waiting for working links
- [ ] Camera / ISP input path, real decision threshold, long-run thermal behavior
- Board housekeeping: dump_*.npy files with an identical PC copy were deleted (28.2 GB, user approved). run_board_eval3.ps1 deletes its own dumps after copying

## 2026-10-27/28: board reinstall, library-default baseline, CPU-fallback audit (see RESULTS_KR.md)
- [x] Board reinstalled with Radxa Debian 12 b3, kernel update to rknpu 0.9.8, runtime 2.5.0, Python 3.12 environment (board/setup_board.sh)
- [x] Perf-mode crash isolated to runtime 2.5.0 (not the driver), earlier wrong diagnosis corrected, invalid results archived (results/new_env_invalid_runtime230)
- [x] Baseline redefined as library defaults (anomalib default ONNX + RKNN default fp16), measured for 15 AD + 5 LOCO. Causes of its accuracy loss found: grid first conversion broken (not reproducible), banks > 32767 rows overflow int16 ArgMin/TopK indices in RKNN
- [x] rmax and rmax_pf (normal and mmse) re-measured on the new environment for 18 categories; rmax_pf adopted (+3.3% FPS, same accuracy)
- [x] CPU-fallback audit: ReduceMax is a CPU operator; Max tree + host maximum variants; per-category autotune (+18.4% mean, max +39.5%)
- [x] Final configuration measured for 15 AD + 5 LOCO (INT8 mmse): AD 0.9795 / 0.9754 at 5.2 ms, LOCO 0.8611 / 0.9645 at 5.8 ms
- [x] LOCO breakfast_box and pushpins added (links work again)
- [x] Batch 1/2/4 scan, 28-minute soak (fan on), CPU load and NPU load, memory and weight sharing (rknn_dup_context, -58% model memory, C only)
- [x] Oracle and realistic threshold metrics for 20 categories
- [x] Quantization recovery for grid and zipper: 7 variants tested, no consistent gain (mmse on all training images: zipper +0.0105, grid -0.0218), not adopted
- [x] C pipeline (one process, 6 threads, shared weights) implemented and verified: bit-identical model outputs, +5.3% FPS, 105 MB; fan-off run reaches 85 C in 4.5 min (throttling)
- [ ] Real decision threshold from line data (no data yet)
- [ ] Camera / ISP input path (no hardware), MVTec AD 2 (links 404)

## 2026-10-29 speed session checklist (21:00 KST, `board/speed_session.sh`, log `~/npu_test/session.log` -> `results/session_20261029_speed.log`)
Checked items that were unverified before: fan really on (gpioset 0, log field fan_on=1 and tmax), NPU >= 1000 MHz and DDR 2112 MHz per run, no ABORT.
- [ ] 2% coreset model FPS vs 1% (K=420 for all 2% models; the 1% models of breakfast_box/juice_bottle/pushpins/screw_bag/splicing/screw/hazelnut use K=275 and metal_nut/toothbrush use the plain pf graph, so those pairs differ in head structure)
- [ ] CPU cost of TOPK=10 (image score) and MAP_SIGMA=8 (65-tap kernel) in the C pipeline (patchcore_rt: env TOPK, MAP_SIGMA; verified against numpy/scipy before: score diff 7.6e-06, map diff 2.7e-05)
- [ ] ondemand vs performance with the in-process big-core pinning, 20 categories
- [ ] decide k (5 or 10), sigma, coreset ratio and write results/optimization summary
- Open: speed values measured before 2026-10-29 have no proof of fan state (fan.sh used hwmon pwm1 from 2026-10-27 23:58 until 2026-10-29); the 2026-10-28 fan session and later ones are valid.

## 2026-10-29/30 follow-up after the speed sessions (user: run everything that was unverified plus the remaining work)
Speed sessions 1-3 done and in the report (results/session_20261029/, board/aggregate_session.py). Fan off, governors restored.
- [x] k for the top-k image score: k=10 (AD 0.9818 vs 0.9817 for k=5, LOCO 0.8797 vs 0.8745, F1 equal; same speed) from results/topk_sweep.csv
- [x] Choice rule for the speed-for-accuracy config: per-category pick on test AUROC is selection on the test set; ask the user (global config vs validation-set rule of appendix G)
- [x] Build INT8 normal models for all 20 categories: 256/384ch/1% (work/<cat>_256) and 224/384ch/5%; MaxParallel 2 (rknn/run_global_cfg.ps1)
- [x] INT8 accuracy on the board for both configs, same algorithm as the reference (normal); pushpins and breakfast_box reference with the existing c275r normal model
- [x] 20-category speed of the candidate configs with the fan (>=120 FPS needed); K retune on the slowest categories only
- [x] Rebuild the final pick with mmse (256/384/1%, metal_nut K550); mmse speed not re-measured (normal models measured), report section 8 / appendix M and README updated (MaxParallel <= 2), verify accuracy and speed, update report 8 / appendix, README verification status
- [x] Anomaly map on the NPU (-31% on bottle, rejected): fp32 equivalence, one bottle model, nopost FPS vs final design; stop if no gain
- Never run a board accuracy eval while a speed run is active (shared NPU, CPU, fan)

## 2026-10-30/31 weekend run (user: run everything, results only)
- [x] AUPRO implemented (rknn/eval_aupro.py, eval_aupro_baseline.py) and added to the report (key conclusions, section 7/8, appendix O, PER_CATEGORY)
- [x] mmse speed of the 256 configuration (149.8 FPS mean, +0.04% vs normal), sigma 6/8 cost (-0.4%, -1.3%)
- [x] K retune at 256 (mean +0.96%, toothbrush +6.8%), algorithm selection at 256 (mmse fixed >= choice), bootstrap CI, holdout thresholds
- [x] seed variance (fp32, 9 runs), 12 h stability test (bottle 154 FPS, pushpins 142 FPS), runtime memory (baseline 931 MB, C 106 MB)
- [x] 2% / 3% coreset for pushpins, screw, capsule, toothbrush at 256 (2% keeps >=120 FPS for pushpins and screw, AUPRO +0.05 / +0.04)
- [x] Disk cleanup of work/ (115.7 GB, list in results/cleanup_20261031_deleted_files.txt); E:
pu_test 178 GB -> 70 GB
- [ ] Open: INT8 seed variance, AUPRO seed variance, production line data, camera path

## 2026-11-01 LLM / VLM on the RK3588 NPU (portfolio project, user: pick models and tests, run, report)
- [ ] Environment: RKLLM v1.3.1 toolkit (WSL, uv venv Python 3.12), runtime + demos on the board, cmake on the board
- [ ] Reproduce the vendor benchmark: Qwen3-0.6B w8a8, seq 128 / 64 new tokens, ~199 ms TTFT, ~32.9 tok/s
- [ ] Baselines: RKLLM defaults (NPU) and llama.cpp on the big cores (CPU reference)
- [ ] LLM: Qwen3 0.6B / 1.7B / 4B, thinking off. Speed (TTFT vs prompt 128-2048, decode tok/s with fixed tokens, memory, NPU/DDR clock), accuracy (perplexity, logit multiple choice vs fp16 on the PC)
- [ ] Levers: optimization_level, quant groups, algorithm, calibration data, NPU cores 1/2/3, CPU pinning, max_context, prompt cache
- [ ] VLM: Qwen3-VL-2B, InternVL3-1B. Vision encoder CPU-fallback audit, fp16 vs int8, resolution, core split
- [ ] Portfolio hook: PatchCore + VLM explanation on the same board, end-to-end latency
- [ ] Report, portfolio, repo; commit and push at each milestone
