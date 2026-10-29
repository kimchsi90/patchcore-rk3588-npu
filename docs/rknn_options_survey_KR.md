# RKNN 컴파일러 옵션과 API 전수조사

대상은 우리 모델(WRN50 224, 384 ch, INT8, kNN을 1x1 Conv와 ReduceMax로 구성, 카테고리당 1개 그래프)과 실행 구조(NPU 코어당 프로세스 2개)임.
근거는 RKNN-Toolkit2 2.5.0의 `config`, `build`, `init_runtime` 설명, `rknn_api.h`, `rknn_matmul_api.h`(v2.5.0)임. 문서에 설명이 없는 옵션은 값과 효과를 모른다고 표시함.

## 1. 변환 옵션 (RKNN-Toolkit2, PC)

| 옵션 | 기본값 | 내용 | 우리 모델 | 상태 |
|---|---|---|---|---|
| `quantized_dtype` | w8a8 | w8a16, w16a16i_dfp, w4a16 선택 가능 | **정확도 회복용** (LOCO screw_bag 등). 속도는 느려짐 | 미시험 |
| `quantized_algorithm` | normal | normal, mmse, kl_divergence, **gdq** | **mmse 사용 중**. gdq는 2.5.0 문서에 이름만 있고 설명 없음 | gdq 미시험 |
| `quantized_method` | channel | layer, channel, group{32..256} | channel이 이미 세밀한 방식. group은 w4용 | 미시험 |
| `quantized_hybrid_level`, `build(auto_hybrid)`, `hybrid_quantization_step1/2` | 0 | 민감한 레이어만 fp16으로 두는 혼합 정밀도 | 정확도가 크게 떨어진 카테고리(screw, grid, screw_bag)에 적용 가능. 속도 비용 있음 | 미시험 |
| `optimization_level` | 3 | 0에서 3 | 0, 1, 2 모두 속도 변화 없음 | **시험함, 효과 없음** |
| `single_core_mode` | False | rk3588 전용, 모델 크기 감소 | 속도 변화 없음 | **시험함, 효과 없음** |
| `model_pruning` | False | 모델 가지치기 | 속도 변화 없음 | **시험함, 효과 없음** |
| `rknn_batch_size` (build) | None | 한 번에 N장 | ReduceMax 적용 후에는 오히려 느림 | **시험함, 제외** |
| `remove_reshape` | False | 입출력의 Reshape를 제거해 런타임 성능 향상 | **우리 병목이 Reshape였음.** 출력 쪽에 남은 Reshape가 있으면 이득 가능 | **미시험, 후보** |
| `compress_weight` | False | 가중치 압축으로 모델 크기 감소 | 크기가 목적이라 속도 이득은 기대 낮음. DDR 읽기량이 줄면 이득 가능 | 미시험 |
| `compute_order` | WidthFirst | 연산 순서 정책. 다른 값은 문서에 없음 | 값을 몰라 시도 가능한 값을 컴파일로 확인해야 함 | 미시험 |
| `memory_plan_strategy` | BestFit | 메모리 배치 정책. 다른 값은 문서에 없음 | 위와 같음 | 미시험 |
| `compiler_control_file` | None | 설명 없음 | 모름 | 미시험 |
| `op_target` | None | 연산별 대상(cpu) 강제 | **`ReduceMax`는 RK3588에서 NPU 연산이 아니라 CPU 연산임**(연산자 문서의 NPU 목록에 없고 프로파일에서 `Target=CPU`). 이 연산을 `Conv` 분할 + `Max`(NPU)로 바꾸고 마지막 채널 최댓값은 호스트가 구함. 그 외 연산은 모두 NPU | **해결함** (`results/cpu_fallback_audit_KR.md`) |
| `inputs_yuv_fmt` | None | 입력에 YUV 전처리 추가 | **카메라(NV12) 입력을 쓰게 되면 변환 CPU 시간 제거 가능** | 카메라 미정이라 보류 |
| `sparse_infer`, `enable_flash_attention`, `mini_rknn`, `remove_weight`, `dynamic_input`, `quantize_weight` | False | 희소 모델, attention, 다른 SoC, 가중치 공유, 동적 입력 | 해당 없음 | 해당 없음 |
| 컴파일 로그의 내부 플래그 | 아래 참조 | `op_group_sram_opt=0`, `op_group_nbuf_opt=0`, `global_fuse=1`, `safe_fuse=0`, `enable_core0_only_mode=0`, `disable_first_conv=0` | `op_group_sram_opt`는 **SRAM을 쓰는 최적화로 보이나** 켜는 방법이 문서에 없음. 2.5.0 변경 기록에 first conv 포함/제외와 core0 전용 옵션이 추가됐다고 함 | 설정 방법 확인 필요 |

## 2. 실행 옵션 (RKNN API, 보드)

`rknnlite`(Python)는 같은 `librknnrt.so`를 부르는 포장이라, 아래는 대부분 **C API에서만** 직접 쓸 수 있음.

| 항목 | 내용 | 우리 모델 | 상태 |
|---|---|---|---|
| `core_mask` | NPU 코어 지정 | 코어당 프로세스 2개로 사용 중. 3코어 동시는 처리량이 낮음 | **사용 중** |
| `RKNN_FLAG_ASYNC_MASK`, `rknn_wait` | 비동기 실행 | 한 프로세스에서 CPU 후처리와 NPU를 겹치게 해 프로세스 수를 줄일 수 있음. 처리량은 NPU 한계라 같을 가능성 | 미시험 |
| `rknn_create_mem`, `rknn_set_io_mem` (zero-copy) | 입출력 버퍼 고정 | 효과 없음 (195.9 대 195.1 FPS) | **시험함, 효과 없음** |
| `RKNN_FLAG_DISABLE_FLUSH_INPUT/OUTPUT_MEM_CACHE` | zero-copy에서 캐시 flush 생략 | 버퍼 복사가 병목이 아니라 이득 작음 | 미시험 |
| `RKNN_FLAG_ENABLE_SRAM`, `RKNN_FLAG_SHARE_SRAM`, `rknn_create_mem2`의 SRAM 플래그 | 중간 데이터를 시스템 SRAM에 두어 DDR 읽기 감소 | 프레임당 메모리 읽기·쓰기 52 MB, 180 FPS에서 약 9.4 GB/s. **DDR이 부담이면 이득 가능.** SRAM 크기는 `RKNN_QUERY_MEM_SIZE`로 확인 | **미시험, 후보** |
| `rknn_dup_context`, `RKNN_FLAG_SHARE_WEIGHT_MEM`, `rknn_set_weight_mem` | 컨텍스트끼리 가중치 공유 | 6개 프로세스가 같은 26 MB 모델을 각자 올림. **메모리 절약용**, 속도는 같을 것 | 미시험 |
| `rknn_set_batch_core_num` | 배치를 여러 코어로 분산 | 배치를 쓰지 않기로 함 | 해당 없음 |
| `RKNN_FLAG_PRIOR_HIGH/MEDIUM/LOW` | NPU 작업 우선순위 | 다른 NPU 작업이 없음 | 해당 없음 |
| `RKNN_FLAG_FENCE_IN/OUT_OUTSIDE`, `rknn_create_mem_from_fd`, `rknn_create_mem_from_phys` | 외부 dma-buf, 동기화 fence | **카메라/RGA 버퍼를 NPU에 직접 넘길 때** 사용. 지금 입력은 파일이라 미사용 | 카메라 구현 시 필요 |
| `RKNN_FLAG_EXECUTE_FALLBACK_PRIOR_DEVICE_GPU`, `fallback_prior_device` | NPU 미지원 연산을 GPU로 | 최적화 모델은 CPU 폴백이 없음. **기본 변환 전체 모델(baseline)에는 해당** | baseline은 기본값 유지 |
| `RKNN_FLAG_COLLECT_PERF_MASK`, `RKNN_QUERY_PERF_DETAIL` | 레이어별 시간 | 이번에 사용해 병목을 찾음 | **사용함** |
| `rknn_set_input_shape(s)`, 동적 입력 | 입력 크기 변경 | 해당 없음 | 해당 없음 |
| `rknn_custom_op.h` | 사용자 정의 연산 | 해당 없음 | 해당 없음 |
| `rknn_matmul_api.h` | NPU 전용 MatMul (fp16, int8, int4 조합) | 그래프 밖에서 kNN 행렬곱을 따로 NPU로 보낼 수 있음. 지금은 Conv로 그래프 안에서 처리 중이라 이점 불확실 | 미시험 |

## 3. 시험 우선순위

1. `remove_reshape` (변환만 바꿈, 병목이 Reshape였음)
2. SRAM 사용 (`RKNN_QUERY_MEM_SIZE`로 SRAM 크기부터 확인)
3. `quantized_algorithm=gdq`, 혼합 정밀도(`auto_hybrid`)와 `w8a16`: 속도가 아니라 **정확도 회복** 수단. 속도 비용을 같이 측정함
4. `compress_weight`, `compute_order`, `memory_plan_strategy`
5. 비동기 실행(`ASYNC_MASK`)과 가중치 공유: 프로세스 수와 메모리를 줄이는 쪽의 이점

## 4. 드라이버

- (2026-10-28 갱신) 보드를 Radxa 공식 Debian 12 이미지로 재설치하고 공식 저장소의 커널 업데이트(6.1.84-8)를 적용해 NPU 드라이버가 **0.9.8**이 됨(이전 Ubuntu 환경은 0.9.6). 런타임 2.5.0의 perf 모드 크래시는 드라이버 버전과 무관했음(0.9.6 / 5.10, 0.9.6 / 6.1, 0.9.8 / 6.1 모두 크래시). 아래 두 줄은 이전 환경의 기록임.
- 0.9.8이 Rockchip에서 배포되지만 이 OS용 공식 커널 패키지가 없고, 적용하려면 커널을 직접 빌드해야 함. **공식 배포만 쓰기로 한 기준에 따라 업데이트하지 않음.**
