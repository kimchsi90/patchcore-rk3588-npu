# PatchCore의 RK3588 NPU 최적화

이상 탐지 모델 PatchCore(WideResNet50)를 Rockchip RK3588 NPU(Radxa ROCK 5A)에서 실시간으로 돌리도록 최적화한 기록임. anomalib 기본 변환 그대로는 이미지 한 장에 약 1초가 걸렸고, 병목을 하나씩 찾아 고쳐 이미지당 4.97 ms(201 FPS)까지 줄였음. 정확도는 거의 그대로 유지함.

<br>

## 목표와 접근

- **목표:** 이미지당 8.3 ms 이하(120 FPS)를 내면서 정확도 손실은 최소로 유지
- **접근:** baseline을 라이브러리 기본값 그대로 먼저 재고, 프로파일링으로 시간을 가장 많이 쓰는 구간부터 하나씩 고침. 바꾼 항목마다 속도와 정확도를 다시 재서 채택 여부를 정함.
- **기준:** 같은 보드, 같은 측정 범위, 같은 조건(팬 켬, NPU 1,000 MHz 유지)에서 잰 값만 비교함.

<br>

## 결과 요약

MVTec AD 15개 카테고리 평균. 이미지 resize부터 anomaly map 생성까지 전부 포함한 시간임.

<div align="center">

| 항목 | baseline (anomalib 기본) | 최적화 | 변화 |
|:---:|:---:|:---:|:---:|
| 이미지당 시간 | 977 ms (1.02 FPS) | 4.97 ms (201.2 FPS) | 처리량 197배 |
| image AUROC | 0.9825 | 0.9795 | -0.0030 |
| 모델 파일 (20개 카테고리 합계) | 5,933 MB | 518 MB | -91% |
| 실행 메모리 (bottle) | 931 MB | 106 MB | -89% |
| 연속 실행 (팬 냉각, 입력 256 구성) | 측정 안 함 | 12시간 동안 FPS 변화 0.3 이내 | 열에 의한 저하 없음 |

</div>

- MVTec LOCO 5개 카테고리는 1,352 ms에서 5.23 ms(191.4 FPS)로 줄었음.
- 속도 여유(목표 120 FPS 대비 약 1.7배)를 정확도에 쓴 입력 256 구성도 있음. 평균 149.7 FPS에 image AUROC가 AD 0.9805, LOCO 0.9037임 ([보고서 8절](docs/NPU_REPORT_KR.md)).

<br>

## 두 구성의 차이

<div align="center">

| 항목 | baseline | 최적화 |
|:---:|:---:|:---:|
| 변환 | anomalib 기본 ONNX, RKNN 기본 변환 | 그래프를 직접 고친 ONNX, RKNN 변환 |
| 정밀도 | fp16 | INT8 (`mmse`, 보정 이미지 100장) |
| kNN 계산 | 거리 계산 후 `ArgMin`, `TopK` | 1x1 `Conv`와 `Max`로 NPU 안에서 계산 |
| memory bank | coreset 10%, 1536 ch | coreset 1%, 384 ch (random projection) |
| 입력 크기 | 256 | 224 |
| 실행 | Python, 배치 2 | C 파이프라인, 스레드 6개, big core 고정 |

</div>

<br>
## 문제와 해결

### 1. kNN 거리 계산이 시간의 80%를 차지함

- **문제:** baseline에서 bottle 한 장에 약 867 ms가 걸렸고 그중 약 80%가 kNN(가장 가까운 정상 패치 찾기)이었음.
- **원인:** memory bank 21,401행과 패치 1,024개의 거리를 fp16으로 모두 계산함(이미지당 약 67 GFLOP). 시간이 bank 행 수에 비례함(상관계수 0.9993).
- **해결:** 거리 계산을 bank를 가중치로 쓰는 1x1 `Conv`로 바꿔 NPU 그래프 안에 넣음. coreset을 10%에서 1%로, 채널을 1536에서 384로 줄이고 INT8로 양자화함.
- **결과:** bank가 21,401행에서 1,638행(bottle), 125.4 MB에서 0.6 MB로 줄어듦. 같은 그래프에서 INT8이 fp16보다 약 2.2배 빠름.

### 2. NPU가 지원하지 않는 `ReduceMax`가 CPU로 넘어감

- **문제:** kNN을 `Conv`로 바꾼 뒤 가장 가까운 행을 고르는 `ReduceMax`에서 NPU가 멈추고 기다림. screw는 NPU 사용률이 약 66%에 그침.
- **원인:** RK3588 NPU 연산자 목록에 `ReduceMax`가 없음. 레이어 프로파일에서 `Target=CPU`로 실행되고, bottle에서 약 16 ms와 CPU 약 3코어를 씀.
- **해결:** `Conv`를 여러 조각으로 나누고, 조각 출력끼리 NPU가 지원하는 원소별 `Max`로 합쳐 채널을 4~16배 줄임. 마지막 남은 채널만 CPU가 처리함. 나누는 단계 수는 카테고리마다 측정해서 고름.
- **결과:** 평균 +18.4%, 최대 +39.5% 빨라짐. fp32 출력은 비트 단위로 같음. 전부 NPU로 옮기면 오히려 느려지는 카테고리가 있어서(screw 135에서 107~110 FPS) 중간 지점을 택함.

### 3. bank가 32,767행을 넘으면 image AUROC가 떨어짐

- **문제:** baseline에서 pushpins, screw_bag 등 일부 카테고리의 image AUROC가 CPU 실행보다 낮음(pushpins -0.048). pixel AUROC는 정상이라 놓치기 쉬움.
- **원인:** NPU가 `ArgMin`, `TopK`의 인덱스를 int16으로 다룸. 32,768 이상이면 overflow로 음수가 됨(CPU 37,043이 NPU에서 -28,493, 차이 정확히 65,536). 틀린 이웃으로 점수를 보정해 image 점수만 틀어짐.
- **해결:** 최적화 구성은 인덱스 연산 없이 channel max만 써서 구조적으로 이 문제가 없음. bank도 3,065행 이하로 작음.
- **참고:** anomalib 기본 변환을 RK3588에서 쓸 때는 bank를 32,767행 이하로 유지해야 함.

### 4. Python 프로세스 6개가 메모리와 속도를 잡아먹음

- **문제:** NPU 코어 3개를 채우려고 Python 프로세스 6개를 띄우면 메모리가 약 816 MB이고, 워커가 little core로 밀리면 처리량이 최대 12% 떨어짐.
- **해결:** C 파이프라인 하나에 스레드 6개를 두고 `rknn_dup_context`로 가중치를 공유함. 프로세스를 big core(CPU 4~7)에 고정함.
- **결과:** 메모리 약 105 MB(87% 감소). 20개 카테고리 모두 같거나 빨라졌고 10%가 넘던 FPS 흔들림이 사라짐.

### 5. 연속 실행하면 열 때문에 느려짐

- **문제:** 팬 없이 돌리면 4.5분 만에 85 °C에 도달하고 NPU 클럭이 1,000 MHz에서 800 MHz로 내려감.
- **해결:** 팬 냉각을 운영 조건으로 정하고, 측정마다 NPU 최저 클럭과 최고 온도를 기록해 1,000 MHz 미만인 실행은 버림.
- **결과:** 입력 256 구성에서 팬을 켜고 bottle과 pushpins를 각각 2시간씩 3번(총 약 12시간) 돌렸을 때 FPS 변화 0.3 이내, 최고 73 °C, NPU 1,000 MHz 유지.

<br>

## 측정 조건

- 보드: Radxa ROCK 5A(RK3588), NPU 드라이버 0.9.8, librknnrt 2.5.0, 변환 RKNN-Toolkit2 2.5.0
- 데이터: MVTec AD 15개, MVTec LOCO AD 5개(구조적 결함)
- 시간 범위: 원본 프레임 resize부터 점수와 anomaly map까지 전부 포함
- 조건: 팬 켬, NPU와 DDR governor `performance`, NPU 1,000 MHz를 유지한 실행만 집계
- baseline은 anomalib 기본 내보내기와 RKNN 기본 변환을 바꾸지 않고 그대로 씀

<br>

## 한계

- 위치 표시 지표 AUPRO는 baseline보다 AD -0.0327, LOCO -0.0416 낮음(입력 224). 입력 256 구성에서 AD -0.0128, LOCO -0.0187까지 줄였음.
- `ReduceMax`가 CPU에서 도는 것은 런타임 2.3.x 프로파일과 2.5.0의 클럭 민감도로 확인했고, 2.5.0의 레이어별 시간은 프로파일 모드가 크래시해 직접 보지 못했음.
- 구현과 반복 측정은 AI 코딩 에이전트로 진행했고, 측정 조건과 채택 기준은 직접 정함.

<br>

## 문서

- [docs/NPU_REPORT_KR.md](docs/NPU_REPORT_KR.md): 전체 결과 보고서와 부록(병목 분석, 실험, 채택하지 않은 방법)
- [docs/PER_CATEGORY_KR.md](docs/PER_CATEGORY_KR.md): 20개 카테고리별 속도와 정확도
- [docs/REPRODUCE_KR.md](docs/REPRODUCE_KR.md): 환경 준비, 모델 빌드, 측정 재현 방법
- [reference_results/](reference_results/): 측정 원본 CSV와 로그

MVTec AD와 MVTec LOCO AD 데이터는 포함하지 않음(CC BY-NC-SA 4.0).
