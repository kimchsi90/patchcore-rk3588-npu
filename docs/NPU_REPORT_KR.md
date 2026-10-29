# PatchCore의 RK3588 NPU 최적화 결과 보고

작성일: 2026-10-29 (추가 검증 항목의 속도 측정 결과 반영)

<br>

## 핵심 결론

- <b>측정한 구성:</b> 두 구성 모두 20개 카테고리(AD 15, LOCO 5)에서 resize부터 anomaly map까지를 포함해 쟀음.

  - baseline: anomalib 기본 ONNX 내보내기와 RKNN 기본 변환(fp16)을 그대로 썼고 입력 256, coreset 10%임. 프로세스 1개, 배치 2로 NPU에서 실행했고 CPU governor는 기본값 `ondemand`임.

  - 최적화: 입력 224, projection으로 384 ch, coreset 1%, INT8(`mmse`)이고 kNN을 `Conv`와 `Max`로 쪼개 NPU에서 계산함. C 파이프라인(프로세스 1개, 스레드 6개)을 big core에 고정하고 NPU, DDR, CPU governor를 `performance`로 둠.

  - 공통: 팬을 켠 상태이고 NPU 클럭 1,000 MHz를 유지한 실행만 씀.

- <b>속도:</b> 이미지당 시간이 baseline(anomalib 기본, fp16) <b>AD 977 ms(1.02 FPS), LOCO 1,352 ms(0.74 FPS)</b>에서 최적화 후 <b>AD 4.97 ms(201.2 FPS), LOCO 5.23 ms(191.4 FPS)</b>로 줄었음. 처리량 기준 <b>AD 197배, LOCO 259배</b>이고 한 장을 처리하는 시간 기준으로는 AD 33배, LOCO 43배임.

- <b>정확도:</b> image AUROC가 AD에서 0.0030, LOCO에서 0.0023 낮음. 일부 카테고리(screw_bag 등)는 하락이 크지만 양자화 알고리즘을 검증 세트로 골라서 줄일 수 있음 (screw_bag은 `mmse` 0.8194에서 `normal` 0.8803).

- <b>속도 여유:</b> 목표는 <b>120 FPS</b>이고 최적화 구성은 AD 201.2 FPS, LOCO 191.4 FPS로 목표의 약 1.6~1.7배임. 이미지당 허용 시간으로 보면 8.3 ms 중 5 ms 안팎만 쓰고 있어서 약 3 ms의 여유가 있음. 이 여유를 정확도 개선에 쓸 수 있음.

  - 속도를 쓰지 않는 개선: image score를 최댓값에서 상위 10개 patch 평균으로 바꾸면 image AUROC가 AD 0.9795에서 0.9818, LOCO 0.8611에서 0.8797로 오름. baseline(AD 0.9825, LOCO 0.8634) 수준이거나 그 이상임.

  - 속도를 쓰는 개선: coreset 비율과 projection 차원을 키우면 정확도가 오름 (PC에서 양자화 없이 잰 fp32 기준으로 projection 768 ch, coreset 5%로 키우면 AD image +0.0037, screw는 0.9410에서 0.9691). 속도 비용은 bottle, screw, pushpins로 측정했음 (8절). 입력 224에서 coreset 5%는 126~156 FPS이고, projection 768 ch와 coreset 5%는 95~126 FPS, 입력 256에서 coreset 5%는 85~110 FPS임. screw는 coreset 5%(134 FPS)에서 image AUROC가 0.9133에서 0.9303(INT8 `normal`)으로 오르고 120 FPS 안에 들어옴.

- <b>메모리:</b> 모델 파일이 <b>5,933 MB에서 518 MB로 91% 줄었음</b> (20개 카테고리 합계. bottle은 241.3 MB에서 25.7 MB).

- <b>속도 이득의 원인:</b> kNN을 NPU 그래프 안으로 옮긴 것, INT8 양자화, CPU로 폴백되던 `ReduceMax`(채널 방향 최댓값을 구하는 연산)를 NPU 연산으로 바꾼 것임.

- <b>baseline의 문제:</b> memory bank가 32,767행을 넘으면 NPU의 int16 인덱스 overflow로 image 정확도가 떨어짐. 최적화 구성은 인덱스 연산을 쓰지 않아 이 문제가 없음 (부록 B).

- <b>운영 조건:</b> 연속 검사에는 팬 냉각이 필수임. 팬이 없으면 4.5분 만에 85 °C에 도달하고 NPU 클럭이 1,000 MHz에서 800 MHz로 내려감.

### 적용 권고

1. <b>최적화 구성을 적용함:</b> C 파이프라인, big core 고정, NPU와 CPU governor `performance`. 속도와 메모리 결과는 확정임.

2. <b>정확도가 크게 떨어지는 카테고리는 최적화를 덜 적용함:</b> 불량 예시가 포함된 검증 세트로 `normal`과 `mmse`의 image AUROC를 비교해 높은 쪽을 쓰면 평균 +0.0041, screw_bag은 +0.083임 (부록 G). 불량 예시가 없으면 `mmse`를 씀.

3. <b>image score를 상위 k개 평균으로 바꿈:</b> NPU 비용이 없고 CPU 비용도 측정 오차 안임 (20개 카테고리 평균 198.3 FPS로 변화 없음). 정확도가 오르므로 적용함. k는 10으로 시험했고 5와의 비교는 남아 있음.

4. <b>목표 120 FPS 안에서 정확도를 더 올림:</b> 속도 여유가 약 1.6~1.7배이므로 coreset 비율과 projection 차원을 키우는 조정을 카테고리별로 고름. 20개 카테고리 평균 기준 coreset 2%는 -8.7%(181.1 FPS, 가장 느린 카테고리 167.2 FPS)로 여유가 큼. coreset 5%, projection 768 ch, 입력 256 조합은 카테고리에 따라 120 FPS 아래로 내려가므로 카테고리마다 측정해서 고름 (8절).

용어는 부록 H에 있음.

<br>

## 목차

1. [전체 파이프라인](#1-전체-파이프라인)

2. [측정 환경과 데이터셋](#2-측정-환경과-데이터셋)

3. [baseline](#3-baseline)

4. [병목](#4-병목)

5. [적용한 최적화](#5-적용한-최적화)

6. [결과: 속도](#6-결과-속도)

7. [결과: 정확도](#7-결과-정확도)

8. [추가 검증 중인 항목](#8-추가-검증-중인-항목)

9. [한계와 미검증 항목](#9-한계와-미검증-항목)

### 부록

- [부록 A. int16 인덱스 overflow](#부록-a-int16-인덱스-overflow)

- [부록 B. baseline 속도의 구성](#부록-b-baseline-속도의-구성)

- [부록 C. ReduceMax 병목과 해결](#부록-c-reducemax-병목과-해결)

- [부록 D. NPU 코어 활용](#부록-d-npu-코어-활용)

- [부록 E. 최적화 세부 설정](#부록-e-최적화-세부-설정)

- [부록 F. 임계값 지표](#부록-f-임계값-지표)

- [부록 G. 양자화 알고리즘 선택 시험](#부록-g-양자화-알고리즘-선택-시험)

- [부록 H. 용어](#부록-h-용어)

- [부록 I. CPU에 남긴 단계와 이유](#부록-i-cpu에-남긴-단계와-이유)

- [부록 J. 속도 세부](#부록-j-속도-세부)

- [부록 K. 메모리 절감 상세](#부록-k-메모리-절감-상세)

- [부록 L. 최적화를 정하려고 한 실험](#부록-l-최적화를-정하려고-한-실험)

<br>

## 1. 전체 파이프라인

PatchCore는 학습된 가중치가 있는 CNN(backbone)과 학습된 가중치가 없는 kNN 두 부분으로 이루어짐. 학습은 backbone 학습이 아니라 정상 이미지의 patch feature로 memory bank를 만드는 것임. 추론은 patch마다 memory bank와의 최근접 거리를 구하고 그 최댓값을 image score로 씀.

### baseline의 실행 위치

<div align="center">

| 단계 | 실행 위치 | 내용 |
|:---:|:---:|:---:|
| 1. 입력과 resize | CPU | 프레임을 256x256으로 줄이고 <b>normalization</b>(픽셀 값 0~255를 255로 나눠 0~1의 float32로 바꿈)을 함 |
| 2. 정규화, backbone, patch feature | NPU (fp16) | ImageNet 평균과 표준편차로 정규화(모델 그래프 안에서 실행), WideResNet50 layer2, layer3, 3x3 pooling, 1536 ch |
| 3. kNN | NPU (fp16) | 거리 제곱 계산, `ArgMin`, `TopK`로 최근접 탐색과 이웃 가중치 계산 |
| 4. image score와 anomaly map | NPU (fp16) | 점수 정규화, anomaly map 생성 (모델 안에 포함) |

</div>

### 최적화 구성의 실행 위치

<div align="center">

| 단계 | 실행 위치 | 내용 |
|:---:|:---:|:---:|
| 1. 입력 | CPU | 카메라 또는 파일에서 원본 프레임(예: 900x900)을 받음 |
| 2. resize | CPU | 224x224로 줄임. Pillow BILINEAR, 약 5.7 ms. 값은 uint8 0~255 그대로 두고 normalization은 하지 않음 |
| 3. normalization과 정규화 | NPU | <b>normalization(0~255를 0~1로)과 정규화(ImageNet 평균과 표준편차)를 모두</b> RKNN 모델에 내장해서 NPU가 처리함 |
| 4. backbone | NPU (INT8) | WideResNet50 layer2, layer3 feature |
| 5. patch feature와 projection (차원 축소) | NPU (INT8) | 3x3 pooling 후 <b>projection으로 차원을 1536 ch에서 384 ch로 줄임</b>. 28x28 patch |
| 6. kNN 거리 | NPU (INT8) | memory bank와의 유사도를 `Conv`로 계산함 (bank 행 하나가 출력 채널 하나). `Conv`를 2^L개로 쪼개고 `Max`로 채널을 반복해서 줄여 약 100~500 ch만 출력 |
| 7. channel max | CPU | 남은 채널 중 가장 큰 값을 CPU가 고름 (patch와 가장 가까운 bank 행의 유사도) |
| 8. distance | CPU | patch마다 feature의 제곱합에서 NPU가 구한 항 m을 빼서 거리 제곱을 만들고 제곱근을 취함 |
| 9. image score | CPU | patch 점수의 최댓값 |
| 10. anomaly map | CPU | 28x28 점수 맵을 nearest로 확대하고 가우시안 블러(sigma 4) |

</div>

- projection은 차원 축소임. 1536 ch의 patch feature를 고정된 무작위 행렬(1x1 `Conv`)로 384 ch로 줄여서 거리 계산량을 줄이며, 이 문서에서는 차원 축소를 projection이라는 이름 하나로 씀.

- 용어: 이 문서에서 normalization은 픽셀 값 0~255를 0~1로 바꾸는 변환이고, 정규화는 ImageNet 평균과 표준편차로 맞추는 처리임. 두 구성 모두 두 가지를 거치고 위치만 다름. <b>baseline은 normalization을 CPU가, 정규화를 모델 그래프(NPU)가 하고, 최적화 구성은 둘 다 RKNN 모델에 내장해 NPU가 함.</b>

- 3번에서 6번까지가 하나의 RKNN 그래프이고 NPU 호출은 프레임당 1회임. memory bank는 모델에 상수로 들어 있고 카테고리마다 모델이 따로 있음.

- 7번부터 10번까지를 CPU에서 하는 이유는 부록 I에 있음.

- NPU 코어 3개에 실행 단위 6개(코어당 2개)를 두어 서로 다른 프레임을 동시에 처리함.

<br>

## 2. 측정 환경과 데이터셋

<div align="center">

| 항목 | 값 |
|:---:|:---:|
| 보드 | Radxa ROCK 5A (RK3588), RAM 8 GB |
| OS | Radxa 공식 Debian 12 이미지, 커널 6.1.84-8-rk2410 |
| NPU 드라이버 | rknpu 0.9.8 |
| 런타임 | librknnrt 2.5.0 |
| 변환 도구 | RKNN-Toolkit2 2.5.0 (PC) |
| CPU | 8코어. big core 4개(Cortex-A76, CPU 4~7)와 little core 4개(Cortex-A55, CPU 0~3) |
| NPU | 코어 3개 (0, 1, 2) |
| NPU와 DDR | governor `performance` 고정 (NPU 1,000 MHz, DDR 2,112 MHz) |
| CPU governor | 최적화 구성은 `performance`, baseline은 기본값 `ondemand` |
| 냉각 | 팬 켬 |

</div>

- 모든 속도에서 NPU 클럭이 1,000 MHz 미만인 실행은 제외함.

- MVTec AD 15개 카테고리와 MVTec LOCO AD의 구조적 결함 5개 카테고리를 사용함. 모델은 카테고리마다 별도로 만들며, 학습은 정상 이미지로 memory bank를 만드는 것임.

- 지표는 image AUROC(불량 이미지 판별)와 pixel AUROC(불량 위치 판별)임. 카테고리별 테스트 세트가 작아서 image AUROC는 약 0.01 흔들릴 수 있음.

<br>

## 3. baseline

<div align="center">

| 항목 | 내용 |
|:---:|:---:|
| 모델 | anomalib PatchCore, WideResNet50, 입력 256x256, 특징 1536 ch, coreset 10% |
| 내보내기 | anomalib 기본 ONNX 내보내기. 정규화와 후처리가 그래프에 포함됨 |
| 변환 | RKNN-Toolkit2 기본 변환. fp16이며 양자화 없음 |
| 실행 | 모델 전체가 NPU에서 실행됨. 프로세스 1개, 배치 2 |
| 속도 | AD 평균 977 ms(1.02 FPS), LOCO 평균 1,352 ms(0.74 FPS) (이미지당) |
| 정확도 | AD image 0.9825 / pixel 0.9797, LOCO image 0.8634 / pixel 0.9745 |

</div>

- baseline이 느린 이유는 resize 같은 CPU 작업이 아니라 모델이 NPU에서 오래 도는 것임. 이미지당 시간의 99.5%가 모델 실행이고 그중 대부분이 kNN임 (부록 B).

- memory bank가 32,767행을 넘는 카테고리는 NPU의 int16 인덱스 overflow 때문에 image AUROC가 낮게 나옴. 최적화 구성에서는 이 문제가 생기지 않음 (부록 A).

<br>

## 4. 병목

### 연산 배치의 원칙

- NPU는 `Conv` 같은 정형 연산을 빠르게 처리하고, NPU가 지원하지 않는 연산(예: `ReduceMax`)과 규모가 작은 연산은 CPU가 처리함.

- 연산을 NPU로 옮기면 CPU의 일은 줄지만 NPU의 일은 늘어남. 그래프 중간에 NPU가 지원하지 않는 연산이 있으면 NPU와 CPU 사이에서 결과를 주고받는 시간과 대기가 생김.

- 프레임 하나는 NPU와 CPU가 번갈아 처리하므로 둘 중 더 바쁜 쪽이 처리 속도를 정함. 어느 쪽이 더 바쁜지는 카테고리마다 다름 (bottle은 NPU 사용률 약 93%, screw는 약 66%).

- 카테고리마다 다른 이유는 memory bank의 크기가 다르기 때문임. coreset 1% 기준으로 bank 행 수가 470(toothbrush)에서 3,065(hazelnut)까지 다름. bank가 클수록 kNN `Conv`의 출력 채널이 늘어서 NPU의 계산이 늘고, CPU에서 도는 `ReduceMax`가 처리할 채널도 같이 늘어남. bank가 큰 screw(2,508행)는 CPU의 `ReduceMax`가 병목이 되어 NPU가 놀고, bank가 작은 bottle(1,638행)은 NPU가 계속 바쁨.

- 이 설명의 근거는 bank가 큰 카테고리일수록 `Conv` 분할의 이득이 컸다는 측정임. `Conv`가 청크 2개로 나뉘는 카테고리(bank 2,195행 이상)는 분할로 +33~40%, 청크 1개 카테고리는 +3~12%가 올랐음. 청크별 CPU 시간을 직접 재지는 않았음 [추정].

- 따라서 NPU로 옮길수록 빠르다는 규칙은 성립하지 않음. `ReduceMax` 대체에서 끝까지 NPU로 옮기면 screw가 135에서 107~110 FPS로 느려졌고, CPU로만 처리하면 NPU가 바쁜 bottle이 5% 느려졌음. 단계마다 옮겼을 때 늘어나는 NPU 시간과 줄어드는 CPU 시간을 측정해서 정했음.

### 병목 목록

<div align="center">

| 구간 | 내용 |
|:---:|:---:|
| fp16 | 같은 그래프에서 fp16이 INT8보다 <b>약 2.2배 느림</b> |
| kNN 거리와 최솟값 탐색 | baseline 시간의 <b>약 80%</b> (bottle 기준). memory bank가 클수록 길어짐 (hazelnut 1,488 ms(0.67 FPS), toothbrush 366 ms(2.73 FPS)) |
| `ReduceMax` | RK3588 NPU 연산자 문서(V2.5.0)의 NPU 목록에 없고 CPU 목록에 있음. 런타임 2.3.x의 레이어 프로파일에서 <b>CPU로 실행됨</b>(`Target=CPU`)이며 bottle에서 1.28 MB를 줄이는 데 약 16 ms임. 런타임 2.5.0은 프로파일이 크래시해서 직접 확인하지 못함 |
| 입력 크기 | 256에서 224로 줄이면 backbone 시간이 줄어듦 (구 환경 측정, 구조 기준 처리 상한 101에서 125 FPS) |
| NPU 코어 활용 | 프레임 하나를 처리하는 동안 NPU 코어가 idle인 시간이 있음 (부록 D) |
| CPU 스케줄 | 워커 스레드가 little core로 밀리면 처리량이 <b>최대 12% 떨어짐</b> |

</div>

- 후처리와 resize를 모두 없애면 FPS가 2~4% 오름. 이 정도 이득도 가치가 있어서 anomaly map을 NPU로 옮기는 시험은 추가 검증 항목에 넣음. 다만 가장 큰 병목은 아님 (`ReduceMax` 대체는 평균 +18.4%).

- 자세한 내용은 부록 C(`ReduceMax`)와 부록 D(NPU 코어 활용)에 있음.

<br>

## 5. 적용한 최적화

<div align="center">

| 최적화 | 내용 | 효과 |
|:---:|:---:|:---:|
| kNN을 `Conv`로 변환 | 거리 계산을 memory bank를 가중치로 쓰는 1x1 `Conv`로 바꿔 NPU 그래프에 넣음 | 모델 하나로 통합, 모델 간 복사 20~40 ms 제거 |
| `ArgMin`, `TopK` 제거 | 인덱스 연산 없이 `Conv` 출력의 channel max만 사용, 이웃 가중치 계산 안 함 | int16 인덱스 overflow가 구조적으로 없음 |
| projection (차원 축소) | 1536 ch를 384 ch로 줄이는 차원 축소. 고정된 무작위 행렬을 쓰는 1x1 `Conv`임 | 거리 계산량 감소 |
| coreset 1% | memory bank를 10%에서 1%로 줄임 | 거리 계산량 감소 |
| 입력 224 | 256에서 224로 줄임 | backbone 시간 감소, fp32 image AUROC 0.0004 하락 |
| INT8 `mmse` | 100장으로 캘리브레이션, 알고리즘 `mmse` | INT8로 fp16보다 약 2.2배 빠름. `mmse`는 `normal`보다 image AUROC가 높음 (AD +0.0097) |
| projection (차원 축소) 위치 변경 | 차원 축소를 layer3 업샘플 앞으로 옮김 | 18개 카테고리 모두 빨라짐, 평균 +3.3% (선형 연산이라 결과가 수학적으로 같음) |
| `ReduceMax`를 NPU 연산으로 대체 | `Conv`를 쪼개서 `Max` 연산으로 채널을 줄이고 마지막 channel max만 CPU가 계산함 | 카테고리 선택 후 평균 +18.4%, 최대 +39.5% |
| 코어당 프로세스 2개 | NPU 코어 3개에 프로세스 6개 | 처리량 약 1.9배 (구 환경 측정, bottle 768 ch) |
| 배치 1 | 배치 2, 4는 각각 8~10%, 5~6% 느림 | 배치 1 유지 |
| C 파이프라인 | 프로세스 1개, 스레드 6개, `rknn_dup_context`로 가중치 공유 | 파이썬 파이프라인(프로세스 6개) 대비 AD +2.2%, LOCO +9.8% (둘 다 고정 없음, `performance`. 3개 카테고리에서는 느림), 메모리 약 105 MB (파이썬 약 816 MB) |
| big core 고정 | C 프로세스를 big core 4~7에 고정 | 고정하지 않은 C 대비 AD +2.2%, LOCO +0.1%. 20개 모두 같거나 빠르고 bottle, pill, tile의 10% 넘는 흔들림이 사라짐 |

</div>

- 세부 설정(쪼개는 단계 수 선택, big core 고정)은 부록 E에, 이 최적화를 정하려고 한 실험(채택하지 않은 것 포함)은 부록 L에 있음.

### 메모리 절감

<div align="center">

| 항목 | 비교 대상 | 최적화 | 절감 |
|:---:|:---:|:---:|:---:|
| 모델 파일 (20개 카테고리 합계) | baseline 5,933 MB (fp16) | 518 MB (INT8) | 91.3% (카테고리별 76.5~93.5%) |
| 모델 파일 (bottle) | baseline 241.3 MB | 25.7 MB | 89.3% |
| memory bank 행 수 (bottle) | baseline 21,401행 (10%, 256 입력) | 1,638행 (1%, 224 입력) | 92.3% |
| memory bank 크기 (bottle) | baseline 125.4 MB (1536 ch, float32) | 0.6 MB (384 ch, INT8) | 99.5% |
| 런타임 메모리 (RSS, 프로세스가 물리 메모리에 올려 둔 크기), 실행 단위 6개 | 최적화 파이썬 파이프라인 약 816 MB (프로세스 6개) | 약 105 MB (C 파이프라인, 프로세스 1개) | 87% |
| 가중치 메모리, 컨텍스트 6개 | 최적화 C 215 MB (독립 `rknn_init`) | 90 MB (`rknn_dup_context`로 공유) | 58% |

</div>

- 정밀도만으로는 모델 파일이 절반이 되어야 함(fp16 2바이트에서 INT8 1바이트). 실제로는 bottle 기준 약 1/9, 20개 합계 약 1/11이 된 것은 memory bank가 함께 줄었기 때문임. bank는 모델 파일 안에 상수로 들어 있고, 행 수가 21,401에서 1,638으로(coreset 10%에서 1%), 채널이 1536에서 384로, 정밀도가 float32에서 INT8로 줄어서 125.4 MB에서 0.6 MB가 되었음.

- baseline 모델 파일(241.3 MB)의 구성 요소별 크기(backbone, bank 등)는 나눠서 확인하지 않았음.

- 메모리 절감 상세와 RSS 설명은 부록 K에 있음.

<br>

## 6. 결과: 속도

아래 최적화 구성 값은 같은 보드, 같은 세션에서 20개 카테고리(AD 15, LOCO 5)를 팬을 켠 상태로 측정한 것이고 모든 실행에서 NPU가 1,000 MHz를 유지했음. baseline은 별도 세션의 값임.

<div align="center">

| 구성 | 실행 방식 | CPU 코어 배치 | CPU governor | AD 시간 (FPS) | AD 배수 | LOCO 시간 (FPS) | LOCO 배수 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| baseline | 프로세스 1개, 배치 2 | 8개 코어 전체 사용 (기본값) | `ondemand` | 977 ms (1.02) | - | 1,352 ms (0.74) | - |
| 최적화, 파이썬 파이프라인 | 프로세스 6개 (NPU 코어당 2개) | 8개 코어 전체 사용 (기본값) | `performance` | 5.20 ms (192.6) | 188배 | 5.75 ms (174.2) | 235배 |
| 최적화, C 파이프라인 | 프로세스 1개, 스레드 6개 (NPU 코어당 2개) | 8개 코어 전체 사용 (기본값) | `ondemand` | 5.07 ms (197.4) | 193배 | 5.30 ms (188.7) | 255배 |
| 최적화, C 파이프라인 | 프로세스 1개, 스레드 6개 (NPU 코어당 2개) | 8개 코어 전체 사용 (기본값) | `performance` | 5.09 ms (196.9) | 192배 | 5.23 ms (191.3) | 259배 |
| <b>최적화, C 파이프라인</b> | <b>프로세스 1개, 스레드 6개 (NPU 코어당 2개)</b> | <b>big core 4개에 프로세스 고정 할당</b> | <b>`performance`</b> | <b>4.97 ms (201.2)</b> | <b>197배</b> | <b>5.23 ms (191.4)</b> | <b>259배</b> |

</div>

배수는 baseline 이미지당 시간(AD 977 ms, LOCO 1,352 ms)을 해당 행의 이미지당 시간으로 나눈 값임. 굵은 행이 최종 최적화 구성임.

### 결과 해석

- <b>향상 배수는 처리량 기준임.</b> baseline 시간을 최적화 구성의 시간으로 나눈 값이 AD 197배, LOCO 259배임(마지막 행). 최적화 구성은 실행 단위 6개가 동시에 한 장씩 처리하므로, 한 장을 처리하는 시간은 AD 약 30 ms, LOCO 약 31 ms이고 baseline 대비로는 AD 33배, LOCO 43배임. 배수 중 약 6배는 동시 처리에서 나옴.

- <b>C 파이프라인이 항상 파이썬 파이프라인보다 빠른 것은 아님.</b> big core 고정 없이 같은 조건(`performance`)에서 비교하면 C가 평균 AD +2.2%, LOCO +9.8% 빠르지만, 20개 중 17개에서만 빠르고 bottle(-7.6%), pill(-6.9%), tile(-6.2%)에서는 느림. 이 세 카테고리는 스레드가 little core로 밀리는 영향이 큰 곳임 (부록 D).

- <b>big core 고정이 이 차이를 없앰.</b> C 파이프라인에서 고정하면 20개 모두 파이썬 파이프라인보다 빠르고, 고정하지 않은 C 파이프라인 대비 AD +2.2%, LOCO +0.1%임. 그 위에 위 세 카테고리의 10% 넘는 흔들림이 사라짐. 파이썬 프로세스에 `taskset -c 4-7`을 적용한 측정은 하지 않아서, C의 이득 중 고정 효과와 구현 효과를 파이썬 쪽에서는 분리하지 못했음.

<br>

## 7. 결과: 정확도

<div align="center">

| 구성 | AD image / pixel | LOCO image / pixel |
|:---:|:---:|:---:|
| baseline | 0.9825 / 0.9797 | 0.8634 / 0.9745 |
| baseline, CPU 기준 (같은 ONNX를 CPU에서 실행) | 0.9824 / 0.9797 | 0.8839 / 0.9745 |
| 최적화 | 0.9795 / 0.9754<br>(-0.0030 / -0.0044) | 0.8611 / 0.9645<br>(-0.0023 / -0.0100) |

</div>

- 최적화 행의 괄호 안은 baseline 대비 차이임.

- LOCO의 보드 baseline은 앞의 int16 인덱스 overflow 때문에 CPU 기준보다 낮음. CPU 기준 대비로는 <b>LOCO image가 0.0228 낮음</b>.

- AD image 하락(약 0.0029) 중 입력 224, 384 ch, coreset 1%로 줄인 알고리즘 설정에서 약 0.0017, INT8 양자화에서 약 0.0012가 나옴.

### 정확도가 크게 떨어지는 카테고리

평균은 하락이 작지만 카테고리별로는 크게 떨어지는 곳이 있음. CPU 기준 대비 image AUROC가 0.02 넘게 낮은 카테고리는 다음 세 곳이고, 나머지는 0.02 안쪽이거나 더 높음 (splicing_connectors 0.017, breakfast_box 0.012).

<div align="center">

| 카테고리 | CPU 기준 | 최적화 | 차이 | 원인 | 최적화를 덜 적용한 결과 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| screw_bag | 0.9005 | 0.8194 | -0.081 | 양자화 알고리즘. 같은 그래프에서 `mmse`가 `normal`보다 낮음 | `normal`로 변경: <b>0.8803</b>. 속도는 같음 |
| screw | 0.9766 | 0.9447 | -0.032 | 알고리즘 설정(224 입력, 384 ch, coreset 1%) | fp32에서 projection을 768 ch로, coreset을 5%로 키우면 0.9691 (현재 384 ch, 1%). INT8과 속도는 측정 중 |
| grid | 0.9900 | 0.9616 | -0.028 | 양자화 (같은 설정의 fp32는 0.9808) | `normal`로 변경: <b>0.9741</b>. 속도는 같음 |

</div>

- 양자화 알고리즘은 카테고리마다 낫고 못함이 다름. 대부분은 `mmse`가 낫거나 비슷하지만(juice_bottle +0.20, toothbrush +0.056, pill +0.035) screw_bag과 grid는 `normal`이 높음 (+0.061, +0.013). 알고리즘은 그래프 구조에 영향이 없어서 속도가 같음 (같은 그래프에서 18개 카테고리를 `normal`과 `mmse`로 재면 평균 차이 +0.5%, 범위 -1.3~+3.1%).

- 최적화를 덜 적용하는 수단은 두 가지임. 하나는 속도 손해 없는 양자화 알고리즘 변경이고, 다른 하나는 projection 차원과 coreset을 키우는 것으로 이 경우 bank와 연산량이 늘어서 속도가 떨어짐. 속도 비용은 측정 중임.

- 위 표의 조정은 테스트 정답을 보고 고른 것이라 테스트 세트에 맞춘 결과일 수 있음. 테스트 이미지를 반으로 나눠 한쪽으로 고르고 다른 쪽에서 평가해도 이득이 남음 (부록 G).

- F1이 가장 높아지는 임계값에서의 판정 지표는 부록 F에 있음. <b>최적화 구성의 F1이 baseline보다 AD 0.006, LOCO 0.014 낮음</b> (FP가 올라감).

<br>

## 8. 추가 검증 중인 항목

현재 최적화 구성에서 한 가지씩 바꿔 본 시험임. 목표(120 FPS)보다 속도 여유가 있어서 정확도를 올리는 방향의 시험임. 정확도는 INT8 보드 결과로, 속도는 팬을 켠 상태에서 20개 카테고리 전체로 측정했음 (기준은 1% coreset, `performance` 평균 198.3 FPS, AD 200.8, LOCO 190.8). 표의 수치는 모두 현재 구성 대비 변화량임.

<div align="center">

| 바꾼 것 | 정확도 변화 (현재 구성 대비) | 속도 비용 |
|:---:|:---:|:---:|
| <b>image score를 최댓값에서 상위 k개 patch 평균으로 변경</b> (k=10으로 시험) | image AUROC: AD 0.9795에서 0.9818, LOCO 0.8611에서 0.8797. F1(best): AD 0.9718에서 0.9775, LOCO 0.7706에서 0.7982. LOCO의 이득 대부분은 pushpins와 screw_bag에서 나오고 capsule(-0.0095)과 metal_nut(-0.0064)은 하락 | NPU 시간 없음. CPU 비용은 측정 오차 안임 (평균 198.3 FPS로 동일) |
| anomaly map의 가우시안 블러 sigma를 4에서 8로 변경 | pixel AUROC: AD +0.0001, LOCO +0.0045 | 평균 -2.7% (193.1 FPS). AD -1.4%(197.9 FPS), LOCO -6.3%(178.7 FPS). breakfast_box가 가장 크게 -11.2%(168.4 FPS) |
| coreset 비율을 1%에서 2%로 변경 (memory bank 2배) | image AUROC: AD +0.0005, LOCO +0.0132. pixel AUROC: AD +0.0021, LOCO +0.0061. F1(best): AD 0.9718에서 0.9737, LOCO 0.7706에서 0.7863 | 평균 -8.7% (181.1 FPS). AD 184.5, LOCO 170.9 FPS. 가장 느린 카테고리는 hazelnut 167.2 FPS |
| anomaly map 생성을 CPU에서 NPU로 이동 | 수치가 같은지 확인 필요 (nearest 확대와 가우시안 블러를 `Resize`와 `Conv`로 표현) | 이론상 최대 +2~4%에서 NPU 시간 증가분을 뺀 값. 아직 측정하지 않음 |

</div>

- 이 중 <b>상위 k개 평균이 비용 대비 효과가 가장 큼.</b> 속도 비용이 없으므로 적용하고, k는 5와 10 중에서 정확도로 정함 (속도는 같음).

- <b>카테고리별 최적화 수준 조절</b>: 양자화 알고리즘은 불량 예시가 있는 검증 세트로 고르는 방법이 효과가 있음 (부록 G). projection의 축소 후 ch 수, 입력 크기, coreset 비율을 키우는 조정의 속도 비용은 아래 표와 같음.

### projection 차원, 입력 크기, coreset 비율 조합

bottle(NPU가 병목), screw(CPU가 병목), pushpins(가장 큰 LOCO bank)로 측정했음. Conv 분할 깊이(K)는 현재 구성 값에 고정했고(bottle 420, 나머지 275), 모델은 INT8 `normal`임. 정확도 비교의 기준은 같은 알고리즘의 현재 구성임.

<div align="center">

| 입력 / projection / coreset | bottle FPS | screw FPS | pushpins FPS | screw image AUROC | pushpins image AUROC |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 224 / 384 ch / 1% (현재 구성) | 203.6 | 194.3 | 189.8 | 0.9133 | 0.8064 (`mmse`) |
| 224 / 384 ch / 5% | 155.9 | 134.3 | 126.0 | 0.9303 | 0.8141 |
| 224 / 768 ch / 1% | 186.9 | 173.8 | 167.5 | 0.9229 | 0.7975 |
| 224 / 768 ch / 5% | 125.5 | 102.7 | 95.0 | 0.9574 | 0.8235 |
| 256 / 384 ch / 1% | 154.4 | 145.4 | 142.4 | 0.9205 | 0.8024 |
| 256 / 384 ch / 5% | 110.0 | 91.5 | 84.8 | 0.9393 | 0.8290 |
| 256 / 768 ch / 5% | 87.2 | 69.2 | 63.6 | 0.9535 | 0.8298 |

</div>

- 120 FPS를 넘는 조합 중 screw는 224 / 384 ch / 5%(134.3 FPS, +0.0170)가, pushpins는 같은 조합(126.0 FPS)이 가장 정확함. 120 FPS 여유는 각각 +14.3, +6.0 FPS임.
- bottle은 모든 조합에서 image AUROC가 1.0000이라 정확도를 올릴 여지가 없음.
- pushpins의 기준값은 `mmse`이고 나머지 행은 `normal`이라 알고리즘 차이가 섞여 있음. 같은 알고리즘 기준값은 측정하지 않았음.
- K를 다시 맞추면 속도가 조금 오를 수 있으나 측정하지 않았음.

<br>

## 9. 한계와 미검증 항목

- <b>카메라, ISP, 트리거 등 실제 입력 경로</b>와 실제 프레임 분배, 결과 전달 인터페이스는 구현하지 않았고 측정하지 않음. 속도는 저장된 프레임 반복 입력 기준임.

- <b>실제 불량 판정 임계값은 정하지 않음.</b> 부록 F의 지표는 테스트 정답으로 고른 임계값 기준의 상한이며, 실제 임계값은 제품의 검증 점수로 정해야 함.

- 코어 분산은 한 프레임의 지연을 늘림(구 환경 측정 25 ms(40 FPS)에서 39 ms(26 FPS)). 검사 위치와 불량 배출 위치 사이 이동 시간이 수십 ms 이하면 단일 프로세스 방식이 필요함.

- LOCO의 논리적 결함(부품 개수와 위치 오류)은 대상에서 제외했고, MVTec AD 2는 링크가 열리지 않아 측정하지 못함.

- AUROC 반복 측정의 편차는 측정하지 않았고, 카테고리별 테스트 세트가 작음.

- RKNN 변환은 매번 같은 결과를 내지 않을 수 있음(같은 입력에서 한 번 확인). 변환한 모델은 CPU 결과와 비교해서 확인해야 함.

- 런타임 2.5.0은 레이어 프로파일(perf 모드)이 크래시해서 새 런타임의 레이어별 시간은 없음. 그래서 `ReduceMax`가 2.5.0에서 실제로 CPU로 도는지는 직접 확인하지 못했고, 문서, 2.3.x 프로파일, CPU 클럭 민감도(부록 C)에 근거함. 2.5.0에서 `Conv` 분할이 +18.4%(최대 +39.5%) 이득이었다는 측정은 `ReduceMax`가 그래프 안에서 느리다는 것까지만 보여 줌.

<br>

## 부록 A. int16 인덱스 overflow

baseline(anomalib 기본 내보내기를 RKNN 기본 변환으로 NPU에서 실행)에서 memory bank가 32,767행을 넘는 카테고리는 image AUROC가 낮게 나옴. pixel AUROC는 영향이 없음.

- 배경: anomalib은 가장 가까운 bank 행의 번호(인덱스)를 `ArgMin`과 `TopK`로 구하고, 이 번호로 이웃을 찾아 image score를 보정함.

- 원인: NPU가 `ArgMin`과 `TopK`가 돌려주는 인덱스를 int16으로 다룸. 인덱스가 32,768 이상이면 overflow가 발생해서 음수가 됨. pushpins에서 CPU의 인덱스 37,043이 NPU에서 -28,493으로 나왔고 차이는 정확히 65,536임.

- 결과: 인덱스가 틀리면 엉뚱한 bank 행을 이웃으로 가져와서 가중치가 무너짐 (CPU 1.0000, NPU 0.0669 등). 패치 점수와 anomaly map은 정상이라 image만 떨어지고 pixel은 같음.

- 영향: baseline의 image AUROC가 CPU 기준(같은 ONNX를 CPU에서 실행)보다 다음만큼 낮음.

<div align="center">

| 카테고리 | bank 행 수 | image AUROC 차이 (보드 baseline 대 CPU 기준) |
|:---:|:---:|:---:|
| pushpins | 38,092 | -0.048 |
| screw_bag | 36,864 | -0.034 |
| juice_bottle | 34,304 | -0.010 |
| breakfast_box | 35,942 | -0.006 |
| splicing_connectors | 36,864 | -0.005 |
| hazelnut | 40,038 | 0.000 (AUROC가 1.0이라 포화) |
| screw | 32,768 | -0.0003 (최대 인덱스가 32,767이라 overflow 없음) |

</div>

- 행 수가 32,767 이하인 나머지 13개 카테고리는 CPU 기준과의 차이가 0.0012 이하임.

최적화 구성에서는 이 문제가 생기지 않으며 이유는 두 가지임.

- 인덱스 연산이 없음. kNN을 `Conv`와 `Max` 연산으로 계산하고 channel max만 구하므로 `ArgMin`과 `TopK`를 쓰지 않음. image score도 최대 패치 거리만 쓰고 이웃 가중치는 계산하지 않음.

- bank가 작음. coreset을 1%로 줄여서 행 수가 470(toothbrush)에서 3,065(hazelnut)까지이고 32,767보다 훨씬 작음.

적용할 때의 주의점은 다음과 같음.

- RK3588에서 anomalib 기본 내보내기를 그대로 쓰려면 memory bank를 32,767행 이하로 유지해야 함 (예: coreset 비율을 낮춤). 그렇지 않으면 image 점수가 틀어지는데 pixel 지표로는 드러나지 않음.

- 최적화 구성에서 coreset 비율을 올리더라도 `Conv`와 `Max` 구조를 유지하면 인덱스 문제는 없음. 단 bank가 커지면 NPU 시간이 늘어남.

- 위 표의 baseline 값은 overflow 때문에 낮아진 값이므로, 최적화 구성과 정확도를 비교할 때는 CPU 기준 값을 함께 봐야 함 (LOCO image: CPU 기준 0.8839, baseline 0.8634, 최적화 0.8611).

<br>

## 부록 B. baseline 속도의 구성

baseline의 이미지당 시간은 프레임을 받아서 점수와 anomaly map이 나올 때까지를 모두 포함함. 원본 프레임의 resize와 float 변환도 포함하며, 20개 카테고리 평균은 다음과 같음.

<div align="center">

| 구간 | 시간 | 비중 |
|:---:|:---:|:---:|
| 전처리 (resize와 float 변환) | 5.4 ms | 0.5% |
| 모델 실행 (NPU, 정규화와 후처리 포함) | 1,065.6 ms | 99.5% |
| 합계 | 1,071.1 ms (0.93 FPS) | 100% |

</div>

- baseline이 느린 이유는 resize나 CPU 쪽 추가 작업이 아니라 모델 자체가 NPU에서 오래 도는 것임. 전처리는 이미지당 5 ms 안팎이라 1 FPS 수준의 시간에 거의 영향이 없음.

- 모델 실행 시간은 memory bank 행 수에 비례함. 20개 카테고리에서 이미지당 시간 = 170 ms + 0.0325 ms x 행 수로 맞고 상관계수가 0.9993임. 행 수는 6,144(toothbrush)에서 40,038(hazelnut)까지이며 시간은 366 ms(2.73 FPS)에서 1,488 ms(0.67 FPS)임.

- 이 식으로 보면 bottle(21,401행)의 약 867 ms(1.15 FPS) 중 약 696 ms(80%)가 kNN이고 나머지 약 170 ms가 backbone, 정규화, 후처리, 전처리임.

- kNN의 계산량은 bottle 기준 이미지당 약 67 GFLOP임 (1,024 patch x 21,401행 x 1,536 ch x 2). 이 계산이 fp16으로 실행되고 `ArgMin`, `TopK`가 뒤따름.

- 최적화 구성의 시간에도 resize(Pillow, 약 5.7 ms)와 후처리, anomaly map 생성이 모두 들어 있음. 두 구성 모두 같은 범위(resize부터 anomaly map까지)를 측정함.

<br>

## 부록 C. ReduceMax 병목과 해결

- 발생 위치: kNN을 `Conv`로 계산하면 memory bank 행 하나가 출력 채널 하나가 됨(bottle은 1,638 ch, 28x28 위치마다). 가장 가까운 행을 찾는 일은 부호를 바꾼 거리의 채널 방향 최댓값을 구하는 것과 같고, 이 연산이 `ReduceMax`임.

- 이 최댓값을 `Reshape`, `Transpose`, `MaxPool`로 표현하던 것을 `ReduceMax`로 바꾸면 bottle이 152.0에서 192.8 FPS(+27%), AD 15개 평균이 131.2에서 179.7 FPS(+37%)로 빨라졌고 fp32 출력은 완전히 같았음.

- 문제: RK3588 NPU 연산자 문서(V2.5.0)의 NPU 목록에 `ReduceMax`가 없고(CPU 목록에 있음. NPU용 명세는 RK3576과 RV1126B에만 있음), 런타임 2.3.x의 레이어 프로파일에서 `Target=CPU`로 실행됨. NPU는 이 연산 앞에서 결과를 CPU로 넘기고 기다림. bottle에서 약 128만 개 원소를 줄이는 데 약 16 ms가 들고, 이 연산 하나가 CPU 약 3.1코어분을 차지함.

- 영향: NPU가 idle 상태가 됨. screw는 NPU 사용률이 약 66%에 그치고, bottle은 약 93%로 NPU가 병목임. 카테고리마다 NPU와 CPU의 균형이 다름.

- 해결: `Conv`를 2^L개로 쪼개고 쪼갠 출력끼리 NPU가 지원하는 원소별 `Max`로 반복해서 합침. 단계마다 채널이 절반이 되어 약 1,600~3,000 ch가 100~500 ch로 줄고, 남은 채널의 최댓값만 CPU가 구함.

- 쪼개는 단계 수(K는 CPU가 받는 채널 수의 상한)는 카테고리마다 최선이 달라서 6가지 후보를 측정해 골랐음. 기본 구조 대비 평균 +18.4%, 최대 +39.5%이고 bottle +2.9%, screw +36%임.

- 정확도: fp32에서는 같은 값들의 최댓값을 다른 순서로 구할 뿐이라 비트 단위로 같음. INT8에서는 `Conv`를 쪼개면 출력 scale이 달라지므로 정확도를 따로 측정함.

- 모든 연산을 NPU에서 끝까지 하면 NPU가 병목인 카테고리가 느려지고(screw 135에서 107~110 FPS), CPU로만 처리하면 NPU가 병목인 쪽이 느려짐(bottle -5%). 채널을 NPU에서 4~16배 줄이고 나머지를 CPU가 처리하는 중간점이 양쪽에서 가장 좋았음 (병목 절의 연산 배치의 원칙).

- `ReduceMax`가 느린 이유(채널 축을 큰 보폭으로 읽기 때문으로 추정)는 확인하지 못했고, 프로파일은 런타임 2.3.x로 얻은 값임(2.5.0은 프로파일 모드가 크래시함).

- 외부 보고: airockchip/rknn-toolkit2 이슈 #571(2026-08-25, 열려 있고 답변 없음)에서도 RK3588에서 `ReduceMax`가 CPU로 실행되어 느리다고 보고됨. 버전은 적혀 있지 않으며 우리 측정이 아님.

### 2.5.0에서 CPU 실행을 간접 확인한 측정

런타임 2.5.0에서 bottle의 big core 클럭을 고정하고(NPU 1,000 MHz, 후처리 제외, 팬 켬) 속도가 클럭에 얼마나 민감한지 비교했음. A는 `ReduceMax`가 그래프 안에 있고, B는 `ReduceMax`를 뺀 원본 출력, C는 채택한 구조임.

<div align="center">

| big core 클럭 | A (그래프 안 `ReduceMax`) | B (`ReduceMax` 제거) | C (채택 구조) |
|:---:|:---:|:---:|:---:|
| 816 MHz | 157.4 FPS | 187.4 FPS | 198.8 FPS |
| 1,416 MHz | 201.8 FPS | 205.4 FPS | 203.4 FPS |
| 2,208 MHz | 204.2 FPS | 205.9 FPS | 204.2 FPS |

</div>

- 816에서 1,416 MHz로 올리면 A는 +28%, B는 +9.6%, C는 +2.3%임. `ReduceMax`가 있는 쪽이 CPU 클럭에 가장 민감하고, 1,416 MHz 이상에서는 NPU 한계(약 204~206 FPS)로 포화됨. `ReduceMax`가 CPU에서 돈다는 정황 증거이며 레이어별 시간으로 직접 확인한 것은 아님.
- 쿨러 없이 쟀을 때도 값이 같았음 (816 MHz에서 A 159.3, B 187.3, C 199.3 FPS).

### NPU 안에서 끝까지 줄이는 대안

채널 최댓값을 NPU 안에서 끝까지 계산하는 다른 표현을 bottle(816 MHz 고정, 채택 구조 C 199.3 FPS 기준)로 측정했음. 모두 fp32 출력은 기준 그래프와 같았음.

<div align="center">

| 표현 | FPS | C 대비 |
|:---:|:---:|:---:|
| 채택 구조 (`Conv` 분할, `Max` 트리, 남은 채널은 CPU) | 199.3 | 기준 |
| 첫 단계를 `Conv`(Wa-Wb)에 합침 | 198.8 | -0.3% (측정 오차 안) |
| `Max`를 `b + ReLU(a-b)`로 교체 | 194.4 | -2.5% |
| 트리로 13 ch까지 줄인 뒤 `Transpose` + `GlobalMaxPool` | 159.5 | -20% |
| 트리로 13 ch까지 줄인 뒤 `Reshape` + `MaxPool` | 157.4 | -21% |
| 트리로 7 ch까지 줄인 뒤 `Transpose` + `GlobalMaxPool` | 126.6 | -36% |
| 트리로 7 ch까지 줄인 뒤 `Reshape` + `MaxPool` | 126.2 | -37% |
| 410 ch 커널 `MaxPool` 하나 | 35.1 | -82% |

</div>

- NPU 안에서 끝까지 계산하는 방식은 모두 채택 구조보다 느리고, 트리를 깊게 할수록 더 느려짐. `Max` 구현만 바꾼 변형도 이득이 없음.
- 원인이 NPU 연산 비용인지 NPU와 CPU 사이 이동 비용인지는 레이어별 시간을 보지 못해 구분하지 못했음. INT8 정확도는 속도 이득이 없어 재지 않았음.

<br>

## 부록 D. NPU 코어 활용

RK3588 NPU는 코어가 3개임. 모델 하나를 3개 코어에 나눠 돌리는 방식과 코어마다 독립된 실행 단위를 두는 방식이 있고, 이 문서의 최적화 구성은 뒤쪽을 씀.

- 프로세스 1개가 모델 하나를 3개 코어에 걸쳐 실행하면 프레임 한 장의 지연은 짧아지지만, 코어를 다 쓰는 만큼 처리량이 오르지는 않음. 구 환경 측정에서 bottle(768 ch)이 약 40 FPS였고, 코어마다 프로세스를 따로 두면 처리량이 약 1.9배로 올랐음.

- 원인은 확인하지 못함. 한 프레임의 CPU 작업(resize, 후처리, `ReduceMax`) 동안 NPU가 idle인 것과 코어 사이 동기화 비용이 후보임 [추정].

- 그래서 NPU 코어마다 독립된 실행 단위를 2개씩 두어, 한쪽이 CPU 작업을 하는 동안 다른 쪽이 NPU를 쓰도록 겹쳐서 실행함. 코어당 3개로 늘려도 처리량은 그대로였음.

- 대신 프레임 한 장의 지연은 길어짐(구 환경 bottle 25 ms(40 FPS)에서 39 ms(26 FPS)). 처리량이 중요한 연속 검사에는 맞고, 한 장의 응답 시간이 중요한 용도에는 단일 실행 단위가 필요할 수 있음.

<br>

## 부록 E. 최적화 세부 설정

- `Conv`를 쪼개는 단계 수는 NPU와 CPU의 균형이 카테고리마다 달라서 카테고리별로 측정해 골랐음. K는 NPU가 CPU에 넘기는 채널 수의 상한이며 작을수록 NPU에서 더 많이 줄임. 후보는 K=1100, 550, 420, 275, 쪼개지 않음(기본), CPU 전용 6가지임.

<div align="center">

| 선택 | 카테고리 |
|:---:|:---:|
| K=420 | bottle, cable |
| K=550 | capsule, carpet, grid, leather, pill, tile, transistor, wood, zipper |
| K=275 | hazelnut, screw, juice_bottle, screw_bag, splicing_connectors, breakfast_box, pushpins |
| 쪼개지 않음 | metal_nut, toothbrush |

</div>

- big core 고정은 little core로 밀린 스레드 때문에 bottle, pill, tile에서 10% 넘게 흔들리던 값을 ±0.5 FPS 안으로 안정시킴. C 파이프라인의 환경 변수 `PIN_CPUS`로 바꾸거나 끌 수 있음.

<br>

## 부록 F. 임계값 지표

이미지 판정 지표임. 카테고리마다 F1이 가장 높아지는 임계값을 골라서 그 임계값에서의 TP, FP, F1을 구하고 카테고리 평균을 냄. 임계값을 테스트 정답으로 골랐으므로 실제 운영에서 정답 없이 정한 임계값으로는 이보다 낮아질 수 있는 상한임.

<div align="center">

| 구성 | 데이터 | TP | FP | F1 |
|:---:|:---:|:---:|:---:|:---:|
| baseline | AD 15개 | 0.984 | 0.077 | 0.9778 |
| 최적화 | AD 15개 | 0.980 (-0.004) | 0.109 (+0.032) | 0.9718 (-0.0060) |
| baseline | LOCO 5개 | 0.794 | 0.162 | 0.7850 |
| 최적화 | LOCO 5개 | 0.795 (+0.001) | 0.190 (+0.028) | 0.7706 (-0.0144) |
| baseline | 20개 평균 | 0.937 | 0.098 | 0.9296 |
| 최적화 | 20개 평균 | 0.934 (-0.003) | 0.129 (+0.031) | 0.9215 (-0.0081) |

</div>

- 괄호 안은 baseline 대비 차이임. TP는 거의 같고 FP가 올라서 최적화 구성의 F1이 baseline보다 AD 0.006, LOCO 0.014 낮음.

<br>

## 부록 G. 양자화 알고리즘 선택 시험

카테고리마다 `mmse`와 `normal` 중 어느 쪽이 나은지 정하는 방법 두 가지를 시험했음. 대상은 같은 그래프의 두 모델이 모두 있는 18개 카테고리임.

### 정답 없는 기준: fp32와의 어긋남

- 방법: 학습 이미지 중 보정에 쓰지 않은 정상 이미지(toothbrush는 정상 테스트 이미지 12장) 60장에서 INT8 모델의 patch 점수가 fp32 모델과 얼마나 다른지 잼. 어긋남이 작은 쪽이 AUROC도 높은지 확인함. AUROC 차이가 0.005 이상인 10개 카테고리를 대상으로 함.

- 결과: 세 가지 척도(image score의 상대 오차, patch 점수의 RMSE, image score 순위 상관) 모두 8개 카테고리에서 일치했음.

- 해석: 일치한 8개는 모두 `mmse`가 어긋남도 적고 AUROC도 높은 경우임. `normal`이 더 나은 screw_bag과 grid에서는 `mmse`의 어긋남이 더 작은데도 AUROC는 `normal`이 높아서 기준이 틀림 (screw_bag의 image score 오차 `normal` 0.0255, `mmse` 0.0075). 이 기준은 `mmse`를 고르게 할 뿐이라, 찾으려던 예외를 찾지 못함.

### 불량 예시가 있는 검증 세트로 고르기

- 방법: 테스트 이미지를 불량과 정상을 나눠서 무작위로 반씩 나누고(200회), 한쪽에서 image AUROC가 높은 알고리즘을 골라 다른 쪽에서 AUROC를 잼. 동점이면 `mmse`를 고름.

<div align="center">

| 선택 방법 | 18개 평균 image AUROC |
|:---:|:---:|
| `normal` 고정 | 0.9480 |
| `mmse` 고정 | 0.9634 |
| 검증 세트로 선택 | 0.9675 |

</div>

- 이득은 screw_bag(`mmse` 0.8093에서 0.8922, 매번 `normal`을 고름)과 grid(0.9681에서 0.9723, 77%에서 `normal`을 고름)에서 나옴. 나머지 카테고리는 차이가 0.001 안팎이고 가장 큰 손해는 pill의 -0.0055임.

- 이 시험에서 검증 세트 크기는 카테고리 테스트 이미지의 절반임 (불량 이미지 수십 장). 불량 예시가 이보다 적을 때의 효과는 시험하지 않았음.

<br>

## 부록 H. 용어

<div align="center">

| 용어 | 뜻 |
|:---:|:---:|
| PatchCore | 정상 이미지의 patch feature를 저장해 두고, 새 이미지의 patch가 저장된 것과 얼마나 다른지로 이상을 찾는 모델 |
| kNN (k-nearest neighbor) | 새 patch와 가장 가까운 memory bank의 행을 찾아 거리를 구하는 방법 |
| memory bank | 정상 이미지에서 모은 patch feature의 목록. 행 하나가 patch 하나임 |
| coreset | memory bank를 줄이는 방법. 전체의 일부(예: 10%, 1%)만 골라서 남김 |
| AD, LOCO | 데이터셋 이름. MVTec AD(산업 제품 15개 카테고리)와 MVTec LOCO AD(구조적 결함 5개 카테고리) |
| 카테고리 | 검사 대상의 종류(예: bottle, screw_bag). 카테고리마다 모델을 따로 만듦 |
| image AUROC, pixel AUROC | 불량 이미지를 가려내는 정도, 불량 위치를 가려내는 정도. 1에 가까울수록 좋음 |
| fp32, fp16, INT8 | 숫자 표현 방식. fp32는 4바이트 부동소수점으로 정밀도가 가장 높고 PC에서 하는 정확도 연구에 씀. baseline을 fp16으로 변환하는데도 연구를 fp32로 하는 이유는 NPU 변환과 양자화의 영향을 빼고 설정(coreset, projection, 입력 크기) 자체의 효과만 보기 위해서이며, baseline의 fp16 결과는 fp32 CPU 결과와 거의 같음(AD image 0.9825 대 0.9824). fp16은 2바이트로 baseline 모델에 씀. INT8은 1바이트 정수로 가장 작고 빠르며 최적화 구성에 쓰지만 정확도 손실이 생길 수 있음 |
| FPS | 초당 처리하는 이미지 수. ms는 이미지 한 장당 시간(1000 / FPS) |
| channel max | `Conv` 출력 채널(memory bank의 행 하나가 채널 하나) 중 가장 큰 값을 고르는 것. 입력 feature의 채널이 아님. 가장 큰 값을 준 행이 patch와 가장 가까운 행이고, 거리 제곱은 `‖x‖² - 최댓값`으로 구함 |
| 처리량, 지연 | 처리량은 단위 시간당 처리한 이미지 수, 지연은 한 장을 처리하는 데 걸리는 시간 |
| `Conv`, `Max`, `ReduceMax` | 신경망 연산 이름. `Conv`는 합성곱(행렬 곱), `Max`는 두 텐서의 원소별 최댓값, `ReduceMax`는 한 축 방향의 최댓값. RK3588 NPU 연산자 문서에는 앞의 둘이 NPU 연산으로 올라 있고 `ReduceMax`는 CPU 연산으로 올라 있음 |
| 양자화 알고리즘 (`normal`, `mmse`) | INT8로 바꿀 때 값의 범위를 정하는 방식. `normal`은 기본 방식, `mmse`는 오차가 작은 범위를 찾는 방식 |
| 배치 | 한 번에 NPU에 넣는 이미지 수 |
| governor | CPU, NPU, DDR의 클럭을 조절하는 방식. `performance`는 최대 클럭 고정, `ondemand`는 부하에 따라 조절 |
| big core, little core | RK3588 CPU의 고성능 코어 4개(CPU 4~7)와 저전력 코어 4개(CPU 0~3) |
| big core 고정 | 프로세스가 big core(CPU 4~7)에서만 실행되도록 지정하는 것. 지정하지 않으면 운영체제가 8개 코어에 스레드를 나눠 배치하며, little core로 밀리면 느려질 수 있음 |
| 추론 파이프라인 (파이썬, C) | 프레임을 받아서 image score와 anomaly map을 내기까지 CPU와 NPU가 하는 일 전체(resize, NPU 호출, channel max, distance, image score, anomaly map). 같은 일을 하는 프로그램을 파이썬과 C로 각각 만들었고, 이 문서에서는 파이썬 파이프라인과 C 파이프라인이라고 부름 |
| 실행 단위 | 프레임 하나를 처음부터 끝까지 처리하는 독립된 프로세스 또는 스레드. 이 문서의 최적화 구성은 NPU 코어당 2개씩 6개를 동시에 돌림 |
| RSS (Resident Set Size) | 프로세스가 실제로 물리 메모리(RAM)에 올려 둔 크기. 디스크로 내려간 부분은 포함하지 않음 |
| GIL (Global Interpreter Lock) | 파이썬이 한 번에 한 스레드만 파이썬 코드를 실행하게 하는 제한. 그래서 파이썬은 동시 실행을 프로세스로 나눔 |
| DMA (Direct Memory Access) 메모리 | NPU 같은 장치가 CPU를 거치지 않고 직접 읽고 쓰는 메모리. NPU 모델의 가중치가 여기에 올라감 |

</div>

<br>

## 부록 I. CPU에 남긴 단계와 이유

병목 절의 연산 배치의 원칙에 따라 파이프라인의 7번부터 10번까지는 CPU에 남겼음.

<div align="center">

| 단계 | 이유 | 근거 |
|:---:|:---:|:---:|
| 7. channel max | RK3588 NPU 연산자 문서에 `ReduceMax`가 CPU 연산으로만 올라 있어서 최종 최댓값은 CPU에서 함. NPU의 `Max`로 채널을 4~16배 줄인 뒤 남은 100~500 ch만 CPU가 처리함 | 끝까지 NPU의 `Max`로 줄이면 NPU가 병목인 카테고리가 느려짐 (screw 135에서 107~110 FPS) |
| 8. distance | 제곱합 계산을 NPU로 옮겨도 이득이 작고 제곱을 INT8로 양자화하면 수치가 달라질 수 있음 | 제곱합 계산을 NPU로 옮겨 측정하니 +1.4%였음 (bottle은 같음). CPU 시간은 1 ms 이하 |
| 9. image score | 784개 값에서 최댓값 하나를 고르는 일이라 CPU 비용이 작음 | CPU 비용이 작아 NPU로 옮기지 않음 |
| 10. anomaly map | nearest 확대와 가우시안 블러가 OpenCV로 약 0.45 ms임 (프레임당 처리 시간 약 30 ms의 1.5%) | 후처리와 resize를 모두 없앤 이론상 최대 이득이 FPS +2~4%임. NPU로 옮기면 NPU 시간이 늘어서 실제 이득은 이보다 작아짐 |

</div>

- 10번(anomaly map)을 NPU로 옮기는 것은 시험하지 않았음. 옮기면 NPU 시간이 늘어서 NPU가 병목인 카테고리(bottle)는 오히려 느려질 수 있음 [추정]. 9번(image score)은 이득이 거의 없어서 시험 대상이 아님.

<br>

## 부록 J. 속도 세부

### 단계별 처리량

AD 15개 평균이며 파이썬 파이프라인 값은 `ondemand`이고 CPU 코어를 고정하지 않은 상태임.

<div align="center">

| 단계 | 추가한 것 | 시간 (FPS) |
|:---:|:---:|:---:|
| baseline | anomalib 기본 | 977 ms (1.02) |
| 최적화 구조 | kNN을 `Conv`로, 입력 224, projection 384 ch, coreset 1%, INT8, `ReduceMax` 사용, 프로세스 6개 | 6.0 ms (168.2) |
| projection 위치 변경 | projection을 업샘플 앞으로 | 5.9 ms (173.8) |
| `ReduceMax` 대체 | `Conv` 분할과 `Max`, 카테고리별 선택 | 5.2 ms (191.0) |
| C 파이프라인 | 프로세스 1개, 스레드 6개 (NPU 코어당 2개) | 5.07 ms (197.4) |
| big core 고정과 `performance` | | 4.97 ms (201.2) |

</div>

- 두 번째 단계는 여러 변경을 한 번에 넣은 것이라 개별 기여는 분리해서 측정하지 않았음. 이 단계가 전체 향상의 대부분(1.02에서 168 FPS)을 차지함.

- 표의 파이썬 파이프라인 단계와 C 파이프라인 단계는 측정 시점이 다름.

### 그 밖의 속도 관련 결과

- <b>CPU governor 효과는 작음.</b> C에서 `ondemand`와 `performance`의 차이는 AD +0.0~2.2%, LOCO +1.4%임. baseline은 `performance`로 재면 약 4% 빨라지므로(bottle 862 ms(1.16 FPS)에서 826 ms(1.21 FPS)) 같은 정책으로 비교하면 향상 배수는 약 4% 줄어듦.

- <b>Python 파이프라인은 코어 고정의 효과가 없었음.</b> 프로세스 6개를 `taskset -c 4-7`로 big core에 고정해도 free와 같았음 (bottle 195.9 대 195.6, pill 193.6 대 193.1, tile 194.8 대 194.8, capsule 193.6 대 193.2 FPS). 코어 고정이 효과를 낸 것은 C 파이프라인(스레드 6개)뿐임.

- <b>20개 카테고리 속도 재측정</b>(2026-10-29, 팬 켬, NPU 1,000 MHz 유지, C 파이프라인 고정): 1% coreset, `performance` 평균 198.3 FPS(AD 200.8, LOCO 190.8, 최저 189.3). `ondemand`는 -1.4%(195.5 FPS)였음. 앞선 측정(AD 201.2, LOCO 191.4 FPS)과 0.3% 안에서 일치함.

- 28분 연속 실행에서 <b>FPS가 일정했고</b>(194.0~194.5) 최고 온도는 60.1 °C였음.

<br>

## 부록 K. 메모리 절감 상세

- 런타임 메모리의 비교 대상은 최적화한 파이썬 파이프라인임. baseline 프로세스의 런타임 메모리는 측정하지 않음.

- 실행 단위 6개를 파이썬은 프로세스 6개로, C는 프로세스 1개의 스레드 6개로 만듦. 파이썬은 GIL 때문에 스레드로는 동시에 돌릴 수 없어서 프로세스를 나눔. 프로세스마다 모델과 라이브러리를 따로 올리므로 메모리가 프로세스 수만큼 늘어남. C에는 이 제한이 없어서 한 프로세스에서 스레드로 돌리고 가중치를 공유함.

- RSS(Resident Set Size)는 프로세스가 실제로 물리 메모리에 올려 둔 크기임. 파이썬은 프로세스당 약 136 MB이고 6개 합계가 약 816 MB임. 프로세스들이 함께 쓰는 라이브러리는 프로세스마다 중복 집계되므로 합계가 실제 사용량보다 클 수 있음.

- RSS에는 NPU 모델이 쓰는 DMA(Direct Memory Access) 메모리, 즉 NPU가 직접 읽고 쓰는 메모리가 들어 있지 않음. 파이썬은 프로세스당 약 29 MB가 더 필요해서 6개 합계는 약 1,000 MB가 됨. C 파이프라인의 DMA 메모리는 이 비교에서 따로 기록하지 않았음.

<br>

## 부록 L. 최적화를 정하려고 한 실험

위 최적화는 아래 실험의 결과로 정했음. 상대방이 모든 실험을 다시 할 필요는 없고, 최종 모델을 만드는 방법은 README에 있음. 구 환경은 Ubuntu 22.04(커널 5.10, 드라이버 0.9.6, 런타임 2.3.2)이고 bottle, 입력 224, 배치 2로 잰 값이 많음. 구 환경 실험은 새 환경에서 반복하지 않았음.

<div align="center">

| 실험 | 결과 | 결정 | 측정 환경 |
|:---:|:---:|:---:|:---:|
| kNN의 채널 최댓값을 `Reshape`, `Transpose`, `MaxPool`에서 `ReduceMax`로 교체 | bottle 152.0에서 192.8 FPS(+27%), AD 15개 평균 131.2에서 179.7 FPS(+37%). fp32 출력은 같음 | 채택 (이후 `Conv` 분할로 대체) | 구 환경 |
| `ReduceMax`를 `Conv` 분할과 `Max` 트리로 대체 | 카테고리 선택 후 평균 +18.4%, 최대 +39.5% | 채택 | 새 환경 |
| projection을 업샘플 앞으로 이동 | 18개 카테고리 모두 빨라짐, 평균 +3.3% | 채택 | 새 환경 |
| 입력 크기 256에서 224로 | 구조 기준 처리 상한 101에서 125 FPS, fp32 image AUROC -0.0004 | 채택 | 구 환경 |
| INT8 양자화 `mmse` | `normal`보다 AD image AUROC +0.0097, LOCO +0.040~0.045 | 채택 (카테고리별 선택은 부록 G) | 새 환경 |
| 프로세스를 NPU 코어당 2개로 | 처리량 약 1.9배. 코어당 3개로 늘려도 변화 없음 | 채택 | 구 환경, 3개는 새 환경 |
| 배치 크기 1, 2, 4 | 배치 2는 -8~10%, 배치 4는 -5~6% | 배치 1 | 새 환경 |
| 가중치 공유(`rknn_dup_context`)와 C 파이프라인 | 가중치 공유는 처리량이 같고 메모리가 58% 줄어듦. C 파이프라인은 파이썬 파이프라인 대비 AD +2.2%, LOCO +9.8% (둘 다 고정 없음, `performance`) | 채택 | 새 환경 |
| big core 고정 | 고정하지 않은 C 파이프라인 대비 AD +2.2%, 20개 모두 같거나 빠름 | 채택 | 새 환경 |
| coreset 0.5% | FPS +9%, image AUROC -0.0114 | 제외 (정확도 손해) | 구 환경 |
| projection 192 ch | FPS +3%, image AUROC -0.0095 | 제외 (이득이 작음) | 구 환경 |
| 작은 backbone(ResNet18, 입력 256) | 181.4 FPS, image AUROC 약 -0.011 | 제외 (정확도 우선) | 구 환경 |
| kNN을 `MatMul`로 표현 | 컴파일러가 `Reshape`와 `Transpose`로 다시 바꿔서 효과 없음 | 제외 | 구 환경 |
| zero-copy 입출력(C API) | 195.9 대 195.1 FPS | 제외 (효과 없음) | 구 환경 |
| RKNN 컴파일 옵션 (`single_core_mode`, `optimization_level` 0~2, `model_pruning`, `remove_reshape`, `compress_weight`, `compute_order`, `memory_plan_strategy`) | 모두 편차(±1%) 안 | 제외 (효과 없음) | 구 환경 |
| NPU SRAM 사용 | SRAM이 0이라 사용 불가 | 제외 | 구 환경 |
| 양자화 손실 회복 (grid, zipper에서 `kl_divergence`, 보정 이미지 전부 사용 등) | 어느 방식도 두 카테고리에서 일관되게 낫지 않음 | 제외 (대신 카테고리별 알고리즘 선택, 부록 G) | 새 환경 |
| CPU `performance` 고정 | 구조 적용 전 bottle +3%, 적용 후 +0.5% | 속도 측정 조건으로 사용 | 새 환경 |

</div>
