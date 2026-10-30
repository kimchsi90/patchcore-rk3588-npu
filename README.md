# PatchCore의 RK3588 NPU 최적화

이상 탐지 모델 PatchCore를 Radxa ROCK 5A(RK3588)의 NPU에서 실행하도록 최적화한 코드와 측정 스크립트임. 이 문서의 순서대로 따라 하면 baseline 측정, 최적화 모델 빌드, 정확도와 속도 측정을 직접 재현할 수 있음. 결과 해설은 [docs/NPU_REPORT_KR.md](docs/NPU_REPORT_KR.md)에 있음.

<div align="center">

| 구성 | AD 15개 평균 | LOCO 5개 평균 |
|:---:|:---:|:---:|
| baseline (anomalib 기본 ONNX 내보내기 + RKNN 기본 변환, fp16) | 977 ms (1.02 FPS) | 1,352 ms (0.74 FPS) |
| 최적화 (INT8, C 파이프라인, big core 고정, `performance`) | 4.97 ms (201.2 FPS) | 5.23 ms (191.4 FPS) |
| image AUROC (baseline 대비 최적화) | 0.9825 대 0.9795 | 0.8634 대 0.8611 |

</div>

<br>

## 결과만 빠르게 보기

실행하지 않아도 아래에서 결과를 볼 수 있음.

- [docs/NPU_REPORT_KR.md](docs/NPU_REPORT_KR.md): 결과 보고서. 맨 앞의 핵심 결론만 보면 됨.

- [docs/PER_CATEGORY_KR.md](docs/PER_CATEGORY_KR.md): 카테고리 20개의 속도와 정확도를 baseline과 나란히 놓은 표.

- 입력 256 구성(속도 여유를 정확도에 쓴 최종 권고)은 보고서의 [8절](docs/NPU_REPORT_KR.md)과 부록 M에 있음. 20개 카테고리 평균 149.7 FPS(최저 141.4)이고 image AUROC는 AD 0.9805, LOCO 0.9037임(상위 10개 평균). 위치 표시 지표 AUPRO는 baseline보다 AD -0.0128, LOCO -0.0187 낮음(보고서 7절, 부록 O).

- [reference_results/](reference_results/): 측정 원본 CSV와 로그. 요약은 `summary_final.csv`, 카테고리별 `Conv` 분할은 `autotune_best.csv`임.

- 보드가 있으면 [4장](#4-보드-준비와-빠른-검증)의 빠른 검증(몇 분)으로 bottle 최적화 모델의 처리량을 직접 확인할 수 있음.

<br>

## 목차

1. [폴더 구성](#1-폴더-구성)

2. [준비물](#2-준비물)

3. [저장소 설정](#3-저장소-설정)

4. [보드 준비와 빠른 검증](#4-보드-준비와-빠른-검증)

5. [따라 하기: 카테고리 하나 (bottle)](#5-따라-하기-카테고리-하나-bottle)

6. [전체 카테고리 재현](#6-전체-카테고리-재현)

7. [적용 가이드](#7-적용-가이드)

8. [속도 측정 조건](#8-속도-측정-조건)

9. [선택 기능](#9-선택-기능)

10. [자주 겪는 문제](#10-자주-겪는-문제)

11. [검증 상태](#11-검증-상태)

<br>

## 1. 폴더 구성

<div align="center">

| 폴더 | 내용 |
|:---:|:---:|
| `export/` | 데이터 준비, ONNX 내보내기, 그래프 변환(projection 위치 변경, `ReduceMax` 대체 등) |
| `rknn/` | RKNN 변환, 카테고리 모델 빌드(`build_category_model.ps1`), 정확도와 임계값 평가 |
| `patchcore/` | PC에서 학습(memory bank 생성)과 fp32 정확도 실험 |
| `board/` | 보드 측정 스크립트, C 파이프라인(`board/c_api/patchcore_rt.c`), 팬과 주파수 제어 |
| `tools/` | 설정(`configure.ps1`), 보드 배포(`deploy_board.ps1`), 빠른 검증(`quick_test.ps1`), C 벤치(`c_bench.ps1`) |
| `assets/` | 빠른 검증용 bottle 최적화 모델과 프레임 |
| `requirements/` | 실제로 쓴 패키지 버전 |
| `reference_results/` | 우리가 측정한 결과 CSV와 로그 (비교용) |
| `results/` | 스크립트가 쓰는 결과 폴더 (비어 있음) |
| `docs/` | 결과 보고서와 조사 문서 |

</div>

<br>

## 2. 준비물

### PC (Windows 11)

- PowerShell 7, NVIDIA GPU (coreset 계산에 CUDA를 씀), WSL2 Ubuntu (배포판 이름이 `Ubuntu`여야 함), [uv](https://docs.astral.sh/uv/)

- Python 가상 환경 3개. 버전은 `requirements/`의 파일과 같게 맞춤.

<div align="center">

| 용도 | Python | 요구 패키지 파일 |
|:---:|:---:|:---:|
| 학습, 모델 빌드, 평가 (`pc-main`) | 3.10 | `requirements/pc-main.txt` |
| anomalib 기본 ONNX 내보내기 (`pc-anomalib-export`) | 3.12 | `requirements/pc-anomalib-export.txt` |
| RKNN 변환 (WSL 안, `rknn`) | 3.10 | `requirements/wsl-rknn-toolkit.txt` |

</div>

```powershell
uv venv C:\envs\pc-main --python 3.10
uv pip install --python C:\envs\pc-main\Scripts\python.exe -r requirements\pc-main.txt --extra-index-url https://download.pytorch.org/whl/cu124
uv venv C:\envs\pc-anomalib-export --python 3.12
uv pip install --python C:\envs\pc-anomalib-export\Scripts\python.exe -r requirements\pc-anomalib-export.txt
```

```bash
# WSL Ubuntu 안에서. rknn-toolkit2 2.5.0 wheel은 https://github.com/airockchip/rknn-toolkit2 (태그 v2.5.0)의 packages 폴더에 있음
uv venv ~/venvs/rknn --python 3.10
uv pip install --python ~/venvs/rknn/bin/python <rknn_toolkit2-2.5.0 wheel>
# 나머지 패키지는 requirements/wsl-rknn-toolkit.txt에서 rknn-toolkit2 줄을 뺀 목록을 설치
```

### 보드 (Radxa ROCK 5A, Radxa 공식 Debian 12 이미지)

- 커널 6.1.84-8-rk2410, NPU 드라이버 rknpu 0.9.8, 런타임 librknnrt 2.5.0이어야 함. 이미지에 들어 있는 드라이버 0.9.6과 런타임 2.3.x는 쓰지 않음. 설치는 `board/setup_board.sh`가 함.

- PC에서 보드로 ssh 키 로그인이 되어야 하고, 보드 계정은 비밀번호 없이 `sudo`를 쓸 수 있어야 함 (주파수와 팬 제어에 필요).

- 보드에 `gcc`와 `gpiod`(`gpioset`)가 있어야 함. 팬 제어는 팬이 GPIO44(gpiochip1 line 12)에 연결된 ROCK 5A 기준임.

### 데이터

- MVTec AD: `patchcore/download_mvtec.py`가 anomalib의 데이터 모듈로 내려받음 (카테고리마다 실행). 라이선스는 CC BY-NC-SA 4.0임.

- MVTec LOCO AD: [MVTec 사이트](https://www.mvtec.com/company/research/datasets/mvtec-loco)에서 직접 내려받아 `datasets\mvtec_loco\<카테고리>`에 풀음. 구조적 결함만 씀.

<br>

## 3. 저장소 설정

스크립트에는 경로와 보드 주소 자리에 `@@TOKEN@@` 표시가 들어 있음. 한 번 실행해서 자신의 값으로 바꿈. PowerShell 7에서 실행하며 Git Bash에서는 경로가 바뀌므로 쓰지 않음.

```powershell
pwsh tools\configure.ps1 `
  -Board <user>@<board-ip> `
  -PcPython C:\envs\pc-main\Scripts\python.exe `
  -PcPythonNew C:\envs\pc-anomalib-export\Scripts\python.exe `
  -WslRknnPython /home/<wsl-user>/venvs/rknn/bin/python
pwsh tools\check_config.ps1      # 표시가 남은 파일이 없어야 함
```

- 설정한 파일은 커밋하지 않음. 다시 설정하려면 `git checkout -- .`로 되돌린 뒤 실행함.

- 이후 모든 명령은 저장소 폴더에서 실행함. 한국어 Windows에서는 Python 출력 인코딩 오류를 막으려고 먼저 `$env:PYTHONUTF8 = '1'`을 설정함.

<br>

## 4. 보드 준비와 빠른 검증

```powershell
# 보드에서 한 번 (ssh로 접속해서). 시스템 업데이트 후 재부팅이 필요한 단계가 있음
scp board\setup_board.sh <user>@<board-ip>:~/ ; ssh <user>@<board-ip> "bash setup_board.sh system"   # 재부팅 후
ssh <user>@<board-ip> "bash setup_board.sh python; bash setup_board.sh runtime; bash setup_board.sh check"

pwsh tools\deploy_board.ps1      # 보드 스크립트 복사와 C 파이프라인 빌드
pwsh tools\quick_test.ps1        # 번들 bottle 모델로 처리량 측정
```

`quick_test.ps1`의 마지막 줄에 `fps=`가 출력되면 정상임. 우리 보드에서는 약 200 FPS였음 (CPU governor `ondemand`, 팬 없음, 몇 초만 실행하므로 팬은 필요 없음).

<br>

## 5. 따라 하기: 카테고리 하나 (bottle)

모든 명령은 저장소 폴더에서 실행함. `$py`는 `pc-main`의 `python.exe`임.

```powershell
$env:PYTHONUTF8 = '1'
$py = 'C:\envs\pc-main\Scripts\python.exe'

# 5-1 데이터 (한 번)
& $py patchcore\download_mvtec.py datasets\mvtec_ad bottle

# 5-2 입력 크기별 데이터 준비. 256은 baseline, 224는 최적화 구성이 씀 (테스트 이미지와 보정 이미지 100장)
& $py export\prep_data.py bottle work\bottle_256 256
& $py export\prep_data.py bottle work\bottle_224 224
```

### baseline: anomalib 기본 설정 그대로

```powershell
# 5-3 학습 (memory bank 생성, coreset 10%). 결과는 results\bottle_wide_resnet50_2_c0.1\ 아래에 저장됨
& $py patchcore\train.py bottle 0.1

# 5-4 anomalib 기본 ONNX 내보내기와 RKNN 기본 변환 (fp16). work\bottle_256\anomalib_default_fp16.rknn이 만들어짐
pwsh export\run_export_default.ps1 -CategoryList bottle

# 5-5 보드에서 정확도 (-AccuracyOnly), 기대값은 image 1.0000 / pixel 0.9854
pwsh board\run_full_default2.ps1 -CategoryList bottle -AccuracyOnly
```

### 최적화 구성

```powershell
# 5-6 모델 빌드. 입력 224, projection(384 ch), coreset 1%, kNN을 Conv + Max로 분할, INT8
#     -Algo normal은 변환이 약 35초임. 보고서의 결과는 -Algo mmse이며 카테고리당 40~55분 걸림
pwsh rknn\build_category_model.ps1 -Ratio 0.01 -CategoryList bottle -Algo normal

# 5-7 보드에서 정확도. 기대값은 normal에서 image 1.0000 / pixel 0.9834, mmse에서 0.9824 부근
pwsh board\run_board_eval3.ps1 -Suffix _rmax_pf_c420r_int8_normal.rknn -Label demo-normal `
  -CategoryList bottle -SeedCsv results\head_seeds_random384_224_r0.01.csv -DefaultTag random384_c0.01 -DirSuffix _224 -RawMax

# 5-8 보드에서 처리량 (C 파이프라인, 프로세스 1개, 스레드 6개, big core 고정)
pwsh tools\c_bench.ps1 -Model work\bottle_224\fused_random384_c0.01_rmax_pf_c420r_int8_normal.rknn `
  -Image datasets\mvtec_ad\bottle\test\good\000.png
```

정확도 결과는 `results\mvtec_board.csv`에 쌓임. 5-8의 속도는 8장의 조건에서 재야 비교할 수 있음.

baseline의 속도(이미지당 지연)는 `board\run_full_default2.ps1`에서 `-AccuracyOnly`를 빼고 실행하면 `results\mvtec_speed.csv`에 쌓임. 이때 NPU와 DDR 주파수를 고정하고 팬을 켜므로 8장의 준비가 먼저 필요함.

<br>

## 6. 전체 카테고리 재현

### 카테고리 목록

- MVTec AD 15개: bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper

- MVTec LOCO 5개: breakfast_box, juice_bottle, pushpins, screw_bag, splicing_connectors

### 방법

- 5장의 명령에서 `bottle` 자리에 쉼표로 이은 목록을 넣으면 됨 (예: `-CategoryList "bottle,cable,capsule"`). `prep_data.py`와 `train.py`와 `download_mvtec.py`는 카테고리마다 실행함.

- LOCO는 `export\prep_loco.py`와 `patchcore\train_loco.py`를 쓰고, 평가 스크립트에는 `-DataRoot datasets\mvtec_loco`를 줌.

- `-Algo mmse`는 카테고리마다 오래 걸리므로 `-MaxParallel 4`로 병렬 실행함. 메모리를 많이 쓰므로 PC 메모리와 WSL 메모리를 확인함.

- 카테고리마다 최적의 `Conv` 분할 단계 수(`-K`)가 다름. 아래 "최종 모델 만들기"의 스크립트가 우리 측정값을 쓰고, 자신의 보드에서 다시 고르려면 `-K 275`, `-K 420`, `-K 550`, `-K 0`(분할 없음)으로 각각 빌드해서 `tools\c_bench.ps1`로 재고 가장 빠른 것을 고름.

- 우리 측정값은 `reference_results\`에 있음 (`summary_final.csv`, `autotune_best.csv`, `final_models.csv` 등).

### 최종 모델 만들기

보고서의 최종 구성(입력 224, projection 384 ch, coreset 1%, INT8, 카테고리별 `Conv` 분할)의 모델을 20개 카테고리에 대해 만드는 방법임. 실험을 다시 할 필요는 없음. 실험 결과와 선택 이유는 보고서에 있음.

```powershell
# 5-2의 데이터 준비를 카테고리마다 먼저 해 둠 (prep_data.py, LOCO는 prep_loco.py)
pwsh rknn\build_final_models.ps1                                    # 20개 카테고리, mmse, 카테고리당 40~55분
pwsh rknn\build_final_models.ps1 -CategoryList "bottle,cable" -Algo normal   # 일부만, 빠른 확인 (카테고리당 약 35초)
```

- 입력 256 구성의 모델은 `pwsh rknn\build_final_models.ps1 -Size 256 -KFile reference_results\autotune_best_256.csv`로 만듦. 데이터 준비는 `work\<카테고리>_256`에 해 둠. 이 구성은 이 사본에서 다시 빌드하지 않았음.

- 카테고리별 `Conv` 분할(K)은 `reference_results\autotune_best.csv`에서 읽음. metal_nut와 toothbrush는 분할하지 않는 쪽(`pf`)이 빨라서 `-K 0`으로 빌드함.

- 결과 모델은 `work\<카테고리>_224\`에 생김. 분할한 모델은 `..._rmax_pf_c<K>r_int8_<알고리즘>.rknn`, 분할하지 않은 모델은 `..._rmax_pf_int8_<알고리즘>.rknn`임.

- 보드 평가는 5-7의 명령을 그대로 쓰되, 분할하지 않은 모델(metal_nut, toothbrush)은 `-RawMax`를 빼고 `-Suffix _rmax_pf_int8_<알고리즘>.rknn`을 줌.

- 정확도가 CPU 기준보다 크게 떨어지는 카테고리(예: screw_bag)는 `-Algo normal`로도 빌드해서 두 모델의 정확도를 비교함 (7장).

<br>

## 7. 적용 가이드

최적화 구성을 자신의 검사 대상에 적용하는 방법임. 결과와 근거는 [docs/NPU_REPORT_KR.md](docs/NPU_REPORT_KR.md)에 있음.

### 모델 만들기 (카테고리마다)

1. 정상 이미지로 memory bank(coreset 1%)를 만들고, 384 ch로 차원을 줄이는 고정 random projection(seed 1)과 함께 backbone에 합쳐 ONNX 하나로 내보냄.

2. projection(차원 축소)을 업샘플 앞으로 옮기고, kNN `Conv`를 쪼개서 `Max` 트리를 붙이고, 그래프 출력을 `Max` 트리의 끝 텐서와 projection된 feature로 바꿈. 1과 2는 `rknn\build_category_model.ps1`이 한 번에 수행함.

3. RKNN-Toolkit2 2.5.0으로 INT8, 캘리브레이션 이미지 100장으로 변환함. 입력의 normalization과 정규화는 모델에 포함됨.

4. 양자화 알고리즘은 기본 `mmse`임. 불량 예시가 있는 검증 세트가 있으면 `-Algo normal`로도 빌드해서 두 모델의 image AUROC를 비교하고 높은 쪽을 씀 (속도는 같음). 정상 이미지만으로 고르는 기준은 시험했지만 맞지 않았음 (보고서 부록 G). 불량 예시가 없으면 `mmse`를 씀.

5. `Conv` 분할 단계(`-K`)는 `275`, `420`, `550`으로 각각 빌드해서 `tools\c_bench.ps1`로 재고 가장 빠른 것을 씀.

### 실행 구성

<div align="center">

| 항목 | 값 |
|:---:|:---:|
| 런타임 | librknnrt 2.5.0. 모델을 만든 Toolkit과 같은 버전이어야 함 (2.3.x 런타임에서 실행하면 힙 손상) |
| 입력 | 원본 프레임을 Pillow BILINEAR로 224x224로 줄임 (torchvision `Resize(antialias=True)`와 같은 값). 값은 uint8 0~255 그대로 모델에 넣음 |
| 스레드 | 프로세스 1개, 스레드 6개 (NPU 코어당 2개), 배치 1, `rknn_dup_context`로 가중치 공유 |
| CPU 배치 | big core 4~7에 고정 (`PIN_CPUS`) |
| 후처리 | channel max, 거리 제곱 계산, 제곱근, image score(최댓값), anomaly map(nearest 확대와 가우시안 블러 sigma 4) |

</div>

### 시스템 설정

- NPU와 DDR governor를 `performance`로 고정함 (`board\npu_perf.sh perf`).

- CPU governor는 `performance`가 약 1.5~2.5% 더 빠름. big core 고정만으로도 흔들림은 사라짐.

- 팬 냉각이 필수임. 팬 없이 연속 실행하면 4.5분 만에 85 °C에 도달해 NPU가 800 MHz로 내려가고 CPU4가 1.2 GHz로 내려감 (8장).

- 수동 방열판이나 더 큰 방열 구조에서의 거동은 측정하지 않음.

<br>

## 8. 속도 측정 조건

속도는 아래 조건에서만 비교할 수 있음. 우리 보고서의 값은 이 조건에서 얻은 것임.

```powershell
ssh <user>@<board-ip> "sudo bash ~/npu_test/npu_perf.sh perf"     # NPU와 DDR governor를 performance로 고정
ssh <user>@<board-ip> "sudo bash ~/npu_test/fan.sh on"            # 팬 켬
# ... 측정 (pwsh tools\c_bench.ps1 ...)
ssh <user>@<board-ip> "sudo bash ~/npu_test/fan.sh off"           # 반드시 이 명령으로 끔
ssh <user>@<board-ip> "sudo bash ~/npu_test/npu_perf.sh restore"
```

- 팬 없이 연속 실행하면 약 4.5분 만에 85 °C에 도달하고 NPU가 1,000 MHz에서 800 MHz로 내려감. 팬 없는 상태의 값은 비교에 쓰지 않음.

- 팬은 `fan.sh on|off`로만 제어함. `fan.sh`는 GPIO44를 `gpioset` 프로세스로 유지하며 0이 켜짐, 1이 꺼짐임. sysfs `export`나 hwmon `pwm1`로는 제어되지 않음. 끈 뒤에도 돌고 있으면 `fan.sh status`로 확인함.

- 측정 로그의 NPU 주파수가 1,000 MHz 미만이면 열 제한이 걸린 실행이므로 버림. `board\speed_session.sh`가 실행마다 NPU 최소 주파수와 최고 온도를 기록함.

- 비교 기준: 최적화 구성은 CPU governor `performance`, baseline은 기본값 `ondemand`로 측정함.

- C 파이프라인은 기본으로 big core(CPU 4~7)에 고정됨. 바꾸려면 환경 변수 `PIN_CPUS`를 줌 (9장).

<br>

## 9. 선택 기능

`board/c_api/patchcore_rt.c`가 읽는 환경 변수임.

<div align="center">

| 변수 | 기본값 | 내용 |
|:---:|:---:|:---:|
| `PIN_CPUS` | `4-7` | 프로세스를 고정할 CPU. `off`면 고정하지 않음 |
| `TOPK` | `1` | image score를 상위 k개 patch 평균으로 계산 (1이면 최댓값, 최대 64) |
| `MAP_SIGMA` | `4` | anomaly map의 가우시안 블러 sigma (0.5~8) |

</div>

예: `ssh <board> "cd ~/npu_test/c_api && TOPK=10 ./patchcore_rt bench ..."`. 정확도에 미치는 영향은 `reference_results\topk_sweep.csv`, `variants_threshold.csv`에 있음.

<br>

## 10. 자주 겪는 문제

<div align="center">

| 증상 | 원인과 조치 |
|:---:|:---:|
| Python에서 `UnicodeEncodeError: 'cp949'` | `$env:PYTHONUTF8 = '1'`을 설정함 |
| 스크립트 경로에 `@@...@@`가 보임 | `tools\configure.ps1`을 실행하지 않았음 |
| 경로가 `C:/Program Files/Git/...`로 바뀜 | Git Bash의 경로 변환 때문임. PowerShell 7에서 실행함 |
| 보드에서 `rknn_run`이 `double free`로 죽음 | 모델을 만든 Toolkit(2.5.0)과 런타임 버전이 다름. `bash setup_board.sh check`로 로드되는 버전을 확인함 |
| 런타임 2.5.0에서 `RKNN_LOG_LEVEL=4`나 perf 모드가 크래시 | 2.5.0의 문제임. 쓰지 않음 |
| RKNN 변환 결과가 이상하게 나옴 (모든 출력이 1.0, AUROC가 0.5 근처 등) | 변환 설정이 모델과 맞지 않는 경우임. 우리 측정에서는 baseline 모델(정규화가 그래프 안에 있음)을 평균·표준편차를 넣는 `convert_algo.py`나 `convert.py`로 변환한 파일이 남아서 생겼음. baseline은 `rknn\convert_default.py`로 변환하고, 설정을 바꾼 뒤에는 이전 산출물을 지우고 다시 변환함. `.rknn`의 앞부분에 `'mean': [0]`이 있으면 정상(baseline), `[123.675, ...]`이 있으면 평균·표준편차가 들어간 모델(최적화 모델)임 |
| 768 ch 그래프에서 컴파일러가 SIGFPE로 종료 | random projection seed를 바꿈 (`build_category_model.ps1`이 자동으로 재시도함) |
| 팬을 껐는데 돎 | `fan.sh off`를 쓰지 않았음. `sudo bash ~/npu_test/fan.sh off`를 실행함 |

</div>

<br>

## 11. 검증 상태

이 저장소의 사본(경로와 보드 주소를 설정 스크립트로 다른 폴더에 채운 것)에서 실제로 실행해 확인한 항목과 확인하지 못한 항목임.

<div align="center">

| 항목 | 상태 |
|:---:|:---:|
| `configure.ps1`, `check_config.ps1`, `deploy_board.ps1`, `quick_test.ps1` | 실행해서 확인함 (quick_test 201.3 FPS) |
| bottle: 데이터 준비, 학습, anomalib 기본 내보내기와 RKNN 기본 변환, 보드 정확도 | 실행해서 확인함 (image 1.0000 / pixel 0.9854, 기록과 같음) |
| bottle: 최적화 모델 빌드(`normal`), 보드 정확도, C 벤치 | 실행해서 확인함 (image 1.0000 / pixel 0.9834, 202.1 FPS) |
| bottle: `mmse` 빌드와 보드 정확도 | 실행해서 확인함 (변환 약 42분, image 1.0000 / pixel 0.9824, 기록과 같음. 변환 결과 파일의 해시는 번들 모델과 다름) |
| 입력 256 구성의 빌드(`-Size 256`)와 20개 카테고리 측정 | 이 사본에서는 실행하지 않음. 원본에서는 20개 카테고리 모두 실행했음 (속도는 `normal` 모델, 정확도는 `mmse` 모델) |
| `download_mvtec.py`, LOCO 경로(`prep_loco.py`, `train_loco.py`), 카테고리 여러 개 한꺼번에 실행 | 이 사본에서는 실행하지 않음. 원본 저장소에서는 같은 코드로 실행했음 |
| baseline 속도 측정(`-AccuracyOnly` 없이), `speed_session.sh`, `run_autotune.ps1` | 이 사본에서는 실행하지 않음. 원본에서는 실행했음 |
| 패키지 설치 명령(`uv pip install ...`) | 이 사본에서는 실행하지 않음. 버전은 실제 환경에서 뽑은 것임 |

</div>
