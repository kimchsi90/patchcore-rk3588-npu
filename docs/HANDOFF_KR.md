# 인수인계: RK3588 NPU 프로젝트 (PatchCore, LLM/VLM)

이 문서는 다른 PC나 새 세션에서 작업을 이어가기 위한 것임. 마지막 갱신은 2026-11-06이고, 이 문서의 기준본은 `rk3588-npu-llm-vlm` 저장소에 있으며 `patchcore-rk3588-npu` 저장소에도 같은 사본이 있음.

<br>

## 한눈에 보기

- 목표: Radxa ROCK 5A(RK3588)의 NPU를 최적화하고, 그 과정을 이직용 포트폴리오로 정리함.
- 프로젝트 1, PatchCore 이상 탐지: 완료. 최종 구성은 입력 256, 투영 384 ch, coreset 1%, INT8 `mmse`, 상위 10개 평균 점수, sigma 4이고 20개 카테고리 평균 149.8 FPS임. 보고서는 `NPU_REPORT_KR.md`.
- 프로젝트 2, LLM/VLM(Qwen3 0.6B, 1.7B, 4B, Qwen3-VL-2B): 측정과 문서화 완료. 보고서는 `docs/LLM_NPU_REPORT_KR.md`, 작업 기록은 `docs/NOTES.md`.
- 지금 하던 일: 보드를 회사에서 집으로 옮기는 중이고 보드는 정상 종료된 상태임(2026-11-06). 집에서 USB Wi-Fi 어댑터로 접속하는 시험이 남아 있음.

<br>

## 저장소와 파일 위치

| 이름 | 위치 | 비고 |
|---|---|---|
| PatchCore 저장소 | `https://github.com/kimchsi90/patchcore-rk3588-npu` (비공개), 로컬 `E:\npu_test\release\patchcore-rk3588-npu` | 코드, 보고서, 결과 CSV |
| LLM/VLM 저장소 | `https://github.com/kimchsi90/rk3588-npu-llm-vlm` (비공개), 로컬 `E:\npu_test\release_llm\rk3588-npu-llm-vlm` | 스크립트, CSV, 보고서, 이 문서 |
| 작업 폴더 | `E:\npu_test` | git 저장소가 아님. 위 두 저장소가 여기서 정리해 만든 사본 |
| 면접 준비 문서 | `E:\npu_test\llm\INTERVIEW_PREP_KR.md` | 개인용이라 git에 넣지 않음. 직접 결정할 지점 4곳이 비어 있음 |

git에 없는 큰 자료(필요하면 외장 디스크로 옮기거나 스크립트로 다시 만듦):

- `E:\npu_test\work` 48 GB(변환 모델, 덤프), `results` 6 GB, `datasets` 17 GB(MVTec AD, LOCO), `llm\out` 3.9 GB
- WSL `~/llm/models`(Hugging Face에서 받은 모델), `~/llm/out`, `out2`, `out3`(변환된 `.rkllm`), `~/llm/vlm`(비전 인코더 변환 산출물), `~/llm/mmb`(MMBench 부분집합)
- 이 자료들의 재생성 방법은 각 저장소의 README와 `scripts/`에 있음.

<br>

## 환경

### 보드

- ROCK 5A, RAM 8 GB, eMMC 58 GB, Radxa Debian 12(b3 이미지), 커널 6.1.84-8-rk2410, NPU 드라이버 0.9.8, `librkllmrt` 1.3.1
- 계정: `<계정>`(SSH 키 로그인, 비밀번호 없는 sudo). 비밀번호는 어떤 파일에도 저장하지 않음.
- 네트워크: 유선 `end1`(DHCP), 회사에서는 `<보드 IP>`. 집에서는 IP가 바뀜(공유기 관리 화면에서 `rock-5a` 확인). Wi-Fi 하드웨어가 없어서 USB 어댑터가 필요함.
- 전원: USB-C. 팬은 GPIO44(`gpiochip1` 라인 12)로 제어하고 `0`이 켜짐이며 `board/fan.sh on|off`로만 다룸(pwm1과 sysfs `unexport`는 쓰지 말 것).
- 보드 안의 주요 경로: `~/npu_test`(PatchCore: `c_api`, `raw/*.rgb`, `fan.sh`, `npu_perf.sh`, 런타임 `rt_v2.3.2`), `~/llm`(LLM/VLM: `rkllm_bench`, `rkllm_ppl`, `rknn_prof1`, `bench_run.sh`, `eval_variant.sh`, `llama.cpp`(빌드 060b2fe), `rknn-llm`(벤더 소스, 멀티모달 데모 빌드), 모델 파일 몇 개)
- 보드에 설치한 것: `cmake`, `g++`, `rtw88-dkms`, `usb-modeswitch`(이번에 추가), 그 밖의 Radxa 이미지 기본 패키지
- `/boot/backup_20261106_*`에 부팅 설정 백업이 있음(필요 없으면 지워도 됨).

### PC (Windows 11 + WSL Ubuntu)

- WSL 가상환경(`~/venvs`): `rkllm`(Python 3.12, `rkllm-toolkit` 1.3.1, `numpy` 1.26.4 이하 유지), `rknn`(3.10, `rknn-toolkit2` 2.5.0, PatchCore용), `rknn_vlm`(3.10, `rknn-toolkit2` 2.5.0, `transformers` 4.57.0, `setuptools<81`)
- `uv`는 `~/.local/bin/uv`. GPU는 RTX 4070 Laptop 8 GB라 4B 모델은 CPU로 변환함(약 4~7시간).
- WSL에서 보드에 접속하는 SSH 키가 따로 있음(`~/.ssh/id_ed25519`, 보드의 `authorized_keys`에 등록). Windows 쪽 SSH 키는 별도임.
- Claude Code 권한 규칙(사용자 설정, git에 없음): `Bash(ssh <계정>@<보드 IP>:*)`, `Bash(scp:*)`, `Bash(wsl:*)`를 허용해 둠.

<br>

## 작업 규칙 (사용자 지시)

전체 목록은 `docs/claude_memory/`와 `docs/history/GUIDELINES.md`에 있음. 핵심만 적으면 다음과 같음.

- 대화는 한국어로 하고, 코드 주석과 커밋 메시지는 영어로 씀. 커밋은 `[Bug|Improvement|New] 제목`(72자 이하)에 영어 불릿을 붙이고, 끝에 `Claude-Session:` 줄을 붙임.
- 한국어 문서는 제목을 명사형으로 쓰고 화살표, 줄표, 가운뎃점 목록, 과한 굵게 표시를 쓰지 않음.
- baseline은 라이브러리 기본값이고, 기본값과 다른 모든 것은 별도 행의 최적화 항목으로 기록함. 측정한 값만 인정하고, 원인은 단정하지 않고 실험으로 확인함. 주장에는 [Certain], [Reasoned], [Opinion], [Unknown] 라벨을 붙임.
- 속도 측정 조건: 팬 켬, NPU와 DDR 클럭 고정, 시작 온도 55 °C 이하, 85 °C에서 중단, NPU 클럭이 1,000 MHz 미만인 실행은 버림. 팬은 사용자가 허용한 시간(평소 21:00부터 08:00까지, 사용자가 따로 연 시간 포함)에만 켬.
- 새 측정 스크립트는 2~3개 항목으로 먼저 돌려 출력 파일을 확인하고 나서 전체를 돌림. 측정 중에는 보드에서 다른 작업을 하지 않음.
- 새 의존성 설치는 사용자가 허용했지만 설치한 내용을 보고함. 시스템 전체 변경(커널, 드라이버)과 파괴적 작업은 먼저 확인함.
- 자동 모드 분류기가 막은 명령은 우회하지 말고 사용자에게 알려 직접 실행하게 함. 지금까지 막힌 것: 외부 코드 설치(처음 한 번), 서비스 영구 활성화와 네트워크 프로필 추가(한 번), 원격 저장소 생성과 푸시.

<br>

## 현재 상태와 결과 요약

- PatchCore: 20개 카테고리 평균 149.8 FPS(최저 141.2), 메모리 114 MB, 12시간 안정. image AUROC는 AD 0.9805, LOCO 0.9037. AUPRO는 baseline보다 낮음(보고서 부록 O).
- LLM(번갈아 측정한 값): 영어 보정 데이터와 `hybrid_rate` 0.5로 perplexity 격차가 0.6B +6.1%에서 +3.1%, 1.7B +8.4%에서 +4.1%, 4B +7.4%에서 +3.9%로 줄고, prefill 비용은 +12%, +17%, +5%임.
- CPU와 NPU: 0.6B 생성은 CPU(llama.cpp)가 더 빠르고(38.6 대 29.9 tok/s), 1.7B에서는 같고, prefill은 NPU가 3~4배 빠름. 4B의 CPU 값은 신뢰하지 않음(열 제한 의심, 재측정 중 보드가 멈춤).
- VLM: 이미지 해상도 448에서 224로 줄이면 질문당 2.74초가 0.92초이고, 일반 이미지(MMBench) 정확도는 같으나 글자 위주(OCRBench, PC fp16 대용)는 55.5%에서 41.8%로 떨어짐.
- 비전 인코더 INT8: 기본은 정확도 30%. LayerNorm 텐서를 fp16으로 두면 62.0%(지연 -23.4%), 가지 출력까지 두면 68.0%(-17.0%)이고 남은 약 9점은 미해결.
- 한 NPU에서 PatchCore와 VLM: 코어를 공유하면 VLM이 15~84초로 멈추고 답이 깨지며, PatchCore를 VLM 응답 동안 `SIGSTOP`으로 멈추면 질문당 0.9~1.1초로 복원됨(PatchCore는 재개 후 100 ms 안에 156 FPS).
- 상세 표와 한계는 `docs/LLM_NPU_REPORT_KR.md`, 시간순 기록은 `docs/NOTES.md`.

<br>

## 이어서 할 일

1. 집에서 Wi-Fi 어댑터(NEXT-1201AC, RTL8812BU) 시험. 순서: LAN을 임시로 연결한 채 보드를 켜고, 어댑터를 파란 USB 3.0 포트에 꽂아 `lsusb | grep -i 0bda`, `ip -br link`, `nmcli device`로 확인함. 집 Wi-Fi 프로필(`nmcli connection add type wifi ...`)은 아직 등록하지 않았음. 안 되면 `sudo apt remove rtw88-dkms usb-modeswitch`로 되돌리고 소형 스위칭 허브나 PC 직결 LAN을 씀.
2. `INTERVIEW_PREP_KR.md`의 "직접 결정할 지점" 4곳을 사용자가 채움(권장 구성, VLM 해상도, 비전 INT8 채택, 한 NPU 공유 방식).
3. 선택 과제: OCR 평가를 보드 파이프라인(INT8 언어 모델)에서 직접 재기, 긴 컨텍스트 속도 저하 완화(`max_context`, 코어 분할), InternVL3-1B(모델은 받아 두었고 측정은 안 함), INT8 남은 격차 후보(패치 임베딩, 어텐션 내부, 양자화 방식, 보정 이미지 수), 게이팅 방식으로 PatchCore와 VLM을 잇는 시연.
4. 닫은 항목(다시 파지 않아도 됨): 벤더 대비 생성 속도 9% 차이(클럭, `cpuidle`, 컨텍스트, 임베딩으로 설명 안 됨), 비전 CPU 전치 제거(방법 5개 실패), 4B CPU 기준선(보드가 멈춤), USB 장치 모드(아래 참고).

<br>

## 알려진 함정

- USB 장치 모드는 이 보드에서 안 됨: OTG 포트(USB-A, `fc000000.usb`)에 Radxa 오버레이 `rk3588-dwc3-peripheral`을 적용해도 PHY가 PC의 VBUS를 감지하지 못함(`bvalid` 0). 로더 모드(BootROM)는 같은 케이블로 잡힘. Radxa 장치 트리는 이 포트를 호스트 전용으로 둠. 모든 변경을 되돌렸고 부팅 설정은 원본과 같음.
- `wsl -d Ubuntu -e bash -lc "... &"`로 분리해 띄운 프로세스는 그 호출이 끝나면 죽음. 오래 도는 작업은 백그라운드 도구 호출의 전경 명령으로 실행함.
- 도구 명령 안의 역슬래시가 절반으로 줄어듦. 이스케이프가 든 문자열은 편집 도구로 고치거나 `chr(92)`를 씀.
- `ssh ... | head`처럼 파이프를 닫으면 체인이 중간에 끝남. 출력을 자르지 말고 파일로 받음.
- 체인의 "DONE" 줄을 믿지 말고 출력 파일 유무를 확인함(결과 파일이 없는데 끝났다고 나온 사례가 여러 번 있었음).
- 같은 프롬프트를 반복하면 KV 캐시로 prefill이 0으로 나옴. 반복마다 토큰을 바꿈. RKLLM의 성능 통계는 `RKLLM_LOG_LEVEL=1`에서만 채워짐.
- 보드 디스크 여유 11 GB 이상을 확인한 뒤 4B 모델 두 개를 올림. 4B CPU(llama.cpp) 시험은 보드를 멈추게 한 적이 있어 감시 없이 돌리지 않음.
- 멀티모달 데모는 질문 앞에 `<image>` 태그가 있어야 이미지가 들어감. VLM 평가 프롬프트는 "Answer with the option's letter from the given choices directly."로 끝나야 함.
- `numpy` 2.x가 설치되면 `rkllm-toolkit`이 깨짐(1.26.4 이하 유지). `custom_quantize_layers`는 레이어 이름을 거부하고 텐서 이름만 받으며, 출력 텐서만 지정하면 조용히 무시됨(입력까지 지정해야 반영됨).

<br>

## 작업 이력

| 날짜 | 내용 |
|---|---|
| 2026-10-22 | 보드 처음 연결. USB-C가 전원임을 확인하고 Radxa 이미지 설치 방침을 정함 |
| 2026-10-27 | Radxa Debian 12 이미지로 eMMC를 다시 씀(`reboot loader`, `rkdeveloptool`, `usbipd`). NPU 드라이버 0.9.8. baseline과 측정 규칙을 정함 |
| 2026-10-28~29 | `ReduceMax` 폴백을 NPU 연산으로 교체, Conv 분할 K 탐색. 팬 제어가 GPIO44임을 확정(10-29) |
| 2026-10-29~31 | 입력 256, `mmse`, 상위 10개 평균 구성 확정. AUPRO 추가, 12시간 안정성, 2%와 3% coreset 시험. 자료 정리 후 저장소 푸시 |
| 2026-11-01 | LLM/VLM 프로젝트 시작. RKLLM 환경, 벤더 수치 재현, 속도와 정확도 측정 하네스 제작. 20여 개 양자화 변형 측정 |
| 2026-11-02~03 | 쿨러 시간대 실험: `cpuidle`, NPU 사용률, 비전 INT8 하이브리드, 게이팅, OCR 해상도. 보고서와 포트폴리오 작성 |
| 2026-11-04~06 | 보드 이전 준비. USB 장치 모드 시도(실패, 롤백). USB Wi-Fi 드라이버 설치. 보드 정상 종료 |

더 자세한 이전 이력은 `docs/history/TASKS.md`(작업 목록과 결과), `docs/history/PITFALLS.md`(실수와 해결), `docs/history/GUIDELINES.md`(규칙과 환경 기록), `docs/history/RESULTS_KR.md`에 있음.

<br>

## 새 PC나 새 세션에서 이어가기

1. 두 저장소를 클론하고, 필요한 큰 자료는 외장 디스크로 옮기거나 README의 명령으로 다시 만듦.
2. 보드를 켜고 IP를 확인한 뒤 `export BOARD_IP=<IP> BOARD_USER=<계정>`을 설정함(스크립트가 이 두 변수를 읽음). 이 PC의 SSH 공개키를 보드의 `authorized_keys`에 넣음(처음 한 번은 비밀번호 접속이 필요함).
3. Claude Code로 작업할 때는 첫 지시에 "`docs/HANDOFF_KR.md`와 `docs/claude_memory/`를 읽고 이어서 작업"이라고 적음. 메모를 자동으로 불러오게 하려면 `docs/claude_memory/README_KR.md`의 복원 방법을 따름.
4. 실행 중인 상태를 확인함: 보드의 `uptime`, `df -h /`, `sudo dkms status`, `lsusb`. 보드 안의 측정 도구는 `~/llm`과 `~/npu_test`에 남아 있으나, 사라졌으면 저장소의 `scripts/board/`에서 다시 올림.
