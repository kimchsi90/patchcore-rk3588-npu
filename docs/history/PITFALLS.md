# 반복된 실수와 예방법 (Windows PC, WSL, 보드 스크립트 작업)

이 프로젝트에서 실제로 겪은 문제임. 각 항목은 증상, 원인, 예방법 순서임. 새 문제가 생기면 여기에 추가함.
자동 검사는 `tools\check_all.ps1`로 함(Python 문법, PowerShell 문법, 보드용 파일의 CRLF).

## 1. 파일 편집과 줄바꿈

| 증상 | 원인 | 예방법 |
|---|---|---|
| 문자열 안의 `\n`이 실제 줄바꿈으로 바뀌어 `SyntaxError: unterminated string literal`이 남 (`dump_anomalib.py`, `bench_full_model.py`, `rknn_bench.c`에서 반복) | bash heredoc으로 만든 파이썬 코드가 `\n` 또는 `\\n`이 들어간 문자열을 치환하면서 이스케이프가 한 번 더 풀림 | 백슬래시가 들어간 문자열은 **스크립트로 치환하지 않고 Edit 도구**로 고침. 치환 직후 `tools\check_all.ps1`을 실행해 문법을 확인함 |
| heredoc 안에 heredoc을 쓰면 뒷부분이 실행되지 않음 (`here-document delimited by end-of-file`) | 같은 종료 문자열(`EOF`)이 겹침 | 파일은 Write 도구로 만들고, 셸 heredoc은 한 단계만 씀 |
| 보드에서 `$'\r': command not found` 또는 `unexpected end of file` | PowerShell의 `Set-Content`와 here-string이 CRLF로 저장함 | 보드로 보내는 `.sh` 파일은 보낸 뒤 `sed -i 's/\r$//'`를 실행하거나 LF로 저장함. 검사 도구가 CRLF를 찾아줌 |
| Windows에서 `sudo` 비밀번호 목록 파일이 삭제 대상 경로와 맞지 않음 | 목록 파일의 줄 끝이 CRLF라 경로 끝에 `\r`이 붙음 | 목록 파일은 `[IO.File]::WriteAllText`로 `"`n"` 구분해서 씀 |
| `E:\...` 경로를 문자열로 만들 때 `\t`, `\n`이 탭, 줄바꿈이 됨 (`E:\npu_test\test`) | 파이썬 일반 문자열에서 백슬래시 이스케이프 | 경로는 raw 문자열 `r"..."`로 씀 |

## 2. 셸과 SSH

| 증상 | 원인 | 예방법 |
|---|---|---|
| `ssh host "... pkill -f 패턴 ..."`를 실행하면 아무 출력 없이 끝남 | `pkill -f`가 그 ssh 셸 자신의 명령줄과 패턴이 일치해서 자기 자신을 종료함 | `pgrep -f 'dump_anom[a]lib'`처럼 대괄호로 패턴을 쪼개거나 **PID로 종료**함 |
| `sudo -S ... < /dev/null`에서 `no password was provided` | 리다이렉트가 `bash`가 아니라 `sudo`의 표준입력에 걸림 | 비밀번호를 파이프로 넘길 때는 `< /dev/null`을 붙이지 않음 |
| `ssh host 'bash -s'`로 여러 줄을 보냈더니 중간에 문법 오류 | 스크립트 안의 `python`, `ssh` 등이 표준입력을 읽어 스크립트 뒷부분을 가져감 | 스크립트를 **파일로 보내 `bash 파일 < /dev/null`**로 실행함 |
| `scp`가 끝났는데 평가 스크립트가 10분 넘게 멈춤 | Windows OpenSSH의 `scp.exe`가 `ssh.exe ... sftp` 자식을 남기고, 그 자식이 파이프를 붙잡음 | `board\watchdog_ssh.ps1`이 부모 없는 sftp용 `ssh`를 종료함. 수동으로는 CIM의 `Terminate`를 씀(`Stop-Process`는 안 먹힘) |
| `ssh ... \| Select-Object -Last 1`로 읽은 값이 항상 틀림 | OpenSSH가 출력 뒤에 `close - IO is still pending` 줄을 붙임 | `Where-Object`로 원하는 줄만 걸러냄 |
| Git Bash에서 `wsl ... /home/...` 인자가 `C:/Program Files/Git/home/...`으로 바뀜 | MSYS의 경로 자동 변환 | `MSYS_NO_PATHCONV=1`을 설정함 |
| Git Bash의 `/tmp`와 Windows 파이썬의 `/tmp`가 다른 곳 | MSYS 가상 경로 | 파이썬에 넘기는 경로는 Windows 경로(`C:/Users/.../Temp/...`)로 씀 |
| 장시간 `sleep` 뒤 명령이 차단됨 | 하네스가 긴 sleep을 막음 | 기다릴 때는 백그라운드 작업과 알림을 쓰거나 짧은 `Start-Sleep`만 씀 |

## 3. 파이썬 환경 (보드, Python 3.12)

| 증상 | 원인 | 예방법 |
|---|---|---|
| 작업 프로세스가 시작 중에 죽고 부모가 결과를 영원히 기다림(30분 정지) | `rknnlite` 2.5.0을 **torch보다 먼저** 가져오면 파이썬 로깅 수준 표가 바뀌어 `torch.fx`가 `ValueError: Unknown level: 'WARNING'`으로 실패함. 자식 프로세스의 예외가 부모에 전달되지 않았음 | **torch를 먼저 가져옴.** 자식 프로세스는 예외를 잡아 부모에 `("error", ...)`로 보냄(`bench_stream.py`) |
| 측정은 성공했는데 스크립트가 "실패"로 판정 | 새 런타임이 `I RKNN: ...` 로그를 stderr로 계속 출력해 결과 줄과 섞임(`I RKNdone: ...`) | 결과는 앞에 `\n`을 붙여 `flush=True`로 출력하고, 파싱은 `^done`이 아니라 `done:`처럼 **줄 중간에서도 찾음** |
| Windows에서 진행 표시줄 출력이 `UnicodeEncodeError: 'cp949'`로 실패 | 출력이 파일일 때 `rich`가 구형 콘솔 방식으로 씀 | `rich.console.detect_legacy_windows = lambda: False`와 `sys.stdout.reconfigure(encoding="utf-8")` (`patchcore\train_loco.py`) |
| `torchmetrics`/anomalib AUROC가 0.5로 나옴 | 점수가 0~1 밖이면 먼저 `sigmoid`가 적용돼 값이 뭉개짐 | anomalib처럼 **0~1로 정규화해서** 넣음(순위는 안 바뀜). sklearn 값과 교차 확인 |
| ONNX가 `Unsupported model IR version: 14` | 최신 onnx가 저장하는 형식 버전을 구버전 onnxruntime이 못 읽음 | `model.ir_version = <원본 값>`으로 맞춤 |

## 4. 작업 습관

1. 파일을 스크립트로 수정한 직후 **바로 문법을 검사**함(`tools\check_all.ps1`).
2. 백슬래시가 있는 수정은 Edit 도구로 함.
3. 보드로 보내는 스크립트는 파일로 보내 `sed -i 's/\r$//'`를 거쳐 실행함.
4. 결과를 파싱하는 코드는 **실제 출력 한 번을 눈으로 확인**한 뒤 돌림. 실패 판정이 나오면 먼저 "측정이 성공했는데 판정만 실패"인지 의심함.
5. 백그라운드로 여러 단계를 이어 돌리기 전에 한 카테고리만 먼저 끝까지 돌려 봄.
6. 자식 프로세스를 쓰는 코드는 예외를 부모에 전달함.

## 5. 보드 재설치와 원격 작업 (2026-10-27)

| 증상 | 원인 | 해결 |
|---|---|---|
| 입력창 `!` 명령이 멈추다 중단됨 | 비밀번호 입력 화면이 없어 `ssh` 비밀번호 요청에서 대기 | 비밀번호 로그인은 `sshpass`(WSL)로 하거나 키 로그인을 먼저 등록 |
| 안내한 키 파일이 없음 | `id_ed25519`를 확인 없이 가정함 (실제는 `id_rsa`) | 키 이름은 `~/.ssh`를 **읽고** 정함 |
| 보드 재설치 후 `Host key verification failed` / `REMOTE HOST IDENTIFICATION HAS CHANGED` | OS가 새로 깔려 호스트 키가 바뀜 | `ssh-keygen -R <ip>` 후 `StrictHostKeyChecking=accept-new`로 한 번 접속 |
| `sudo -S` 두 번째 명령에서 `no password was provided` | 첫 `sudo`가 stdin의 비밀번호를 다 읽음 | `sudo -S bash -c 'a; b'`로 한 번에 실행 (새 계정은 NOPASSWD라 해당 없음) |
| `usbipd attach`가 `distribution is not running` | WSL이 꺼져 있음 | `wsl -d Ubuntu -e sleep 7200`을 백그라운드로 띄워 둔 채 attach |
| 새로 설치한 `usbipd`가 PATH에 없음 | 현재 셸이 설치 전에 시작됨 | `C:\Program Files\usbipd-win\usbipd.exe` 전체 경로 사용 |
| `tail -8 a b`가 `option used in invalid context` | 파일이 둘 이상이면 `-8` 형식이 안 됨 | `tail -n 8` 사용 |
| `grep -iE "error"`로 대기하다 오탐 | 출력 파일에 무관한 문구가 섞임 | 대기 조건은 완료 표시(`WRITE_DONE` 등)와 고정된 실패 표시만 사용 |
| 임시 스크립트에 비밀번호가 들어감 | 계정 생성 명령을 파일로 보냄 | 사용 후 PC와 보드 양쪽에서 삭제하고, 비밀번호는 환경 변수(`SSHPASS`)로만 전달 |
| 시스템 전체 업그레이드 중 `dpkg` 오류 | 새 패키지(`radxa-system-config-gdm3-disable-sleep`)가 풀리다 멈춤 | `apt-get -f install` 후 `dpkg --audit`로 확인 |

## 6. 런타임 버전 확인 (2026-10-27, 잘못된 결론을 낸 사례)

| 증상 | 원인 | 해결 |
|---|---|---|
| "2.5.0으로 연결했다"고 보고했는데 실제는 2.3.0이 로드됨 | 라이브러리 **파일** 버전(`strings`)만 확인함. 심볼릭 링크가 여러 경로(`librknnrt.so`, `librknn_api.so`)로 갈라져 있었음 | 연결 변경 후 **라이브러리 스스로 출력하는 버전**을 확인함 (`RKNN Runtime Information, librknnrt version`). 모든 경로가 한 파일로 가는지 `readlink -f`로 확인 |
| 그 상태에서 얻은 "드라이버 0.9.8이 perf 크래시를 해결" 결론이 틀림 | 위 이유로 2.3.0에서 시험한 결과를 2.5.0으로 착각함 | 환경을 바꾼 뒤에는 **같은 시험을 올바른 조합에서 다시** 하고, 결론은 조합별 표로 정리한 뒤에 씀 |
| 툴킷 2.5.0 모델을 런타임 2.3.x로 돌리면 `double free or corruption` | 모델/런타임 버전 불일치 (`Model version: 2.5.0 not match with rknn runtime version: 2.3.0` 경고가 나옴) | 실행 로그의 `not match` 경고를 에러로 취급함. 측정 스크립트는 시작 때 런타임 링크를 검사함 (`run_master1.ps1`) |
| `RKNN_LOG_LEVEL=4`를 켜면 2.5.0에서 `rknn_run`이 세그폴트 | 런타임 2.5.0의 상세 로그 경로 문제 (resnet18 기본 실행도 같음) | 진단에 로그 레벨 4를 쓰지 않음 (3까지 사용). 비교 시험은 변수를 하나씩만 바꿈 |
| perf 모드(`RKNN_FLAG_COLLECT_PERF_MASK`)가 2.5.0에서만 세그폴트 | 드라이버(0.9.6/5.10, 0.9.6/6.1, 0.9.8/6.1 모두 동일)와 무관, 2.2.0~2.3.2는 정상 | 레이어 프로파일은 `LD_LIBRARY_PATH`로 2.3.x 런타임을 불러서 얻고 "런타임 2.3.x 프로파일"로 표시 |
| 측정 중 보드 온도 82°C, FPS가 낮게 나옴 | 팬 켜기를 이전 스크립트에 암묵적으로 의존함 | 측정 스크립트가 직접 `fan.sh on`을 호출함 |
| ONNX 그래프 수정 후 `... is not output of any previous nodes` | `id(node)`를 식별자로 썼음. protobuf 노드 객체는 순회할 때마다 새로 만들어졌다 사라져서 같은 `id`가 다른 노드에 재사용됨 | 노드는 **위치 인덱스** 또는 **출력 이름**으로 식별함 (`export/rewrite_raw_out.py`, `rewrite_max_tree.py`) |
| 변환 스크립트에서 `| tail`로 오류를 가려 뒤 단계가 헛돎 | 중간 산출물이 없는데도 다음 단계를 실행함 | 다음 단계 전에 산출물 존재를 확인하고 없으면 메시지를 출력함 (`work/os_image/mkraw.sh`) |
| 팬 제어를 `pwm1`으로 바꿔서 팬을 켠 줄 알았지만 냉각 효과가 없음 (Debian 6.1, 2026-10-28) | 팬은 GPIO44로 제어됨(`export` 후 값 0 = 켬, `unexport` = 끔). `pwm1` 0/255는 효과가 없음. 보드가 85 °C까지 오른 뒤에야 발견함 | 속도 측정 전에 부하 후 냉각 속도로 팬을 A/B 확인하고, 하드웨어 사실을 단정하기 전에 이전 대화 기록을 찾아봄 |
| `unexport` / `echo 1`로 팬을 껐다고 생각했지만 계속 돎 (Debian 6.1, 2026-10-29) | sysfs로 export한 GPIO44는 이후 값 쓰기를 무시하고 low로 남음. `unexport`도 low를 유지함 | `gpioset --mode=signal gpiochip1 12=1`로 high를 유지함(`board/fan.sh off`). 끈 뒤에는 냉각 A/B로 확인함 |
| 세션을 다시 시작하면 보드에서 돌던 스크립트가 로컬 연결 없이 남음 | `ssh ... 'bash -s' < script`는 로컬 연결이 끊겨도 원격 프로세스가 살아 있을 수 있음 | 오래 걸리는 보드 작업은 `nohup setsid`로 독립 실행하고 결과를 보드의 로그 파일에 쓴 뒤 PC에서 읽음 (`board/fan_session.sh`). 재시작 후에는 `ps`로 남은 프로세스와 주파수 정책, 팬 상태부터 확인 |
