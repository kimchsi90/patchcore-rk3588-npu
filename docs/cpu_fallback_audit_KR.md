# NPU 지원 연산 감사와 CPU 폴백 제거 실험 (2026-10-28)

목적: 파이프라인에서 NPU가 지원하지 않아 CPU로 도는 연산을 모두 찾고, NPU가 지원하는 연산으로 바꾸거나 위치를 옮겨 속도를 개선한다.
환경: Radxa ROCK 5A, RK3588, Radxa Debian 12 (커널 6.1.84-8), rknpu 드라이버 0.9.8, 런타임 librknnrt 2.5.0, 팬 켬, NPU/DDR 고정.
측정: 6프로세스(NPU 코어당 2개), Pillow 리사이즈 + OpenCV 이상 맵, 배치 1, INT8 `normal` 양자화, 입력 224.

## 1. 감사: CPU에서 도는 곳

| 구간 | 위치 | 근거 | 비고 |
|---|---|---|---|
| `ReduceMax` (kNN 거리의 채널 최댓값) | 런타임 내부 CPU 연산 | 프로파일 `Target=CPU`, 연산자 문서의 RK3588 NPU 목록에 없음 | 프레임당 약 16 ms (bottle), 1.28 MB를 줄이는 데 걸림. [런타임 2.3.x 프로파일] |
| `InputOperator`, `OutputOperator` | 런타임 CPU | 프로파일 | 0.3~0.9 ms (출력 float32 변환) |
| 리사이즈(Pillow) | 호스트 | 코드 | 5.7 ms. NPU `Resize`는 Pillow의 안티앨리어싱을 재현하지 못함(수치 불일치) |
| `‖x‖² − m`, `sqrt`, `max` | 호스트 | 코드 | 1 ms 이하 |
| 가우시안 33×33 이상 맵 | 호스트(OpenCV) | 코드 | 0.45 ms |
| CPU 주파수 `ondemand` | OS | `/sys/.../cpufreq` | 부하 중 1.2~2.35 GHz 사이를 오감 |

`ReduceMax` 외의 그래프 연산은 모두 NPU에서 돈다(프로파일 `Target=NPU`).

## 2. 확인된 병목 구조

- 후처리와 리사이즈를 모두 빼도 FPS는 +2~4%만 오른다 → 호스트 후처리는 병목이 아니다.
- NPU 코어 사용률: bottle(단일 청크) 약 93%, screw(청크 2개) 약 66% → screw는 NPU가 아니라 CPU 쪽(`ReduceMax`)이 한계.
- 빅코어 4개 약 77%, 리틀코어 거의 미사용. `ReduceMax` 하나가 약 3.1코어분(16.3 ms × 189 FPS)을 차지.
- 따라서 "모든 연산을 NPU로"만으로는 개선되지 않는다. NPU 일을 늘리면 NPU가 병목인 카테고리는 손해이고, CPU가 병목인 카테고리만 이득이다.

## 3. 시험한 대체안과 결과 (bottle / screw FPS)

| 변형 | 설명 | bottle | screw |
|---|---|---|---|
| 기준 `rmax_pf` | `ReduceMax` 그래프 안(CPU) | 189.6 | 135 |
| `mt24`, `mt8` | `Split` + `Max` 트리를 끝까지, 마지막 `ReduceMax`는 그래프 안 | 189 | 107~110 (−20%) |
| `raw` | 그래프는 `Conv` 출력만, 호스트가 NumPy로 최댓값 | 179.5 (−5%) | 152.5 (+13%) |
| `c420` | `Conv`를 4개로 쪼개 `Max`(NPU), 마지막 `ReduceMax`는 그래프 안 | 196 | 120 (−11%) |
| **`c420r`** | `Conv` 분할 + `Max` 트리(NPU) + **호스트 최댓값** | **195.1 (+2.9%)** | **183.5 (+36%)** |
| `s420r` | `Split` 트리 + 호스트 최댓값 | 192.3 | 180.5 |
| `c1100r` (1단계) | | 193.5 | 170 |
| `c210r` (3단계) | | 193.3 | 180.7 |
| `c420rss` (`‖x‖²`도 NPU) | `Mul` + 1×1 `Conv`(모두 1) | 194.5 | 186 (+1.4%) |
| OpenMP/BLAS 스레드 1개 | | 변화 없음 | 변화 없음 |
| CPU `performance` 고정 | | +3% (189 → 194) | +6.7% (136 → 145) |

해석:
- 런타임 안의 CPU `ReduceMax`가 크기에 비해 매우 느리다(채널축 큰 보폭 접근으로 추정, [Reasoned]).
- `Conv`를 쪼개 `Max`로 채널을 먼저 줄이면(NPU) 출력 텐서가 작아지고, 남은 소수 채널은 호스트에서 연속 메모리로 처리하면 거의 비용이 없다.
- fp32에서 결과는 비트 단위로 같다(`export/check_equal_onnx.py`, 차이 0). INT8에서는 `Conv`를 쪼개면 출력 스케일이 달라지므로 정확도를 따로 측정했다.

## 4. 관련 파일

- `export/rewrite_max_tree.py` (Conv 분할 또는 Split 트리), `export/rewrite_raw_out.py` (ReduceMax를 그래프 밖으로), `export/rewrite_norm_out.py` (`‖x‖²` NPU)
- `rknn/run_hybrid.ps1` (변환), `board/run_autotune.ps1` (카테고리별 후보 FPS 측정), `rknn/make_autotune_table.py` (선택)
- 프로파일: `results/perf_layers_rt232_*.txt` (런타임 2.3.2, 2.5.0 런타임은 perf 모드가 크래시)
