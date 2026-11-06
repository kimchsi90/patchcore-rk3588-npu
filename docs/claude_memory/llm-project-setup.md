---
name: llm-project-setup
description: "LLM/VLM-on-RK3588 project environment facts and gotchas (rkllm toolkit venv, board access from WSL, perf stat quirks)"
metadata:
  node_type: memory
  type: project
  originSessionId: 7615709e-e92d-44e7-8442-cba3ccd61e01
  modified: 2026-11-01T02:41:05.426Z
---

LLM/VLM project (started 2026-11-01): optimize LLM and VLM on the RK3588 NPU with RKLLM v1.3.1, write up as a resume/portfolio problem-solving story.

- WSL venv `~/venvs/rkllm` (py3.12, toolkit 1.3.1, torch 2.6 CUDA ok). Models in WSL `~/llm/models`, built `.rkllm` in `~/llm/out` (mirror on `E:\npu_test\llm\out`). Board dir `~/llm` has `llm_demo`, `rkllm_bench`, `bench_run.sh`.
- User added permission rules for `ssh <계정>@<보드 IP>`, `scp`, `wsl` and allowed a WSL ssh key for the board (done, key-only, no password stored).
- RKLLM perf stats (prefill/generate) are filled only with `RKLLM_LOG_LEVEL=1`. An identical prompt on repeated runs is served from the KV cache (prefill_tokens 0), so vary the tokens per repetition.
- Reproduction of vendor Qwen3-0.6B (128 prompt, 64 new): fixed clocks prefill 200.8 ms (vendor 199 ms), decode 29.5 tok/s (vendor 32.9). Default governors: 226 ms, 25.4 tok/s.

**Why:** the classifier blocked board-side install steps until the user added the rules.
**How to apply:** use `bench_run.sh` for any speed row (fan on, <=55 C start, logs npu_min and tmax); label governor condition.

**Never run other NPU/CPU work on the board while a speed sweep is running** (2026-11-01: a vision-encoder latency test during the 1.7B sweep inflated 512-token prefill 7.5x; rows discarded and re-measured). PC-side builds are fine; scp is fine; any board execution is not.

## State at 2026-11-02 07:30 KST
- All fan-needing measurements are done (free-run window ended 08:00). Remaining work needs no fan: user decisions in `llm/INTERVIEW_PREP_KR.md` (4 blank "결정:" lines), repo push, optional extras.
- Local repo (2 commits, private intended): `E:\npu_test\release_llm\rk3588-npu-llm-vlm` (scripts/data/docs, board IP and user replaced by BOARD_IP/BOARD_USER). `gh repo create ... --push` was DENIED by the classifier ("Public Data-Sharing Upload"); the user must run it or allow it.
- Docs: `llm/LLM_NPU_REPORT_KR.md`, `llm/PORTFOLIO_KR.md`, `llm/INTERVIEW_PREP_KR.md` (personal, not in repo), working log `llm/NOTES.md`.
- Board hung for 2 h during a 4B llama.cpp CPU run (cause unknown); do not rerun the 4B CPU baseline unmonitored. Keep >=11 GB free on the board before copying two 4B models.
