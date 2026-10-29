#!/bin/bash
# Rebuild the measurement environment on a freshly installed Radxa ROCK 5A (Radxa Debian 12 image, kernel 6.1).
# Verified on 2026-10-28: kernel 6.1.84-8-rk2410, rknpu 0.9.8, runtime librknnrt 2.5.0, Python 3.12, rknn-toolkit-lite2 2.5.0.
# Run as the normal user with sudo rights:   bash setup_board.sh [stage]    (stages: system | python | runtime | check, default: all after a reboot)
#
# Why each step exists (all from the 2026-10-27/28 reinstall):
#  - The RKNN 2.5.0 documents recommend NPU driver >= 0.9.8. The Radxa image ships 0.9.6; the official apt update brings 0.9.8.
#  - The package "rknpu2-rk3588" installs librknnrt 2.3.0 under three names. A model converted by toolkit 2.5.0 must not run on a 2.3.x
#    runtime (heap corruption), so every name is pointed to 2.5.0 and the packages are put on hold.
#  - Never trust the file on disk: check what the loader really picks up (stage check prints the version the library reports).
#  - Do not use RKNN_LOG_LEVEL=4 with runtime 2.5.0 (rknn_run crashes). The perf mode (RKNN_FLAG_COLLECT_PERF_MASK) also crashes on 2.5.0;
#    layer profiles are taken with an older runtime through LD_LIBRARY_PATH (stage runtime keeps rt_v2.3.2 for that).
set -eu
STAGE=${1:-all}
RKNN_TAG=v2.5.0
PYVER=3.12
VENV=$HOME/venvs/py312
REPO=$HOME/RKNN/rknn-toolkit2
LIBDIR=/usr/lib/aarch64-linux-gnu

system() {
  echo "== system update (Radxa/Debian repositories)"
  export DEBIAN_FRONTEND=noninteractive
  sudo apt-get update
  sudo -E apt-get -y -o Dpkg::Options::=--force-confold full-upgrade || sudo -E apt-get -y -f install
  sudo dpkg --audit
  echo "reboot now, then check: sudo dmesg | grep 'Initialized rknpu'   (expect 0.9.8)"
}

python_env() {
  echo "== uv, Python $PYVER, packages"
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  export PATH=$HOME/.local/bin:$PATH
  uv python install "$PYVER"
  mkdir -p "$HOME/venvs"
  [ -d "$VENV" ] || uv venv "$VENV" --python "$PYVER"
  uv pip install --python "$VENV/bin/python" torch torchvision numpy opencv-python-headless pillow
  # recorded versions: torch 2.14.1, torchvision 0.29.1, numpy 2.5.4, OpenCV 5.0.0, Pillow 13.0.0
}

runtime() {
  echo "== RKNN repository $RKNN_TAG, lite2 wheel, runtime 2.5.0"
  mkdir -p "$HOME/RKNN"
  [ -d "$REPO" ] || git clone --depth 1 --branch "$RKNN_TAG" https://github.com/airockchip/rknn-toolkit2.git "$REPO"
  local whl; whl=$(ls "$REPO"/rknn-toolkit-lite2/packages/rknn_toolkit_lite2-2.5.0-cp312-*aarch64*.whl)
  export PATH=$HOME/.local/bin:$PATH
  uv pip install --python "$VENV/bin/python" "$whl"
  local rt="$REPO/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so"
  mkdir -p "$HOME/npu_test"
  [ -f "$HOME/npu_test/librknnrt_2.3.0_pkg.so" ] || sudo cp -L "$LIBDIR/librknnrt.so.2.3.0" "$HOME/npu_test/librknnrt_2.3.0_pkg.so" 2>/dev/null || true
  sudo cp "$rt" "$LIBDIR/librknnrt.so.2.5.0"
  sudo ln -sfn librknnrt.so.2.5.0 "$LIBDIR/librknnrt.so"
  sudo ln -sfn librknnrt.so.2.5.0 "$LIBDIR/librknnrt.so.1"
  sudo ln -sfn librknnrt.so.2.5.0 "$LIBDIR/librknnrt.so.2.3.0"     # librknn_api.so and /usr/lib/librknnrt.so reach the library through this name
  sudo apt-mark hold rknpu2-rk3588 python3-rknnlite2 || true
  sudo ldconfig
  # an older runtime for layer profiles only (use with LD_LIBRARY_PATH)
  ( cd "$REPO" && git fetch --depth 1 origin tag v2.3.2 && mkdir -p "$HOME/npu_test/rt_v2.3.2" && \
    git show v2.3.2:rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so > "$HOME/npu_test/rt_v2.3.2/librknnrt.so" )
}

check() {
  echo "== check"
  sudo dmesg | grep -i "Initialized rknpu" | tail -1
  for p in /usr/lib/librknnrt.so /usr/lib/librknn_api.so $LIBDIR/librknnrt.so $LIBDIR/librknn_api.so; do echo "$p -> $(readlink -f $p)"; done
  # The version the loaded library itself reports. Log level 4 crashes rknn_run on runtime 2.5.0, but init only (no run) is safe.
  RKNN_LOG_LEVEL=4 "$VENV/bin/python" - <<'PY' 2>&1 | grep -E "librknnrt version|Driver Information|not match|init ok"
import torch  # must be imported before rknnlite 2.5.0
from rknnlite.api import RKNNLite
import glob, os
m = sorted(glob.glob(os.path.expanduser("~/RKNN/rknn-toolkit2/rknn-toolkit-lite2/examples/resnet18/resnet18_for_rk3588.rknn")))
r = RKNNLite(); assert r.load_rknn(m[0]) == 0 and r.init_runtime() == 0
print("rknnlite init ok")
r.release()
PY
  echo "also confirm: no 'not match with rknn runtime version' warning may appear when a model is loaded"
}

case "$STAGE" in
  system) system ;;
  python) python_env ;;
  runtime) runtime ;;
  check) check ;;
  all) python_env; runtime; check ;;
  *) echo "usage: $0 [system|python|runtime|check|all]"; exit 2 ;;
esac
