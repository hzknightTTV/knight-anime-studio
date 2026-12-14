#!/usr/bin/env bash
set -euo pipefail
export PATH=/d/ChatGPT-Work/knight/knight-2d-lab/toolchain/llvm-mingw-20261202-ucrt-x86_64/bin:$PATH
cd /d/ChatGPT-Work/knight/knight-2d-lab/forge-src
which clang; clang --version | head -1
bash scripts/bootstrap-windows.sh /d/ChatGPT-Work/knight/knight-2d-lab/toolchain/pion-toolchain
export PATH=/d/ChatGPT-Work/knight/knight-2d-lab/toolchain/pion-toolchain/bin:$PATH
which pionc
pionc doctor --json || true
pionc test
pionc build --release -o live2d-forge.exe
./live2d-forge.exe --help | head -40
echo FORGE_BUILD_OK
