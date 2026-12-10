#!/bin/bash
# Cross-compile cwskim._accel for the PolarFire SoC board, inside Clifford's Linux build container:
# Buildroot's compiler wrapper and the board's own Python headers, so the module matches the board.
# ~/storage/cwskim-accel on the build machine holds _accel.cpp, third_party/ (pocketfft) and pybind11-include/
# (a copy of pybind11's include directory); the module comes back there.
set -e
C=polarfire-discovery-linux-build
S=~/storage/cwskim-accel
docker exec $C rm -rf /tmp/accel
docker cp $S $C:/tmp/accel
docker exec $C sh -c '
  set -e
  BR=/tmp/build/buildroot/output
  cd /tmp/accel
  $BR/host/bin/riscv64-buildroot-linux-gnu-g++ -O3 -funroll-loops -ffp-contract=off -std=c++17 -shared -fPIC -fvisibility=hidden \
    -I pybind11-include -I $BR/staging/usr/include/python3.12 \
    _accel.cpp -o _accel.cpython-312-riscv64-linux-gnu.so
  file _accel.cpython-312-riscv64-linux-gnu.so'
docker cp $C:/tmp/accel/_accel.cpython-312-riscv64-linux-gnu.so $S/
