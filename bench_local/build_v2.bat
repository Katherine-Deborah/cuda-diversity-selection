@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d C:\Users\Katherine\Documents\diverse\bench_local
nvcc -O2 --fmad=false -std=c++17 -arch=sm_75 -allow-unsupported-compiler kcenter_cuda_v2.cu -o kcenter_cuda_v2.exe > build_v2.log 2>&1
