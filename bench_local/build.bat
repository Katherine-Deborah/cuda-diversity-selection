@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d C:\Users\Katherine\Documents\diverse\bench_local
cl /nologo /EHsc /O2 /std:c++17 kcenter_cpu.cpp /Fe:kcenter_cpu.exe > build_cpu.log 2>&1
nvcc -O2 --fmad=false -std=c++17 -arch=sm_75 -allow-unsupported-compiler kcenter_cuda.cu -o kcenter_cuda.exe > build_cuda.log 2>&1
