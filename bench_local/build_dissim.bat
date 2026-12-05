@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d C:\Users\Katherine\Documents\diverse\bench_local
nvcc -O2 -std=c++17 -arch=sm_75 -allow-unsupported-compiler -Xcompiler /openmp dissim_cuda.cu -o dissim_cuda.exe > build_dissim.log 2>&1
