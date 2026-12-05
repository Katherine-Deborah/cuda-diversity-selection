@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d C:\Users\Katherine\Documents\diverse\bench_local
nvcc -O2 --fmad=false -std=c++17 -arch=sm_75 -allow-unsupported-compiler prof_rounds.cu -o prof_rounds.exe > build_prof.log 2>&1
