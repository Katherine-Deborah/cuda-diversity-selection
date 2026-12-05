@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d C:\Users\Katherine\Documents\diverse\bench_local
cl /nologo /EHsc /O2 /std:c++17 /openmp:experimental /arch:AVX2 /fp:precise kcenter_cpu_opt.cpp /Fe:kcenter_cpu_opt.exe > build_opt.log 2>&1
