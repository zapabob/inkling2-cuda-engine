@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" > nul
set "CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA%\bin;%PATH%"
"%CUDA%\bin\nvcc.exe" -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr -arch=sm_86 -I"%~dp0include" "%~dp0src\ampere_gemm.cu" "%~dp0ampere_gemm_bench.cu" -o "H:\Strata\build\ampere_gemm_bench.exe"
exit /b %errorlevel%
