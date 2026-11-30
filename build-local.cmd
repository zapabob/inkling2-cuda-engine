@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" > nul
if errorlevel 1 exit /b 1
set "CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA%\bin;%PATH%"
set "CUDACXX=%CUDA%\bin\nvcc.exe"
cmake -S "%~dp0." -B "H:\Strata\build\inkling2-cuda-engine" -G Ninja -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
cmake --build "H:\Strata\build\inkling2-cuda-engine" --parallel 4
exit /b %errorlevel%
