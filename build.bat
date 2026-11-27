@echo off
setlocal enabledelayedexpansion

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "OUT=C:\Users\downl\inkling2-cuda-engine\bin"
if not exist "%OUT%" mkdir "%OUT%"

echo [BUILD] Compiling CUDA 13.5 sm_120a kernels (cuda_kernels.cu)...
"%CUDA_PATH%\bin\nvcc.exe" -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr --generate-line-info ^
    -gencode=arch=compute_120a,code=sm_120a ^
    -I"C:\Users\downl\inkling2-cuda-engine\include" ^
    -I"%CUDA_PATH%\include" ^
    -Xcompiler "/W3 /O2 /arch:AVX2 /utf-8 /EHsc /MD" ^
    -c "C:\Users\downl\inkling2-cuda-engine\src\cuda_kernels.cu" ^
    -o "%OUT%\cuda_kernels.obj"
if errorlevel 1 exit /b 1

echo [BUILD] Compiling C++20 core sources (6C/12T /MP)...
cl /nologo /std:c++20 /W4 /O2 /Oi /Ot /arch:AVX2 /MP /utf-8 /EHsc /MD /permissive- /external:W0 ^
    /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS ^
    /I"C:\Users\downl\inkling2-cuda-engine\include" ^
    /external:I"%CUDA_PATH%\include" ^
    /external:I"%CUDA_PATH%\include\cccl" ^
    /Fo"%OUT%\\" ^
    /c ^
    "C:\Users\downl\inkling2-cuda-engine\src\logging.cpp" ^
    "C:\Users\downl\inkling2-cuda-engine\src\os_runtime.cpp" ^
    "C:\Users\downl\inkling2-cuda-engine\src\strata_format.cpp" ^
    "C:\Users\downl\inkling2-cuda-engine\src\tiered_cache.cpp" ^
    "C:\Users\downl\inkling2-cuda-engine\src\tokenizer.cpp" ^
    "C:\Users\downl\inkling2-cuda-engine\src\engine.cpp" ^
    "C:\Users\downl\inkling2-cuda-engine\src\main.cpp" ^
    "C:\Users\downl\inkling2-cuda-engine\tests\test_engine.cpp"
if errorlevel 1 exit /b 1

echo [BUILD] Linking inkling2-engine.exe...
link /nologo /OUT:"%OUT%\inkling2-engine.exe" ^
    "%OUT%\cuda_kernels.obj" "%OUT%\logging.obj" "%OUT%\os_runtime.obj" ^
    "%OUT%\strata_format.obj" "%OUT%\tiered_cache.obj" "%OUT%\tokenizer.obj" "%OUT%\engine.obj" "%OUT%\main.obj" ^
    "%CUDA_PATH%\lib\x64\cudart.lib" "%CUDA_PATH%\lib\x64\cublas.lib" "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    bcrypt.lib advapi32.lib
if errorlevel 1 exit /b 1

echo [BUILD] Linking inkling2-tests.exe...
link /nologo /OUT:"%OUT%\inkling2-tests.exe" ^
    "%OUT%\cuda_kernels.obj" "%OUT%\logging.obj" "%OUT%\os_runtime.obj" ^
    "%OUT%\strata_format.obj" "%OUT%\tiered_cache.obj" "%OUT%\engine.obj" "%OUT%\test_engine.obj" ^
    "%CUDA_PATH%\lib\x64\cudart.lib" "%CUDA_PATH%\lib\x64\cublas.lib" "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    bcrypt.lib advapi32.lib
if errorlevel 1 exit /b 1

echo [BUILD] SUCCESS: %OUT%\inkling2-engine.exe and %OUT%\inkling2-tests.exe
