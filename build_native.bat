@echo off
setlocal
REM ============================================================
REM JDataKit Native Library Build Script for Windows
REM Requires: 64-bit GCC (MinGW-w64, MSYS2, or similar)
REM ============================================================

REM Try to find GCC
where gcc >nul 2>&1
if errorlevel 1 (
    echo ERROR: gcc not found in PATH
    echo Please install MinGW-w64 and add it to PATH
    echo Download from: https://winlibs.com/ or https://www.msys2.org/
    exit /b 1
)

REM Check if GCC is 64-bit
gcc -dumpmachine | findstr "x86_64" >nul
if errorlevel 1 (
    echo ERROR: gcc is 32-bit. Please use a 64-bit MinGW-w64 compiler.
    exit /b 1
)

REM Find JAVA_HOME
if "%JAVA_HOME%"=="" (
    for /f "tokens=*" %%i in ('where java') do set JAVA_PATH=%%i
    echo WARNING: JAVA_HOME not set, attempting auto-detect
)

echo Compiling JDataKit native library...

gcc -shared -O2 -fPIC ^
  -o lib\jdatakit.dll ^
  -I"%JAVA_HOME%\include" ^
  -I"%JAVA_HOME%\include\win32" ^
  -I"src\main\native" ^
  src\main\native\ndarray_core.c ^
  src\main\native\math_ops.c ^
  src\main\native\linalg_core.c ^
  src\main\native\fft_core.c ^
  src\main\native\random_core.c ^
  src\main\native\sort_core.c ^
  src\main\native\csv_parser.c ^
  src\main\native\png_encoder.c ^
  src\main\native\jni_bridge.c ^
  -lm

if errorlevel 1 (
    echo ERROR: Compilation failed
    exit /b 1
)

echo SUCCESS: lib\jdatakit.dll compiled
dir lib\jdatakit.dll
