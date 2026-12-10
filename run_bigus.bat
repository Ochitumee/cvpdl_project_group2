@echo off
REM Windows launcher: loads the MSVC compiler (needed for the CUDA JIT build),
REM then runs the repo's venv Python with whatever arguments you pass.
REM Run from the repo root, e.g.
REM   run_bigus.bat bigus\main.py --mode train --data_dir data\TEE_065_rot
REM   run_bigus.bat tools\smoke_test_kernel.py
REM If your Visual Studio is not version 18, fix the path below.
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=%~dp0.venv\Scripts;%PATH%"
set PYTHONUTF8=1
"%~dp0.venv\Scripts\python.exe" %*
