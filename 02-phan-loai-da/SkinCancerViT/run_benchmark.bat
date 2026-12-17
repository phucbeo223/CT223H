@echo off
title Benchmark 8 Models (Frozen Backbone)
echo ==========================================================================
echo    KHOI CHAY BENCHMARK 8 MO HINH (FEATURE EXTRACTION / FROZEN BACKBONE)
echo ==========================================================================

if exist ".venv\Scripts\python.exe" (
    set PYTHON_CMD=.venv\Scripts\python.exe
) else (
    set PYTHON_CMD=python
)

if not exist "results\benchmark_frozen" mkdir "results\benchmark_frozen"

echo Dang chay tien trinh Huan luyen va Danh gia...
echo Xem tien do qua file: results\benchmark_frozen\benchmark.log
echo --------------------------------------------------------------------------

%PYTHON_CMD% -u benchmark_frozen.py --data-dir ./data/2 --output-dir ./results/benchmark_frozen --batch-size 32

echo.
echo ==========================================================================
echo    DA HOAN TAT BENCHMARK! Ket qua luu tai results\benchmark_frozen
echo ==========================================================================
pause
