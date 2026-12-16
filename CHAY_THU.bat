@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PY=python"
if exist "01-tim-duong\.venv\Scripts\python.exe" set "PY=01-tim-duong\.venv\Scripts\python.exe"
set "ML=02-phan-loai-da\SkinCancerViT\.cache\py312bench\python.exe"
:menu
echo.
echo CT223H - Luu thu.py bang Ctrl+S, sau do chon lai so de chay.
echo 1. Tim duong UCS va A*
echo 2. Tinh chi so phan loai da
echo 3. Logic va phan tich cau
echo 4. Thu mot buoc huan luyen tren CPU (may goc)
echo 5. Kiem tra cac vi du mau
echo 6. Mo tai lieu va code bang VS Code
echo 0. Thoat
choice /c 1234560 /n /m "Chon 1-6 hoac 0: "
if errorlevel 7 exit /b 0
if errorlevel 6 goto editor
if errorlevel 5 goto tests
if errorlevel 4 goto train
if errorlevel 3 goto logic
if errorlevel 2 goto skin
if errorlevel 1 goto route
exit /b 1
:route
"%PY%" -X utf8 -B 01-tim-duong\thu.py
goto menu
:skin
"%PY%" -X utf8 -B 02-phan-loai-da\thu.py
goto menu
:logic
"%PY%" -X utf8 -B 03-logic\thu.py
goto menu
:train
if not exist "%ML%" echo Can moi truong Python cua SkinCancerViT. Chon 2 de tinh chi so.
if exist "%ML%" "%ML%" -X utf8 -B 02-phan-loai-da\thu_train.py
goto menu
:tests
"%PY%" -X utf8 -B demo-web\kiem_tra.py
goto menu
:editor
call code -r . 01-tim-duong\thu.py 02-phan-loai-da\thu.py 03-logic\thu.py ON_TAP.md
goto menu
