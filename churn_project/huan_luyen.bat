@echo off
rem ======================================================================
rem  huan_luyen.bat - CHAY LAI TOAN BO PHAN TINH TOAN (bam dup, khoang 20-25 phut)
rem  eda.py -> train.py -> scratch_logreg.py -> svm.py -> nang_cap_hgb.py
rem  Ket qua ghi vao figures\, results\, models\. Chi can chay khi sua code
rem  hoac du lieu: ung dung (mo_app.bat) chi doc lai cac tep ket qua nay.
rem ======================================================================
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Chua co moi truong .venv: hay bam dup cai_dat.bat truoc.
    pause
    exit /b 1
)
rem Gioi han so luong tinh toan song song cua thu vien dai so -> do ton RAM tren may it bo nho
set OPENBLAS_NUM_THREADS=4
set BAT_DAU=%time%

echo ===== [1/5] eda.py: kham pha du lieu =====
".venv\Scripts\python.exe" eda.py
if errorlevel 1 goto :loi
echo ===== [2/5] train.py: so sanh, tinh chinh, danh gia, luu mo hinh =====
".venv\Scripts\python.exe" train.py
if errorlevel 1 goto :loi
echo ===== [3/5] scratch_logreg.py: Logistic Regression tu cai dat =====
".venv\Scripts\python.exe" scratch_logreg.py
if errorlevel 1 goto :loi
echo ===== [4/5] svm.py: SVM theo bai giang tuan 2 (khoang 10-15 phut) =====
".venv\Scripts\python.exe" svm.py
if errorlevel 1 goto :loi
echo ===== [5/5] nang_cap_hgb.py: mo hinh thu 6 Gradient Boosting =====
".venv\Scripts\python.exe" nang_cap_hgb.py
if errorlevel 1 goto :loi

echo.
echo XONG (bat dau %BAT_DAU%, ket thuc %time%). Bam dup mo_app.bat de xem ket qua tren ung dung.
pause
exit /b 0

:loi
echo.
echo LOI: buoc tren bi dung giua chung. Xem thong bao loi o tren (thuong do thieu RAM: dong bot ung dung khac roi chay lai).
pause
exit /b 1
