    @echo off
rem ======================================================================
rem  mo_app.bat - MO UNG DUNG (bam dup de chay)
rem  Trinh duyet tu mo http://localhost:8501 sau vai giay.
rem  Giu cua so nay mo trong luc dung app; dong cua so de tat app.
rem ======================================================================
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Chua co moi truong .venv: hay bam dup cai_dat.bat truoc.
    pause
    exit /b 1
)
if not exist "models\mo_hinh_churn.joblib" (
    echo Chua co mo hinh trong thu muc models: hay bam dup huan_luyen.bat truoc.
    pause
    exit /b 1
)
echo Dang mo ung dung tai http://localhost:8501 ...
echo Giu cua so nay mo trong luc dung app. Dong cua so de tat app.
rem Mo trinh duyet sau 5 giay (de may chu kip khoi dong), chay song song voi lenh ben duoi.
rem (Bien KHONG_MO_TRINH_DUYET chi dung khi chay thu tu dong, nguoi dung khong can quan tam.)
if not defined KHONG_MO_TRINH_DUYET start "" /min cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
echo.
echo Ung dung da dung. Neu bao loi "Port 8501 is already in use", hay dong cua so app cu roi chay lai.
pause
