@echo off
rem ======================================================================
rem  cai_dat.bat - CAI DAT MOT LAN TREN MAY MOI (bam dup de chay)
rem  - Tao moi truong ao .venv NGAY TRONG thu muc project.
rem  - Cai dung phien ban thu vien trong requirements.txt.
rem  - Khong thay doi cai dat nao cua Windows; xoa thu muc .venv la go sach.
rem  Can cai Python 3.13 truoc: https://www.python.org/downloads/
rem  (khi cai, tick o "Add python.exe to PATH").
rem ======================================================================
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :cai_thu_vien
echo [1/2] Dang tao moi truong ao .venv ...
py -3.13 -m venv .venv >nul 2>&1
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto :khong_co_python

:cai_thu_vien
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) else 1)"
if errorlevel 1 echo CANH BAO: .venv khong dung Python 3.13, co the cai thu vien bi loi. Nen cai Python 3.13.
echo [2/2] Dang cai thu vien - lan dau mat vai phut, tai khoang 500 MB ...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :loi_cai
echo.
echo CAI DAT XONG. Bam dup mo_app.bat de mo ung dung.
pause
exit /b 0

:khong_co_python
echo LOI: khong tim thay Python. Hay cai Python 3.13 tu https://www.python.org/downloads/
echo      nho tick o "Add python.exe to PATH", roi bam dup lai cai_dat.bat.
pause
exit /b 1

:loi_cai
echo LOI khi cai thu vien: kiem tra ket noi mang roi bam dup lai cai_dat.bat.
pause
exit /b 1
