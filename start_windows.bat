@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
if errorlevel 1 goto fail
python -m pip install -r requirements.txt
if errorlevel 1 goto fail
start "" http://127.0.0.1:7860
python -m uvicorn app:app --host 127.0.0.1 --port 7860
pause
exit /b
:fail
echo Installation failed. See README.md for manual setup.
pause
