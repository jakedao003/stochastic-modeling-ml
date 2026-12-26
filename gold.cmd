@echo off
setlocal
set "py=%~dp0.venv\Scripts\python.exe"
if not exist "%py%" set "py=python"
if /i "%~1"=="--replay" (
    "%py%" -B "%~dp0run.py" replay %2
    exit /b
)
"%py%" -B "%~dp0research\model\gold_now.py" %*
exit /b %errorlevel%
