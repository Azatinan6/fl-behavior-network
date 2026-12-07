@echo off
REM Kiosk web arayuzunu baslatir ve tarayiciyi acar.
cd /d "%~dp0"
".venv\Scripts\python.exe" src\web_main.py
pause
