@echo off
setlocal
cd /d "%~dp0"
python -I reset_demo.py
if errorlevel 1 echo Reset did not complete.
pause
