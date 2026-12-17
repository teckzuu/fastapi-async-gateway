@echo off
cd /d "%~dp0"
uv run --no-project --python 3.14 --with-requirements requirements-review.txt python demo.py
if errorlevel 1 pause
