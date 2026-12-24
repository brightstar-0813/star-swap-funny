@echo off
title FaceFX
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The Python environment .venv was not found. See Setup in README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m facefx live --virtual-cam
pause
