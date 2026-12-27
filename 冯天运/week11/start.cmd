@echo off
setlocal
if "%~1"=="" (
    python -B -X utf8 "%~dp0main.py" --open
) else (
    python -B -X utf8 "%~dp0main.py" --open "%~1"
)
pause
