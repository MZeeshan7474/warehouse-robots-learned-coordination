@echo off
rem Opens the live window with both methods side by side, using the project environment.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The environment does not exist yet. Run setup_env.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_demo.py --method compare --robots 32 --steps 1000 --live
pause
