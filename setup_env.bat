@echo off
rem Creates a private Python environment in the .venv folder of this project.
rem Nothing is installed into your main Python or Anaconda setup.
cd /d "%~dp0"

set PY=python
where python >nul 2>nul
if errorlevel 1 (
    set PY=py -3
    where py >nul 2>nul
    if errorlevel 1 (
        echo Python was not found. Open "Anaconda Prompt", go to this folder and run setup_env.bat again.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Could not create the environment.
        pause
        exit /b 1
    )
)

echo Installing the packages into .venv ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Some packages failed to install. Copy the messages above and send them to me.
    pause
    exit /b 1
)

echo.
echo Done. The environment is in the .venv folder.
echo Double-click run_demo.bat to watch both methods side by side.
pause
