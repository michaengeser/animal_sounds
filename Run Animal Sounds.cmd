@echo off
setlocal
pushd "%~dp0" || exit /b 1
rem The portable download supplies its own interpreter; a source checkout uses Conda.
if exist "Animal Sounds.exe" (
    "Animal Sounds.exe" %*
) else (
    where conda >nul 2>nul
    if errorlevel 1 (
        echo Conda is not on PATH. Open a Miniconda Prompt or use the portable download.
        echo See README.md for source installation instructions.
        pause
        popd
        exit /b 1
    )
    call conda run --no-capture-output -n animal-sounds python public_game.py %*
)
set "run_status=%errorlevel%"
if not "%run_status%"=="0" (
    echo See README.md for setup help. From source, run conda env create -f environment.yaml once.
    pause
)
if "%~1"=="check" if "%run_status%"=="0" pause
popd
exit /b %run_status%
