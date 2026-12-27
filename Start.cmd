@echo off
setlocal
cd /d "%~dp0"
echo Mini Legion Runner - experimental source edition
if exist ".runner-env\Scripts\python.exe" (
  ".runner-env\Scripts\python.exe" -I launch_runner.py %*
) else (
  where py.exe >nul 2>&1
  if errorlevel 1 (
    python -I launch_runner.py %*
  ) else (
    py -3 -I launch_runner.py %*
  )
)
if errorlevel 1 (
  echo Check the error above. You need 64-bit Python 3.12-3.14 and internet on first start.
  if not defined MINILEGION_DATA pause
  exit /b 1
)
