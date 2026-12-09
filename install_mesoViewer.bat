@echo off
rem Creates the Python environment for mesoViewer in %USERPROFILE%\mesoViewer-env (once).
set ENV=%USERPROFILE%\mesoViewer-env
where py >nul 2>nul && (py -3 -m venv "%ENV%") || (python -m venv "%ENV%")
"%ENV%\Scripts\python.exe" -m pip install --upgrade pip
"%ENV%\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
echo.
rem Desktop shortcut with the mesoViewer icon
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make_shortcut.ps1"
echo.
echo Done. Start mesoViewer with the desktop shortcut or mesoViewer.bat (or drag a .nii.gz onto either).
pause
