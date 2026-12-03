@echo off
rem Start mesoViewer. Drag a .nii / .nii.gz file onto this file to open it directly.
start "" "%USERPROFILE%\mesoViewer-env\Scripts\pythonw.exe" "%~dp0mesoviewer.py" %*
