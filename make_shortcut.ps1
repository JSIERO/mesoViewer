# Creates (or updates) a mesoViewer shortcut with the mesoViewer icon on the desktop.
# Called by install_mesoViewer.bat; can also be run on its own after moving the mesoViewer folder.
# -Folder: put the shortcut somewhere else (default: the user's desktop, also when that is in OneDrive).
param([string]$Folder = [Environment]::GetFolderPath('Desktop'))

$here = $PSScriptRoot
$pyw = Join-Path $env:USERPROFILE 'mesoViewer-env\Scripts\pythonw.exe'
if (-not (Test-Path $pyw)) {
    Write-Host "Python environment not found ($pyw): run install_mesoViewer.bat first."
    exit 1
}
$lnk = Join-Path $Folder 'mesoViewer.lnk'
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$s.TargetPath = $pyw
$s.Arguments = '"' + (Join-Path $here 'mesoviewer.py') + '"'
$s.WorkingDirectory = $here
$s.IconLocation = (Join-Path $here 'icons\mesoViewer.ico') + ',0'
$s.Description = 'mesoViewer - viewer for mesoscopic MRI (drop a .nii / .nii.gz on this icon to open it)'
$s.Save()
Write-Host "Desktop shortcut: $lnk"
