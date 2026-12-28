# Puts "YT Commentary Studio" on the Desktop and in the Start menu.
param([switch]$DesktopOnly)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $Python)) { throw "Run setup_windows.ps1 first." }

$Folders = @([Environment]::GetFolderPath("Desktop"))
if (-not $DesktopOnly) { $Folders += [Environment]::GetFolderPath("Programs") }
$Shell = New-Object -ComObject WScript.Shell
foreach ($Folder in $Folders) {
    $Link = $Shell.CreateShortcut((Join-Path $Folder "YT Commentary Studio.lnk"))
    $Link.TargetPath = $Python
    $Link.Arguments = "-m studio.launcher"
    $Link.WorkingDirectory = $Root
    $Link.IconLocation = Join-Path $Root "studio\static\studio.ico"
    $Link.Description = "Turn videos into commentary"
    $Link.Save()
    Write-Host "Added to $Folder"
}
