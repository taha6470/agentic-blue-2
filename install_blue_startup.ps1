# Creates a Startup shortcut to start_blue.bat (run once as your user).
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$bat = Join-Path $root "start_blue.bat"
$startup = [Environment]::GetFolderPath("Startup")
$shortcutPath = Join-Path $startup "Blue.lnk"
$shell = New-Object -ComObject WScript.Shell
$sc = $shell.CreateShortcut($shortcutPath)
$sc.TargetPath = $bat
$sc.WorkingDirectory = $root
$sc.Description = "Blue v2 tray + worker"
$sc.WindowStyle = 1
$sc.Save()
Write-Host "Installed: $shortcutPath"
