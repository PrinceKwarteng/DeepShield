param(
    [string]$DesktopPath = [Environment]::GetFolderPath('Desktop')
)

$projectDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$launcherPath = Join-Path $projectDirectory 'DeepShield_Launcher.bat'
$shortcutPath = Join-Path $DesktopPath 'DeepShield.lnk'

if (-not (Test-Path -LiteralPath $launcherPath)) {
    throw "Launcher not found: $launcherPath"
}

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $launcherPath
$shortcut.WorkingDirectory = $projectDirectory
$shortcut.Description = 'Start DeepShield and open the local security console.'
$shortcut.IconLocation = "$env:SystemRoot\System32\imageres.dll,102"
$shortcut.Save()

Write-Host "Desktop shortcut created: $shortcutPath"
