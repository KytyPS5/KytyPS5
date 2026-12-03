param([string]$Package)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
try {
    if (!$Package) {
        $picker = New-Object System.Windows.Forms.OpenFileDialog
        $picker.Title = 'Choose a PS5 base debug PKG (not an LIH patch)'
        $picker.Filter = 'PS5 packages (*.pkg;*.fpkg)|*.pkg;*.fpkg'
        if ($picker.ShowDialog() -ne 'OK') { exit 0 }
        $Package = $picker.FileName
        $picker.Dispose()
    }
    $folder = New-Object System.Windows.Forms.FolderBrowserDialog
    $folder.Description = 'Choose a library folder with space for the UNCOMPRESSED game'
    if ($folder.ShowDialog() -ne 'OK') { exit 0 }
    $destination = Join-Path $folder.SelectedPath ([IO.Path]::GetFileNameWithoutExtension($Package))
    $folder.Dispose()
    $emulator = Join-Path (Split-Path -Parent $PSScriptRoot) 'kyty_emulator.exe'
    if (!(Test-Path -LiteralPath $emulator -PathType Leaf)) {
        $picker = New-Object System.Windows.Forms.OpenFileDialog
        $picker.Title = 'Choose kyty_emulator.exe'
        $picker.Filter = 'KytyPS5 emulator (kyty_emulator.exe)|kyty_emulator.exe'
        if ($picker.ShowDialog() -ne 'OK') { exit 0 }
        $emulator = $picker.FileName
        $picker.Dispose()
    }
    & "$PSScriptRoot\Import-Ps5Pkg.ps1" -Package $Package -Destination $destination -Emulator $emulator
} catch {
    [void][System.Windows.Forms.MessageBox]::Show($_.Exception.Message, 'PS5 PKG import failed')
    Write-Error $_
    exit 1
}
