[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Package,
    [Parameter(Mandatory = $true)][string]$Destination,
    [string]$Emulator,
    [string]$Passcode,
    [string]$Extractor = "$PSScriptRoot\alembic\alembic-v0.7.2-windows-x64\alembic.exe"
)

$ErrorActionPreference = 'Stop'
$packagePath = (Resolve-Path -LiteralPath $Package).ProviderPath
$destinationPath = [IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $destinationPath) {
    throw "Destination already exists: $destinationPath. Choose a new directory."
}
if ($Emulator) {
    $Emulator = (Resolve-Path -LiteralPath $Emulator).ProviderPath
}
$stream = [IO.File]::OpenRead($packagePath)
try {
    $magic = New-Object byte[] 4
    if ($stream.Read($magic, 0, 4) -ne 4) { throw 'Package is truncated.' }
    $signature = [BitConverter]::ToString($magic)
} finally { $stream.Dispose() }
if ($signature -eq '7F-4C-49-48') {
    throw 'This is an LIH patch, not a standalone game. Use the full base FIH package.'
}
if ($signature -ne '7F-46-49-48') {
    throw 'Expected a PS5 debug FIH package. Retail encrypted packages are not supported.'
}
if (!(Test-Path -LiteralPath $Extractor -PathType Leaf)) {
    throw "Alembic extractor not found: $Extractor. Run tools/Setup-PkgExtractor.ps1 first, or pass -Extractor."
}
$Extractor = (Resolve-Path -LiteralPath $Extractor).ProviderPath
$parentPath = Split-Path -Parent $destinationPath
if (!(Test-Path -LiteralPath $parentPath -PathType Container)) {
    throw "Destination parent must already exist: $parentPath"
}
# Only the completed game is published under the requested name. Keep staging on
# the same volume so publication is a rename, without a second full game copy.
$stagingPath = Join-Path $parentPath ('.kyty-pkg-' + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($stagingPath)
$dumpPath = Join-Path $stagingPath 'game'
$extractArgs = @('convert', $packagePath, $dumpPath, '--to', 'folder', '--no-fake-sign', '--progress')
if ($Passcode) { $extractArgs += @('--passcode', $Passcode) }
Write-Host 'Extracting the package. Large games can need hundreds of GB of free space.'
try {
    & $Extractor @extractArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Extraction failed (exit $LASTEXITCODE)."
    }
    if (!(Test-Path -LiteralPath (Join-Path $dumpPath 'eboot.bin') -PathType Leaf) -or
        !(Test-Path -LiteralPath (Join-Path $dumpPath 'sce_sys\param.json') -PathType Leaf)) {
        throw 'Extraction did not produce a PS5 game with eboot.bin and sce_sys/param.json.'
    }
    [IO.Directory]::Move($dumpPath, $destinationPath)
} catch {
    throw "$($_.Exception.Message) Staging files, if any, remain at $stagingPath. Do not add them to your library."
}
[IO.Directory]::Delete($stagingPath)
Write-Host "Game extracted: $destinationPath"
if ($Emulator) {
    Push-Location (Split-Path -Parent $Emulator)
    try {
        & $Emulator --game $destinationPath
        if ($LASTEXITCODE -ne 0) { throw "Emulator exited with code $LASTEXITCODE." }
    } finally { Pop-Location }
} else {
    Write-Host 'Add the destination folder to your KytyPS5 game folders, then refresh the library.'
}
