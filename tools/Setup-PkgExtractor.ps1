[CmdletBinding()]
param([string]$ToolsDirectory = "$PSScriptRoot\alembic")
$ErrorActionPreference = 'Stop'
$version = 'v0.7.2'
$asset = "alembic-$version-windows-x64.zip"
$expectedHash = '456abfad4fcceca0366b87ba78013bec52abc0c9602d03756f4783ed31b81313'
$target = Join-Path ([IO.Path]::GetFullPath($ToolsDirectory)) "alembic-$version-windows-x64"
if (Test-Path -LiteralPath $target) { throw "Already installed: $target" }
[void][IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($ToolsDirectory))
$staging = Join-Path ([IO.Path]::GetFullPath($ToolsDirectory)) ('.setup-' + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($staging)
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $archive = Join-Path $staging $asset
    Invoke-WebRequest "https://github.com/fthdgn-gh/Alembic/releases/download/$version/$asset" -OutFile $archive -UseBasicParsing
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expectedHash) {
        throw 'Alembic download checksum mismatch. Installation aborted.'
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $staging
    $unpacked = Join-Path $staging "alembic-$version-windows-x64"
    if (!(Test-Path -LiteralPath (Join-Path $unpacked 'alembic.exe') -PathType Leaf)) {
        throw 'Extractor missing from release archive.'
    }
    [IO.Directory]::Move($unpacked, $target)
    Write-Host "Installed verified Alembic $version at $target (including its license and notices)."
} finally {
    # The GUID directory is owned solely by this installer.
    Remove-Item -LiteralPath $staging -Recurse -Force
}
