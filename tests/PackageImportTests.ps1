# No game files or third-party downloads are needed for these integration tests.
$ErrorActionPreference = 'Stop'
$importer = Join-Path (Split-Path -Parent $PSScriptRoot) 'tools/Import-Ps5Pkg.ps1'
$testRoot = Join-Path ([IO.Path]::GetTempPath()) ('kyty-pkg-tests-' + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($testRoot)
$passed = 0
function Assert-True($condition, $message) {
    if (!$condition) { throw $message }
}
function Assert-Fails([scriptblock]$action, [string]$pattern) {
    try { & $action } catch {
        if ($_.Exception.Message -notlike $pattern) { throw }
        return
    }
    throw "Expected failure: $pattern"
}
try {
    $base = Join-Path $testRoot 'base [test] space.pkg'
    $patch = Join-Path $testRoot 'patch.pkg'
    $short = Join-Path $testRoot 'short.pkg'
    $other = Join-Path $testRoot 'other.pkg'
    [IO.File]::WriteAllBytes($base, [byte[]](0x7f,0x46,0x49,0x48))
    [IO.File]::WriteAllBytes($patch, [byte[]](0x7f,0x4c,0x49,0x48))
    [IO.File]::WriteAllBytes($short, [byte[]](0x7f))
    [IO.File]::WriteAllBytes($other, [byte[]](1,2,3,4))
    $mock = Join-Path $testRoot 'extractor fixture.ps1'
    @'
$output = $args[2]
[void][IO.Directory]::CreateDirectory((Join-Path $output 'sce_sys'))
[IO.File]::WriteAllText((Join-Path $output 'eboot.bin'), 'fixture')
if ($env:KYTY_PKG_TEST_MODE -ne 'missing-metadata') {
    [IO.File]::WriteAllText((Join-Path $output 'sce_sys/param.json'), '{}')
}
if ($env:KYTY_PKG_TEST_MODE -eq 'fail') { $global:LASTEXITCODE = 7 } else { $global:LASTEXITCODE = 0 }
if ($env:KYTY_PKG_TEST_MODE -eq 'race') {
    [void][IO.Directory]::CreateDirectory($env:KYTY_PKG_TEST_DESTINATION)
    [IO.File]::WriteAllText((Join-Path $env:KYTY_PKG_TEST_DESTINATION 'keep.txt'), 'untouched')
}
if ($args -contains '--passcode') {
    if ($args[-1] -ne 'test passcode') { throw 'Passcode argument was split.' }
}
'@ | Set-Content -LiteralPath $mock
    $dest = Join-Path $testRoot 'imported [game] space'
    Assert-Fails { & $importer -Package $patch -Destination $dest -Extractor $mock } '*LIH patch*'
    Assert-Fails { & $importer -Package $short -Destination $dest -Extractor $mock } '*truncated*'
    Assert-Fails { & $importer -Package $other -Destination $dest -Extractor $mock } '*Expected a PS5*'
    Assert-Fails { & $importer -Package $base -Destination $dest -Extractor "$testRoot/missing.exe" } '*extractor not found*'
    $passed += 4
    & $importer -Package $base -Destination $dest -Extractor $mock -Passcode 'test passcode'
    Assert-True (Test-Path -LiteralPath "$dest/eboot.bin") 'Game not published.'
    Assert-True (@(Get-ChildItem -LiteralPath $testRoot -Directory -Filter '.kyty-pkg-*').Count -eq 0) 'Successful import left staging.'
    Assert-Fails { & $importer -Package $base -Destination $dest -Extractor $mock } '*already exists*'
    Assert-True ((Get-Content -LiteralPath "$dest/eboot.bin") -eq 'fixture') 'Existing game changed.'
    $passed += 2
    foreach ($mode in @('fail', 'missing-metadata')) {
        $env:KYTY_PKG_TEST_MODE = $mode
        $failedDest = Join-Path $testRoot $mode
        Assert-Fails { & $importer -Package $base -Destination $failedDest -Extractor $mock } '*Staging files*'
        Assert-True (!(Test-Path -LiteralPath $failedDest)) 'Failed extraction was published.'
        $passed++
    }
    $env:KYTY_PKG_TEST_MODE = 'race'
    $env:KYTY_PKG_TEST_DESTINATION = Join-Path $testRoot 'concurrent'
    Assert-Fails { & $importer -Package $base -Destination $env:KYTY_PKG_TEST_DESTINATION -Extractor $mock } '*Staging files*'
    Assert-True ((Get-Content -LiteralPath "$env:KYTY_PKG_TEST_DESTINATION/keep.txt") -eq 'untouched') 'Concurrent destination was overwritten.'
    $passed++
    Write-Host "PASS: $passed package import cases"
} finally {
    Remove-Item Env:KYTY_PKG_TEST_MODE -ErrorAction SilentlyContinue
    Remove-Item Env:KYTY_PKG_TEST_DESTINATION -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $testRoot -Recurse -Force
}
