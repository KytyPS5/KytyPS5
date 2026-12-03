@echo off
powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0tools\Open-Ps5Pkg.ps1" %*
if errorlevel 1 pause
