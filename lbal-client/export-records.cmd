@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0export-records.ps1"
if errorlevel 1 pause
