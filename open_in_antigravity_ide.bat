@echo off
setlocal
set "ROOT=%~dp0"
set "IDE_CLI=%LOCALAPPDATA%\Programs\Antigravity IDE\bin\antigravity-ide.cmd"
if exist "%IDE_CLI%" (
  call "%IDE_CLI%" "%ROOT%."
) else (
  start "" "%LOCALAPPDATA%\Programs\Antigravity IDE\Antigravity IDE.exe" "%ROOT%."
)
