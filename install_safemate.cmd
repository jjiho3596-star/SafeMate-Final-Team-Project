@echo off
rem SafeMate installer: double-click this file. It does not need administrator rights.
rem The execution policy below applies only to this process. Group Policy restrictions still apply.
setlocal
cd /d "%~dp0"
if not exist "%~dp0install_safemate.ps1" goto missing
if not exist "%~dp0safemate_install.py" goto missing
chcp 65001 >nul
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_safemate.ps1" %*
set "CODE=%ERRORLEVEL%"
goto done
:missing
echo SafeMate files are missing. Extract the whole ZIP first, then run this file again.
set "CODE=1"
:done
echo.
if not defined SAFEMATE_NO_PAUSE pause
exit /b %CODE%
