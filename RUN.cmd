@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYEXE="
set "PYARG="
if exist ".venv\Scripts\python.exe" (
  set "PYEXE=.venv\Scripts\python.exe"
  goto execute
)
where py >nul 2>nul
if not errorlevel 1 (
  for %%V in (3.11 3.12 3.10) do (
    py -%%V -c "import sys;sys.exit(0 if sys.maxsize>2**32 else 1)" >nul 2>nul
    if not errorlevel 1 (
      set "PYEXE=py"
      set "PYARG=-%%V"
      goto execute
    )
  )
)
for %%P in ("%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%ProgramData%\anaconda3\python.exe" "python.exe") do (
  "%%~P" -c "import sys;sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) and sys.maxsize>2**32 else 1)" >nul 2>nul
  if not errorlevel 1 (
    set "PYEXE=%%~P"
    goto execute
  )
)
echo Python 3.10-3.12 x64 required. See HUONG_DAN.md for the Anaconda command.
set "RUN_RC=1"
goto finish
:execute
"%PYEXE%" %PYARG% bootstrap.py %*
set "RUN_RC=%ERRORLEVEL%"
:finish
if "%~1"=="" pause
popd
exit /b %RUN_RC%
