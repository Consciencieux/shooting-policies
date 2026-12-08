@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "CHOOSE=--choose"
echo %* | findstr /i /c:"--preset" /c:"--benchmark" /c:"--curriculum" /c:"--resume" /c:"--eval-only" /c:"--init" /c:"--demo" /c:"--iterations" /c:"--matches" /c:"--players" /c:"--hide-items" /c:"--pairs" /c:"--pairs-per-job" >nul
if not errorlevel 1 set "CHOOSE="

where uv >nul 2>&1
if errorlevel 1 goto fallback
uv run --locked python -m tankdriver.tasks.train --prepare-game %CHOOSE% %*
goto done

:fallback
if exist ".venv\Scripts\python.exe" goto train
where py >nul 2>&1
if errorlevel 1 goto use_python
py -3.12 -m venv .venv
goto check_env

:use_python
python -m venv .venv
:check_env
if errorlevel 1 goto done

:train
".venv\Scripts\python.exe" -m pip --version >nul 2>&1
if not errorlevel 1 goto install
".venv\Scripts\python.exe" -m ensurepip
if errorlevel 1 goto done
:install
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto done
".venv\Scripts\python.exe" -m tankdriver.tasks.train --prepare-game %CHOOSE% %*

:done
set "result=%errorlevel%"
popd
exit /b %result%
