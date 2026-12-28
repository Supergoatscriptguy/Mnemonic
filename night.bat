@echo off
rem starts the long run, or carries on with it. it saves and stops on its own at the
rem given time (hhmm, default 0800), ctrl+c saves and stops any time.
rem   night          until 8 am
rem   night 1700     until 5 pm
cd /d "%~dp0"
set UNTIL=0800
if not "%~1"=="" set UNTIL=%~1
rem pruning only leaves the last hour, so keep the checkpoint each session starts
rem from (9 GB each). if a night goes bad, copy it into a new run folder and go on there
set "LAST="
for /f "delims=" %%f in ('dir /b /o:n checkpoints\long\step_*.ckpt 2^>nul') do set "LAST=%%f"
if not defined LAST goto go
if not exist "checkpoints\long\session_%LAST:step_=%" copy /b "checkpoints\long\%LAST%" "checkpoints\long\session_%LAST:step_=%" >nul || echo couldn't keep a copy of %LAST%
:go
bin\train long until=%UNTIL%
rem 5 = the 4096 part starts, run it again
if %errorlevel%==5 goto go
pause
