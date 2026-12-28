@echo off
rem starts the long run, or carries on with it. it saves and stops on its own at the
rem given time (hhmm, default 0800), ctrl+c saves and stops any time.
rem   night          until 8 am
rem   night 1700     until 5 pm
cd /d "%~dp0"
set UNTIL=0800
if not "%~1"=="" set UNTIL=%~1
:go
bin\train long until=%UNTIL%
rem 5 = the 4096 part starts, run it again
if %errorlevel%==5 goto go
pause
