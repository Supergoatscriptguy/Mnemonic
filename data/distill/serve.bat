@echo off
rem serve PARALLEL [port]: an ollama of our own with that many slots, next to the normal one.
rem stop it with: serve stop [port]
setlocal
set PORT=%~2
if "%PORT%"=="" set PORT=11520
if "%~1"=="" (echo usage: serve PARALLEL^|stop [port]& exit /b 1)
if "%~1"=="stop" goto stop
rem a server that was just stopped holds the port a moment longer
for /l %%i in (1,1,20) do (
    netstat -ano | findstr /r /c:"127.0.0.1:%PORT% .*LISTENING" >nul || goto free
    ping -n 2 127.0.0.1 >nul
)
echo something is already on port %PORT%
exit /b 1
:free
set OLLAMA_HOST=127.0.0.1:%PORT%
set OLLAMA_NUM_PARALLEL=%~1
set OLLAMA_MAX_LOADED_MODELS=1
set OLLAMA_NOPRUNE=1
set OLLAMA_FLASH_ATTENTION=1
if not exist "%~dp0..\..\scratch\distill" mkdir "%~dp0..\..\scratch\distill"
start "" /b ollama serve >"%~dp0..\..\scratch\distill\serve-%PORT%.log" 2>&1
for /l %%i in (1,1,30) do (
    curl -s -o nul http://127.0.0.1:%PORT%/api/version && exit /b 0
    ping -n 2 127.0.0.1 >nul
)
echo ollama didn't start, see scratch\distill\serve-%PORT%.log
exit /b 1

:stop
rem only the one on that port, with its runner
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:"127.0.0.1:%PORT% .*LISTENING"') do taskkill /f /t /pid %%p >nul
for /l %%i in (1,1,30) do (
    netstat -ano | findstr /r /c:"127.0.0.1:%PORT% .*LISTENING" >nul || exit /b 0
    ping -n 2 127.0.0.1 >nul
)
exit /b 0
