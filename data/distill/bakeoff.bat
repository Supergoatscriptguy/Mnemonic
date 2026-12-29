@echo off
rem bakeoff [chats] [row]: the same jobs through each teacher, on servers of our own. first a
rem short run per parallel= (for ollama's gemma4 with and without its draft model too) to find
rem the fastest setting, then the real one with that. everything goes to scratch\distill\bakeoff,
rem and it carries on where it stopped if it's run again. the gpu has to be free.
rem   data\distill\bakeoff              200 chats each, all three
rem   data\distill\bakeoff 200 gemma4   only that one: lfm3, gemma4 (both in ollama) or vllm
rem   set SWEEP=4 8                     other parallel= settings to try
rem   set MORE=maxturns=8               more options for distill
rem vllm (gemma 4 12b too) lives in the wsl distro mnemonic-vllm, on port 8001
setlocal enabledelayedexpansion
pushd "%~dp0..\.."
set CHATS=%~1
if "%CHATS%"=="" set CHATS=200
set ONLY=%~2
set PORT=11520
set DISTRO=mnemonic-vllm
set HEALTH=http://127.0.0.1:8001/health
set DIR=scratch\distill\bakeoff
if not exist %DIR% mkdir %DIR%
if "%CUDA_VISIBLE_DEVICES%"=="-1" goto go
call :used
if %USED% gtr 4000 (echo %USED% MiB of the gpu is in use, stop whatever that is first& popd& exit /b 1)
:go
rem     row    model          parallel=     draft=  the rest
call :ollama lfm3   lfm3:1.7b-q8_0 "8 16 32 64" "-"     "think=false ctx=3072 max=1500 temp=0.4 repeat=1.0"
call :ollama gemma4 gemma4:12b     "2 4 8 16"   "- 0"   "think=false ctx=3072 max=1500 temp=1.0"
call :vllm   vllm   gemma4-12b     "16 32 48"   "vllm"  "api=openai think=false max=1500 temp=1.0"
echo.
if exist %DIR%\results.txt type %DIR%\results.txt
popd
exit /b 0

:used
set USED=0
for /f %%m in ('nvidia-smi --query-gpu^=memory.used --format^=csv^,noheader^,nounits') do set USED=%%m
exit /b 0

:ollama
if not "%ONLY%"=="" if not "%ONLY%"=="%1" exit /b 0
set TRY=%~3
if not "%SWEEP%"=="" set TRY=%SWEEP%
if not exist %DIR%\%1 mkdir %DIR%\%1
for %%d in (%~4) do for %%p in (%TRY%) do call :try %1 %2 %%p %%d "%~5"
call :best %1 %2 || exit /b 1
echo.
echo == %2: %CHATS% chats at parallel=%P% draft=%D%
set DRAFT=
set NOTE=ollama
if not "%D%"=="-" (set DRAFT=draft=%D%& set NOTE=oll-d%D%)
call "%~dp0serve.bat" %P% %PORT% || exit /b 1
bin\distill port=%PORT% model=%2 out=%DIR%\%1\chats count=%CHATS% parallel=%P% seed=1 %~5 %DRAFT% %MORE% note=%NOTE% table=%DIR%\results.txt
call "%~dp0serve.bat" stop %PORT%
exit /b 0

rem row model parallel draft rest
:try
set DRAFT=
if not "%4"=="-" set DRAFT=draft=%4
echo.
echo == %2: trying parallel=%3 draft=%4
call "%~dp0serve.bat" %3 %PORT% || exit /b 1
call :sweep %1 %2 %3 %4 "port=%PORT% %~5 %DRAFT%"
rem anything but 100%% GPU here means it didn't fit
set OLLAMA_HOST=127.0.0.1:%PORT%
ollama ps
set OLLAMA_HOST=
call "%~dp0serve.bat" stop %PORT%
exit /b 0

rem row model parallel note options. three chats per slot
:sweep
set /a N=%3*3
if %N% lss 8 set N=8
bin\distill model=%2 out=%DIR%\%1\sweep-%3-%4 count=%N% parallel=%3 seed=2 %~5 %MORE% note=%4 table=%DIR%\%1\sweep.txt
exit /b 0

rem row model. P and D = the parallel= and the note with the most tokens/s
:best
if not exist %DIR%\%1\sweep.txt (echo %2: no run worked& exit /b 1)
set BEST=-1
for /f "usebackq skip=1 tokens=3,4,5" %%a in ("%DIR%\%1\sweep.txt") do if %%c gtr !BEST! (set BEST=%%c& set P=%%a& set D=%%b)
echo.
type %DIR%\%1\sweep.txt
exit /b 0

:vllm
if not "%ONLY%"=="" if not "%ONLY%"=="%1" exit /b 0
echo.
if "%CUDA_VISIBLE_DEVICES%"=="-1" (echo == %2 in vllm: skipped, it needs the gpu& exit /b 0)
curl -s -o nul -m 3 %HEALTH% && (echo == %2 in vllm: skipped, something is on port 8001 already& exit /b 0)
rem ollama takes a moment to give its memory back
call :used
for /l %%i in (1,1,30) do (
    if !USED! gtr 4000 (ping -n 3 127.0.0.1 >nul& call :used)
)
if %USED% gtr 4000 (echo == %2 in vllm: skipped, %USED% MiB of the gpu is still in use& exit /b 0)
set TRY=%~3
if not "%SWEEP%"=="" set TRY=%SWEEP%
if not exist %DIR%\%1 mkdir %DIR%\%1
echo == %2 in vllm: starting it, that takes a few minutes
start "" /b wsl -d %DISTRO% -u root -- env SEQS=32 UTIL=0.88 /root/start-vllm.sh >%DIR%\vllm.log 2>&1 <nul
set UP=
for /l %%i in (1,1,120) do if not defined UP (
    curl -s -f -o nul -m 2 %HEALTH% && set UP=1
    if not defined UP ping -n 4 127.0.0.1 >nul
)
if not defined UP (
    echo == %2 in vllm: skipped, it didn't come up in 10 minutes, see %DIR%\vllm.log
    call :unvllm
    exit /b 0
)
for %%p in (%TRY%) do (
    echo.
    echo == %2 in vllm: trying parallel=%%p
    call :sweep %1 %2 %%p %~4 "port=8001 %~5"
)
call :best %1 %2 || (call :unvllm& exit /b 1)
echo.
echo == %2 in vllm: %CHATS% chats at parallel=%P%
bin\distill port=8001 model=%2 out=%DIR%\%1\chats count=%CHATS% parallel=%P% seed=1 %~5 %MORE% note=%~4 table=%DIR%\results.txt
call :unvllm
exit /b 0

:unvllm
wsl -d %DISTRO% -u root -- /root/stop-vllm.sh
wsl --terminate %DISTRO%
exit /b 0
