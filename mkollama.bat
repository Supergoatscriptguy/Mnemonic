@echo off
setlocal
rem mkollama checkpoint tag ctx [name] [modelfile] [tokenizer] [forcetok]   e.g. mkollama checkpoints\chatid\step_00000306.ckpt 126m 1024
rem bin\gguf turns the checkpoint into models\mnemonic-<tag>-{q8_0,q4_0,f16}.gguf, then these
rem become the ollama models <name>:<tag> (q8_0), <name>:<tag>-q4_0 and <name>:<tag>-f16.
rem name defaults to mnemonic. chat\Modelfile has the chat template and the sampling settings
rem (sized for a context of 2048. a model with 1024 takes chat\Modelfile.1024: mkollama ckpt 126m 1024 mnemonic chat\Modelfile.1024)
rem gguf takes the tokenizer the checkpoint names, so the 6th is rarely needed. an old checkpoint names none
rem and gets tokenizer.bin, for another one add the word: ... chat\Modelfile datasets\tokenizer-v2.bin forcetok
pushd "%~dp0"
if "%~3"=="" (echo usage: mkollama checkpoint tag ctx [name] [modelfile] [tokenizer] [forcetok]& popd& exit /b 1)
set NAME=%~4
if "%NAME%"=="" set NAME=mnemonic
set MF=%~5
if "%MF%"=="" set MF=chat\Modelfile
set TOK=
if not "%~6"=="" set TOK="tok=%~6"
rem a word, since cmd would split forcetok=1 in two
if "%~7"=="forcetok" set TOK=%TOK% "forcetok=1"
call :one "%~1" %2 %3 q8_0 %NAME%:%2 || goto fail
call :one "%~1" %2 %3 q4_0 %NAME%:%2-q4_0 || goto fail
call :one "%~1" %2 %3 f16 %NAME%:%2-f16 || goto fail
popd
exit /b 0

:one
bin\gguf.exe %1 models\mnemonic-%2-%4.gguf %4 %TOK% || exit /b 1
> models\Modelfile.tmp echo FROM %CD%\models\mnemonic-%2-%4.gguf
>> models\Modelfile.tmp echo PARAMETER num_ctx %3
type "%MF%" >> models\Modelfile.tmp
ollama create %5 -f models\Modelfile.tmp || exit /b 1
del models\Modelfile.tmp
exit /b 0

:fail
echo failed
popd
exit /b 1
