@echo off
setlocal
rem builds every test program and every tool, then runs the self-checking tests
pushd "%~dp0"
set BAD=0

for %%t in (hello cpuinfo fmt sys conread rng threads progress ctrltest data tok gpu mx grad model rows muon infer geng gengreal ggufkeys mnm) do (
    call .\build.bat test\%%t >nul || (echo build failed: %%t& set BAD=1)
)
rem the tools too, so nothing rots unnoticed
for %%t in (pqinfo pqcat extract docsinfo download chatdocs distill) do (
    call .\build.bat data\%%t >nul || (echo build failed: %%t& set BAD=1)
)
for %%t in (bpetrain tokenize tokshow cleanval longdoc mixtok rowpack) do (
    call .\build.bat tokenizer\%%t >nul || (echo build failed: %%t& set BAD=1)
)
for %%t in (gpuinfo gpubench) do (
    call .\build.bat gpu\%%t >nul || (echo build failed: %%t& set BAD=1)
)
call .\build.bat train\train >nul || (echo build failed: train& set BAD=1)
call .\build.bat train\chatpack >nul || (echo build failed: chatpack& set BAD=1)
call .\build.bat test\packtest >nul || (echo build failed: packtest& set BAD=1)
call .\build.bat test\cuttest >nul || (echo build failed: cuttest& set BAD=1)
call .\build.bat train\profile >nul || (echo build failed: profile& set BAD=1)
call .\build.bat train\bench >nul || (echo build failed: bench& set BAD=1)
call .\build.bat test\resume >nul || (echo build failed: resume& set BAD=1)
for %%t in (quantize chat gguf pick pickgui) do (
    call .\build.bat chat\%%t >nul || (echo build failed: %%t& set BAD=1)
)
call .\build.bat site\engine >nul || (echo build failed: engine.wasm& set BAD=1)
if %BAD%==1 goto done

bin\cpuinfo.exe
echo.
echo == fmt
bin\fmt.exe || set BAD=1
echo == sys
bin\sys.exe lr=1e-3 foo="a b" || set BAD=1
echo == console input
bin\conread.exe || set BAD=1
echo == rng
bin\rng.exe || set BAD=1
echo == threads
bin\threads.exe || set BAD=1
echo == ctrl+c
bin\ctrltest.exe || set BAD=1
echo == data
bin\data.exe || set BAD=1
echo == tokenizer
bin\tok.exe || set BAD=1
echo == chatpack
bin\packtest.exe || set BAD=1
echo == cut short .tok files, download's sizes
bin\cuttest.exe || set BAD=1
echo == gpu
bin\gpu.exe || set BAD=1
echo == mxfp8
bin\mx.exe || set BAD=1
echo == gradients
bin\grad.exe || set BAD=1
echo == fast kernels vs naive
bin\model.exe || set BAD=1
echo == long rows
bin\model.exe long || set BAD=1
echo == head_targets
bin\rows.exe || set BAD=1
echo == muon
bin\muon.exe || set BAD=1
echo == stop and resume training
bin\resume.exe || set BAD=1
echo == gguf export
rem a file left from last time mustn't pass for this one
del scratch\restest\*.gguf scratch\restest\untied.ckpt scratch\restest\normonly.ckpt 2>nul
bin\gguf.exe checkpoints\restest_a\step_00000040.ckpt scratch\restest\tiny.gguf q8_0 >nul || set BAD=1
rem the same checkpoint again as it is, and made over into untied=1 embed_norm=1
bin\ggufkeys.exe make || set BAD=1
bin\gguf.exe checkpoints\restest_a\step_00000040.ckpt scratch\restest\tied32.gguf f32 >nul || set BAD=1
bin\gguf.exe scratch\restest\untied.ckpt scratch\restest\untied32.gguf f32 >nul || set BAD=1
bin\gguf.exe scratch\restest\untied.ckpt scratch\restest\untied4.gguf q4_0 >nul || set BAD=1
rem embed_norm without untied isn't a thing, it has to be refused
bin\gguf.exe scratch\restest\normonly.ckpt scratch\restest\normonly.gguf >nul && set BAD=1
bin\ggufkeys.exe || set BAD=1
echo == model files
bin\mnm.exe || set BAD=1
echo == cpu inference
bin\infer.exe || set BAD=1
echo == the gpu chat engine
bin\geng.exe || set BAD=1
echo == the webassembly engine vs bin\chat
node site\test.mjs threads=12 || set BAD=1
echo == the same with int4 weights
node site\test.mjs threads=12 model=models\mnemonic-q4.mnm tol=2e-3 || set BAD=1
echo == the browser engine's two tokenizers
node site\test-tok.mjs || set BAD=1
echo == the browser chat's conversation
node site\test-session.mjs threads=12 || set BAD=1

:done
echo.
if %BAD%==1 (echo SOME TESTS FAILED) else (echo all tests passed)
popd
exit /b %BAD%
