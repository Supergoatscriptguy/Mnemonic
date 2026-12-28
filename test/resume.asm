; stage 5 test: stop a training run half way, carry on from its checkpoint, and end
; up with exactly the same weights and adam state as a run that never stopped.
; runs bin\train.exe (the tiny preset) three times, on three little .tok files cut
; from the real ones, so the runs cross files. the stop is past the val (and the sample) at 20,
; so the rng and val loss in the checkpoint have been used by then.
; then all of it again with fp8=1 adam16=1: the fp8 weight copies get rebuilt on
; load, and the bf16 moments go through the f32 ones in the checkpoint. and again
; with muon=1, whose momentum sits in adam's m. last, a straight run with
; recompute=1 on two streams has to end on the same bytes as the fp8 one
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "train/train.inc"
%include "test/check.inc"

extern CreateProcessA, WaitForSingleObject, GetExitCodeProcess, TerminateProcess, CloseHandle

section .rdata
run_a    db "bin\train.exe tiny run=restest_a data=scratch\restest\*.tok", 0
run_b1   db "bin\train.exe tiny run=restest_b data=scratch\restest\*.tok stop_at=23", 0
run_b2   db "bin\train.exe tiny run=restest_b data=scratch\restest\*.tok", 0
s_scr    db "scratch", 0
s_dir    db "scratch\restest", 0
src      db "datasets\fineweb\shard_00000.tok", 0
dst      db "scratch\restest\part_0.tok", 0
PARTTOK  equ 10000              ; ~9.8 tiny steps per file
pat_a    db "checkpoints\restest_a\*.ckpt", 0
pat_b    db "checkpoints\restest_b\*.ckpt", 0
log_a    db "logs\restest_a.log", 0
log_b    db "logs\restest_b.log", 0
mid_b    db "checkpoints\restest_b\step_00000023.ckpt", 0
end_a    db "checkpoints\restest_a\step_00000040.ckpt", 0
end_b    db "checkpoints\restest_b\step_00000040.ckpt", 0
e_spawn  db "CreateProcess failed", 0
run_c    db "bin\train.exe tiny run=restest_c data=scratch\restest\*.tok fp8=1 adam16=1", 0
run_d1   db "bin\train.exe tiny run=restest_d data=scratch\restest\*.tok stop_at=23 fp8=1 adam16=1", 0
run_d2   db "bin\train.exe tiny run=restest_d data=scratch\restest\*.tok fp8=1 adam16=1", 0
pat_c    db "checkpoints\restest_c\*.ckpt", 0
pat_d    db "checkpoints\restest_d\*.ckpt", 0
log_c    db "logs\restest_c.log", 0
log_d    db "logs\restest_d.log", 0
mid_d    db "checkpoints\restest_d\step_00000023.ckpt", 0
end_c    db "checkpoints\restest_c\step_00000040.ckpt", 0
end_d    db "checkpoints\restest_d\step_00000040.ckpt", 0
run_e    db "bin\train.exe tiny run=restest_e data=scratch\restest\*.tok fp8=1 adam16=1 muon=1", 0
run_f1   db "bin\train.exe tiny run=restest_f data=scratch\restest\*.tok stop_at=23 fp8=1 adam16=1 muon=1", 0
run_f2   db "bin\train.exe tiny run=restest_f data=scratch\restest\*.tok fp8=1 adam16=1 muon=1", 0
pat_e    db "checkpoints\restest_e\*.ckpt", 0
pat_f    db "checkpoints\restest_f\*.ckpt", 0
log_e    db "logs\restest_e.log", 0
log_f    db "logs\restest_f.log", 0
mid_f    db "checkpoints\restest_f\step_00000023.ckpt", 0
end_e    db "checkpoints\restest_e\step_00000040.ckpt", 0
end_f    db "checkpoints\restest_f\step_00000040.ckpt", 0
run_g    db "bin\train.exe tiny run=restest_g data=scratch\restest\*.tok fp8=1 adam16=1 recompute=1 streams=2", 0
pat_g    db "checkpoints\restest_g\*.ckpt", 0
log_g    db "logs\restest_g.log", 0
end_g    db "checkpoints\restest_g\step_00000040.ckpt", 0
m_recomp db "recompute=1 on two streams ends on the same bytes", 0
run_h    db "bin\train.exe tiny run=restest_h data=scratch\restest\*.tok long_ctx=256 long_tokens=20480", 0
pat_h    db "checkpoints\restest_h\*.ckpt", 0
log_h    db "logs\restest_h.log", 0
end_h    db "checkpoints\restest_h\step_00000040.ckpt", 0
before_h db "checkpoints\restest_h\before_long.ckpt", 0
align 8
; a round: straight run, stopped run, resumed run, their checkpoint patterns and
; logs, the stopped run's checkpoint, and the two final ones
set_bf   dq run_a, run_b1, run_b2, pat_a, pat_b, log_a, log_b, mid_b, end_a, end_b
set_fp8  dq run_c, run_d1, run_d2, pat_c, pat_d, log_c, log_d, mid_d, end_c, end_d
set_muon dq run_e, run_f1, run_f2, pat_e, pat_f, log_e, log_f, mid_f, end_e, end_f

section .bss
alignb 8
si_      resb 104               ; STARTUPINFOA
pi_      resb 24                ; PROCESS_INFORMATION
cmd      resb 256
code     resd 1
fa       resq 1
fb       resq 1
sza      resq 1
fh       resq 1
namebuf  resb 256

section .text

global start
start:
    sub rsp, 40
    call lib_init
    call parts
    say "bf16", 13, 10
    lea rcx, [set_bf]
    call round
    say "fp8=1 adam16=1", 13, 10
    lea rcx, [set_fp8]
    call round
    say "muon=1", 13, 10
    lea rcx, [set_muon]
    call round
    say "recompute=1", 13, 10
    call recomputed
    say "long_ctx=256 for the second half", 13, 10
    call phased
    jmp t_done

; the same command twice: stops with 5 where the long phase starts, then finishes
phased:
    sub rsp, 40
    lea rcx, [pat_h]
    call wipe
    lea rcx, [log_h]
    call file_delete
    lea rcx, [before_h]
    call file_delete
    lea rcx, [run_h]
    call run
    cmp eax, 5
    check e, "first run stops where the phase starts and exits with 5"
    lea rcx, [before_h]
    call file_exists
    test eax, eax
    check nz, "and keeps a copy of where the short ctx ended"
    lea rcx, [run_h]
    call run
    test eax, eax
    check z, "second run finishes at the long ctx"
    lea rcx, [end_h]
    call file_exists
    test eax, eax
    check nz, "with its final checkpoint"
    add rsp, 40
    ret

; a straight recompute=1 run against the fp8 round's straight run
recomputed:
    sub rsp, 40
    lea rcx, [pat_g]
    call wipe
    lea rcx, [log_g]
    call file_delete
    lea rcx, [run_g]
    call run
    test eax, eax
    check z, "straight run with recompute=1"
    lea rcx, [end_c]
    lea rdx, [end_g]
    lea r8, [m_recomp]
    call same
    add rsp, 40
    ret

section .rdata
m_same db "both end on the same weights, adam state, step, data position and rng, bit for bit", 0
s_from db "start step=23", 13, 10, 0
section .text

; rcx = a set (see set_bf)
round:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    ; start clean
    mov rcx, [rbx+24]
    call wipe
    mov rcx, [rbx+32]
    call wipe
    mov rcx, [rbx+40]
    call file_delete
    mov rcx, [rbx+48]
    call file_delete

    mov rcx, [rbx]
    call run
    test eax, eax
    check z, "straight run, 40 steps"
    mov rcx, [rbx+8]
    call run
    cmp eax, 2
    check e, "stopped run, saves at step 23 and exits with 2"
    mov rcx, [rbx+56]
    call file_exists
    test eax, eax
    check nz, "its checkpoint is there"
    mov rcx, [rbx+16]
    call run
    test eax, eax
    check z, "resumed run, from 23 to 40"
    ; a run that started over would end on the same bytes too
    mov rcx, [rbx+48]
    call file_read_all
    mov rcx, rax
    lea r8, [s_from]
    call has
    test eax, eax
    check nz, "and it really started at 23 (its log says so)"

    mov rcx, [rbx+64]
    mov rdx, [rbx+72]
    lea r8, [m_same]
    call same
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx, rdx = two checkpoints, r8 = the check's name. same bytes, apart from the
; wall clock time in the header
same:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, r8
    mov rsi, rdx
    call file_read_all
    mov [fa], rax
    mov [sza], rdx
    mov rcx, rsi
    call file_read_all
    mov [fb], rax
    xor ecx, ecx
    cmp rdx, [sza]
    jne .diff
    test rdx, rdx
    jz .diff
    mov rsi, [fa]
    mov rdi, [fb]
    mov qword [rsi+CK_ELAPSED], 0
    mov qword [rdi+CK_ELAPSED], 0
    mov rcx, rdx
    repe cmpsb
    sete cl
.diff:
    movzx ecx, cl
    mov rdx, rbx
    call t_ok
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; scratch\restest\part_{0,1,2}.tok: the header and first PARTTOK tokens of
; shards 0, 1, 2, with the token count patched to match
parts:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rcx, [s_scr]
    call make_dir
    lea rcx, [s_dir]
    call make_dir
    mov ecx, 65536
    call mem_alloc
    mov rsi, rax
    lea rbx, [namebuf]
    xor edi, edi
.f:
    ; copy the names and bump the digit
    mov rcx, rbx
    lea rdx, [src]
    call fmt_str
    mov byte [rax], 0
    add [rax-5], dil            ; shard_0000N.tok
    lea rcx, [rbx+128]
    lea rdx, [dst]
    call fmt_str
    mov byte [rax], 0
    add [rax-5], dil            ; part_N.tok
    mov rcx, rbx
    call file_open
    mov [fh], rax
    mov rcx, rax
    mov rdx, rsi
    mov r8d, TF_SIZE + PARTTOK * 2
    call file_read
    mov rcx, [fh]
    call file_close
    mov qword [rsi+TF_NTOK], PARTTOK
    lea rcx, [rbx+128]
    call file_create
    mov [fh], rax
    mov rcx, rax
    mov rdx, rsi
    mov r8d, TF_SIZE + PARTTOK * 2
    call file_write
    mov rcx, [fh]
    call file_close
    inc edi
    cmp edi, 3
    jb .f
    mov rcx, rsi
    call mem_free
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = text, rdx = its length, r8 = zero-terminated literal. eax = 1 if it's in there
has:
    xor r10d, r10d              ; where it might start
.at:
    xor r11d, r11d
.c:
    movzx eax, byte [r8+r11]
    test eax, eax
    jz .yes
    lea r9, [r10+r11]
    cmp r9, rdx
    jae .no
    cmp al, [rcx+r9]
    jne .next
    inc r11
    jmp .c
.next:
    inc r10
    jmp .at
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; rcx = pattern. deletes whatever matches
wipe:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov ecx, 1 << 16
    call mem_alloc
    mov rbx, rax
    mov rcx, rsi
    mov rdx, rbx
    mov r8d, 1 << 16
    call file_find
    mov rsi, rdx
    mov rdi, rax
.d:
    test rdi, rdi
    jz .done
    mov rcx, [rsi]
    call file_delete
    add rsi, 8
    dec rdi
    jmp .d
.done:
    mov rcx, rbx
    call mem_free
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = command line. runs it in a hidden console, eax = its exit code
; (999 if it didn't finish within two minutes)
run:
    push rbx
    sub rsp, 80
    mov rdx, rcx
    lea rcx, [cmd]
    call fmt_str                ; CreateProcess wants a writable copy
    mov byte [rax], 0
    mov dword [si_], 104
    xor ecx, ecx
    lea rdx, [cmd]
    xor r8d, r8d
    xor r9d, r9d
    mov qword [rsp+32], 0
    mov qword [rsp+40], 0x08000000  ; CREATE_NO_WINDOW
    mov qword [rsp+48], 0
    mov qword [rsp+56], 0
    lea rax, [si_]
    mov [rsp+64], rax
    lea rax, [pi_]
    mov [rsp+72], rax
    call CreateProcessA
    test eax, eax
    jz .fail
    mov rcx, [pi_+8]
    call CloseHandle
    mov rbx, [pi_]
    mov rcx, rbx
    mov edx, 120000
    call WaitForSingleObject
    test eax, eax
    jz .ok
    mov rcx, rbx
    mov edx, 999
    call TerminateProcess
    mov rcx, rbx
    mov edx, -1
    call WaitForSingleObject
.ok:
    mov rcx, rbx
    lea rdx, [code]
    call GetExitCodeProcess
    mov rcx, rbx
    call CloseHandle
    mov eax, [code]
    add rsp, 80
    pop rbx
    ret
.fail:
    lea rcx, [e_spawn]
    call fatal
