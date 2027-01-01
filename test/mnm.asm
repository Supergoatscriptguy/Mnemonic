; bin\quantize's model files and who opens them, all on the cpu. makes up a small
; checkpoint, tied and then untied=1 embed_norm=1, quantizes both as f32 and checks
; the file against the checkpoint: the embedding rows have to come out normalized,
; everything else as it was. then eng_load on good files and on ones whose magic and
; MF_U disagree, and on cut ones. it dies on those, so each try is a process of its
; own (mnm load x). last, bin\chat (built first) on a file marked with each tokenizer's
; hash: it has to go and get that one
; uses: chat\quant chat\engine chat\kernels
default rel
bits 64
%include "lib.inc"
%include "train/train.inc"
%include "tokenizer/tok.inc"
%include "chat/model.inc"
%include "test/check.inc"

extern CreateProcessA, WaitForSingleObject, GetExitCodeProcess, TerminateProcess, CloseHandle

BD    equ 64                    ; also F, and one head
BV    equ 256
BQKV  equ 3 * BD
NE    equ BV * BD
NREST equ BQKV * BD + BD * BD + 2 * BD * BD + BD * BD + 3 * BD ; a layer and the norms
MAXNP equ 2 * NE + NREST

section .rdata
d_scr    db "scratch", 0
d_dir    db "scratch\mnm", 0
p_ck     db "scratch\mnm\tiny.ckpt", 0
p_mnm    db "scratch\mnm\tiny.mnm", 0
p_bad    db "scratch\mnm\bad.mnm", 0
q_cmd    db "bin\quantize.exe scratch\mnm\tiny.ckpt scratch\mnm\tiny.mnm f32", 0
l_good   db "bin\mnm.exe load scratch\mnm\tiny.mnm", 0
l_bad    db "bin\mnm.exe load scratch\mnm\bad.mnm", 0
p_tok    db "scratch\mnm\tiny.tok", 0
t_v1     db "datasets\tokenizer.bin", 0
t_v2     db "datasets\tokenizer-v2.bin", 0
%define CHAT "bin\chat.exe model=scratch\mnm\bad.mnm eval=scratch\mnm\tiny.tok rows=1 threads=1"
l_chat   db CHAT, 0
l_chat1  db CHAT, " tok=datasets\tokenizer.bin", 0
l_chat2  db CHAT, " tok=datasets\tokenizer-v2.bin", 0
m_hv1    db "bin\chat: a model with tokenizer.bin's hash runs", 0
m_hv2    db "bin\chat: one with tokenizer-v2.bin's hash runs, no tok= needed", 0
m_h0     db "bin\chat: one that notes no hash runs", 0
m_hx     db "bin\chat: a hash neither file has is refused", 0
m_hw     db "bin\chat: tok= wins, so the wrong one is refused", 0
m_hr     db "bin\chat: and the right one by name is fine", 0
m_cut    db "cut by 4 bytes: refused", 0
m_cuth   db "cut to the header: refused", 0
m_cuts   db "cut inside the header: refused", 0
m_cutu   db "untied, cut by 4 bytes: refused", 0
m_mis    db "one table marked as two: too short for that, refused", 0
m_qn     db "embed_norm without a second table: quantize refuses", 0
m_qt     db "tied: quantize writes a file", 0
m_t1     db "tied: MNMODEL1, MF_U = 0", 0
m_tb     db "tied: every tensor is the checkpoint's", 0
m_tl     db "tied: the engine loads it", 0
m_t2     db "tied under MNMODEL2: refused", 0
m_t3     db "a magic nobody knows: refused", 0
m_qu     db "untied: quantize writes a file", 0
m_u2     db "untied: MNMODEL2, MF_U right behind E", 0
m_un     db "untied: E's rows are x / sqrt(mean x^2 + 1e-5)", 0
m_ub     db "untied: and they're enorm_row's bits", 0
m_ur     db "untied: U, the layers and the norms are the checkpoint's", 0
m_ul     db "untied: the engine loads it", 0
m_u1     db "untied under MNMODEL1: refused", 0
m_u0     db "MNMODEL2 with MF_U = 0: refused", 0
m_uoff   db "MNMODEL2 with U somewhere else: refused", 0
align 8
c_eps    dq 1e-5
c_one    dq 1.0
c_rtol   dq 2.0e-6
c_step   dd 0.015625
c_low    dd 0.05

section .bss
alignb 8
rng      resb RNG_SIZE
ck       resq 1                 ; the made up checkpoint
par      resq 1                 ; its params
mf       resq 1                 ; the model file read back
mflen    resq 1
si_      resb 104
pi_      resb 24
cmd      resb 256
code     resd 1

section .text

global start
start:
    sub rsp, 40
    call lib_init
    cmp qword [argc], 3
    jb .test
    call kern_pick
    mov rcx, [argv+16]
    call eng_load
    xor ecx, ecx
    call ExitProcess
.test:
    lea rcx, [d_scr]
    call make_dir
    lea rcx, [d_dir]
    call make_dir
    call make_ck
    call tied
    call untied
    call picks
    call normonly
    jmp t_done

; the header and params. rows of E get very different lengths, so a wrong scale shows
make_ck:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ecx, CK_SIZE + MAXNP * 4
    call mem_alloc
    mov [ck], rax
    lea rdx, [rax+CK_SIZE]
    mov [par], rdx
    mov rcx, CK_MAGIC_V
    mov [rax+CK_MAGIC], rcx
    mov qword [rax+CK_L], 1
    mov qword [rax+CK_D], BD
    mov qword [rax+CK_H], 1
    mov qword [rax+CK_KVH], 1
    mov qword [rax+CK_F], BD
    mov qword [rax+CK_V], BV
    mov qword [rax+CK_T], 8
    lea rcx, [rng]
    mov edx, 7
    call rng_seed
    xor ebx, ebx
.p:
    lea rcx, [rng]
    call rng_normal
    cvtsd2ss xmm0, xmm0
    mov rax, [par]
    movss [rax+rbx*4], xmm0
    inc ebx
    cmp ebx, MAXNP
    jb .p
    xor ebx, ebx
    mov rsi, [par]
.row:
    cvtsi2ss xmm1, ebx
    mulss xmm1, [c_step]
    addss xmm1, [c_low]
    xor ecx, ecx
.c:
    movss xmm0, [rsi+rcx*4]
    mulss xmm0, xmm1
    movss [rsi+rcx*4], xmm0
    inc ecx
    cmp ecx, BD
    jb .c
    add rsi, BD * 4
    inc ebx
    cmp ebx, BV
    jb .row
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = params. writes the checkpoint and quantizes it, eax = 1 if the file is
; there and as long as it should be
quant:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    mov rax, [ck]
    mov [rax+CK_NP], rbx
    lea rcx, [p_mnm]
    call file_delete
    lea rcx, [p_ck]
    call file_create
    mov rsi, rax
    mov rcx, rax
    mov rdx, [ck]
    lea r8, [rbx*4+CK_SIZE]
    call file_write
    mov rcx, rsi
    call file_close
    lea rcx, [q_cmd]
    call run
    test eax, eax
    jnz .no
    lea rcx, [p_mnm]
    call file_read_all
    test rax, rax
    jz .no
    mov [mf], rax
    mov [mflen], rdx
    lea rcx, [rbx*4+MF_SIZE]
    cmp rdx, rcx
    jne .no
    mov eax, 1
    jmp .out
.no:
    xor eax, eax
.out:
    add rsp, 40
    pop rsi
    pop rbx
    ret

tied:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ecx, NE + NREST
    call quant
    mov ebx, eax
    mov ecx, eax
    lea rdx, [m_qt]
    call t_ok
    test ebx, ebx
    jz .out
    mov rax, [mf]
    mov rcx, MF_MAGIC_V
    cmp [rax+MF_MAGIC], rcx
    sete cl
    cmp qword [rax+MF_U], 0
    sete dl
    and cl, dl
    movzx ecx, cl
    lea rdx, [m_t1]
    call t_ok
    mov rsi, [par]
    mov rdi, [mf]
    add rdi, MF_SIZE
    mov ecx, NE + NREST
    repe cmpsd
    sete cl
    movzx ecx, cl
    lea rdx, [m_tb]
    call t_ok
    lea rcx, [l_good]
    call run
    test eax, eax
    check z, "tied: the engine loads it"
    mov rax, MF_MAGIC2_V
    xor edx, edx
    lea r8, [m_t2]
    call refused
    mov rax, 'MNMODEL3'
    xor edx, edx
    lea r8, [m_t3]
    call refused

    mov rax, MF_MAGIC2_V        ; where U would be, if it had one
    mov rdx, MF_SIZE + NE * 4
    lea r8, [m_mis]
    call refused
    mov rsi, [mflen]
    lea rax, [rsi-4]
    mov [mflen], rax
    mov rax, MF_MAGIC_V
    xor edx, edx
    lea r8, [m_cut]
    call refused
    mov qword [mflen], MF_SIZE
    mov rax, MF_MAGIC_V
    xor edx, edx
    lea r8, [m_cuth]
    call refused
    mov qword [mflen], 100
    mov rax, MF_MAGIC_V
    xor edx, edx
    lea r8, [m_cuts]
    call refused
    mov [mflen], rsi
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; the same params with a table between E and the layers
untied:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48
    mov rax, [ck]
    mov qword [rax+CK_UNTIED], 1
    mov qword [rax+CK_ENORM], 1
    mov ecx, MAXNP
    call quant
    mov ebx, eax
    mov ecx, eax
    lea rdx, [m_qu]
    call t_ok
    test ebx, ebx
    jz .out
    mov rax, [mf]
    mov rcx, MF_MAGIC2_V
    cmp [rax+MF_MAGIC], rcx
    sete cl
    cmp qword [rax+MF_U], MF_SIZE + NE * 4
    sete dl
    and cl, dl
    movzx ecx, cl
    lea rdx, [m_u2]
    call t_ok

    ; against the formula in f64, not through enorm_row
    mov rsi, [par]
    mov rdi, [mf]
    add rdi, MF_SIZE
    mov r12d, BV
    xor ebx, ebx                ; values that are off
.row:
    xorpd xmm0, xmm0
    xor ecx, ecx
.sq:
    cvtss2sd xmm1, [rsi+rcx*4]
    mulsd xmm1, xmm1
    addsd xmm0, xmm1
    inc ecx
    cmp ecx, BD
    jb .sq
    mov eax, BD
    cvtsi2sd xmm1, eax
    divsd xmm0, xmm1
    addsd xmm0, [c_eps]
    sqrtsd xmm0, xmm0
    movsd xmm2, [c_one]
    divsd xmm2, xmm0            ; r
    xor ecx, ecx
.v:
    cvtss2sd xmm0, [rsi+rcx*4]
    mulsd xmm0, xmm2            ; what it should be
    cvtss2sd xmm1, [rdi+rcx*4]
    subsd xmm1, xmm0
    movq rax, xmm1
    btr rax, 63
    movq xmm1, rax
    movq rax, xmm0
    btr rax, 63
    movq xmm0, rax
    mulsd xmm0, [c_rtol]
    comisd xmm0, xmm1           ; this way round so nan counts
    jae .near
    inc ebx
.near:
    inc ecx
    cmp ecx, BD
    jb .v
    add rsi, BD * 4
    add rdi, BD * 4
    dec r12d
    jnz .row
    test ebx, ebx
    check z, "untied: E's rows are x / sqrt(mean x^2 + 1e-5)"

    xor r12d, r12d
    xor r13d, r13d              ; rows that differ
.bits:
    mov rax, r12
    imul rax, BD * 4
    mov rcx, [par]
    add rcx, rax
    mov rdx, BD
    lea r8, [cmd]               ; 64 floats fit
    call enorm_row
    mov rax, r12
    imul rax, BD * 4
    mov rdi, [mf]
    lea rdi, [rdi+rax+MF_SIZE]
    lea rsi, [cmd]
    mov ecx, BD
    repe cmpsd
    je .same
    inc r13d
.same:
    inc r12d
    cmp r12d, BV
    jb .bits
    test r13d, r13d
    check z, "untied: and they're enorm_row's bits"

    mov rsi, [par]
    add rsi, NE * 4
    mov rdi, [mf]
    add rdi, MF_SIZE + NE * 4
    mov ecx, NE + NREST
    repe cmpsd
    sete cl
    movzx ecx, cl
    lea rdx, [m_ur]
    call t_ok
    lea rcx, [l_good]
    call run
    test eax, eax
    check z, "untied: the engine loads it"
    mov rax, MF_MAGIC_V
    mov rdx, MF_SIZE + NE * 4
    lea r8, [m_u1]
    call refused
    mov rax, MF_MAGIC2_V
    xor edx, edx
    lea r8, [m_u0]
    call refused
    mov rax, MF_MAGIC2_V
    mov rdx, MF_SIZE + NE * 4 + 64
    lea r8, [m_uoff]
    call refused
    sub qword [mflen], 4
    mov rax, MF_MAGIC2_V
    mov rdx, MF_SIZE + NE * 4
    lea r8, [m_cutu]
    call refused
    add qword [mflen], 4
.out:
    add rsp, 48
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; the untied file again (mf), marked with one hash after another, through bin\chat's eval
; of a few zero tokens
picks:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    ; T + 1 = 9 of them
    lea rdi, [cmd]
    xor eax, eax
    mov ecx, (TF_SIZE + 18 + 7) / 8
    rep stosq
    mov rax, TF_MAGIC_V
    mov [cmd+TF_MAGIC], rax
    mov qword [cmd+TF_NTOK], 9
    lea rcx, [p_tok]
    call file_create
    mov rsi, rax
    mov rcx, rax
    lea rdx, [cmd]
    mov r8d, TF_SIZE + 18
    call file_write
    mov rcx, rsi
    call file_close

    mov rax, [mf]
    mov rcx, MF_MAGIC2_V
    mov [rax+MF_MAGIC], rcx
    mov qword [rax+MF_U], MF_SIZE + NE * 4
    lea rcx, [t_v1]
    call file_read_all
    mov rbx, [rax+TKH_HASH]
    lea rcx, [t_v2]
    call file_read_all
    mov rsi, [rax+TKH_HASH]

    mov rcx, rbx
    lea rdx, [l_chat]
    call chat
    test eax, eax
    check z, "bin\chat: a model with tokenizer.bin's hash runs"
    mov rcx, rsi
    lea rdx, [l_chat]
    call chat
    test eax, eax
    check z, "bin\chat: one with tokenizer-v2.bin's hash runs, no tok= needed"
    xor ecx, ecx
    lea rdx, [l_chat]
    call chat
    test eax, eax
    check z, "bin\chat: one that notes no hash runs"
    lea rcx, [rbx+1]
    lea rdx, [l_chat]
    call chat
    cmp eax, 1
    check e, "bin\chat: a hash neither file has is refused"
    mov rcx, rsi
    lea rdx, [l_chat1]
    call chat
    cmp eax, 1
    check e, "bin\chat: tok= wins, so the wrong one is refused"
    mov rcx, rsi
    lea rdx, [l_chat2]
    call chat
    test eax, eax
    check z, "bin\chat: and the right one by name is fine"
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = the model's tokenizer hash, rdx = command line. eax = its exit code
chat:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rdx
    mov rax, [mf]
    mov [rax+MF_TOKHASH], rcx
    lea rcx, [p_bad]
    call file_create
    mov rsi, rax
    mov rcx, rax
    mov rdx, [mf]
    mov r8, [mflen]
    call file_write
    mov rcx, rsi
    call file_close
    mov rcx, rbx
    call run
    add rsp, 40
    pop rsi
    pop rbx
    ret

; the checkpoint the trainer can't write
normonly:
    sub rsp, 40
    mov rax, [ck]
    mov qword [rax+CK_UNTIED], 0
    mov qword [rax+CK_ENORM], 1
    mov qword [rax+CK_NP], NE + NREST
    lea rcx, [p_ck]
    call file_create
    mov [rsp+32], rax
    mov rcx, rax
    mov rdx, [ck]
    mov r8d, CK_SIZE + (NE + NREST) * 4
    call file_write
    mov rcx, [rsp+32]
    call file_close
    lea rcx, [p_mnm]
    call file_delete
    lea rcx, [q_cmd]
    call run
    cmp eax, 1
    sete bl
    lea rcx, [p_mnm]
    call file_exists
    test eax, eax
    setz al
    and al, bl
    movzx ecx, al
    lea rdx, [m_qn]
    call t_ok
    add rsp, 40
    ret

; rax = magic, rdx = MF_U, r8 = name. the last file with those two in its header
; has to be turned down
refused:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, r8
    mov rcx, [mf]
    mov [rcx+MF_MAGIC], rax
    mov [rcx+MF_U], rdx
    lea rcx, [p_bad]
    call file_create
    mov rsi, rax
    mov rcx, rax
    mov rdx, [mf]
    mov r8, [mflen]
    call file_write
    mov rcx, rsi
    call file_close
    lea rcx, [l_bad]
    call run
    cmp eax, 1                  ; fatal's code. a crash is something else
    sete cl
    movzx ecx, cl
    mov rdx, rbx
    call t_ok
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = command line. runs it in a hidden console, eax = its exit code
; (999 if it didn't finish in a minute)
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
    mov edx, 60000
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
    jmp .out
.fail:
    mov eax, 998
.out:
    add rsp, 80
    pop rbx
    ret
