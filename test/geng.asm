; the gpu chat engine (chat\geng.asm) on a small random model:
;  - its fast kernels by themselves against the naive ones, and the same bits as the
;    trainer's fast ones
;  - the trainer's own forward pass: the same bits, naive in f32 and bf16, and fast
;  - the cpu engine, in f32
;  - the same bits however the text is cut up, with conversations mixed in one run and
;    their pages anywhere, after going back, after a stop. naive and fast
;  - the loss like the trainer's, int8 and int4 files, and a wrong page has to show
;  - many conversations at once (chat\gbatch.asm), coming and going, some with the same
;    prompt, against each one alone: the same tokens from the same logits, bit for bit.
;    kept ones that go on for turns and outgrow the context, and all the pages back at the end
; then most of it again on a model with an output table of its own and embed_norm=1, whose
; file has E's rows normalized
; test\gengreal does the real models
; uses: gpu\cuda gpu\kernels model\model chat\quant chat\kernels chat\engine chat\geng chat\gbatch
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "chat/model.inc"
%include "chat/geng.inc"
%include "chat/gbatch.inc"
%include "tokenizer/tok.inc"
%include "test/check.inc"

extern ptx_attn, ptx_attn_end, f_put, f_ref, f_att, f_mm, f_thin, f_tc

extern CreateThread, CloseHandle, Sleep

TT  equ 256                     ; context
VV  equ 512
NC  equ 3                       ; conversations, all as long as the context
RB  equ VV * 4                  ; a row of logits
NV  equ 60                      ; conversations that get compared
NVV equ 500                     ; and this many just come and go
SPEC equ 500                    ; from here on a token ends a reply, in a vocab of 512
NK  equ 5                       ; conversations that get kept, for
NTU equ 12                      ; turns

section .rdata
align 8
c_ftol   dq 1e-4
c_qtol   dq 1e-6
c_btol   dq 5e-3                ; bf16 out: a rounding that went the other way is 1/256
c_atol   dq 5e-3                ; the same as flash_fwd's own test
c_nw     dq 0.3
c_one    dq 1.0
pieces   dd 1, 7, 64, 100, 84, 0
kn_flash db "flash_fwd", 0
tinypath db "scratch\tinyg.mnm", 0
m_cpu    db "f32: the cpu engine at every position, max |diff| / max |logit|", 0
m_q8     db "an int8 file's weights on the card, against the cpu's matvec", 0
m_q4     db "an int4 file's", 0
m_att    db "kv_att reading, against kv_ref: max |diff| / max |y|", 0
m_thinb  db "gemm_thin, bf16 out, against mm_ref", 0
m_thinf  db "gemm_thin, f32 out", 0
m_thinr  db "gemm_thin, added to R in place", 0
; jobs that begin and end anywhere: rows 31 to 94 are in one, across a page's end
align 4
odd      dd 0, 1, 0, 0,  1, 30, 0, 1,  31, 64, 0, 31,  95, 64, 0, 95,  159, 42, 0, 159
         dd 201, 55, 0, 201
NODD     equ ($ - odd) / 16
apages   dd 2, 0, 3, 1

c_temp   dq 0.8
c_topp   dq 0.95
c_rep    dq 1.05
lens     dd 1, 2, 63, 64, 65, 128, 129, 200

section .bss
alignb 8
rng      resb RNG_SIZE
; the conversations: prompt, its length, limit, generator
pp_       resq NVV
pl_       resd NVV
pm_       resd NVV
crng     resb NVV * RNG_SIZE
cvof     resq NVV               ; who's writing it
; what each one gives alone, and a hash of all the logits it saw
xt       resw NV * (TT + 8)
xn       resd NV
xc       resd NV
xh       resq NV
gh       resq NVV               ; the hash in the batch
probs    resq 1
nadd     resq 1                 ; how many run in this test
checked  resq 1                 ; replies that got compared
; the kept ones: a hash of every token they had and saw logits for, by turn
kt       resd NK                ; turns so far
kh       resq NK
kref     resq NK
ktrim    resq 1                 ; times the oldest had to go
         resw 1                 ; the <|bos|> of a first one
kmsg     resw 64
krng     resb NK * RNG_SIZE
hp       resq 1                 ; the f32 model file: header, params
np       resq 1
htok     resq 1                 ; u16 [NC][TT+1], some with MASKBIT
log32    resq 1                 ; the trainer's logits, [NC][TT][VV]
log16    resq 1
logf     resq 1                 ; with its fast kernels
loss32   resq 1                 ; and loss sums
loss16   resq 1
lossf    resq 1
want     resq 1                 ; what the engine's get compared to
wloss    resq 1
kl       resb KL_SIZE
bad      resq 1                 ; numbers that differed
mb       resb MB_SIZE
hbuf     resq 1
pos      resq NC
who      resd TT * 2            ; the mix: conversation and position per row
qf       resq 1                 ; a quantized file
untied   resq 1                 ; this round's model has a U and embed_norm=1
hraw     resq 1                 ; its params as the trainer has them
x        resd 1024
y        resd 1024

section .text

global start
start:
    sub rsp, 40
    call lib_init
    mov ecx, 6
    call pool_init
    call kern_pick
    lea rcx, [rng]
    mov edx, 29
    call rng_seed
    call gpu_init
    call trainer
    mov dword [gc_fast], 0
    call t_f32
    mov rax, [log16]
    mov [want], rax
    mov rax, [loss16]
    mov [wloss], rax
    say "  naive kernels", 13, 10
    call t_bf
    call t_cuts
    say "  fast kernels", 13, 10
    mov dword [gc_fast], 1
    call t_att
    call t_thin
    mov rax, [logf]
    mov [want], rax
    mov rax, [lossf]
    mov [wloss], rax
    call t_bf
    call t_cuts
    call t_batch
    call t_keep
    mov ecx, QT_Q8
    lea rdx, [m_q8]
    call t_quant
    mov ecx, QT_Q4
    lea rdx, [m_q4]
    call t_quant

    say "  untied, embed_norm", 13, 10
    mov qword [untied], 1
    call trainer
    mov dword [gc_fast], 0
    call t_f32
    mov rax, [log16]
    mov [want], rax
    mov rax, [loss16]
    mov [wloss], rax
    say "  naive kernels", 13, 10
    call t_bf
    call t_cuts
    say "  fast kernels", 13, 10
    mov dword [gc_fast], 1
    mov rax, [logf]
    mov [want], rax
    mov rax, [lossf]
    mov [wloss], rax
    call t_bf
    call t_cuts
    call t_batch
    call t_keep
    mov ecx, QT_Q8
    lea rdx, [m_q8]
    call t_quant
    mov ecx, QT_Q4
    lea rdx, [m_q4]
    call t_quant
    jmp t_done

; the small model through the trainer: a model file of it, and its logits and losses for
; NC random conversations
trainer:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov qword [mdl+MD_L], 2
    mov qword [mdl+MD_D], 256
    mov qword [mdl+MD_H], 4     ; two kv heads, so a wrong head shows
    mov qword [mdl+MD_KVH], 2
    mov qword [mdl+MD_F], 384
    mov qword [mdl+MD_V], VV
    mov qword [mdl+MD_T], TT
    mov qword [mdl+MD_B], NC
    mov qword [mdl+MD_NAIVE], 1
    mov rax, [untied]
    mov [mdl+MD_UNTIED], rax
    mov [mdl+MD_ENORM], rax
    mov rax, __?float64?__(10000.0)
    mov [mdl+MD_ROPE], rax
    mov dword [mdl_fast], 0
    mov ecx, 4
    call model_setup
    mov ecx, 23
    call model_init
    ; the file: the params as they are (every matrix is a multiple of 64 bytes)
    mov rcx, [mdl+MD_NP]
    mov [np], rcx
    lea rcx, [rcx*4+MF_SIZE]
    call mem_alloc
    mov [hp], rax
    mov rdi, rax
    mov rax, MF_MAGIC_V
    mov [rdi+MF_MAGIC], rax
%macro hdr 2
    mov rax, [mdl+%2]
    mov [rdi+%1], rax
%endmacro
    hdr MF_L, MD_L
    hdr MF_D, MD_D
    hdr MF_H, MD_H
    hdr MF_KVH, MD_KVH
    hdr MF_HD, MD_HD
    hdr MF_F, MD_F
    hdr MF_V, MD_V
    hdr MF_T, MD_T
    hdr MF_ROPE, MD_ROPE
    mov qword [rdi+MF_QT], QT_F32
    lea rcx, [rdi+MF_SIZE]
    mov rdx, [d_params]
    mov r8, [np]
    shl r8, 2
    call gpu_down
    ; norm weights 1 + 0.3 n, so reading the wrong one shows
    mov rbx, [mdl+MD_NDEC]
.n:
    lea rcx, [rng]
    call rng_normal
    mulsd xmm0, [c_nw]
    addsd xmm0, [c_one]
    cvtsd2ss xmm0, xmm0
    movss [rdi+MF_SIZE+rbx*4], xmm0
    inc rbx
    cmp rbx, [np]
    jb .n
    ; the trainer keeps the params as they are
    mov rcx, [np]
    shl rcx, 2
    call mem_alloc
    mov [hraw], rax
    push rsi
    push rdi
    lea rsi, [rdi+MF_SIZE]
    mov rdi, rax
    mov rcx, [np]
    rep movsd
    pop rdi
    pop rsi
    cmp qword [untied], 0
    je .file
    ; in the file U is named, and E's rows are normalized
    mov rax, [mdl+MD_V]
    imul rax, [mdl+MD_D]
    lea rax, [rax*4+MF_SIZE]
    mov [rdi+MF_U], rax
    mov rax, MF_MAGIC2_V
    mov [rdi+MF_MAGIC], rax
    xor ebx, ebx
.en:
    mov rax, rbx
    imul rax, [mdl+MD_D]
    lea rcx, [rdi+rax*4+MF_SIZE]
    mov r8, rcx
    mov rdx, [mdl+MD_D]
    call enorm_row
    inc rbx
    cmp rbx, [mdl+MD_V]
    jb .en
.file:
    mov rcx, rdi
    mov rdx, [np]
    lea rdx, [rdx*4+MF_SIZE]
    call load

    mov ecx, NC * (TT + 1) * 2
    call mem_alloc
    mov [htok], rax
    mov rsi, rax
    xor ebx, ebx
.tk:
    lea rcx, [rng]
    call rng_next
    and eax, MASKBIT + VV - 1
    mov [rsi+rbx*2], ax
    inc ebx
    cmp ebx, NC * (TT + 1)
    jb .tk
    mov ecx, NC * (TT + 1) * 2
    call gpu_alloc
    mov [mb+MB_TOK], rax
    mov rcx, rax
    mov rdx, rsi
    mov r8d, NC * (TT + 1) * 2
    call gpu_up
    mov qword [mb+MB_B], NC
    mov qword [mb+MB_T], TT
    mov dword [mb+MB_FLAGS], 1
    mov ecx, NC * TT * RB
    call mem_alloc
    mov [log32], rax
    mov ecx, NC * TT * RB
    call mem_alloc
    mov [log16], rax
    mov ecx, NC * TT * RB
    call mem_alloc
    mov [hbuf], rax

    mov rcx, [log32]
    call fwd
    movsd [loss32], xmm0
    mov ecx, 2                  ; the same again in bf16
    call model_setup
    mov rcx, [log16]
    call fwd
    movsd [loss16], xmm0
    mov ecx, NC * TT * RB
    call mem_alloc
    mov [logf], rax
    mov dword [mdl_fast], 1
    mov rcx, [logf]
    call fwd
    movsd [lossf], xmm0
    mov dword [mdl_fast], 0
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; the file's params into the trainer and a forward pass. rcx = where the logits go,
; xmm0 = the loss sum
fwd:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    mov rcx, [d_params]
    mov rdx, [hraw]
    mov r8, [np]
    shl r8, 2
    call gpu_up
    call model_cast
    call model_zero
    lea rcx, [mb]
    mov edx, FW_LOSS
    call model_fwd
    call gpu_sync
    mov rcx, rbx
    mov rdx, [d_logits]
    mov r8d, NC * TT * RB
    call gpu_down
    call model_loss
    add rsp, 32
    pop rbx
    ret

; rcx = a model file in memory, rdx = bytes. writes it and loads it in the cpu engine
load:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov rdi, rdx
    mov rcx, [eng+EN_BASE]      ; the last one is still mapped
    test rcx, rcx
    jz .w
    call file_unmap
.w:
    lea rcx, [tinypath]
    call file_create
    mov rbx, rax
    mov rcx, rbx
    mov rdx, rsi
    mov r8, rdi
    call file_write
    mov rcx, rbx
    call file_close
    lea rcx, [tinypath]
    call eng_load
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx, rdx = two lots of u32s, r8 = how many. the ones that differ get counted in bad
diff:
    xor eax, eax
.l:
    mov r9d, [rcx+rax*4]
    cmp r9d, [rdx+rax*4]
    je .n
    inc qword [bad]
.n:
    inc rax
    cmp rax, r8
    jb .l
    ret

; ecx = conversation, edx = position, r8d = row of EN_LOGITS, r9 = the trainer's logits
one:
    imul ecx, ecx, TT
    add ecx, edx
    imul rcx, rcx, RB
    add rcx, r9
    mov edx, r8d
    imul rdx, rdx, RB
    add rdx, [eng+EN_LOGITS]
    mov r8d, VV
    jmp diff

; ecx = conversation. rax = its tokens
toks:
    imul ecx, ecx, (TT + 1) * 2
    mov rax, [htok]
    add rax, rcx
    ret

%macro same 1                   ; nothing differed?
    cmp qword [bad], 0
    check e, %1
    mov qword [bad], 0
%endmacro

; rcx = the trainer's logits. every conversation read in one go, against them
readall:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rcx
    xor ebx, ebx
.c:
    mov qword [eng+EN_POS], 0
    mov ecx, ebx
    call toks
    mov rcx, rax
    mov edx, TT
    xor r8d, r8d
    call gc_feed
    xor ecx, ecx
    mov edx, TT
    call gc_head
    mov ecx, TT
    call gc_fetch
    imul ecx, ebx, TT * RB
    add rcx, rsi
    mov rdx, [eng+EN_LOGITS]
    mov r8d, TT * VV
    call diff
    inc ebx
    cmp ebx, NC
    jb .c
    add rsp, 40
    pop rsi
    pop rbx
    ret

; the losses of all the conversations. xmm0 = their sum, rax = targets
evalall:
    push rbx
    push rsi
    sub rsp, 40
    xorpd xmm0, xmm0
    movsd [rsp+32], xmm0
    xor ebx, ebx
    xor esi, esi
.c:
    mov ecx, ebx
    call toks
    mov rcx, rax
    lea rdx, [rsp+32]
    mov r8d, 1
    call gc_eval
    add rsi, rax
    inc ebx
    cmp ebx, NC
    jb .c
    movsd xmm0, [rsp+32]
    mov rax, rsi
    add rsp, 40
    pop rsi
    pop rbx
    ret

t_f32:
    push rbx
    push rsi
    sub rsp, 56
    mov dword [gc_f32], 1
    mov ecx, 1
    mov edx, TT
    xor r8d, r8d
    call gc_open
    mov rcx, [log32]
    call readall
    same "f32: the trainer's logits, bit for bit"
    call evalall
    movq rax, xmm0
    cmp rax, [loss32]
    check e, "f32: the trainer's loss, bit for bit"
    call gc_close

    ; the cpu, a token at a time
    call eng_reset
    xorpd xmm0, xmm0
    movsd [rsp+32], xmm0        ; max diff
    movsd [rsp+40], xmm0        ; max logit
    xor ebx, ebx
.t:
    mov rax, [htok]
    movzx ecx, word [rax+rbx*2]
    and ecx, MASKBIT - 1
    mov edx, 1
    call eng_step
    mov rcx, [eng+EN_LOGITS]
    imul edx, ebx, RB
    add rdx, [log32]
    mov r8d, VV
    lea r9, [rsp+32]
    call worst
    inc ebx
    cmp ebx, TT
    jb .t
    lea rcx, [rsp+32]
    lea rdx, [m_cpu]
    movsd xmm1, [c_ftol]
    call within
    mov dword [gc_f32], 0
    add rsp, 56
    pop rsi
    pop rbx
    ret

; rcx, rdx = f32s, r8 = how many, r9 -> f64 max |diff|, max |b|, both kept up to date
worst:
    mov rax, 0x7fffffffffffffff
    movq xmm5, rax
    xor eax, eax
.l:
    cvtss2sd xmm0, [rcx+rax*4]
    cvtss2sd xmm1, [rdx+rax*4]
    subsd xmm0, xmm1
    andpd xmm0, xmm5
    andpd xmm1, xmm5
    ucomisd xmm0, [r9]          ; a nan goes in and stays: maxsd would drop it
    jp .d
    maxsd xmm0, [r9]
.d:
    movsd [r9], xmm0
    maxsd xmm1, [r9+8]
    movsd [r9+8], xmm1
    inc rax
    cmp rax, r8
    jb .l
    ret

; rcx -> max |diff|, max |b| (worst's), rdx = name, xmm1 = how far apart is fine
within:
    sub rsp, 40
    movsd xmm2, [rcx]
    divsd xmm2, [rcx+8]
    xor ecx, ecx
    comisd xmm1, xmm2
    seta cl
    call t_okf
    add rsp, 40
    ret

%macro arg 2
    mov rax, %2
    mov [kl+KL_ARGS+%1*8], rax
%endmacro

; rcx = kernel, edx = grid x, r8d = grid y, r9d = block x
go:
    sub rsp, 40
    mov [kl+KL_FUNC], rcx
    mov [kl+KL_GX], edx
    mov [kl+KL_GY], r8d
    mov dword [kl+KL_GZ], 1
    mov [kl+KL_BX], r9d
    mov dword [kl+KL_BZ], 1
    lea rcx, [kl]
    call gpu_launch
    call gpu_sync
    mov dword [kl+KL_BY], 1
    add rsp, 40
    ret

; ecx = bf16 numbers, a multiple of 2. rax = that many normal ones on the card
rnd:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov edi, ecx
    lea ecx, [rdi*2]
    call mem_alloc
    mov rsi, rax
    xor ebx, ebx
.r:
    lea rcx, [rng]
    call rng_normal
    cvtsd2ss xmm0, xmm0
    movd eax, xmm0
    shr eax, 16
    mov [rsi+rbx*2], ax
    inc ebx
    cmp ebx, edi
    jb .r
    lea ecx, [rdi*2]
    call gpu_alloc
    mov rbx, rax
    mov rcx, rax
    mov rdx, rsi
    lea r8d, [rdi*2]
    call gpu_up
    mov rax, rbx
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = numbers on the card, edx = bytes. rax = a copy here
fetch:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov edi, edx
    mov ecx, edx
    call mem_alloc
    mov rbx, rax
    mov rcx, rax
    mov rdx, rsi
    mov r8d, edi
    call gpu_down
    mov rax, rbx
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = bf16s, edx = how many. rax = them as f32
wide:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rcx
    mov ebx, edx
    lea ecx, [rdx*4]
    call mem_alloc
    xor ecx, ecx
.w:
    movzx edx, word [rsi+rcx*2]
    shl edx, 16
    mov [rax+rcx*4], edx
    inc ecx
    cmp ecx, ebx
    jb .w
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx, rdx = bf16s here, r8d = how many, r9 = name, xmm1 = how far apart is fine
apart:
    push rbx
    push rsi
    push rdi
    sub rsp, 64
    movsd [rsp+48], xmm1
    mov rsi, rdx
    mov ebx, r8d
    mov [rsp+56], r9
    mov edx, ebx
    call wide
    mov rdi, rax
    mov rcx, rsi
    mov edx, ebx
    call wide
    mov rcx, rdi
    mov rdx, rax
    mov r8d, ebx
    xorpd xmm0, xmm0
    movsd [rsp+32], xmm0
    movsd [rsp+40], xmm0
    lea r9, [rsp+32]
    call worst
    lea rcx, [rsp+32]
    mov rdx, [rsp+56]
    movsd xmm1, [rsp+48]
    call within
    add rsp, 64
    pop rdi
    pop rsi
    pop rbx
    ret

; kv_att on random numbers, one conversation of TT tokens, 4 heads on 2 kv heads
QH  equ 4
KH  equ 2
QW  equ (QH + 2 * KH) * 64      ; a row of qkv
YB  equ QH * 64 * 2             ; bytes of a row of y
t_att:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov ecx, 1                  ; only for its kernels
    mov edx, 16
    xor r8d, r8d
    call gc_open
    mov ecx, (TT + 64) * QW     ; a job of less than 64 rows still loads 64
    call rnd
    mov r12, rax                ; qkv
    mov ecx, TT / 64 * KH * 16384
    call gpu_alloc
    mov r13, rax                ; the cache
    mov ecx, TT * YB
    call gpu_alloc
    mov r14, rax                ; y
    mov ecx, 64 + TT * 8 + TT * 16
    call gpu_alloc
    mov r15, rax                ; pages, put, jobs
    mov ecx, 64 + TT * 8 + TT * 16
    call mem_alloc
    mov rsi, rax
    lea rdx, [apages]
    mov rax, [rdx]
    mov [rsi], rax
    mov rax, [rdx+8]
    mov [rsi+8], rax
    xor ecx, ecx
.put:
    mov dword [rsi+64+rcx*8], 0
    mov [rsi+64+rcx*8+4], ecx
    inc ecx
    cmp ecx, TT
    jb .put
    call .up
    arg 0, r12
    arg 1, r13
    arg 2, r15
    lea rcx, [r15+64]
    arg 3, rcx
    arg 4, TT
    arg 5, TT / 64
    arg 6, QH
    arg 7, KH
    arg 8, 1
    mov dword [kl+KL_BY], 1
    mov rcx, [f_put]
    mov edx, TT * KH * 64 * 2 / 2 / 256
    mov r8d, 1
    mov r9d, 256
    call go

    arg 0, r12
    arg 1, r14
    arg 2, r13
    arg 3, r15
    lea rcx, [r15+64]
    arg 4, rcx
    arg 5, TT / 64
    arg 6, QH
    arg 7, KH
    mov dword [kl+KL_ARGS+8*8], __?float32?__(0.125)
    arg 9, 1
    mov dword [kl+KL_SMEM], TT * 4
    mov rcx, [f_ref]
    mov edx, QH
    mov r8d, TT
    mov r9d, 64
    call go
    mov dword [kl+KL_SMEM], 0
    call .down
    mov rbx, rax                ; what kv_ref says

    ; the jobs gc_run would make of it: a page each
    lea rdi, [rsi+64+TT*8]
    xor ecx, ecx
.page:
    mov [rdi], ecx
    mov dword [rdi+4], 64
    mov dword [rdi+8], 0
    mov [rdi+12], ecx
    add rdi, 16
    add ecx, 64
    cmp ecx, TT
    jb .page
    call .up
    mov edx, QH
    mov r8d, TT / 64
    mov r9d, 128
    call .att
    mov rdi, rax
    mov rcx, rax
    mov rdx, rbx
    mov r8d, TT * QH * 64
    lea r9, [m_att]
    movsd xmm1, [c_atol]
    call apart
    mov rbx, rdi                ; from here on that's the one to match

    lea rcx, [ptx_attn]
    lea rdx, [ptx_attn_end]
    sub rdx, rcx
    call gpu_module
    mov rcx, rax
    lea rdx, [kn_flash]
    call gpu_func
    mov [rsp+32], rax
    mov ecx, QH * TT * 4
    call gpu_alloc
    arg 2, rax                  ; its lse, nobody wants it
    arg 3, TT
    arg 4, QH
    arg 5, KH
    mov dword [kl+KL_ARGS+6*8], __?float32?__(0.125)
    mov rcx, [rsp+32]
    mov edx, QH
    mov r8d, TT / 64
    mov r9d, 128
    call go
    call .down
    call .cmp
    same "kv_att reading, against flash_fwd: the same bits"

    push rsi
    push rdi
    lea rdi, [rsi+64+TT*8]
    lea rsi, [odd]
    mov ecx, NODD * 4
    rep movsd
    pop rdi
    pop rsi
    call .up
    mov edx, QH
    mov r8d, NODD
    mov r9d, 128
    call .att
    call .cmp
    same "jobs that begin and end anywhere: the same bits"

    lea rdi, [rsi+64+TT*8]
    xor ecx, ecx
.single:
    mov [rdi], ecx
    mov dword [rdi+4], 1
    mov dword [rdi+8], 0
    mov [rdi+12], ecx
    add rdi, 16
    inc ecx
    cmp ecx, TT
    jb .single
    call .up
    mov edx, KH
    mov r8d, TT
    mov r9d, 32
    call .att
    call .cmp
    same "kv_att writing: the same bits"

    ; it stores the rows a job has and no others. 28 rows, somebody who's nobody, no rows
    mov rax, 28 << 32 | 100
    mov [rsi+64+TT*8], rax
    mov rax, 100 << 32
    mov [rsi+64+TT*8+8], rax
    mov rax, 64 << 32
    mov [rsi+64+TT*8+16], rax
    mov eax, GC_NOBODY
    mov [rsi+64+TT*8+24], rax
    mov qword [rsi+64+TT*8+32], 0
    mov qword [rsi+64+TT*8+40], 0
    call .up
    mov edx, QH
    mov r8d, 3
    mov r9d, 128
    call .att
    lea rcx, [rax+100*YB]
    mov rdi, rax
    lea rdx, [rbx+100*YB]
    mov r8d, 28 * YB / 4
    call diff
    xor ecx, ecx
.sent:
    cmp ecx, 100 * YB / 4
    jb .outside
    cmp ecx, 128 * YB / 4
    jb .sn
.outside:
    cmp dword [rdi+rcx*4], 0x7fc07fc0
    je .sn
    inc qword [bad]
.sn:
    inc ecx
    cmp ecx, TT * YB / 4
    jb .sent
    same "a short job: its rows, and nothing else gets written"

    ; what has to show: a mask one off (the row's position is, which is the same), and a
    ; page listed twice
    mov rax, 1 << 32 | 99
    mov [rsi+64+TT*8], rax
    mov rax, 100 << 32
    mov [rsi+64+TT*8+8], rax
    call .up
    mov edx, KH
    mov r8d, 1
    mov r9d, 32
    call .att
    lea rcx, [rax+99*YB]
    lea rdx, [rbx+99*YB]
    mov r8d, YB / 4
    call diff
    cmp qword [bad], YB / 4 / 2
    check a, "the mask one off: that shows"
    mov qword [bad], 0
    mov eax, 99
    mov [rsi+64+TT*8+12], eax
    mov eax, [rsi]
    mov [rsi+4], eax
    call .up
    mov edx, KH
    mov r8d, 1
    mov r9d, 32
    call .att
    lea rcx, [rax+99*YB]
    lea rdx, [rbx+99*YB]
    mov r8d, YB / 4
    call diff
    cmp qword [bad], YB / 4 / 2
    check a, "a page listed twice: that too"
    mov qword [bad], 0
    call gc_close
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.up:
    sub rsp, 40
    mov rcx, r15
    mov rdx, rsi
    mov r8d, 64 + TT * 8 + TT * 16
    call gpu_up
    add rsp, 40
    ret
.down:
    mov rcx, r14
    mov edx, TT * YB
    jmp fetch
; rax = y, against rbx
.cmp:
    mov rcx, rax
    mov rdx, rbx
    mov r8d, TT * YB / 4
    jmp diff
; edx, r8d, r9d for go. rax = y, nans where it didn't write
.att:
    push rdx
    push r8
    push r9
    sub rsp, 32
    mov rcx, r14
    mov edx, 0x7fc07fc0
    mov r8d, TT * YB / 4
    CU cuMemsetD32
    add rsp, 32
    pop r9
    pop r8
    pop rdx
    sub rsp, 40
    arg 0, r12
    arg 1, r14
    arg 2, r13
    arg 3, r15
    lea rcx, [r15+64+TT*8]
    arg 4, rcx
    arg 5, TT / 64
    arg 6, QH
    arg 7, KH
    mov dword [kl+KL_ARGS+8*8], __?float32?__(0.125)
    mov rcx, [f_att]
    call go
    call .down
    add rsp, 40
    ret

; the matmul for a few rows against the naive one and the trainer's, C = R + A B^T with
; 128 x 512 and k = 384
MR  equ 128
MN  equ 512
MK  equ 384
t_thin:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov ecx, 1
    mov edx, 16
    xor r8d, r8d
    call gc_open
    mov ecx, MR * MK
    call rnd
    mov r12, rax
    mov ecx, MN * MK
    call rnd
    mov r13, rax
    mov ecx, MR * MN * 2        ; as f32 they're odd ones, but all finite and most of a size
    call rnd
    mov r14, rax
    mov ecx, MR * MN * 4
    call gpu_alloc
    mov r15, rax
    ; bf16 out, f32 out, and added to what's there
    xor ebx, ebx
.use:
    mov rcx, [f_mm]
    mov edx, MN / 16
    mov r8d, MR / 16
    mov r9d, 16
    mov eax, 16
    call .run
    mov rsi, rax
    mov rcx, [f_tc]
    mov edx, MN / 128
    mov r8d, MR / 128
    mov r9d, 256
    mov eax, 1
    call .run
    mov rdi, rax
    mov rcx, [f_thin]
    mov edx, MN / 8
    mov r8d, MR / 16
    mov r9d, 32
    mov eax, 1
    call .run
    mov [rsp+32], rax
    mov rcx, rax
    mov rdx, rdi
    mov r8d, MR * MN
    test ebx, ebx
    jnz .f
    mov r8d, MR * MN / 2
.f:
    call diff
    same "gemm_thin, against gemm_tc: the same bits"
    mov rcx, [rsp+32]
    mov rdx, rsi
    test ebx, ebx
    jnz .f32
    mov r8d, MR * MN
    lea r9, [m_thinb]
    movsd xmm1, [c_btol]
    call apart
    jmp .next
.f32:
    xorpd xmm0, xmm0
    movsd [rsp+32], xmm0
    movsd [rsp+40], xmm0
    mov r8d, MR * MN
    lea r9, [rsp+32]
    call worst
    lea rcx, [rsp+32]
    lea rdx, [m_thinf]
    lea rax, [m_thinr]
    cmp ebx, 2
    cmove rdx, rax
    movsd xmm1, [c_ftol]
    call within
.next:
    inc ebx
    cmp ebx, 3
    jb .use
    call gc_close
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; ebx = the use, the rest for go, eax = block y. rax = C
.run:
    sub rsp, 72
    mov [rsp+32], rcx
    mov [rsp+40], rdx
    mov [rsp+48], r8
    mov [rsp+56], r9
    mov [kl+KL_BY], eax
    mov rcx, r15
    mov rdx, r14
    mov r8d, MR * MN * 4
    CU cuMemcpyDtoD
    arg 0, r12
    arg 1, r13
    arg 2, r15
    arg 3, MR
    arg 4, MN
    arg 5, MK
    xor ecx, ecx
    cmp ebx, 2
    cmove rcx, r15
    arg 6, rcx
    xor ecx, ecx
    test ebx, ebx
    setz cl
    shl ecx, 2
    arg 7, rcx
    mov rcx, [rsp+32]
    mov rdx, [rsp+40]
    mov r8, [rsp+48]
    mov r9, [rsp+56]
    call go
    mov rcx, r15
    mov edx, MR * MN * 4
    call fetch
    add rsp, 72
    ret

; bf16: against the trainer, a token at a time, and everything mixed together
t_bf:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov ecx, NC
    mov edx, TT
    xor r8d, r8d
    call gc_open
    ; the weights: the head's table and the matrices are the trainer's NDEC params,
    ; without the E that only embeds when there's a U (r12 of them)
    mov r12, [mdl+MD_V]
    imul r12, [mdl+MD_D]
    neg r12
    add r12, [mdl+MD_LOFF]
    mov r13, [mdl+MD_NDEC]
    sub r13, r12
    lea rcx, [r13*4]
    call mem_alloc
    mov rsi, rax
    lea rcx, [r13*4]
    call mem_alloc
    mov rdi, rax
    mov rcx, rsi
    mov rdx, [gc_w]
    lea r8, [r13*2]
    call gpu_down
    mov rcx, rdi
    mov rdx, [d_bf]
    lea rdx, [rdx+r12*2]
    lea r8, [r13*2]
    call gpu_down
    mov rcx, rsi
    mov rdx, rdi
    mov r8, r13
    shr r8, 1
    call diff
    same "the weights on the card are the trainer's bf16 ones"

    mov rcx, [want]
    call readall
    same "bf16: the trainer's logits, bit for bit"

    mov qword [eng+EN_POS], 0
    xor ebx, ebx
.t:
    mov rax, [htok]
    movzx ecx, word [rax+rbx*2]
    mov edx, 1
    call gc_step
    xor ecx, ecx
    mov edx, ebx
    xor r8d, r8d
    mov r9, [want]
    call one
    inc ebx
    cmp ebx, TT
    jb .t
    same "a token at a time: the same bits"

    ; pages dealt out at random, then runs of a random size with rows of all three
    ; conversations in any order, and a few rows that are nobody's
    mov rsi, [gc_pages]
    mov ebx, NC * TT / 64 - 1
.sh:
    lea rcx, [rng]
    call rng_next
    xor edx, edx
    lea ecx, [rbx+1]
    div rcx
    mov eax, [rsi+rbx*4]
    mov ecx, [rsi+rdx*4]
    mov [rsi+rdx*4], eax
    mov [rsi+rbx*4], ecx
    dec ebx
    jnz .sh
    lea rdi, [pos]
    xor eax, eax
    mov ecx, NC
    rep stosq
    xor r13d, r13d              ; tokens in
.run:
    lea rcx, [rng]
    call rng_next
    movzx r12d, al
    inc r12d                    ; rows
    lea rsi, [who]
    xor ebx, ebx
.row:
    lea rcx, [rng]
    call rng_next
    xor edx, edx
    mov ecx, NC + 1
    div rcx
    mov dword [rsi+rbx*8], GC_NOBODY
    cmp edx, NC
    je .rn
    lea rcx, [pos]
    mov rax, [rcx+rdx*8]
    cmp eax, TT
    jae .rn                     ; that one's done
    mov [rsi+rbx*8], edx
    mov [rsi+rbx*8+4], eax
    inc qword [rcx+rdx*8]
    inc r13d
.rn:
    inc ebx
    cmp ebx, r12d
    jb .row
    mov ebx, r12d
.mix:
    dec ebx
    jz .put
    lea rcx, [rng]
    call rng_next
    xor edx, edx
    lea ecx, [rbx+1]
    div rcx
    mov rax, [rsi+rbx*8]
    mov rcx, [rsi+rdx*8]
    mov [rsi+rdx*8], rax
    mov [rsi+rbx*8], rcx
    jmp .mix
.put:
    mov ecx, [rsi+rbx*8]
    mov rax, [rsi+rbx*8]
    mov rdx, [gc_put]
    mov [rdx+rbx*8], rax
    xor eax, eax
    cmp ecx, GC_NOBODY
    je .tok
    call toks
    mov ecx, [rsi+rbx*8+4]
    movzx eax, word [rax+rcx*2]
.tok:
    mov rdx, [gc_tok]
    mov [rdx+rbx*2], ax
    inc ebx
    cmp ebx, r12d
    jb .put
    mov ecx, r12d
    call gc_run
    xor ecx, ecx
    mov edx, r12d
    call gc_head
    mov ecx, r12d
    call gc_fetch
    xor ebx, ebx
.cmp:
    mov ecx, [rsi+rbx*8]
    cmp ecx, GC_NOBODY
    je .cn
    mov edx, [rsi+rbx*8+4]
    mov r8d, ebx
    mov r9, [want]
    call one
.cn:
    inc ebx
    cmp ebx, r12d
    jb .cmp
    cmp r13d, NC * TT
    jb .run
    same "three conversations mixed in every run, pages anywhere: the same bits"
    call gc_close
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; at most 100 rows to a run: reading in pieces, going back, stopping, a wrong page
t_cuts:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ecx, 1
    mov edx, 100
    xor r8d, r8d
    call gc_open
    lea rsi, [pieces]
.p:
    mov edi, [rsi]
    test edi, edi
    jz .whole
    mov rbx, [eng+EN_POS]
    mov rax, [htok]
    lea rcx, [rax+rbx*2]
    mov edx, edi
    xor r8d, r8d
    call gc_feed
    xor ecx, ecx
    mov edx, edi
    call gc_head
    mov ecx, edi
    call gc_fetch
    imul ecx, ebx, RB
    add rcx, [want]
    mov rdx, [eng+EN_LOGITS]
    imul r8d, edi, VV
    call diff
    add rsi, 4
    jmp .p
.whole:
    same "in pieces of 1, 7, 64, 100 and 84: the same bits"
    ; more than fits a run, just the last one's logits
    mov qword [eng+EN_POS], 0
    mov rcx, [htok]
    mov edx, TT - 1
    mov r8d, 1
    call gc_feed
    xor ecx, ecx
    mov edx, TT - 2
    xor r8d, r8d
    mov r9, [want]
    call one
    cmp qword [eng+EN_POS], TT - 1
    je .fed
    inc qword [bad]
.fed:
    same "gc_feed over three runs: the last one's logits"

    ; back to 90, something else for a while, back again and on as before
    mov qword [eng+EN_POS], 90
    mov ecx, 1
    call toks
    lea rcx, [rax+90*2]
    mov edx, 120
    xor r8d, r8d
    call gc_feed
    mov qword [eng+EN_POS], 90
    mov dword [stop_flag], 1
    mov rcx, [htok]
    add rcx, 90 * 2
    mov edx, 60
    mov r8d, 1
    call gc_feed
    mov dword [stop_flag], 0
    test eax, eax
    jnz .st
    cmp qword [eng+EN_POS], 90
.st:
    check e, "stopped: says so, and nothing went in"
    mov rcx, [htok]
    add rcx, 90 * 2
    mov edx, 60
    mov r8d, 1
    call gc_feed
    xor ecx, ecx
    mov edx, 149
    xor r8d, r8d
    mov r9, [want]
    call one
    same "gone back and written over: the same bits"

    call evalall
    movq rbx, xmm0
    cmp rbx, [wloss]
    check e, "bf16: the trainer's loss, bit for bit"

    ; a wrong page: this has to go wrong, or the tests see nothing. (two pages swapped
    ; would not: attention doesn't care what order the keys come in)
    mov qword [eng+EN_POS], 0
    mov rcx, [htok]
    mov edx, 200
    xor r8d, r8d
    call gc_feed
    mov rax, [gc_pages]
    mov ecx, [rax]
    mov [rax+4], ecx
    mov rax, [htok]
    movzx ecx, word [rax+200*2]
    mov edx, 1
    call gc_step
    xor ecx, ecx
    mov edx, 200
    xor r8d, r8d
    mov r9, [want]
    call one
    cmp qword [bad], VV / 2
    check a, "a page listed twice: that shows"
    mov qword [bad], 0
    call gc_close

    ; ctrl+c in the middle, with a run per token so there is one
    mov ecx, 1
    mov edx, 1
    xor r8d, r8d
    call gc_open
    sub rsp, 48
    xor ecx, ecx
    xor edx, edx
    lea r8, [stopper]
    xor r9d, r9d
    mov qword [rsp+32], 0
    mov qword [rsp+40], 0
    call CreateThread
    mov rcx, rax
    call CloseHandle
    add rsp, 48
    mov rcx, [htok]
    mov edx, TT
    xor r8d, r8d
    call gc_feed
    mov dword [stop_flag], 0
    mov rbx, [eng+EN_POS]
    test eax, eax
    jnz .late
    dec rbx
    cmp rbx, TT - 2
.late:
    check b, "stopped between two runs: says so"
    mov rbx, [eng+EN_POS]
    mov rcx, [htok]
    lea rcx, [rcx+rbx*2]
    mov edx, TT
    sub rdx, rbx
    mov r8d, 1
    call gc_feed
    xor ecx, ecx
    mov edx, TT - 1
    xor r8d, r8d
    mov r9, [want]
    call one
    same "and goes on from there: the same bits"
    call gc_close
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
stopper:
    sub rsp, 40
    mov ecx, 5
    call Sleep
    mov dword [stop_flag], 1
    xor eax, eax
    add rsp, 40
    ret

; ---- the batch

; rcx -> hash, rdx = logits: all of them go in it
mixin:
    mov rax, [rcx]
    mov r9, 0x100000001b3
    xor r8d, r8d
.l:
    mov r10d, [rdx+r8*4]
    xor rax, r10
    imul rax, r9
    rol rax, 23
    inc r8d
    cmp r8d, VV
    jb .l
    mov [rcx], rax
    ret

; rcx = a conversation of the batch, rdx = its logits
see:
    mov rax, [rcx+CV_TAG]
    lea rcx, [gh]
    lea rcx, [rcx+rax*8]
    jmp mixin

; a random conversation for every place in the list. of every six the first three have the
; same prompt
deal:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    xor ebx, ebx
.c:
    lea rcx, [rng]
    call rng_next
    mov rsi, rax
    lea rcx, [rng]
    call rng_next
    mov rdi, rax
    mov eax, ebx                ; same as the one before?
    xor edx, edx
    mov ecx, 6
    div ecx
    dec edx
    cmp edx, 2
    jae .new
    lea rdx, [pp_]
    mov rax, [rdx+rbx*8-8]
    mov [rdx+rbx*8], rax
    lea rdx, [pl_]
    mov eax, [rdx+rbx*4-4]
    mov [rdx+rbx*4], eax
    lea rdx, [pm_]
    mov eax, [rdx+rbx*4-4]
    mov [rdx+rbx*4], eax
    jmp .seed
.new:
    mov eax, esi                ; from some conversation's tokens
    and eax, 1
    imul eax, eax, (TT + 1) * 2
    mov ecx, esi
    shr ecx, 8
    and ecx, 63
    lea rax, [rax+rcx*2]
    add rax, [htok]
    lea rdx, [pp_]
    mov [rdx+rbx*8], rax
    ; lengths around the pages' ends, or any
    mov ecx, esi
    shr ecx, 16
    test ecx, 1
    jz .any
    shr ecx, 1
    and ecx, 7
    lea rdx, [lens]
    mov ecx, [rdx+rcx*4]
    jmp .len
.any:
    shr ecx, 1
    and ecx, 127
    inc ecx
.len:
    ; two whole pages and one more token: the ones that share this have nothing left to read,
    ; but they can't write before the first one is through
    mov eax, 129
    test ebx, ebx
    cmovz ecx, eax
    and edi, 63
    cmp ebx, 3                  ; and one that runs into the end of the context
    jne .lim
    mov ecx, 240
    mov edi, 99
.lim:
    lea rdx, [pl_]
    mov [rdx+rbx*4], ecx
    lea eax, [rdi+1]
    lea rdx, [pm_]
    mov [rdx+rbx*4], eax
.seed:
    imul rcx, rbx, RNG_SIZE
    lea rdx, [crng]
    add rcx, rdx
    mov rdx, rbx
    call rng_seed
    inc ebx
    cmp ebx, NVV
    jb .c
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = one of the first NV, by itself: gc_feed, gc_step and the sampler, the way pick does it
alone:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32 + RNG_SIZE
    mov ebx, ecx
    imul rsi, rbx, RNG_SIZE
    lea rdx, [crng]
    add rsi, rdx
    lea rdi, [rsp+32]
    mov ecx, RNG_SIZE
    rep movsb
    imul r12, rbx, (TT + 8) * 2
    lea rdx, [xt]
    add r12, rdx
    xor esi, esi                ; tokens
    xor r13d, r13d              ; cut
    lea rax, [xh]
    mov qword [rax+rbx*8], 0
    mov qword [eng+EN_POS], 0
    lea rax, [pp_]
    mov rcx, [rax+rbx*8]
    lea rax, [pl_]
    mov edx, [rax+rbx*4]
    mov r8d, 1
    call gc_feed
.g:
    lea rcx, [xh]
    lea rcx, [rcx+rbx*8]
    mov rdx, [eng+EN_LOGITS]
    call mixin
    mov edx, 64
    cmp esi, edx
    cmovb edx, esi
    mov eax, esi
    sub eax, edx
    lea rcx, [r12+rax*2]
    mov r8, [eng+EN_LOGITS]
    call pen_from
    lea rcx, [rsp+32]
    mov rdx, [eng+EN_LOGITS]
    mov r8, [probs]
    call samp_from
    cmp eax, SPEC
    jae .end
    lea rdx, [pm_]
    cmp esi, [rdx+rbx*4]
    jae .cut
    mov [r12+rsi*2], ax
    inc esi
    cmp qword [eng+EN_POS], TT
    jae .cut
    mov ecx, eax
    mov edx, 1
    call gc_step
    jmp .g
.cut:
    mov r13d, 1
.end:
    lea rax, [xn]
    mov [rax+rbx*4], esi
    lea rax, [xc]
    mov [rax+rbx*4], r13d
    add rsp, 32 + RNG_SIZE
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; gb_done: is it what it was alone?
over:
    push rsi
    push rdi
    mov rax, [rcx+CV_TAG]
    lea rdx, [cvof]
    mov qword [rdx+rax*8], 0
    cmp rax, NV
    jae .out
    cmp qword [nadd], NV        ; not in the long run
    jne .out
    inc qword [checked]
    lea rdx, [xn]
    mov r8d, [rdx+rax*4]
    cmp r8, [rcx+CV_LEN]
    jne .bad
    lea rdx, [xc]
    mov edx, [rdx+rax*4]
    cmp edx, [rcx+CV_CUT]
    jne .bad
    lea rdx, [xh]
    mov r9, [rdx+rax*8]
    lea rdx, [gh]
    cmp r9, [rdx+rax*8]
    jne .bad
    imul rsi, rax, (TT + 8) * 2
    lea rdx, [xt]
    add rsi, rdx
    mov rdi, [rcx+CV_TOKS]
    mov rdx, [rcx+CV_START]
    lea rdi, [rdi+rdx*2]
    mov ecx, r8d
    cmp ecx, ecx                ; an empty one is the same too
    repe cmpsw
    je .out
.bad:
    inc qword [bad]
.out:
    pop rdi
    pop rsi
    ret

; the first [nadd] of the list through the batch that's open
many:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    lea rdi, [gh]
    xor eax, eax
    mov ecx, NVV
    rep stosq
    mov [checked], rax
    lea rax, [over]
    mov [gb_done], rax
    lea rax, [see]
    mov [gb_see], rax
    xor ebx, ebx
.add:
    cmp rbx, [nadd]
    jae .run
    imul rsi, rbx, RNG_SIZE
    lea rax, [crng]
    add rsi, rax
    ; is one of its kind there? (the others with this prompt are the one or two before)
    mov eax, ebx
    xor edx, edx
    mov ecx, 6
    div ecx
    cmp edx, 3
    jae .new
    mov edi, edx
.sib:
    test edi, edi
    jz .new
    mov rax, rbx
    sub rax, rdi
    dec edi
    lea rdx, [cvof]
    mov rcx, [rdx+rax*8]
    test rcx, rcx
    jz .sib
    mov rdx, rsi
    call gb_share
    jmp .in
.new:
    lea rax, [pp_]
    mov rcx, [rax+rbx*8]
    lea rax, [pl_]
    mov edx, [rax+rbx*4]
    lea rax, [pm_]
    mov r8d, [rax+rbx*4]
    mov r9, rsi
    mov qword [rsp+32], 0
    call gb_add
.in:
    test rax, rax
    jz .run
    mov [rax+CV_TAG], rbx
    lea rdx, [cvof]
    mov [rdx+rbx*8], rax
    inc ebx
    jmp .add
.run:
    call gb_run
    test eax, eax
    jnz .add
    ; everything given back?
    cmp rbx, [nadd]
    jne .bad
    cmp qword [gb_live], 0
    jne .bad
    mov rax, [gb_free]
    cmp rax, [gc_npg]
    jne .bad
    mov rdx, [gb_refs]
.ref:
    cmp dword [rdx+rax*4-4], 0
    jne .bad
    dec rax
    jnz .ref
    jmp .out
.bad:
    add qword [bad], 1000
.out:
    mov qword [gb_see], 0
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; the first three of the list, each one sharing from the one before it
chain:
    push rbx
    push rsi
    sub rsp, 40
    lea rax, [over]
    mov [gb_done], rax
    lea rax, [see]
    mov [gb_see], rax
    lea rax, [gh]
    xor edx, edx
    mov [rax], rdx
    mov [rax+8], rdx
    mov [rax+16], rdx
    mov [checked], rdx
    mov rcx, [pp_]
    mov edx, [pl_]
    mov r8d, [pm_]
    lea r9, [crng]
    mov qword [rsp+32], 0
    call gb_add
    mov qword [rax+CV_TAG], 0
    mov rbx, rax
    mov rcx, rax
    lea rdx, [crng+RNG_SIZE]
    call gb_share
    mov qword [rax+CV_TAG], 1
    mov rcx, rax
    lea rdx, [crng+RNG_SIZE*2]
    call gb_share
    mov qword [rax+CV_TAG], 2
.run:
    call gb_run
    test eax, eax
    jnz .run
    mov rax, [gb_free]
    cmp rax, [gc_npg]
    jne .bad
    cmp qword [checked], 3
    je .out
.bad:
    inc qword [bad]
.out:
    mov qword [gb_see], 0
    add rsp, 40
    pop rsi
    pop rbx
    ret

t_batch:
    push rbx
    sub rsp, 32
    mov dword [gb_special], SPEC
    mov ecx, RB
    call mem_alloc
    mov [probs], rax
    movsd xmm0, [c_temp]
    movsd [samp_temp], xmm0
    movsd xmm0, [c_topp]
    movsd [samp_topp], xmm0
    movsd xmm0, [c_rep]
    movsd [samp_rep], xmm0
    call deal
    call .alone
    mov qword [nadd], NV
    mov ecx, 48
    mov edx, 100
    mov r8d, 110                ; pages for about half of them, so some have to wait
    call gb_open
    call many
    cmp qword [checked], NV
    je .n1
    inc qword [bad]
.n1:
    same "60 conversations, 48 at once: tokens and logits as each one alone"
    mov qword [nadd], NVV
    call many
    same "500 more: every page came back"
    call gb_close

    mov qword [nadd], NV
    mov ecx, 1
    mov edx, 7
    xor r8d, r8d
    call gb_open
    call many
    same "one at a time, 7 prompt tokens a run: the same again"
    call gb_close

    ; a reply shared from one that's itself still waiting for the prompt. 129 tokens of it,
    ; so it has one to read and would write right away
    mov ecx, 3
    mov edx, 7
    xor r8d, r8d
    call gb_open
    call chain
    same "a sharer of a sharer that's still waiting waits too"
    call gb_close

    ; naive kernels give other bits, but they have to agree with themselves too
    xorpd xmm0, xmm0
    movsd [samp_temp], xmm0
    mov dword [gc_fast], 0
    call .alone
    mov ecx, 13
    mov edx, 9
    xor r8d, r8d
    call gb_open
    call many
    same "13 at once, 9 prompt tokens a run, temperature 0, naive kernels"
    call gb_close
    mov dword [gc_fast], 1
    add rsp, 32
    pop rbx
    ret
.alone:
    push rbx
    sub rsp, 32
    mov ecx, 1
    mov edx, TT
    xor r8d, r8d
    call gc_open
    xor ebx, ebx
.a:
    mov ecx, ebx
    call alone
    inc ebx
    cmp ebx, NV
    jb .a
    call gc_close
    add rsp, 32
    pop rbx
    ret

; the next message for kept conversation ecx, made up from which one and which turn it is.
; rax = its tokens, edx = how many
say_:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rax, [kt]
    mov edi, [rax+rcx*4]
    mov ebx, ecx
    lea rsi, [kmsg]
    mov word [rsi], SPEC + TOK_USER - SPECIAL0
    imul ecx, ecx, 7
    lea ecx, [rcx+rdi*8+5]
    imul edx, edi, 5
    add ecx, edx
    and ecx, 31
    add ecx, 3                  ; words
    xor edx, edx
.w:
    imul eax, edx, 37
    imul r8d, ebx, 101
    add eax, r8d
    imul r8d, edi, 59
    add eax, r8d
    and eax, 255
    inc edx
    mov [rsi+rdx*2], ax
    cmp edx, ecx
    jb .w
    mov word [rsi+rdx*2+2], SPEC + TOK_END - SPECIAL0
    mov word [rsi+rdx*2+4], SPEC + TOK_ASSIST - SPECIAL0
    add edx, 3
    mov rax, rsi
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

ksee:
    mov rax, [rcx+CV_TAG]
    lea rcx, [kh]
    lea rcx, [rcx+rax*8]
    jmp mixin

; gb_done for the kept ones: the next turn, or that was it
kover:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov rsi, [rbx+CV_TAG]
    lea rax, [kt]
    inc dword [rax+rsi*4]
    cmp dword [rax+rsi*4], NTU
    jae .last
    mov rdi, [rbx+CV_N]
    mov ecx, esi
    call say_
    mov rcx, rbx
    mov r8d, edx
    mov rdx, rax
    mov r9d, 40
    call gb_more
    test eax, eax
    jnz .in
    inc qword [bad]
.in:
    cmp [rbx+CV_N], rdi
    ja .out
    inc qword [ktrim]
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.last:
    mov rcx, rbx
    call gb_drop
    jmp .out

; the kept conversations, as many at once as the batch that's open has room for
kept:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    lea rax, [kover]
    mov [gb_done], rax
    lea rax, [ksee]
    mov [gb_see], rax
    lea rdi, [kt]
    xor eax, eax
    mov ecx, NK
    rep stosd
    lea rdi, [kh]
    mov ecx, NK
    rep stosq
    mov [ktrim], rax
    xor ebx, ebx
.add:
    cmp ebx, NK
    jae .run
    lea rcx, [krng]
    imul rdx, rbx, RNG_SIZE
    add rcx, rdx
    mov rsi, rcx
    lea edx, [rbx+77]
    call rng_seed
    mov ecx, ebx
    call say_
    mov word [rax-2], SPEC      ; <|bos|>
    lea rcx, [rax-2]
    lea edx, [rdx+1]
    mov r8d, 40
    mov r9, rsi
    mov qword [rsp+32], 1
    call gb_add
    test rax, rax
    jz .run
    mov [rax+CV_TAG], rbx
    inc ebx
    jmp .add
.run:
    call gb_run
    test eax, eax
    jnz .add
    mov rax, [gb_free]
    cmp rax, [gc_npg]
    je .out
    inc qword [bad]
.out:
    mov qword [gb_see], 0
    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret

; T = 256 and a reply limit over 64, so 64 are kept free: from <|user|> to <|assistant|> a message can be
; 138 tokens, the same as in bin\chat
toolong:
    push rbx
    push rsi
    sub rsp, 40
    xor eax, eax
    mov [gb_done], rax
    mov ecx, 1
    mov edx, 64
    xor r8d, r8d
    call gb_open
    mov rcx, [htok]
    mov edx, 10
    mov r8d, 4
    lea r9, [crng]
    mov qword [rsp+32], 1
    call gb_add
    mov rbx, rax
    call .run
    mov rsi, [rbx+CV_N]
    mov rcx, rbx
    mov rdx, [htok]
    mov r8d, 139                ; one over
    mov r9d, 100
    call gb_more
    cmp eax, GB_LONG
    jne .bad
    mov rcx, rbx
    mov rdx, [htok]
    mov r8d, 400                ; and more than the context
    mov r9d, 100
    call gb_more
    cmp eax, GB_LONG
    jne .bad
    cmp dword [rbx+CV_STATE], CV_IDLE
    jne .bad
    cmp [rbx+CV_N], rsi
    jne .bad
    cmp qword [rbx+CV_LIMIT], 4
    jne .bad
    mov rcx, rbx
    mov rdx, [htok]
    mov r8d, 138
    mov r9d, 100
    call gb_more
    cmp eax, 1
    jne .bad
    call .run
    lea rax, [rsi+138]
    cmp [rbx+CV_START], rax
    je .drop
.bad:
    inc qword [bad]
.drop:
    mov rcx, rbx
    call gb_drop
    mov rax, [gb_free]
    cmp rax, [gc_npg]
    je .out
    inc qword [bad]
.out:
    call gb_close
    add rsp, 40
    pop rsi
    pop rbx
    ret
.run:
    sub rsp, 40
.r:
    call gb_run
    test eax, eax
    jnz .r
    add rsp, 40
    ret

t_keep:
    push rsi
    push rdi
    sub rsp, 40
    movsd xmm0, [c_temp]
    movsd [samp_temp], xmm0
    mov ecx, 1
    mov edx, 256
    xor r8d, r8d
    call gb_open
    call kept
    call gb_close
    lea rsi, [kh]
    lea rdi, [kref]
    mov ecx, NK
    rep movsq
    cmp qword [ktrim], NK       ; that has to be in it, or it's no test
    jae .t
    inc qword [bad]
.t:
    mov ecx, NK
    mov edx, 30
    xor r8d, r8d
    call gb_open
    call kept
    call gb_close
    lea rcx, [kh]
    lea rdx, [kref]
    mov r8d, NK * 2
    call diff
    same "5 kept for 12 turns, through full contexts, together and alone: the same logits"
    call toolong
    same "a message over chat's cap is refused as GB_LONG and changes nothing"
    mov dword [gb_special], SPECIAL0
    add rsp, 40
    pop rdi
    pop rsi
    ret

; ecx = QT_Q8 or QT_Q4, rdx = name. a file like that, and the f32 weights the card gets
; from it against what the cpu's matvec makes of it: W times (0 .. 1 .. 0) is a column
t_quant:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 80
    mov [rsp+64], rcx
    mov [rsp+72], rdx
    xorpd xmm0, xmm0
    movsd [rsp+48], xmm0        ; worst's two
    movsd [rsp+56], xmm0
    mov rcx, [np]
    lea rcx, [rcx*4+MF_SIZE]
    call mem_alloc
    mov [qf], rax
    mov rdi, rax
    mov rsi, [hp]
    mov ecx, MF_SIZE
    rep movsb                   ; rsi, rdi: on to the first tensor
    mov rcx, [rsp+64]
    mov [rax+MF_QT], rcx
    ; E, then the layers' four each
    mov ebx, VV
    mov r12d, 256
    call .mat
    cmp qword [untied], 0
    je .oneT
    mov rax, rdi
    mov rcx, [qf]
    sub rax, rcx
    mov [rcx+MF_U], rax
    mov ebx, VV
    mov r12d, 256
    call .mat
.oneT:
    mov r14d, 2
.l:
    mov ebx, 512
    mov r12d, 256
    call .mat
    mov ebx, 256
    mov r12d, 256
    call .mat
    mov ebx, 768
    mov r12d, 256
    call .mat
    mov ebx, 256
    mov r12d, 384
    call .mat
    dec r14d
    jnz .l
    mov ecx, 5 * 256
    rep movsd
    mov rcx, [qf]
    mov rdx, rdi
    sub rdx, rcx
    call load

    mov dword [gc_f32], 1
    mov ecx, 1
    mov edx, 16
    xor r8d, r8d
    call gc_open
    mov rcx, [mdl+MD_NDEC]
    shl rcx, 2
    call mem_alloc
    mov rdi, rax
    mov rcx, rax
    mov rdx, [gc_w]
    mov r8, [mdl+MD_V]
    imul r8, [mdl+MD_D]
    sub r8, [mdl+MD_LOFF]
    add r8, [mdl+MD_NDEC]       ; the same without an E beside U
    shl r8, 2
    call gpu_down
    call gc_close
    mov dword [gc_f32], 0
    lea rsi, [eng+EN_U]         ; E again when tied
    xor r14d, r14d
.m:
    call .cols
    add rsi, MX_SIZE
    test r14d, r14d
    jnz .mn
    mov rsi, [eng+EN_LAYERS]    ; E isn't in there
.mn:
    inc r14d
    cmp r14d, 9
    jb .m
    cmp qword [untied], 0
    je .all
    ; and E, which has a buffer of its own then. rdi has just that much room left
    mov dword [gc_f32], 1
    mov ecx, 1
    mov edx, 16
    xor r8d, r8d
    call gc_open
    mov rcx, rdi
    mov rdx, [gc_e]
    mov r8d, VV * 256 * 4
    call gpu_down
    call gc_close
    mov dword [gc_f32], 0
    lea rsi, [eng+EN_E]
    call .cols
.all:
    lea rcx, [rsp+48]
    mov rdx, [rsp+72]
    movsd xmm1, [c_qtol]
    call within
    add rsp, 80
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rsi = the cpu's matrix, rdi = the card's copy of it, moved past. every column of the two,
; into worst's pair in the caller's frame
.cols:
    sub rsp, 40
    xor ebx, ebx                ; column
.c:
    lea rax, [x]
    mov dword [rax+rbx*4], __?float32?__(1.0)
    mov rcx, rsi
    lea rdx, [x]
    lea r8, [y]
    call mv_run
    lea rax, [x]
    mov dword [rax+rbx*4], 0
    ; that column of the card's, next to each other
    lea rdx, [tbuf2]
    lea rax, [rdi+rbx*4]
    mov r8, [rsi+MX_C]
    xor ecx, ecx
.g:
    mov r9d, [rax]
    mov [rdx+rcx*4], r9d
    lea rax, [rax+r8*4]
    inc rcx
    cmp rcx, [rsi+MX_R]
    jb .g
    lea rcx, [tbuf2]
    lea rdx, [y]
    mov r8, [rsi+MX_R]
    lea r9, [rsp+48+48]
    call worst
    inc rbx
    cmp rbx, [rsi+MX_C]
    jb .c
    mov rax, [rsi+MX_R]
    imul rax, [rsi+MX_C]
    lea rdi, [rdi+rax*4]
    add rsp, 40
    ret

; ebx x r12d floats at rsi to rdi in that type, both move on. the type is in the
; caller's frame
.mat:
    mov r15, [rsp+72]
    sub rsp, 40
    mov ecx, ebx
    mov edx, r12d
    mov r8, r15
    call mf_size
    mov [rsp+32], rax
    ; scales after the weights, on 64
    mov r13d, ebx
    imul r13d, r12d
    cmp r15d, QT_Q4
    jne .s
    shr r13d, 1
.s:
    add r13, 63
    and r13, -64
    add r13, rdi
    push rdi
    sub rsp, 40
.r:
    mov rcx, rsi
    mov edx, r12d
    mov r8, rdi
    mov r9, r13
    mov eax, r12d
    cmp r15d, QT_Q4
    je .r4
    add rdi, rax
    add r13, 4
    call q8_row
    jmp .rn
.r4:
    shr eax, 1
    add rdi, rax
    shr eax, 2                  ; 4 bytes per 32
    add r13, rax
    call q4_row_fit
.rn:
    lea rsi, [rsi+r12*4]
    dec ebx
    jnz .r
    add rsp, 40
    pop rdi
    add rdi, [rsp+32]
    add rsp, 40
    ret

section .bss
tbuf2    resd 1024
