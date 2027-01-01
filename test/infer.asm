; stage 8 test: cpu inference.
;  - int8 and int4 matrix x vector on every dot product path the cpu has: the
;    same bits on all of them, and the exact integer math done in f64 agrees
;  - exp8 against the x87's exp
;  - tokens in passes and replies in lanes against one token at a time: the same bits
;  - the embedding lookup of int8 and int4 tables against the format in model.inc
;  - a model with an output table of its own (untied, the embedding normalized): the
;    same bits every way again, the logits from that table, and the gpu's forward
;  - the whole forward pass on the cpu (f32 weights, one token at a time through
;    the kv cache) against the gpu's forward pass, on a small random model: the
;    naive f32 kernels, and the fast bf16 ones the trainer uses
; uses: gpu\cuda gpu\kernels model\model chat\quant chat\kernels chat\engine
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "chat/model.inc"
%include "test/check.inc"

extern embed

R   equ 256                     ; test matrix
C   equ 768
TT  equ 64                      ; the small model's context
BCTX equ 64                      ; the other small model, all on the cpu (bhead has the rest)
BV  equ 512
KVB equ 2 * BCTX * 128 * 4        ; bytes of k in its cache, and of v
LSTEPS equ 10
ED  equ 256                     ; embedding width and rows of the lookup test
EV  equ 64

section .rdata
align 8
c_w      dq 0.05
c_tol    dq 1e-5
c_etol   dq 3e-7
c_ftol   dq 1e-4
c_q8tol  dq 0.02
c_q4tol  dq 0.15
c_half   dq 0.5
c_step   dq 0.37
c_start  dq -20.0
c_end    dq 20.0
c_big    dq 8.0
c_nw     dq 0.3
c_one    dq 1.0
; fresh weights this small hardly use attention: the scores are all near 0, so flash
; attention's scale could be anything. t_fast turns q, k and v up first. mean |diff| over
; mean |logit| is then 0.63% (bf16 rounding, the cpu is f32), 3.7% with the scale at
; 0.95x, 14% at 0.8x and 49% at 0
c_attq   dq 3.0
c_btol   dq 0.015
c_bltol  dq 0.001               ; loss, nats per token
m_emb8   db "q8 embedding rows = byte * the row's scale (wrong values)", 0
m_emb4   db "q4 embedding rows = (nibble - 8) * the group's scale (wrong values)", 0
m_fast   db "cpu forward = gpu fast (bf16, flash), mean |diff| / mean |logit|", 0
m_floss  db "and the loss on the same rows, |cpu - gpu| per token", 0
tinypath db "scratch\tiny.mnm", 0
loudpath db "scratch\tinyf.mnm", 0
m_same8  db "q8 matvec: every dot product path gives the same bits", 0
m_same4  db "q4 matvec: every dot product path gives the same bits", 0
m_ref8   db "q8 matvec = the same integer math in f64 (max rel diff)", 0
m_ref4   db "q4 matvec = the same integer math in f64 (max rel diff)", 0
m_err8   db "q8 against the f32 product (quantization error, relative)", 0
m_err4   db "q4 against the f32 product (quantization error, relative)", 0
m_ref4f  db "q4, fitted scales: = the same integer math in f64 (max rel diff)", 0
m_err4f  db "q4, fitted scales: against the f32 product (relative)", 0
m_sse4f  db "q4, fitted scales: squared weight error / max/7's", 0
m_exp    db "exp8 against x87 exp, -20..20 (max rel err)", 0
m_bf     db "f32: passes and lanes = one token at a time, the same bits", 0
m_b8     db "q8: passes and lanes = one token at a time, on every path", 0
m_b4     db "q4: passes and lanes = one token at a time, on every path", 0
align 8
m_b      dq m_bf, m_b8, m_b4
m_uf     db "untied f32: passes and lanes = one token at a time", 0
m_u8     db "untied q8: the same on every path", 0
m_u4     db "untied q4: the same on every path", 0
m_u      dq m_uf, m_u8, m_u4
m_tab    db "untied: the logits are the second table's, to the bit", 0
bhead    dq MF_MAGIC_V, 2, 256, 4, 2, 64, 384, BV, BCTX
         dq 10000.0
%define BLAYERS 512, 256, 256, 256, 768, 256, 256, 384
bshape   dd BV, 256, BLAYERS, BLAYERS, 0         ; E, then the layers, rows x cols
bshapeu  dd BV, 256, BV, 256, BLAYERS, BLAYERS, 0   ; and U
bsizes   dd 2, 3, 5, 8, 31, 32, 0
m_fwd    db "cpu forward (f32, kv cache) = gpu forward, max |diff| / max |logit|", 0
m_fwdu   db "untied with embed_norm: cpu = gpu forward, max |diff| / max |logit|", 0
tinyupath db "scratch\tinyu.mnm", 0

section .data
bpath    db "scratch\tinyb0.mnm", 0

section .bss
alignb 32
rng      resb RNG_SIZE
w        resq 1                 ; f32 [R][C]
x        resq 1                 ; f32 [C]
y        resq 3                 ; one result per path
yref     resq 1
yf       resq 1                 ; the f32 product
q8m      resb MX_SIZE
q4m      resb MX_SIZE
q8buf    resq 1
q4buf    resq 1
q4fm     resb MX_SIZE
q4fbuf   resq 1
sse4     resq 1
xq       resb C
xs       resd C / 32
paths    resq 1                 ; how many paths this cpu has (1..3)
tbuf8    resd 8
mb       resb MB_SIZE
hp       resq 1                 ; host params / logits
htok     resq 1
glog     resq 1
diffs    resq 1                 ; places where the bits weren't the same
blog     resq 1                 ; logits one token at a time, [BCTX][BV]
llog     resq 1                 ; and the lanes', [3][LSTEPS][BV]
kvold    resq 1
bsum     resq 1
untied   resq 1                 ; the model the tests make has a U
ulog     resd BV
bsums    resq 2                 ; the loss over all targets, over the marked ones
bcnts    resq 2
bmx      resb MX_SIZE
brow     resd 1024
lwho     resd 3
lnew     resd 3
btok     resw BCTX + 1
etab     resb EV * ED
escale   resd EV * ED / 32
erow     resd ED
ewant    resd ED
flogits  resq 1                 ; the fast kernels' logits, 2 rows of TT
closs    resq 1
gloss    resq 1

section .text

global start
start:
    sub rsp, 40
    call lib_init
    xor ecx, ecx
    call pool_init
    lea rcx, [rng]
    mov edx, 17
    call rng_seed
    call kern_pick
    say "  cpu dot product path: "
    call kern_name
    mov rcx, rax
    call print_z
    say 13, 10
    ; paths to compare: avx2 always, then whatever else the cpu has
    mov qword [paths], 1
    test dword [cpu_feat], F_AVXVNNI
    jz .p
    mov qword [paths], 2
    test dword [cpu_feat], F_VNNIINT8
    jz .p
    mov qword [paths], 3
.p:
    call t_matvec
    call t_exp
    call t_batch
    call t_embed
    call gpu_init
    call t_forward
    call t_fast
    mov qword [untied], 1
    call t_forward
    jmp t_done

; ---- matrix x vector
t_matvec:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov ecx, R * C * 4
    call mem_alloc
    mov [w], rax
    mov ecx, C * 4
    call mem_alloc
    mov [x], rax
    xor ebx, ebx
.y:
    mov ecx, R * 4
    call mem_alloc
    lea rcx, [y]
    mov [rcx+rbx*8], rax
    inc ebx
    cmp ebx, 3
    jb .y
    mov ecx, R * 8
    call mem_alloc
    mov [yref], rax
    mov ecx, R * 8
    call mem_alloc
    mov [yf], rax
    ; weights normal * 0.05, x normal with a few big values (like real activations)
    xor ebx, ebx
.wf:
    lea rcx, [rng]
    call rng_normal
    mulsd xmm0, [c_w]
    cvtsd2ss xmm0, xmm0
    mov rax, [w]
    movss [rax+rbx*4], xmm0
    inc ebx
    cmp ebx, R * C
    jb .wf
    xor ebx, ebx
.xf:
    lea rcx, [rng]
    call rng_normal
    test ebx, 63
    jnz .xs
    mulsd xmm0, [c_big]         ; every 64th one is 8x bigger
.xs:
    cvtsd2ss xmm0, xmm0
    mov rax, [x]
    movss [rax+rbx*4], xmm0
    inc ebx
    cmp ebx, C
    jb .xf
    ; the f32 product, in f64
    xor ebx, ebx
.f:
    xorpd xmm0, xmm0
    xor ecx, ecx
.fk:
    mov rax, [w]
    imul edx, ebx, C
    add edx, ecx
    cvtss2sd xmm1, [rax+rdx*4]
    mov rax, [x]
    cvtss2sd xmm2, [rax+rcx*4]
    mulsd xmm1, xmm2
    addsd xmm0, xmm1
    inc ecx
    cmp ecx, C
    jb .fk
    mov rax, [yf]
    movsd [rax+rbx*8], xmm0
    inc ebx
    cmp ebx, R
    jb .f

    ; quantize the matrix both ways
    mov ecx, R
    mov edx, C
    mov r8d, QT_Q8
    call mf_size
    mov rcx, rax
    call mem_alloc
    mov [q8buf], rax
    lea rdi, [q8m]
    mov rsi, rax
    mov ecx, R
    mov edx, C
    mov r8d, QT_Q8
    call eng_mx
    mov ecx, R
    mov edx, C
    mov r8d, QT_Q4
    call mf_size
    mov rcx, rax
    call mem_alloc
    mov [q4buf], rax
    lea rdi, [q4m]
    mov rsi, rax
    mov ecx, R
    mov edx, C
    mov r8d, QT_Q4
    call eng_mx
    mov ecx, R
    mov edx, C
    mov r8d, QT_Q4
    call mf_size
    mov rcx, rax
    call mem_alloc
    mov [q4fbuf], rax
    lea rdi, [q4fm]
    mov rsi, rax
    mov ecx, R
    mov edx, C
    mov r8d, QT_Q4
    call eng_mx
    xor ebx, ebx
.qr:
    imul ecx, ebx, C
    shl rcx, 2
    add rcx, [w]
    mov edx, C
    imul r8d, ebx, C
    add r8, [q8m+MX_Q]
    mov r9, [q8m+MX_S]
    lea r9, [r9+rbx*4]
    call q8_row
    imul ecx, ebx, C
    shl rcx, 2
    add rcx, [w]
    mov edx, C
    imul r8d, ebx, C / 2
    add r8, [q4m+MX_Q]
    imul r9d, ebx, C / 32 * 4
    add r9, [q4m+MX_S]
    call q4_row
    imul ecx, ebx, C
    shl rcx, 2
    add rcx, [w]
    mov edx, C
    imul r8d, ebx, C / 2
    add r8, [q4fm+MX_Q]
    imul r9d, ebx, C / 32 * 4
    add r9, [q4fm+MX_S]
    call q4_row_fit
    inc ebx
    cmp ebx, R
    jb .qr

    ; the activation quantization every path uses
    mov rcx, [x]
    mov edx, C
    lea r8, [xq]
    lea r9, [xs]
    call qx_vec

    lea rcx, [q8m]
    call allpaths
    check e, "q8 matvec: every dot product path gives the same bits"
    lea rcx, [q8m]
    call exact
    lea rdx, [m_ref8]
    lea r8, [c_tol]
    call cmpref
    lea r8, [c_q8tol]
    lea rdx, [m_err8]
    call cmpf32
    lea rcx, [q4m]
    call allpaths
    check e, "q4 matvec: every dot product path gives the same bits"
    lea rcx, [q4m]
    call exact
    lea rdx, [m_ref4]
    lea r8, [c_tol]
    call cmpref
    lea r8, [c_q4tol]
    lea rdx, [m_err4]
    call cmpf32
    ; the same on the fitted scales, which also use -8 (nibble 0) and negative scales
    lea rcx, [q4fm]
    call allpaths
    check e, "q4, fitted scales: every dot product path gives the same bits"
    lea rcx, [q4fm]
    call exact
    lea rdx, [m_ref4f]
    lea r8, [c_tol]
    call cmpref
    lea r8, [c_q4tol]
    lea rdx, [m_err4f]
    call cmpf32
    mov rsi, [q4fm+MX_Q]
    xor ecx, ecx
    xor eax, eax
.n0:
    movzx edx, byte [rsi+rcx]
    test dl, 0x0f
    setz r8b
    or al, r8b
    test dl, 0xf0
    setz r8b
    or al, r8b
    inc ecx
    cmp ecx, R * C / 2
    jb .n0
    cmp al, 1
    check e, "q4, fitted scales: -8 gets used"
    lea rcx, [q4m]
    call q4sse
    movsd [sse4], xmm0
    lea rcx, [q4fm]
    call q4sse
    movapd xmm2, xmm0
    divsd xmm2, [sse4]
    xor ecx, ecx
    movsd xmm1, [sse4]
    comisd xmm1, xmm0           ; plain > fitted, so a nan fails
    seta cl
    lea rdx, [m_sse4f]
    call t_okf
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = an int4 matrix of w. xmm0 = sum of (w - its int4 value)^2, in f64
q4sse:
    push rbx
    push rsi
    push rdi
    mov rsi, [rcx+MX_Q]
    mov rdi, [rcx+MX_S]
    mov r8, [w]
    xorpd xmm0, xmm0
    xor ebx, ebx
.g:
    cmp ebx, R * C / 32
    jae .r
    movss xmm1, [rdi+rbx*4]
    cvtss2sd xmm1, xmm1
    xor ecx, ecx
.e:
    mov eax, ecx
    and eax, 15
    movzx edx, byte [rsi+rax]
    cmp ecx, 16
    jb .lo
    shr edx, 4
.lo:
    and edx, 15
    sub edx, 8
    cvtsi2sd xmm2, edx
    mulsd xmm2, xmm1
    mov eax, ebx
    shl eax, 5
    add eax, ecx
    cvtss2sd xmm3, [r8+rax*4]
    subsd xmm3, xmm2
    mulsd xmm3, xmm3
    addsd xmm0, xmm3
    inc ecx
    cmp ecx, 32
    jb .e
    add rsi, 16
    inc ebx
    jmp .g
.r:
    pop rdi
    pop rsi
    pop rbx
    ret
; rcx = matrix. mv_run on every path into y[path], zf set if they all match path 0
allpaths:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    xor ebx, ebx
.p:
    cmp rbx, [paths]
    jae .cmp
    mov ecx, ebx
    call kern_set
    mov rcx, rsi
    mov rdx, [x]
    lea rax, [y]
    mov r8, [rax+rbx*8]
    call mv_run
    inc ebx
    jmp .p
.cmp:
    call kern_pick              ; back to the normal one
    mov ebx, 1
.c:
    cmp rbx, [paths]
    jae .same
    mov rsi, [y]
    lea rax, [y]
    mov rdi, [rax+rbx*8]
    mov ecx, R * 4
    repe cmpsb
    jne .out
    inc ebx
    jmp .c
.same:
    xor eax, eax                ; zf
.out:
    lea rsp, [rsp+32]           ; add would change zf
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = matrix. yref = the same integer dot products and scales, in f64
exact:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    mov rsi, rcx
    xor ebx, ebx                ; row
.r:
    cmp ebx, R
    jae .done
    xorpd xmm0, xmm0
    xor r12d, r12d              ; group
.g:
    xor r13d, r13d              ; int dot
    xor ecx, ecx
.j:
    ; weight j of the group, as a signed int
    cmp qword [rsi+MX_T], QT_Q4
    je .w4
    imul eax, ebx, C
    mov edx, r12d
    shl edx, 5
    add eax, edx                ; + group * 32
    add eax, ecx
    mov rdx, [rsi+MX_Q]
    movsx eax, byte [rdx+rax]
    jmp .have
.w4:
    imul eax, ebx, C / 2
    mov edx, r12d
    shl edx, 4
    add eax, edx                ; + group * 16
    mov edx, ecx
    and edx, 15
    add eax, edx
    mov rdx, [rsi+MX_Q]
    movzx eax, byte [rdx+rax]
    cmp ecx, 16
    jb .lo
    shr eax, 4
.lo:
    and eax, 15
    sub eax, 8
.have:
    mov edx, r12d
    shl edx, 5
    add edx, ecx
    lea rdi, [xq]
    movsx edx, byte [rdi+rdx]
    imul eax, edx
    add r13d, eax
    inc ecx
    cmp ecx, 32
    jb .j
    cvtsi2sd xmm1, r13d
    lea rdi, [xs]
    cvtss2sd xmm2, [rdi+r12*4]
    mulsd xmm1, xmm2
    cmp qword [rsi+MX_T], QT_Q4
    jne .acc
    imul eax, ebx, C / 32
    add eax, r12d
    mov rdx, [rsi+MX_S]
    cvtss2sd xmm2, [rdx+rax*4]
    mulsd xmm1, xmm2
.acc:
    addsd xmm0, xmm1
    inc r12d
    cmp r12d, C / 32
    jb .g
    cmp qword [rsi+MX_T], QT_Q8
    jne .st
    mov rdx, [rsi+MX_S]
    cvtss2sd xmm2, [rdx+rbx*4]
    mulsd xmm0, xmm2
.st:
    mov rax, [yref]
    movsd [rax+rbx*8], xmm0
    inc ebx
    jmp .r
.done:
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rdx = name, r8 = tolerance. max |y[0] - yref| / max |yref|
cmpref:
    mov rcx, [yref]
    jmp cmpd

; rdx = name, r8 = tolerance. max |y[0] - yf| / max |yf|
cmpf32:
    mov rcx, [yf]
    ; fall through

; rcx = f64 reference [R], rdx = name, r8 = tolerance: checks y[0] against it
cmpd:
    push rbx
    sub rsp, 48
    mov rbx, [y]
    xorpd xmm3, xmm3            ; max diff
    xorpd xmm4, xmm4            ; max ref
    mov rax, 0x7fffffffffffffff
    movq xmm5, rax
    xor eax, eax
.l:
    cvtss2sd xmm0, [rbx+rax*4]
    movsd xmm1, [rcx+rax*8]
    subsd xmm0, xmm1
    andpd xmm0, xmm5
    andpd xmm1, xmm5
    ucomisd xmm3, xmm3          ; a nan stays once it's in (maxsd takes it, then drops it)
    jp .m1
    maxsd xmm3, xmm0
.m1:
    ucomisd xmm4, xmm4
    jp .m2
    maxsd xmm4, xmm1
.m2:
    inc eax
    cmp eax, R
    jb .l
    divsd xmm3, xmm4
    movsd [rsp+32], xmm3
    movsd xmm1, [r8]
    comisd xmm1, xmm3           ; tol > err, so a nan fails
    seta cl
    movzx ecx, cl
    movsd xmm2, [rsp+32]
    call t_okf
    add rsp, 48
    pop rbx
    ret

; ---- many tokens at once against eng_step, on a small random model in every format and on
; every dot product path. all of it has to be the same bits: the kv cache, the logits,
; the loss. then the same for lanes
t_batch:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    mov ecx, BCTX * BV * 4
    call mem_alloc
    mov [blog], rax
    mov ecx, 3 * LSTEPS * BV * 4
    call mem_alloc
    mov [llog], rax
    mov ecx, KVB * 2
    call mem_alloc
    mov [kvold], rax
    ; random tokens, about half of them with the mark of a training target
    xor ebx, ebx
.tk:
    lea rcx, [rng]
    call rng_next
    shr rax, 20
    and eax, 0x8000 | BV - 1
    lea rdx, [btok]
    mov [rdx+rbx*2], ax
    inc ebx
    cmp ebx, BCTX + 1
    jb .tk
.tied:
    xor r12d, r12d              ; QT_*
.type:
    mov ecx, r12d
    call bmodel
    lea rcx, [bpath]
    call eng_load
    mov qword [diffs], 0
    xor r13d, r13d              ; dot product path
.path:
    mov ecx, r13d
    call kern_set
    call plain
    cmp qword [untied], 0
    je .sizes
    test r13d, r13d
    jnz .sizes
    mov ecx, r12d
    call utable
.sizes:
    lea r14, [bsizes]
.size:
    mov eax, [r14]
    test eax, eax
    jz .lanes
    mov [eng_batch], rax
    call bwipe
    lea rcx, [btok]
    mov edx, BCTX
    mov r8d, 1
    call eng_feed
    mov rsi, [eng+EN_LOGITS]
    mov rdi, [blog]
    add rdi, (BCTX - 1) * BV * 4
    mov ecx, BV * 4
    call differ
    call kvdiffer
    ; its loss, all the targets and only the marked ones
    xor ebx, ebx
.ev:
    mov qword [bsum], 0
    lea rcx, [btok]
    lea rdx, [bsum]
    mov r8d, ebx
    call eng_eval
    lea rcx, [bcnts]
    cmp rax, [rcx+rbx*8]
    setne al
    movzx eax, al
    add [diffs], rax
    lea rcx, [bsums]
    mov rax, [rcx+rbx*8]
    cmp rax, [bsum]
    setne al
    movzx eax, al
    add [diffs], rax
    inc ebx
    cmp ebx, 2
    jb .ev
    add r14, 4
    jmp .size
.lanes:
    mov ecx, 3
    mov edx, LSTEPS
    call eng_lanes
    mov ebx, 40                 ; prompts of every length mod 4
.pl:
    mov ecx, ebx
    call lanes3
    inc ebx
    cmp ebx, 44
    jb .pl
    inc r13d
    test r12d, r12d             ; f32 has only one
    jz .checked
    cmp r13, [paths]
    jb .path
.checked:
    xor ecx, ecx
    cmp qword [diffs], 0
    sete cl
    lea rdx, [m_b]
    lea rax, [m_u]
    cmp qword [untied], 0
    cmovne rdx, rax
    mov rdx, [rdx+r12*8]
    call t_ok
    inc r12d
    cmp r12d, 3
    jb .type
    xor qword [untied], 1
    jnz .tied
    call kern_pick
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = QT_*. the last token's logits (plain has just run) against its normed x times
; the matrix that's second in the file
utable:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ebx, ecx
    mov ecx, BV
    mov edx, 256
    mov r8d, ebx
    call mf_size
    mov rsi, [eng+EN_BASE]
    lea rsi, [rsi+rax+MF_SIZE]
    lea rdi, [bmx]
    mov ecx, BV
    mov edx, 256
    mov r8d, ebx
    call eng_mx
    lea rcx, [bmx]
    mov rdx, [eng+EN_XN]
    lea r8, [ulog]
    call mv_run
    mov rsi, [eng+EN_LOGITS]
    lea rdi, [ulog]
    mov ecx, BV * 4
    repe cmpsb
    sete cl
    movzx ecx, cl
    lea rdx, [m_tab]
    call t_ok
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = QT_*. writes the model, weights normal * 0.05 and norms 1 + 0.3 n
bmodel:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r12d, ecx
    add cl, '0'
    mov rax, [untied]
    lea eax, [rax+rax*2]
    add cl, al
    mov [bpath+13], cl          ; (the last model's file is still mapped)
    mov ecx, 1 << 23
    call mem_alloc
    mov r15, rax
    mov rdi, rax
    lea rsi, [bhead]
    mov ecx, MF_QT
    rep movsb
    mov [r15+MF_QT], r12
    lea r14, [bshape]
    cmp qword [untied], 0
    je .shapes
    mov ecx, BV
    mov edx, 256
    mov r8d, r12d
    call mf_size
    add rax, MF_SIZE
    mov [r15+MF_U], rax
    mov rax, MF_MAGIC2_V
    mov [r15+MF_MAGIC], rax
    lea r14, [bshapeu]
.shapes:
    lea rsi, [r15+MF_SIZE]
.mat:
    mov ecx, [r14]
    test ecx, ecx
    jz .norms
    mov edx, [r14+4]
    lea rdi, [bmx]
    mov r8d, r12d
    call eng_mx
    mov r13, rax                ; the next one
    xor ebx, ebx
.row:
    xor esi, esi
.w:
    lea rcx, [rng]
    call rng_normal
    mulsd xmm0, [c_w]
    cvtsd2ss xmm0, xmm0
    lea rax, [brow]
    movss [rax+rsi*4], xmm0
    inc esi
    cmp rsi, [bmx+MX_C]
    jb .w
    lea rcx, [brow]
    mov rdx, [bmx+MX_C]
    mov r8, rdx
    imul r8, rbx                ; weights before this row
    mov r9, [bmx+MX_S]
    cmp r12d, QT_Q8
    je .q8
    ja .q4
    mov rsi, rcx
    mov rdi, [bmx+MX_Q]
    lea rdi, [rdi+r8*4]
    mov ecx, edx
    rep movsd
    jmp .next
.q8:
    add r8, [bmx+MX_Q]
    lea r9, [r9+rbx*4]
    call q8_row
    jmp .next
.q4:
    mov rax, r8
    shr rax, 3
    add r9, rax
    shr r8, 1
    add r8, [bmx+MX_Q]
    call q4_row
.next:
    inc ebx
    cmp rbx, [bmx+MX_R]
    jb .row
    mov rsi, r13
    add r14, 8
    jmp .mat
.norms:
    xor ebx, ebx
.n:
    lea rcx, [rng]
    call rng_normal
    mulsd xmm0, [c_nw]
    addsd xmm0, [c_one]
    cvtsd2ss xmm0, xmm0
    movss [rsi+rbx*4], xmm0
    inc ebx
    cmp ebx, 5 * 256
    jb .n
    lea rbx, [rsi+5*256*4]
    sub rbx, r15
    lea rcx, [bpath]
    call file_create
    mov rsi, rax
    mov rcx, rax
    mov rdx, r15
    mov r8, rbx
    call file_write
    mov rcx, rsi
    call file_close
    mov rcx, r15
    call mem_free
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; an empty kv cache, really empty
bwipe:
    push rdi
    sub rsp, 32
    call eng_reset
    xor eax, eax
    mov rdi, [eng+EN_KC]
    mov ecx, KVB
    rep stosb
    mov rdi, [eng+EN_VC]
    mov ecx, KVB
    rep stosb
    add rsp, 32
    pop rdi
    ret

; every token by itself: what the rest gets compared with
plain:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    call bwipe
    xorpd xmm0, xmm0
    movsd [bsums], xmm0
    movsd [bsums+8], xmm0
    mov qword [bcnts], 0
    mov qword [bcnts+8], 0
    xor ebx, ebx
.t:
    lea rax, [btok]
    movzx ecx, word [rax+rbx*2]
    and ecx, 0x7fff
    mov edx, 1
    call eng_step
    mov rsi, [eng+EN_LOGITS]
    imul rdi, rbx, BV * 4
    add rdi, [blog]
    mov ecx, BV
    rep movsd
    lea rax, [btok]
    movzx esi, word [rax+rbx*2+2]
    mov ecx, esi
    and ecx, 0x7fff
    call eng_nll
    movapd xmm1, xmm0
    addsd xmm1, [bsums]
    movsd [bsums], xmm1
    inc qword [bcnts]
    test esi, 0x8000
    jz .no
    addsd xmm0, [bsums+8]
    movsd [bsums+8], xmm0
    inc qword [bcnts+8]
.no:
    inc ebx
    cmp ebx, BCTX
    jb .t
    call kvkeep
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

kvkeep:
    push rsi
    push rdi
    mov rsi, [eng+EN_KC]
    mov rdi, [kvold]
    mov ecx, KVB
    rep movsb
    mov rsi, [eng+EN_VC]
    mov ecx, KVB
    rep movsb
    pop rdi
    pop rsi
    ret

kvdiffer:
    push rsi
    push rdi
    mov rsi, [eng+EN_KC]
    mov rdi, [kvold]
    mov ecx, KVB
    call differ
    mov rsi, [eng+EN_VC]
    mov rdi, [kvold]
    add rdi, KVB
    mov ecx, KVB
    call differ
    pop rdi
    pop rsi
    ret

; counts it if the ecx bytes at rsi and rdi aren't the same
differ:
    repe cmpsb
    setne al
    movzx eax, al
    add [diffs], rax
    ret

; ecx = tokens in the prompt. three lanes go on from it with different tokens, the last one
; stops first. then the same by hand, on the kv cache
lanes3:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rbx, rcx
    call .prompt
    xor esi, esi
.save:
    mov ecx, esi
    mov rdx, rbx
    call lane_save
    inc esi
    cmp esi, 3
    jb .save
    xor r12d, r12d              ; step
.step:
    xor esi, esi
.l:
    mov eax, LSTEPS
    sub eax, esi
    cmp r12d, eax
    jae .go
    lea rax, [lwho]
    mov [rax+rsi*4], esi
    mov ecx, esi
    call .tok
    lea rcx, [lnew]
    mov [rcx+rsi*4], eax
    inc esi
    cmp esi, 3
    jb .l
.go:
    lea rcx, [lwho]
    lea rdx, [lnew]
    mov r8, rsi
    mov r9, rbx
    call lane_step
    ; their logits, [lane][step]
    mov rdx, [eng_blog]
    xor r8d, r8d
.k:
    imul edi, r8d, LSTEPS
    add edi, r12d
    imul edi, edi, BV * 4
    add rdi, [llog]
    push rsi
    mov rsi, rdx
    mov ecx, BV
    rep movsd
    mov rdx, rsi
    pop rsi
    inc r8d
    cmp r8d, esi
    jb .k
    inc r12d
    cmp r12d, LSTEPS
    jb .step
    xor r13d, r13d              ; lane
.back:
    call .prompt
    mov ecx, r13d
    mov rdx, rbx
    call lane_back
    xor eax, 1
    add [diffs], rax
    call kvkeep
    call .prompt
    xor r12d, r12d
.hand:
    mov ecx, r13d
    call .tok
    mov ecx, eax
    mov edx, 1
    call eng_step
    mov rsi, [eng+EN_LOGITS]
    imul edi, r13d, LSTEPS
    add edi, r12d
    imul edi, edi, BV * 4
    add rdi, [llog]
    mov ecx, BV * 4
    call differ
    inc r12d
    mov eax, LSTEPS
    sub eax, r13d
    cmp r12d, eax
    jb .hand
    call kvdiffer
    inc r13d
    cmp r13d, 3
    jb .back
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; just the prompt in the cache
.prompt:
    sub rsp, 40
    call bwipe
    lea rcx, [btok]
    mov rdx, rbx
    xor r8d, r8d
    call eng_feed
    add rsp, 40
    ret
; eax = lane ecx's token at step r12
.tok:
    lea rax, [btok]
    lea rdx, [rbx+r12]
    movzx eax, word [rax+rdx*2]
    add eax, ecx
    and eax, BV - 1
    ret

; ---- exp8 over -20..20 against x87
t_exp:
    push rbx
    sub rsp, 80
    movdqu [rsp+48], xmm6       ; ours to keep (xmm7 holds exp8's result across math_exp)
    movdqu [rsp+64], xmm7
    xorpd xmm0, xmm0            ; max rel err
    movsd [rsp+32], xmm0
    movsd xmm0, [c_start]
    movsd [rsp+40], xmm0
.l:
    movsd xmm0, [rsp+40]
    comisd xmm0, [c_end]
    jae .done
    cvtsd2ss xmm1, xmm0
    vbroadcastss ymm0, xmm1
    call exp8
    vmovss [tbuf8], xmm0
    vzeroupper
    movss xmm1, [tbuf8]
    cvtsd2ss xmm0, [rsp+40]     ; the same f32 input, in f64
    cvtss2sd xmm0, xmm0
    cvtss2sd xmm7, xmm1
    call math_exp
    subsd xmm7, xmm0
    divsd xmm7, xmm0
    mov rax, 0x7fffffffffffffff
    movq xmm1, rax
    andpd xmm7, xmm1
    ucomisd xmm7, xmm7          ; maxsd would drop a nan here
    jp .keep
    maxsd xmm7, [rsp+32]
.keep:
    movsd [rsp+32], xmm7
    movsd xmm0, [rsp+40]
    addsd xmm0, [c_step]
    movsd [rsp+40], xmm0
    jmp .l
.done:
    movsd xmm2, [rsp+32]
    movsd xmm1, [c_etol]
    comisd xmm1, xmm2
    seta cl
    movzx ecx, cl
    lea rdx, [m_exp]
    call t_okf
    movdqu xmm6, [rsp+48]
    movdqu xmm7, [rsp+64]
    add rsp, 80
    pop rbx
    ret

; the int8 and int4 embedding lookup, on a table of random bytes: every code there is,
; -8 and negative scales too. it's the engine's own routine, pointed at our table
t_embed:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    xor ebx, ebx
.b:
    lea rcx, [rng]
    call rng_next
    shr rax, 24
    lea rdx, [etab]
    mov [rdx+rbx], al
    inc ebx
    cmp ebx, EV * ED
    jb .b
    xor ebx, ebx
.s:
    lea rcx, [rng]
    call rng_normal
    mulsd xmm0, [c_w]
    cvtsd2ss xmm0, xmm0
    lea rax, [escale]
    movss [rax+rbx*4], xmm0
    inc ebx
    cmp ebx, EV * ED / 32
    jb .s
    mov qword [eng+EN_D], ED
    lea rax, [etab]
    mov [eng+EN_E+MX_Q], rax
    lea rax, [escale]
    mov [eng+EN_E+MX_S], rax
    mov r12d, QT_Q8
.type:
    mov [eng+EN_QT], r12
    xor r13d, r13d              ; wrong ones
    xor ebx, ebx                ; token
.t:
    mov ecx, ebx
    lea rdx, [erow]
    call embed
    ; what it should be, the slow way
    xor esi, esi                ; element
.e:
    cmp r12d, QT_Q8
    jne .q4
    imul eax, ebx, ED
    add eax, esi
    lea rdx, [etab]
    movsx eax, byte [rdx+rax]
    lea rdx, [escale]
    mov ecx, ebx                ; a scale per row
    jmp .have
.q4:
    ; 16 bytes a group of 32: element j < 16 is the low half of byte j, j + 16 the high
    imul eax, ebx, ED / 2
    mov edx, esi
    shr edx, 5
    shl edx, 4
    add eax, edx
    mov edx, esi
    and edx, 15
    add eax, edx
    lea rdx, [etab]
    movzx eax, byte [rdx+rax]
    test esi, 16
    jz .lo
    shr eax, 4
.lo:
    and eax, 15
    sub eax, 8
    imul ecx, ebx, ED / 32
    mov edx, esi
    shr edx, 5
    add ecx, edx                ; a scale per group
    lea rdx, [escale]
.have:
    cvtsi2ss xmm0, eax
    mulss xmm0, [rdx+rcx*4]
    movd eax, xmm0
    lea rdx, [erow]
    cmp eax, [rdx+rsi*4]
    je .ok
    inc r13d
.ok:
    inc esi
    cmp esi, ED
    jb .e
    inc ebx
    cmp ebx, EV
    jb .t
    xor ecx, ecx
    test r13d, r13d
    sete cl
    lea rdx, [m_emb8]
    lea rax, [m_emb4]
    cmp r12d, QT_Q4
    cmove rdx, rax
    call t_ok
    inc r12d
    cmp r12d, QT_Q4
    jbe .type
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; t_forward's weights with attention turned up, and two rows of tokens through the kernels
; training runs (bf16, flash attention), against the cpu's logits and loss. a micro-batch's
; rows are T + 1 tokens apart, the last one is only a target
t_fast:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 64
    mov qword [mdl+MD_B], 2     ; fast wants a multiple of 128 rows
    mov qword [mdl+MD_NAIVE], 0
    mov dword [mdl_fast], 1
    mov ecx, 2
    call model_setup
    call louder
    mov rcx, [d_params]
    mov rdx, [hp]
    add rdx, MF_SIZE
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_up
    call model_cast
    mov qword [mb+MB_B], 2
    lea rcx, [mb]
    mov edx, FW_LOGITS
    call model_fwd
    mov ecx, 2 * TT * 512 * 4
    call mem_alloc
    mov [flogits], rax
    mov rcx, rax
    mov rdx, [d_logits]
    mov r8d, 2 * TT * 512 * 4
    call gpu_down

    xorpd xmm0, xmm0
    movsd [rsp+32], xmm0        ; sum of |diff|
    movsd [rsp+40], xmm0        ; and of |logit|
    movsd [closs], xmm0
    movsd [gloss], xmm0
    xor r12d, r12d              ; position in the two rows
.t:
    test r12d, TT - 1
    jnz .step
    call eng_reset
.step:
    mov rbx, r12                ; rbx = where this token is in htok
    shr rbx, 6                  ; its row, TT = 64
    add rbx, r12
    mov rax, [htok]
    movzx ecx, word [rax+rbx*2]
    mov edx, 1
    call eng_step
    mov rsi, [eng+EN_LOGITS]
    mov rdi, r12
    imul rdi, 512 * 4
    add rdi, [flogits]
    xor ecx, ecx
.v:
    cvtss2sd xmm0, [rsi+rcx*4]
    cvtss2sd xmm1, [rdi+rcx*4]
    subsd xmm0, xmm1
    mov rax, 0x7fffffffffffffff
    movq xmm2, rax
    andpd xmm0, xmm2
    andpd xmm1, xmm2
    addsd xmm0, [rsp+32]
    movsd [rsp+32], xmm0
    addsd xmm1, [rsp+40]
    movsd [rsp+40], xmm1
    inc ecx
    cmp ecx, 512
    jb .v
    ; the next token's loss, from either's logits
    mov rax, [htok]
    movzx ecx, word [rax+rbx*2+2]
    mov r13d, ecx
    call eng_nll
    addsd xmm0, [closs]
    movsd [closs], xmm0
    mov rsi, rdi
    mov rdi, [eng+EN_LOGITS]
    mov ecx, 512
    rep movsd
    mov ecx, r13d
    call eng_nll
    addsd xmm0, [gloss]
    movsd [gloss], xmm0
    inc r12d
    cmp r12d, 2 * TT
    jb .t

    movsd xmm2, [rsp+32]
    divsd xmm2, [rsp+40]
    movsd xmm1, [c_btol]
    comisd xmm1, xmm2
    seta cl
    movzx ecx, cl
    lea rdx, [m_fast]
    call t_okf
    movsd xmm2, [closs]
    subsd xmm2, [gloss]
    mov rax, 0x7fffffffffffffff
    movq xmm1, rax
    andpd xmm2, xmm1
    mov eax, 2 * TT
    cvtsi2sd xmm1, eax
    divsd xmm2, xmm1
    movsd xmm1, [c_bltol]
    comisd xmm1, xmm2
    seta cl
    movzx ecx, cl
    lea rdx, [m_floss]
    call t_okf
    add rsp, 64
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; scales every layer's qkv matrix in the host copy, and loads that into the engine
louder:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rbx, [hp]
    add rbx, MF_SIZE
    mov rsi, [mdl+MD_V]
    imul rsi, [mdl+MD_D]        ; past the embedding
    mov r12, [mdl+MD_L]
.layer:
    mov rdi, [mdl+MD_QKV]
    imul rdi, [mdl+MD_D]
    add rdi, rsi
    movsd xmm1, [c_attq]
    cvtsd2ss xmm1, xmm1
.q:
    movss xmm0, [rbx+rsi*4]
    mulss xmm0, xmm1
    movss [rbx+rsi*4], xmm0
    inc rsi
    cmp rsi, rdi
    jb .q
    mov rax, [mdl+MD_F]
    lea rax, [rax+rax*2]        ; both ffn matrices
    add rax, [mdl+MD_QD]        ; and the attention's output one
    imul rax, [mdl+MD_D]
    add rsi, rax
    dec r12
    jnz .layer
    lea rcx, [loudpath]
    call save_tiny
    lea rcx, [loudpath]
    call eng_load
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = path. the header and params at hp
save_tiny:
    push rsi
    sub rsp, 32
    call file_create
    mov rsi, rax
    mov rcx, rax
    mov rdx, [hp]
    mov r8, [mdl+MD_NP]
    lea r8, [r8*4+MF_SIZE]
    call file_write
    mov rcx, rsi
    call file_close
    add rsp, 32
    pop rsi
    ret

; norm weights 1 + 0.3 n instead of all 1, so reading the wrong one shows. on the gpu
; (the bf16 copies too)
rand_norms:
    push rbx
    push rsi
    sub rsp, 40
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov rbx, rax
    mov rcx, rax
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    mov rsi, [mdl+MD_NDEC]      ; the norms are everything after the matrices
.n:
    cmp rsi, [mdl+MD_NP]
    jae .up
    lea rcx, [rng]
    call rng_normal
    mulsd xmm0, [c_nw]
    addsd xmm0, [c_one]
    cvtsd2ss xmm0, xmm0
    movss [rbx+rsi*4], xmm0
    inc rsi
    jmp .n
.up:
    mov rcx, [d_params]
    mov rdx, rbx
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_up
    mov rcx, rbx
    call mem_free
    call model_cast
    add rsp, 40
    pop rsi
    pop rbx
    ret

; ---- cpu forward against the gpu's, small random model, f32 everywhere
t_forward:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 56
    mov qword [mdl+MD_L], 2
    mov qword [mdl+MD_D], 256       ; two kv heads, so a wrong head mapping shows
    mov qword [mdl+MD_H], 4
    mov qword [mdl+MD_KVH], 2
    mov qword [mdl+MD_F], 384
    mov qword [mdl+MD_V], 512
    mov qword [mdl+MD_T], TT
    mov qword [mdl+MD_B], 1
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
    call rand_norms

    ; the model file: the header, then the params exactly as they are (every
    ; matrix here is a multiple of 64 bytes, so there's no padding between them)
    mov rcx, [mdl+MD_NP]
    lea rcx, [rcx*4+MF_SIZE]
    call mem_alloc
    mov [hp], rax
    mov rbx, rax
    mov rax, MF_MAGIC_V
    mov [rbx+MF_MAGIC], rax
    mov rax, [mdl+MD_L]
    mov [rbx+MF_L], rax
    mov rax, [mdl+MD_D]
    mov [rbx+MF_D], rax
    mov rax, [mdl+MD_H]
    mov [rbx+MF_H], rax
    mov rax, [mdl+MD_KVH]
    mov [rbx+MF_KVH], rax
    mov rax, [mdl+MD_HD]
    mov [rbx+MF_HD], rax
    mov rax, [mdl+MD_F]
    mov [rbx+MF_F], rax
    mov rax, [mdl+MD_V]
    mov [rbx+MF_V], rax
    mov qword [rbx+MF_T], TT
    mov rax, [mdl+MD_ROPE]
    mov [rbx+MF_ROPE], rax
    mov qword [rbx+MF_QT], QT_F32
    lea rcx, [rbx+MF_SIZE]
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    lea rsi, [tinypath]
    cmp qword [untied], 0
    je .save
    ; the gpu normalizes in the forward pass, the file has it done
    mov rax, [mdl+MD_V]
    imul rax, [mdl+MD_D]
    lea rax, [rax*4+MF_SIZE]
    mov [rbx+MF_U], rax
    mov rax, MF_MAGIC2_V
    mov [rbx+MF_MAGIC], rax
    xor r12d, r12d
.row:
    mov rax, r12
    imul rax, [mdl+MD_D]
    lea rcx, [rbx+rax*4+MF_SIZE]
    mov r8, rcx
    mov rdx, [mdl+MD_D]
    call enorm_row
    inc r12
    cmp r12, [mdl+MD_V]
    jb .row
    lea rsi, [tinyupath]
.save:
    mov rcx, rsi
    call save_tiny
    mov rcx, rsi
    call eng_load

    ; random tokens, the gpu's logits for all of them in one go
    mov ecx, 4096
    call mem_alloc
    mov [htok], rax
    xor ebx, ebx
.tk:
    lea rcx, [rng]
    call rng_next
    and eax, 511
    mov rdx, [htok]
    mov [rdx+rbx*2], ax
    inc ebx
    cmp ebx, 2 * (TT + 1)       ; a second row for t_fast
    jb .tk
    mov ecx, 4096
    call gpu_alloc
    mov [mb+MB_TOK], rax
    mov rcx, rax
    mov rdx, [htok]
    mov r8d, 4096
    call gpu_up
    mov qword [mb+MB_B], 1
    mov qword [mb+MB_T], TT
    lea rcx, [mb]
    mov edx, FW_LOGITS
    call model_fwd
    mov ecx, TT * 512 * 4
    call mem_alloc
    mov [glog], rax
    mov rcx, rax
    mov rdx, [d_logits]
    mov r8d, TT * 512 * 4
    call gpu_down

    ; the cpu, one token at a time, every row of logits against the gpu's
    call eng_reset
    xorpd xmm0, xmm0
    movsd [rsp+32], xmm0        ; max diff
    movsd [rsp+40], xmm0        ; max logit
    xor r12d, r12d
.t:
    cmp r12d, TT
    jae .cmp
    mov rax, [htok]
    movzx ecx, word [rax+r12*2]
    mov edx, 1
    call eng_step
    mov rsi, [eng+EN_LOGITS]
    mov rdi, r12
    imul rdi, 512 * 4
    add rdi, [glog]
    xor ecx, ecx
.v:
    cvtss2sd xmm0, [rsi+rcx*4]
    cvtss2sd xmm1, [rdi+rcx*4]
    subsd xmm0, xmm1
    mov rax, 0x7fffffffffffffff
    movq xmm2, rax
    andpd xmm0, xmm2
    andpd xmm1, xmm2
    ucomisd xmm0, xmm0          ; maxsd would drop a nan
    jp .f1
    maxsd xmm0, [rsp+32]
.f1:
    movsd [rsp+32], xmm0
    ucomisd xmm1, xmm1
    jp .f2
    maxsd xmm1, [rsp+40]
.f2:
    movsd [rsp+40], xmm1
    inc ecx
    cmp ecx, 512
    jb .v
    inc r12d
    jmp .t
.cmp:
    movsd xmm2, [rsp+32]
    divsd xmm2, [rsp+40]
    movsd [rsp+32], xmm2
    movsd xmm1, [c_ftol]
    comisd xmm1, xmm2
    seta cl
    movzx ecx, cl
    lea rdx, [m_fwd]
    lea rax, [m_fwdu]
    cmp qword [untied], 0
    cmovne rdx, rax
    movsd xmm2, [rsp+32]
    call t_okf
    add rsp, 56
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
