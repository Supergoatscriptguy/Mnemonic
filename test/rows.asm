; head_targets against the plain step: one chat micro-batch through a small
; model, the per row losses and every gradient compared, bit for bit.
;  - naive kernels on f32
;  - fast kernels, bf16, then fp8
;  - and in fp8 with fp8_logits, where head_targets keeps chunks in pairs
; uses: gpu\cuda gpu\kernels model\model
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "tokenizer/tok.inc"
%include "test/check.inc"

RB    equ 2
MAXT  equ 256
BUF   equ 1 << 16

section .rdata
align 8
c_one   dq 1.0
; the target spans, tokens [first, last] of a row
spans4  dq 20, 61, 101, 140, 30, 90, 0, 0
spans1  dq 3, 9, 33, 50, 17, 40, 0, 0
m_loss  db "the same loss on every row, bit for bit", 0
m_grad  db "the same gradients, bit for bit", 0
m_two   db "two streams: the same bits as one", 0
m_work  db "rows were left out", 0

section .bss
alignb 8
mb      resb MB_SIZE
rng     resb RNG_SIZE
T       resq 1
spans   resq 1
htok    resq 1                  ; the micro-batch as loaded
hsort   resq 1
hrows   resq 1
g0      resq 1                  ; the plain step's gradients and losses
g1      resq 1
l0      resq 1
l1      resq 1
dtok    resq 1
dsort   resq 1
drows   resq 1
scale   resd 1
slot    resq 1
hkeep   resw (MAXT + 1) * RB

section .text

global start
start:
    sub rsp, 40
    call lib_init
    call gpu_init
    %macro host 2
    mov ecx, %2
    call mem_alloc
    mov [%1], rax
    %endmacro
    host htok, BUF
    host hsort, BUF
    host hrows, BUF
    mov ecx, BUF
    call gpu_alloc
    mov [dtok], rax
    mov ecx, BUF
    call gpu_alloc
    mov [dsort], rax
    mov ecx, BUF
    call gpu_alloc
    mov [drows], rax
    mov dword [mdl_pick], 1

    say "naive kernels, f32, 2 layers, d 64, T 96, B 2", 13, 10
    mov qword [mdl+MD_D], 64
    mov qword [mdl+MD_H], 2
    mov qword [mdl+MD_F], 128
    mov qword [mdl+MD_V], 512
    mov qword [T], 96
    lea rax, [spans1]
    mov [spans], rax
    mov dword [mdl_fast], 0
    mov ecx, 4
    call setup
    call round

    say "fast kernels, bf16, d 128, T 256, B 2, vocab 32768", 13, 10
    mov qword [mdl+MD_D], 128
    mov qword [mdl+MD_H], 2
    mov qword [mdl+MD_F], 384
    mov qword [mdl+MD_V], 32768
    mov qword [T], 256
    lea rax, [spans4]
    mov [spans], rax
    mov dword [mdl_fast], 1
    mov dword [mdl_fp8], 1
    mov dword [mdl_bfall], 1
    mov dword [mdl_fp8l], 1         ; for the last round: E's fp8 copies and the scratch
    mov ecx, 2
    call setup
    mov dword [mdl_fp8], 0
    mov dword [mdl_fp8l], 0
    call round
    say "the same in fp8", 13, 10
    mov dword [mdl_fp8], 1
    call model_cast
    call round
    say "fp8 with fp8_logits", 13, 10
    mov dword [mdl_fp8l], 1
    call model_cast
    call round
    ; the kept rows go through the output matrix, U when untied
    say "the same with untied=1 embed_norm=1", 13, 10
    mov qword [mdl+MD_UNTIED], 1
    mov qword [mdl+MD_ENORM], 1
    mov ecx, 2
    call setup
    call round
    jmp t_done

; ecx = bytes per activation. the model, its weights and the micro-batch
setup:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ebx, ecx
    mov qword [mdl+MD_L], 2
    mov qword [mdl+MD_KVH], 1
    mov rax, [T]
    mov [mdl+MD_T], rax
    mov qword [mdl+MD_B], RB
    mov qword [mdl+MD_NAIVE], 1
    mov rax, __?float64?__(10000.0)
    mov [mdl+MD_ROPE], rax
    mov ecx, ebx
    call model_setup
    mov ecx, 11
    call model_init
    lea rcx, [rng]
    mov edx, 7
    call rng_seed
    xor ebx, ebx
.tok:
    lea rcx, [rng]
    call rng_next
    and eax, 511
    mov rdx, [htok]
    mov [rdx+rbx*2], ax
    inc ebx
    mov rax, [T]
    inc rax
    imul rax, RB
    cmp rbx, rax
    jb .tok
    ; mark each row's two spans
    xor esi, esi                ; row
    xor ebx, ebx                ; targets
.row:
    mov rax, [T]
    inc rax
    imul rax, rsi
    mov rdi, [htok]
    lea rdi, [rdi+rax*2]
    mov rax, rsi
    shl rax, 5
    add rax, [spans]
    xor r8d, r8d                ; which span
.span:
    mov rcx, [rax+r8]
    mov rdx, [rax+r8+8]
.m:
    cmp rcx, rdx
    ja .sn
    or word [rdi+rcx*2], MASKBIT
    inc ebx
    inc rcx
    jmp .m
.sn:
    add r8d, 16
    cmp r8d, 32
    jb .span
    inc esi
    cmp esi, RB
    jb .row
    cvtsi2sd xmm1, ebx
    movsd xmm0, [c_one]
    divsd xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    movd [scale], xmm0

    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [g0], rax
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [g1], rax
    mov rcx, [mdl+MD_M]
    shl rcx, 2
    call mem_alloc
    mov [l0], rax
    mov rcx, [mdl+MD_M]
    shl rcx, 2
    call mem_alloc
    mov [l1], rax
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = gradients out, rdx = losses out, r8d = 1 for head_targets
step:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    mov r13, rcx
    mov r14, rdx
    mov ebx, r8d
    mov rdi, [htok]
    mov r12, [T]
    mov rcx, rdi
    mov edx, RB
    mov r8, r12
    mov r9, [hsort]
    call model_sort
    mov [mb+MB_NU], rax
    xor eax, eax
    mov [mb+MB_NC], rax
    mov [mb+MB_NK], rax
    test ebx, ebx
    jz .up
    mov rcx, rdi
    mov edx, RB
    mov r8, r12
    mov r9, [hrows]
    call model_rows
    mov [mb+MB_NC], rax
    mov [mb+MB_NK], rdx
.up:
    mov rcx, [dtok]
    mov rdx, rdi
    mov r8d, BUF
    call gpu_up
    mov rcx, [dsort]
    mov rdx, [hsort]
    mov r8d, BUF
    call gpu_up
    mov rcx, [drows]
    mov rdx, [hrows]
    mov r8d, BUF
    call gpu_up
    mov rax, [dtok]
    mov [mb+MB_TOK], rax
    mov rax, [dsort]
    mov [mb+MB_POS], rax
    mov rcx, r12
    imul rcx, RB
    lea rdx, [rax+rcx*4]
    mov [mb+MB_UTOK], rdx
    lea rdx, [rax+rcx*8]
    mov [mb+MB_UST], rdx
    mov rcx, [mdl+MD_M]
    call model_rows_size
    mov rax, [drows]
    mov [mb+MB_MAP], rax
    add rax, rdx
    mov [mb+MB_CTOK], rax
    mov qword [mb+MB_B], RB
    mov [mb+MB_T], r12
    mov eax, [scale]
    mov [mb+MB_SCALE], eax
    mov dword [mb+MB_FLAGS], 1
    call model_zero
    lea rcx, [mb]
    mov edx, FW_GRAD
    call model_fwd
    lea rcx, [mb]
    call model_bwd
    mov rcx, r13
    mov rdx, [d_grad]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    mov rcx, r14
    mov rdx, [d_loss]
    mov r8, [mdl+MD_M]
    shl r8, 2
    call gpu_down
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx, rdx = two buffers, r8 = bytes. zf set if the same
same:
    push rsi
    push rdi
    mov rsi, rcx
    mov rdi, rdx
    mov rcx, r8
    repe cmpsb
    pop rdi
    pop rsi
    ret

; the plain step, then head_targets against it
round:
    push rbx
    push rsi
    sub rsp, 40
    mov rcx, [g0]
    mov rdx, [l0]
    xor r8d, r8d
    call step
    say " head_targets", 13, 10
    call one
    ; again on two streams (g1 still has one stream's)
    cmp dword [mdl_fast], 0
    je .out
    mov rsi, [g1]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov rbx, rax
    mov [g1], rax
    mov dword [mdl_streams], 2
    mov rcx, rax
    mov rdx, [l1]
    mov r8d, 1
    call step
    mov dword [mdl_streams], 1
    mov [g1], rsi
    mov rcx, rsi
    mov rdx, rbx
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call same
    check e, "two streams: the same bits as one"
    mov rcx, rbx
    call mem_free
.out:
    ; a micro-batch with no target at all, which a step can hold among others that
    ; have some (so the scale stays). nothing to learn: zeros either way
    say " no targets", 13, 10
    mov rdx, [htok]
    mov rax, [T]
    inc rax
    imul rax, RB
    lea r8, [hkeep]
.strip:
    dec rax
    mov cx, [rdx+rax*2]
    mov [r8+rax*2], cx
    and cx, ~MASKBIT & 0xffff
    mov [rdx+rax*2], cx
    test rax, rax
    jnz .strip
    mov rcx, [g0]
    mov rdx, [l0]
    xor r8d, r8d
    call step
    call one
    mov rdx, [htok]
    mov rax, [T]
    inc rax
    imul rax, RB
    lea r8, [hkeep]
.back:
    dec rax
    mov cx, [r8+rax*2]
    mov [rdx+rax*2], cx
    test rax, rax
    jnz .back
    add rsp, 40
    pop rsi
    pop rbx
    ret

; a head_targets step against g0 and l0
one:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rcx, [g1]
    mov rdx, [l1]
    mov r8d, 1
    call step
    say "  output head on "
    mov rcx, [mb+MB_NC]
    test rcx, rcx
    jnz .nc
    mov rcx, [mdl+MD_M]
.nc:
    mov rdi, rcx
    call print_dec
    say " of "
    mov rcx, [mdl+MD_M]
    call print_dec
    say " rows", 13, 10
    cmp rdi, [mdl+MD_M]
    check b, "rows were left out"
    mov rcx, [l0]
    mov rdx, [l1]
    mov r8, [mdl+MD_M]
    shl r8, 2
    call same
    check e, "the same loss on every row, bit for bit"
    ; how many gradient elements differ at all
    mov r8, [g0]
    mov r9, [g1]
    xor ecx, ecx
    xor edi, edi
.g:
    mov eax, [r8+rcx*4]
    cmp eax, [r9+rcx*4]
    je .eq
    inc rdi
.eq:
    inc rcx
    cmp rcx, [mdl+MD_NP]
    jb .g
    test rdi, rdi
    check z, "the same gradients, bit for bit"
    test rdi, rdi
    jz .out
    mov rcx, rdi
    call print_dec
    say " elements differ. by tensor:", 13, 10
    call where
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; which tensors of g0 and g1 aren't the same bytes
where:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    xor esi, esi                ; offset
    mov rdx, [mdl+MD_V]
    imul rdx, [mdl+MD_D]
    lea rcx, [n_e]
    call tensor
    xor ebx, ebx
.l:
    mov rdx, [mdl+MD_QKV]
    imul rdx, [mdl+MD_D]
    lea rcx, [n_qkv]
    call tensor
    mov rdx, [mdl+MD_QD]
    imul rdx, [mdl+MD_D]
    lea rcx, [n_o]
    call tensor
    mov rdx, [mdl+MD_F]
    imul rdx, [mdl+MD_D]
    add rdx, rdx
    lea rcx, [n_13]
    call tensor
    mov rdx, [mdl+MD_F]
    imul rdx, [mdl+MD_D]
    lea rcx, [n_2]
    call tensor
    inc ebx
    cmp rbx, [mdl+MD_L]
    jb .l
    mov rdx, [mdl+MD_NP]
    sub rdx, rsi
    lea rcx, [n_n]
    call tensor
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = name, rdx = elements from rsi on
tensor:
    push rbx
    push rdi
    sub rsp, 40
    mov rbx, rcx
    mov rdi, rdx
    mov rcx, [g0]
    lea rcx, [rcx+rsi*4]
    mov rdx, [g1]
    lea rdx, [rdx+rsi*4]
    lea r8, [rdi*4]
    call same
    je .out
    say "    differs: "
    mov rcx, rbx
    call print_z
    say 13, 10
.out:
    add rsi, rdi
    add rsp, 40
    pop rdi
    pop rbx
    ret

section .rdata
n_e     db "embedding", 0
n_qkv   db "qkv", 0
n_o     db "attention out", 0
n_13    db "gate and up", 0
n_2     db "down", 0
n_n     db "norm weights", 0
