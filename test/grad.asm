; stage 5 test: the naive model in f32, gradients against finite differences.
; a tiny model with awkward sizes, random tokens. for every parameter tensor, nudge
; it along a direction u and compare (L(w + eu) - L(w - eu)) / 2e with g.u, once
; along the gradient itself and once along a random direction. then all of it again
; with the chat mask on.
; after that untied=1 (an output table of its own) with its adam settings, then
; embed_norm=1 on top, and init_style=nano's weights
; uses: gpu\cuda gpu\kernels model\model
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "tokenizer/tok.inc"
%include "test/check.inc"

TL  equ 2                       ; layers
TD  equ 48
TH  equ 4                       ; 4 query heads of 12 over 2 kv heads
TKV equ 2
TF  equ 72
TV  equ 97
TT  equ 9
TB  equ 3
TM  equ TB * TT

section .rdata
align 8
c_eps   dq 1e-3
c_shift dq 2e-4                 ; aim for a loss change this big, well above f32 noise
c_tol   dq 3e-3
c_half  dq 0.5
c_eeps  dq 1e-5
c_1em6y dq 1e-6
; the tables' own adam settings (TB_*): everything differs from the run's, and E's
; rate and decay from U's
own     dq 3e-2, 0.8, 0.9, 1e-3, 0.0
        dq 5e-3, 0.8, 0.9, 1e-3, 0.2
m_y     db "embed_norm: the stream is E[tok] / sqrt(mean(E[tok]^2) + 1e-5) (max rel err)", 0
m_loss  db "loss at init = ln(97) +- 0.05", 0

section .bss
alignb 8
mb      resb MB_SIZE
rng     resb RNG_SIZE
htok    resq 1
hsort   resq 1
w0      resq 1                  ; params, host copy
g0      resq 1                  ; gradient
u       resq 1                  ; direction
loss0   resq 1
ldiv    resq 1                  ; f64, how many targets the loss is a mean over
eps     resq 1
shift   resq 1                  ; how much fd wants the loss to move
tname   resb 64
; t_adam16's f32 constants: b1 b2 1-b1 1-b2 -lr eps -lr*wd, then bc1 bc2 for steps 1, 2
ac      resd 12

section .text

global start
start:
    sub rsp, 40
    call lib_init
    call gpu_init
    xor ecx, ecx
    call pool_init
    mov qword [mdl+MD_L], TL
    mov qword [mdl+MD_D], TD
    mov qword [mdl+MD_H], TH
    mov qword [mdl+MD_KVH], TKV
    mov qword [mdl+MD_F], TF
    mov qword [mdl+MD_V], TV
    mov qword [mdl+MD_T], TT
    mov qword [mdl+MD_B], TB
    mov qword [mdl+MD_NAIVE], 1
    mov rax, __?float64?__(10000.0)
    mov [mdl+MD_ROPE], rax
    mov rax, [c_shift]
    mov [shift], rax
    mov ecx, 4
    call model_setup
    call model_summary
    mov ecx, 7
    call model_init
    lea rcx, [rng]
    mov edx, 99
    call rng_seed

    ; random tokens and their sort, on the gpu
    mov ecx, 4096
    call mem_alloc
    mov [htok], rax
    mov ecx, 4096
    call mem_alloc
    mov [hsort], rax
    xor ebx, ebx
.tok:
    cmp ebx, TB * (TT + 1)
    jae .tokd
    lea rcx, [rng]
    call rng_next
    xor edx, edx
    mov ecx, TV
    div rcx
    mov rax, [htok]
    mov [rax+rbx*2], dx
    inc ebx
    jmp .tok
.tokd:
    mov rcx, [htok]
    mov edx, TB
    mov r8d, TT
    mov r9, [hsort]
    call model_sort
    mov [mb+MB_NU], rax
    mov ecx, 4096
    call gpu_alloc
    mov [mb+MB_TOK], rax
    mov rcx, rax
    mov rdx, [htok]
    mov r8d, 4096
    call gpu_up
    mov ecx, 4096 * 4
    call gpu_alloc
    mov [mb+MB_POS], rax
    lea rcx, [rax+TM*4]
    mov [mb+MB_UTOK], rcx
    lea rcx, [rax+TM*8]
    mov [mb+MB_UST], rcx
    mov rcx, rax
    mov rdx, [hsort]
    mov r8d, 4096
    call gpu_up
    mov qword [mb+MB_B], TB
    mov qword [mb+MB_T], TT
    mov eax, __?float32?__(0.037037037037037035)    ; 1/TM
    mov [mb+MB_SCALE], eax
    mov dword [mb+MB_FLAGS], 0
    mov rax, __?float64?__(27.0)    ; TM
    mov [ldiv], rax

    ; loss at init
    call loss
    movsd [loss0], xmm0
    say "  loss "
    movsd xmm0, [loss0]
    mov edx, 5
    call print_fixed
    say 13, 10
    movsd xmm0, [loss0]
    mov rax, __?float64?__(4.574710978503383)  ; ln(97)
    movq xmm1, rax
    subsd xmm0, xmm1
    close_to 0.0, 0.05, "loss at init is about ln(97)"

    mov rbx, [mdl+MD_NP]
    lea rcx, [rbx*4]
    call mem_alloc
    mov [g0], rax
    lea rcx, [rbx*4]
    call mem_alloc
    mov [w0], rax
    lea rcx, [rbx*4]
    call mem_alloc
    mov [u], rax
    mov rcx, [w0]
    mov rdx, [d_params]
    lea r8, [rbx*4]
    call gpu_down
    call allfd
    call t_adam
    call t_overfit
    call t_adam16
    call t_mask

    ; an output table of its own. the tokens go back to plain ones
    say "untied=1", 13, 10
    mov qword [mdl+MD_UNTIED], 1
    call again
    call allfd
    say "untied=1, E and U with adam settings of their own", 13, 10
    mov dword [mdl_tabs], 1
    lea rsi, [own]
    lea rdi, [tabs]
    mov ecx, TB_SIZE / 8
    rep movsq
    call t_adam
    mov dword [mdl_tabs], 0
    say "untied=1 embed_norm=1", 13, 10
    mov qword [mdl+MD_ENORM], 1
    call again
    call t_enorm
    ; at init the layers add next to nothing to the embedding, the final norm takes
    ; its length back out and the radial part of dy (the only thing embed_norm's
    ; backward removes) is about zero: fd passed with that term left out. layers
    ; 25 times louder give it something to do. and E at rms 1: at 0.02 the norm
    ; makes a nudge 50 times longer and fd's own error swamps the rest
    call louder
    ; with the stream at rms 1 the mlp norms' gradients get tiny, and a step that
    ; moves the loss 2e-4 is so long there that fd's own error takes over (it falls
    ; with the step's square: 2.5e-2, then 1.5e-3 at a quarter of it)
    mov rax, __?float64?__(4e-5)
    mov [shift], rax
    call allfd
    call radial
    say "init_style=nano", 13, 10
    call t_nano
    jmp t_done

; the model again after a change of shape: fresh weights, w0, and the plain
; batch (no chat mask)
again:
    push rbx
    push rsi
    sub rsp, 40
    mov ecx, 4
    call model_setup
    mov ecx, 7
    call model_init
    mov rsi, [htok]
    xor ebx, ebx
.t:
    and word [rsi+rbx*2], 0x7fff
    inc ebx
    cmp ebx, TB * (TT + 1)
    jb .t
    mov rcx, [mb+MB_TOK]
    mov rdx, rsi
    mov r8d, 4096
    call gpu_up
    mov eax, __?float32?__(0.037037037037037035)
    mov [mb+MB_SCALE], eax
    mov dword [mb+MB_FLAGS], 0
    mov rax, __?float64?__(27.0)
    mov [ldiv], rax
    mov rbx, [mdl+MD_NP]
    lea rcx, [rbx*4]
    call mem_alloc
    mov [g0], rax
    lea rcx, [rbx*4]
    call mem_alloc
    mov [w0], rax
    lea rcx, [rbx*4]
    call mem_alloc
    mov [u], rax
    mov rcx, [w0]
    mov rdx, [d_params]
    lea r8, [rbx*4]
    call gpu_down
    add rsp, 40
    pop rsi
    pop rbx
    ret

; scaling a row of E leaves y alone, so dE's row has to be at right angles to E's.
; fd can't see this one: along g a radial error only counts squared. g0 is allfd's
section .rdata
align 8
c_cos   dq 1e-4
m_radial db "embed_norm: every row of dE is orthogonal to E's (the worst |cos|)", 0
section .text
radial:
    sub rsp, 40
    mov rax, [w0]
    mov r8, [g0]
    xorpd xmm5, xmm5            ; worst
    xor edx, edx                ; rows
.row:
    xorpd xmm0, xmm0            ; g.w
    xorpd xmm1, xmm1            ; |g|^2
    xorpd xmm2, xmm2            ; |w|^2
    xor ecx, ecx
.v:
    cvtss2sd xmm3, [rax+rcx*4]
    cvtss2sd xmm4, [r8+rcx*4]
    movapd [rsp], xmm3
    mulsd xmm3, xmm4
    addsd xmm0, xmm3
    mulsd xmm4, xmm4
    addsd xmm1, xmm4
    movapd xmm3, [rsp]
    mulsd xmm3, xmm3
    addsd xmm2, xmm3
    inc ecx
    cmp ecx, TD
    jb .v
    xorpd xmm3, xmm3
    ucomisd xmm1, xmm3          ; a token nothing used
    je .next
    mulsd xmm1, xmm2
    sqrtsd xmm1, xmm1
    divsd xmm0, xmm1
    movq rcx, xmm0
    btr rcx, 63
    movq xmm0, rcx
    maxsd xmm5, xmm0
.next:
    add rax, TD * 4
    add r8, TD * 4
    inc edx
    cmp edx, TV
    jb .row
    movsd xmm2, xmm5
    movsd xmm0, [c_cos]
    comisd xmm0, xmm5
    seta cl
    movzx ecx, cl
    lea rdx, [m_radial]
    call t_okf
    add rsp, 40
    ret

; E x 50 and the layers' matrices x 25, in w0 and on the card
louder:
    mov rax, [w0]
    mov edx, __?float32?__(50.0)
    vmovd xmm1, edx
    xor ecx, ecx
.e:
    vmulss xmm0, xmm1, [rax+rcx*4]
    vmovss [rax+rcx*4], xmm0
    inc rcx
    cmp rcx, TV * TD
    jb .e
    mov rcx, [mdl+MD_LOFF]
    mov edx, __?float32?__(25.0)
    vmovd xmm1, edx
.l:
    vmulss xmm0, xmm1, [rax+rcx*4]
    vmovss [rax+rcx*4], xmm0
    inc rcx
    cmp rcx, [mdl+MD_NDEC]
    jb .l
    sub rsp, 40
    mov rcx, [d_params]
    mov rdx, rax
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_up
    add rsp, 40
    ret

; layer 0's input after a forward pass against the same norm done here
t_enorm:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    call loss
    mov ecx, TM * TD * 4
    call mem_alloc
    mov rdi, rax
    mov rcx, rax
    mov rax, [lp]
    mov rdx, [rax+LP_X]
    mov r8d, TM * TD * 4
    call gpu_down
    xorpd xmm5, xmm5            ; worst
    xor ebx, ebx                ; row
.row:
    mov eax, ebx                ; its token: m + m / T
    xor edx, edx
    mov ecx, TT
    div ecx
    add eax, ebx
    mov rdx, [htok]
    movzx eax, word [rdx+rax*2]
    imul eax, eax, TD
    mov rsi, [w0]
    lea rsi, [rsi+rax*4]        ; x = E[tok]
    xorpd xmm0, xmm0
    xor ecx, ecx
.s:
    cvtss2sd xmm1, [rsi+rcx*4]
    mulsd xmm1, xmm1
    addsd xmm0, xmm1
    inc ecx
    cmp ecx, TD
    jb .s
    mov eax, TD
    cvtsi2sd xmm1, eax
    divsd xmm0, xmm1
    addsd xmm0, [c_eeps]
    sqrtsd xmm4, xmm0           ; 1/r
    mov eax, ebx
    imul eax, eax, TD
    lea r12, [rdi+rax*4]
    xor ecx, ecx
.c:
    cvtss2sd xmm0, [rsi+rcx*4]
    divsd xmm0, xmm4            ; y
    cvtss2sd xmm1, [r12+rcx*4]
    subsd xmm1, xmm0
    divsd xmm1, xmm0
    movq rax, xmm1
    btr rax, 63
    movq xmm1, rax
    ucomisd xmm5, xmm5
    jp .nx
    maxsd xmm5, xmm1
.nx:
    inc ecx
    cmp ecx, TD
    jb .c
    inc ebx
    cmp ebx, TM
    jb .row
    movsd xmm2, xmm5
    movsd xmm0, [c_1em6y]
    comisd xmm0, xmm5
    seta cl
    movzx ecx, cl
    lea rdx, [m_y]
    call t_okf
    mov rcx, rdi
    call mem_free
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; model_init with init_style=nano, tensor by tensor: rms, the uniform ones'
; bound, the zeros. and the same seed gives the same weights
section .rdata
align 8
c_s     dq 0.25                 ; sqrt(3 / 48)
c_one_s dq 0.14433756729740643  ; its rms, s / sqrt(3)
c_n1    dq 1.0
c_n001  dq 0.001
c_n002  dq 0.02
c_5pc   dq 0.05
c_near  dq 0.95
m_ne    db "E is normal(0, 1) under the embed norm (rms)", 0
m_nu    db "U is normal(0, 0.001) (rms)", 0
m_nin   db "qkv and gate/up are uniform with rms sqrt(1/D)", 0
m_nbnd  db "and reach sqrt(3/D) but never pass it", 0
m_nz    db "the two projections are all zeros", 0
m_n1    db "the norms are all ones", 0
m_nsame db "the same seed again: the same weights", 0
m_ne2   db "without the embed norm E is normal(0, 0.02) (rms)", 0
section .text

t_nano:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov dword [mdl_nano], 1
    mov ecx, 7
    call model_init
    mov rcx, [w0]
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    xor ecx, ecx
    mov edx, TV * TD
    movsd xmm2, [c_n1]
    lea r8, [m_ne]
    call rmsis
    mov ecx, TV * TD
    mov edx, TV * TD
    movsd xmm2, [c_n001]
    lea r8, [m_nu]
    call rmsis
    mov r12, [mdl+MD_LOFF]
    xor r13d, r13d              ; layer
.layer:
    mov rdi, [mdl+MD_QKV]
    imul rdi, [mdl+MD_D]
    call uni
    mov rdi, [mdl+MD_QD]
    imul rdi, [mdl+MD_D]
    call zeros
    mov rdi, [mdl+MD_F]
    imul rdi, [mdl+MD_D]
    add rdi, rdi
    call uni
    mov rdi, [mdl+MD_F]
    imul rdi, [mdl+MD_D]
    call zeros
    inc r13
    cmp r13, TL
    jb .layer
    xor ebx, ebx                ; norms that aren't 1
    mov rax, [w0]
    mov rcx, r12
.n:
    cmp dword [rax+rcx*4], __?float32?__(1.0)
    setne dl
    movzx edx, dl
    add ebx, edx
    inc rcx
    cmp rcx, [mdl+MD_NP]
    jb .n
    test ebx, ebx
    check z, "the norms are all ones"
    mov ecx, 7
    call model_init
    mov rcx, [u]
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    mov rsi, [w0]
    mov rdi, [u]
    mov rcx, [mdl+MD_NP]
    repe cmpsd
    check e, "the same seed again: the same weights"
    mov qword [mdl+MD_ENORM], 0
    mov ecx, 7
    call model_init
    mov rcx, [w0]
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    xor ecx, ecx
    mov edx, TV * TD
    movsd xmm2, [c_n002]
    lea r8, [m_ne2]
    call rmsis
    mov dword [mdl_nano], 0
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = offset, rdx = count: xmm0 = rms, xmm1 = the biggest magnitude, of w0
rms:
    mov rax, [w0]
    lea rax, [rax+rcx*4]
    xorpd xmm0, xmm0
    xorpd xmm1, xmm1
    xor ecx, ecx
.v:
    cvtss2sd xmm3, [rax+rcx*4]
    movq r8, xmm3
    btr r8, 63
    movq xmm4, r8
    maxsd xmm1, xmm4
    mulsd xmm3, xmm3
    addsd xmm0, xmm3
    inc rcx
    cmp rcx, rdx
    jb .v
    cvtsi2sd xmm3, rdx
    divsd xmm0, xmm3
    sqrtsd xmm0, xmm0
    ret

; rcx, rdx = a range, xmm2 = the rms it should have (within 5%), r8 = the name
rmsis:
    push rbx
    sub rsp, 48
    mov rbx, r8
    movsd [rsp+32], xmm2
    call rms
    movsd xmm2, xmm0
    divsd xmm0, [rsp+32]
    subsd xmm0, [c_n1]
    movq rax, xmm0
    btr rax, 63
    movq xmm0, rax
    movsd xmm1, [c_5pc]
    comisd xmm1, xmm0
    seta cl
    movzx ecx, cl
    mov rdx, rbx
    call t_okf
    add rsp, 48
    pop rbx
    ret

; rdi = how many at r12 (moves past them)
uni:
    sub rsp, 40
    mov rcx, r12
    mov rdx, rdi
    movsd xmm2, [c_one_s]
    lea r8, [m_nin]
    call rmsis
    mov rcx, r12
    mov rdx, rdi
    call rms
    movsd xmm2, xmm1
    movsd xmm0, [c_s]
    comisd xmm0, xmm1
    setae cl
    mulsd xmm0, [c_near]
    comisd xmm1, xmm0
    seta al
    and cl, al
    movzx ecx, cl
    lea rdx, [m_nbnd]
    call t_okf
    add r12, rdi
    add rsp, 40
    ret

zeros:
    sub rsp, 40
    mov rax, [w0]
    lea rax, [rax+r12*4]
    xor ecx, ecx
    xor edx, edx
.z:
    or edx, [rax+rcx*4]
    inc rcx
    cmp rcx, rdi
    jb .z
    add r12, rdi
    test edx, edx
    check z, "the two projections are all zeros"
    add rsp, 40
    ret

; the gradient at w0 into g0, then every tensor against finite differences
allfd:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 40
    call model_zero
    lea rcx, [mb]
    mov edx, FW_GRAD
    call model_fwd
    lea rcx, [mb]
    call model_bwd
    mov rbx, [mdl+MD_NP]
    mov rcx, [g0]
    mov rdx, [d_grad]
    lea r8, [rbx*4]
    call gpu_down

    ; every tensor: the embedding, each layer's four matrices and two norms, the last norm
    xor ecx, ecx
    mov rdx, [mdl+MD_V]
    imul rdx, [mdl+MD_D]
    lea r8, [n_emb]
    mov r9, -1
    call fdcheck
    cmp qword [mdl+MD_UNTIED], 0
    je .nou
    mov rdx, [mdl+MD_V]
    imul rdx, [mdl+MD_D]
    mov rcx, rdx
    lea r8, [n_u]
    mov r9, -1
    call fdcheck
.nou:
    mov r12, [mdl+MD_LOFF]      ; offset
    xor r13d, r13d              ; layer
.layer:
    cmp r13, TL
    jae .norms
    mov r14, [mdl+MD_QKV]
    imul r14, [mdl+MD_D]
    mov rcx, r12
    mov rdx, r14
    lea r8, [n_qkv]
    mov r9, r13
    call fdcheck
    add r12, r14
    mov r14, [mdl+MD_QD]
    imul r14, [mdl+MD_D]
    mov rcx, r12
    mov rdx, r14
    lea r8, [n_o]
    mov r9, r13
    call fdcheck
    add r12, r14
    mov r14, [mdl+MD_F]
    imul r14, [mdl+MD_D]
    add r14, r14
    mov rcx, r12
    mov rdx, r14
    lea r8, [n_13]
    mov r9, r13
    call fdcheck
    add r12, r14
    mov r14, [mdl+MD_F]
    imul r14, [mdl+MD_D]
    mov rcx, r12
    mov rdx, r14
    lea r8, [n_2]
    mov r9, r13
    call fdcheck
    add r12, r14
    inc r13
    jmp .layer
.norms:
    xor r13d, r13d
.nl:
    cmp r13, TL
    jae .last
    mov rcx, r12
    mov rdx, [mdl+MD_D]
    lea r8, [n_n1]
    mov r9, r13
    call fdcheck
    add r12, [mdl+MD_D]
    mov rcx, r12
    mov rdx, [mdl+MD_D]
    lea r8, [n_n2]
    mov r9, r13
    call fdcheck
    add r12, [mdl+MD_D]
    inc r13
    jmp .nl
.last:
    mov rcx, r12
    mov rdx, [mdl+MD_D]
    lea r8, [n_nf]
    mov r9, -1
    call fdcheck
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; chat training: only MASKBIT tokens are targets, the rest of dlogits has to be
; zero and the scale is 1 / targets, as train.asm does it. nothing else turns it on
t_mask:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    say "chat mask on, a random half of the tokens are targets", 13, 10
    mov rcx, [d_params]         ; the adam tests moved the weights
    mov rdx, [w0]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_up
    ; leave every position a real dlogits first. an ignored one that doesn't get
    ; zeroed would otherwise hold whatever the last test left, next to nothing
    ; after the overfit
    call model_zero
    lea rcx, [mb]
    mov edx, FW_GRAD
    call model_fwd
    mov rsi, [htok]
    xor ebx, ebx                ; token
    xor edi, edi                ; targets: a row's first token is never one
.t:
    lea rcx, [rng]
    call rng_next
    test eax, 1
    jz .next
    or word [rsi+rbx*2], MASKBIT
    mov eax, ebx
    xor edx, edx
    mov ecx, TT + 1
    div ecx
    test edx, edx
    jz .next
    inc edi
.next:
    inc ebx
    cmp ebx, TB * (TT + 1)
    jb .t
    mov rcx, [mb+MB_TOK]
    mov rdx, rsi
    mov r8d, 4096
    call gpu_up
    cvtsi2sd xmm1, edi
    movsd [ldiv], xmm1
    movsd xmm0, [c_one]
    divsd xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    movd [mb+MB_SCALE], xmm0
    mov dword [mb+MB_FLAGS], 1
    call loss
    mov rax, __?float64?__(4.574710978503383)
    movq xmm1, rax
    ; the weights are still as initialized, so it's ln(97) per target
    subsd xmm0, xmm1
    close_to 0.0, 0.15, "masked loss is a mean over the targets, about ln(97)"
    call allfd
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

section .rdata
n_emb   db "embedding", 0
n_u     db "output table", 0
n_qkv   db "wqkv", 0
n_o     db "wo", 0
n_13    db "w1/w3", 0
n_2     db "w2", 0
n_n1    db "attn norm", 0
n_n2    db "mlp norm", 0
n_nf    db "final norm", 0
m_layer db "layer ", 0
m_along db ": fd along g and a random direction, err/|g|", 0
section .text

; rcx = offset, rdx = count, r8 = name, r9 = layer (-1 = none).
; fd along the gradient and along a random direction, both against g.u
fdcheck:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 64
    mov rsi, rcx
    mov rdi, rdx
    mov r12, r8
    mov r13, r9
    ; |g|
    mov rax, [g0]
    lea rbx, [rax+rsi*4]
    xorpd xmm0, xmm0
    xor ecx, ecx
.n:
    cmp rcx, rdi
    jae .nd
    cvtss2sd xmm1, [rbx+rcx*4]
    mulsd xmm1, xmm1
    addsd xmm0, xmm1
    inc rcx
    jmp .n
.nd:
    sqrtsd xmm0, xmm0
    movsd [rsp+32], xmm0        ; |g|
    ; the step: big enough that the loss moves ~2e-4 (tiny gradients, like the
    ; norm weights', would otherwise measure f32 rounding), at least 1e-3
    movsd xmm1, [shift]
    divsd xmm1, xmm0
    maxsd xmm1, [c_eps]
    movsd [eps], xmm1
    ; along g: u = g/|g|, so g.u = |g|
    mov rax, [u]
    xor ecx, ecx
.u1:
    cmp rcx, rdi
    jae .u1d
    cvtss2sd xmm1, [rbx+rcx*4]
    divsd xmm1, [rsp+32]
    cvtsd2ss xmm1, xmm1
    movss [rax+rcx*4], xmm1
    inc rcx
    jmp .u1
.u1d:
    mov rcx, rsi
    mov rdx, rdi
    call fd
    subsd xmm0, [rsp+32]
    call absdiv
    movsd [rsp+40], xmm0
    ; random unit direction
    xorpd xmm0, xmm0
    movsd [rsp+48], xmm0
    xor ebx, ebx
.u2:
    cmp rbx, rdi
    jae .u2d
    lea rcx, [rng]
    call rng_normal
    cvtsd2ss xmm0, xmm0
    mov rax, [u]
    movss [rax+rbx*4], xmm0
    cvtss2sd xmm0, xmm0
    mulsd xmm0, xmm0
    addsd xmm0, [rsp+48]
    movsd [rsp+48], xmm0
    inc rbx
    jmp .u2
.u2d:
    movsd xmm2, [rsp+48]
    sqrtsd xmm2, xmm2
    mov rax, [u]
    mov rdx, [g0]
    lea rdx, [rdx+rsi*4]
    xorpd xmm3, xmm3            ; g.u
    xor ecx, ecx
.un:
    cmp rcx, rdi
    jae .und
    cvtss2sd xmm1, [rax+rcx*4]
    divsd xmm1, xmm2
    cvtsd2ss xmm1, xmm1
    movss [rax+rcx*4], xmm1
    cvtss2sd xmm1, xmm1
    cvtss2sd xmm4, [rdx+rcx*4]
    mulsd xmm1, xmm4
    addsd xmm3, xmm1
    inc rcx
    jmp .un
.und:
    movsd [rsp+48], xmm3
    mov rcx, rsi
    mov rdx, rdi
    call fd
    subsd xmm0, [rsp+48]
    call absdiv
    ucomisd xmm0, xmm0          ; maxsd would drop a nan here
    jp .worst
    maxsd xmm0, [rsp+40]
.worst:
    movsd [rsp+40], xmm0

    ; "layer 1 wqkv: ..."
    lea rcx, [tname]
    test r13, r13
    js .nolayer
    lea rdx, [m_layer]
    call fmt_str
    mov rcx, rax
    mov rdx, r13
    call fmt_dec
    mov byte [rax], ' '
    lea rcx, [rax+1]
.nolayer:
    mov rdx, r12
    call fmt_str
    mov rcx, rax
    lea rdx, [m_along]
    call fmt_str
    mov byte [rax], 0
    movsd xmm0, [rsp+40]
    movsd xmm1, [c_tol]
    comisd xmm1, xmm0           ; tol > err, so a nan fails
    seta cl
    movzx ecx, cl
    lea rdx, [tname]
    movsd xmm2, [rsp+40]
    call t_okf
    add rsp, 64
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; xmm0 = |xmm0| / |g| (the |g| at [rsp+32] of fdcheck's frame, 8 up from here)
absdiv:
    movq rax, xmm0
    btr rax, 63
    movq xmm0, rax
    divsd xmm0, [rsp+8+32]
    ret

; rcx = offset, rdx = count. (L(w + eps u) - L(w - eps u)) / 2 eps
fd:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    mov rsi, rdx
    movsd xmm0, [eps]
    call nudge
    call loss
    movsd [rsp+32], xmm0
    movsd xmm0, [eps]
    xorpd xmm1, xmm1
    subsd xmm1, xmm0
    movapd xmm0, xmm1
    call nudge
    call loss
    movsd xmm1, [rsp+32]
    subsd xmm1, xmm0
    movsd xmm0, xmm1
    divsd xmm0, [eps]
    mulsd xmm0, [c_half]
    movsd [rsp+32], xmm0
    xorpd xmm0, xmm0
    call nudge                  ; back to w
    movsd xmm0, [rsp+32]
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rbx = offset, rsi = count (fd's), xmm0 = step. uploads w + step u for that range
nudge:
    push rdi
    sub rsp, 48
    movsd [rsp+32], xmm0
    mov rcx, rsi
    shl rcx, 2
    call mem_alloc
    mov rdi, rax
    mov r8, [w0]
    lea r8, [r8+rbx*4]
    mov r9, [u]
    xor ecx, ecx
.l:
    cmp rcx, rsi
    jae .up
    cvtss2sd xmm0, [r8+rcx*4]
    cvtss2sd xmm1, [r9+rcx*4]
    mulsd xmm1, [rsp+32]
    addsd xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    movss [rdi+rcx*4], xmm0
    inc rcx
    jmp .l
.up:
    mov rcx, [d_params]
    lea rcx, [rcx+rbx*4]
    mov rdx, rdi
    lea r8, [rsi*4]
    call gpu_up
    mov rcx, rdi
    call mem_free
    add rsp, 48
    pop rdi
    ret

; one adamw step from w0 with gradient g0 (still in d_grad), clipped, against
; the same math in f64 on the cpu
t_adam:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    mov rcx, [d_grad]           ; the fd runs zeroed it
    mov rdx, [g0]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_up
    lea rcx, [opt]
    mov edx, 1
    call model_step
    lea rcx, [rsp+32]
    mov rdx, [d_gn]
    mov r8d, 4
    call gpu_down
    ; |g|^2 on the cpu
    mov rbx, [g0]
    xorpd xmm0, xmm0
    xor ecx, ecx
.n:
    cmp rcx, [mdl+MD_NP]
    jae .nd
    cvtss2sd xmm1, [rbx+rcx*4]
    mulsd xmm1, xmm1
    addsd xmm0, xmm1
    inc rcx
    jmp .n
.nd:
    movsd [rsp+40], xmm0
    cvtss2sd xmm1, [rsp+32]
    subsd xmm1, xmm0
    divsd xmm1, xmm0
    movapd xmm0, xmm1
    close_to 0.0, 1e-5, "gradient norm^2 matches the cpu (relative)"
    movsd xmm0, [rsp+40]
    sqrtsd xmm0, xmm0
    ; clip factor
    addsd xmm0, [c_1em6]
    movsd xmm1, [opt+OP_CLIP]
    divsd xmm1, xmm0
    minsd xmm1, [c_one]
    movsd [rsp+40], xmm1
    ; the new weights
    mov rcx, [u]
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    mov rsi, [w0]
    mov rdi, [u]
    xorpd xmm4, xmm4            ; max |diff|
    xor ecx, ecx
.p:
    cmp rcx, [mdl+MD_NP]
    jae .pd
    call hpof                   ; r8 = this element's settings
    cvtss2sd xmm0, [rbx+rcx*4]
    mulsd xmm0, [rsp+40]        ; g
    ; t = 1: mhat = g, vhat = g^2
    movapd xmm1, xmm0
    mulsd xmm1, xmm1
    sqrtsd xmm1, xmm1
    addsd xmm1, [r8+OP_EPS]
    divsd xmm0, xmm1
    mulsd xmm0, [r8+OP_LR]      ; the step
    cvtss2sd xmm2, [rsi+rcx*4]  ; p
    cmp rcx, [mdl+MD_NDEC]
    jae .nodecay
    movsd xmm3, [r8+OP_LR]
    mulsd xmm3, [r8+OP_WD]
    mulsd xmm3, xmm2
    subsd xmm2, xmm3
.nodecay:
    subsd xmm2, xmm0
    cvtss2sd xmm3, [rdi+rcx*4]
    subsd xmm3, xmm2
    movq rax, xmm3
    btr rax, 63
    movq xmm3, rax
    ucomisd xmm4, xmm4          ; once it's a nan keep it, maxsd would drop it
    jp .pn
    maxsd xmm4, xmm3
.pn:
    inc rcx
    jmp .p
.pd:
    movapd xmm0, xmm4
    close_to 0.0, 1e-6, "adamw step with clipping matches the cpu (max abs diff)"

    ; step 1 can't see beta1 or beta2: the bias correction takes them straight back
    ; out. so a second one, with g0 backwards (same norm, so the same clip factor)
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov rsi, rax                ; g2
    mov rcx, [mdl+MD_NP]
    xor eax, eax
.rev:
    dec rcx
    mov edx, [rbx+rcx*4]
    mov [rsi+rax*4], edx
    inc rax
    test rcx, rcx
    jnz .rev
    mov rcx, [d_grad]
    mov rdx, rsi
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_up
    lea rcx, [opt]
    mov edx, 2
    call model_step
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov rdi, rax                ; the gpu's weights after it
    mov rcx, rdi
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    xorpd xmm4, xmm4
    xor ecx, ecx
    mov rdx, [u]                ; still the weights after step 1
.q:
    cmp rcx, [mdl+MD_NP]
    jae .qd
    call hpof
    cvtss2sd xmm0, [rbx+rcx*4]
    mulsd xmm0, [rsp+40]        ; g1
    cvtss2sd xmm1, [rsi+rcx*4]
    mulsd xmm1, [rsp+40]        ; g2
    movsd xmm2, [c_one]
    subsd xmm2, [r8+OP_B1]      ; 1 - b1
    movapd xmm3, xmm0
    mulsd xmm3, [r8+OP_B1]
    addsd xmm3, xmm1
    mulsd xmm3, xmm2            ; m
    movsd xmm2, [r8+OP_B1]
    mulsd xmm2, xmm2
    movsd xmm5, [c_one]
    subsd xmm5, xmm2
    divsd xmm3, xmm5            ; mhat
    mulsd xmm0, xmm0
    mulsd xmm1, xmm1
    mulsd xmm0, [r8+OP_B2]
    addsd xmm0, xmm1
    movsd xmm2, [c_one]
    subsd xmm2, [r8+OP_B2]
    mulsd xmm0, xmm2            ; v
    movsd xmm2, [r8+OP_B2]
    mulsd xmm2, xmm2
    movsd xmm5, [c_one]
    subsd xmm5, xmm2
    divsd xmm0, xmm5
    sqrtsd xmm0, xmm0
    addsd xmm0, [r8+OP_EPS]
    divsd xmm3, xmm0
    mulsd xmm3, [r8+OP_LR]      ; the step
    cvtss2sd xmm2, [rdx+rcx*4]
    cmp rcx, [mdl+MD_NDEC]
    jae .nodecay2
    movsd xmm0, [r8+OP_LR]
    mulsd xmm0, [r8+OP_WD]
    mulsd xmm0, xmm2
    subsd xmm2, xmm0
.nodecay2:
    subsd xmm2, xmm3
    cvtss2sd xmm0, [rdi+rcx*4]
    subsd xmm0, xmm2
    movq rax, xmm0
    btr rax, 63
    movq xmm0, rax
    ucomisd xmm4, xmm4
    jp .qn
    maxsd xmm4, xmm0
.qn:
    inc rcx
    jmp .q
.qd:
    movapd xmm0, xmm4
    close_to 0.0, 1e-6, "and a second step with another gradient (max abs diff)"
    mov rcx, rsi
    call mem_free
    mov rcx, rdi
    call mem_free
    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = a param's index. r8 = the settings adam should use on it
hpof:
    lea r8, [opt]
    cmp dword [mdl_tabs], 0
    je .out
    mov rax, [mdl+MD_V]
    imul rax, [mdl+MD_D]
    lea r8, [tabs+TB_E]
    cmp rcx, rax
    jb .out
    lea r8, [tabs+TB_U]
    add rax, rax
    cmp rcx, rax
    jb .out
    lea r8, [opt]
.out:
    ret

; keep training on the same batch, it should learn it by heart
t_overfit:
    push rbx
    sub rsp, 32
    mov ebx, 3                  ; t_adam took two
.s:
    cmp ebx, 200
    ja .done
    call model_zero
    lea rcx, [mb]
    mov edx, FW_GRAD
    call model_fwd
    lea rcx, [mb]
    call model_bwd
    lea rcx, [opt]
    mov edx, ebx
    call model_step
    inc ebx
    jmp .s
.done:
    call loss
    movsd [loss0], xmm0
    close_to 0.0, 0.05, "200 adamw steps on one batch memorize it, loss"
    add rsp, 32
    pop rbx
    ret

; adamw16 (adam16=1): two steps from w0 with g0, against the cpu doing the same f32
; ops, with m and v rounded to bf16 in between. bit for bit. the moments get the
; adam16 layout (v right after m) inside the f32 m buffer, which is big enough
t_adam16:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov rbx, [mdl+MD_NP]
    mov rcx, [d_params]
    mov rdx, [w0]
    lea r8, [rbx*4]
    call gpu_up
    mov rcx, [d_grad]
    mov rdx, [g0]
    lea r8, [rbx*4]
    call gpu_up
    mov rax, [d_adv]
    mov [rsp+32], rax           ; the f32 v, back at the end
    mov rax, [d_adm]
    lea rax, [rax+rbx*2]
    mov [d_adv], rax
    mov dword [mdl_adam16], 1
    call model_adam0
    lea rcx, [opt16]
    mov edx, 1
    call model_step
    lea rcx, [opt16]
    mov edx, 2
    call model_step
    mov rcx, [u]
    mov rdx, [d_params]
    lea r8, [rbx*4]
    call gpu_down
    lea rcx, [rbx*4]
    call mem_alloc
    mov r15, rax                ; m then v, bf16
    mov rcx, r15
    mov rdx, [d_adm]
    lea r8, [rbx*4]
    call gpu_down
    mov dword [mdl_adam16], 0
    mov rax, [rsp+32]
    mov [d_adv], rax

    ; the f32 constants, made the way model_step and the kernel make them
    lea rsi, [ac]
    cvtsd2ss xmm0, [opt16+OP_B1]
    movss [rsi], xmm0
    cvtsd2ss xmm0, [opt16+OP_B2]
    movss [rsi+4], xmm0
    mov eax, __?float32?__(1.0)
    movd xmm0, eax
    subss xmm0, [rsi]
    movss [rsi+8], xmm0
    movd xmm0, eax
    subss xmm0, [rsi+4]
    movss [rsi+12], xmm0
    cvtsd2ss xmm0, [opt16+OP_LR]
    movss [rsi+16], xmm0
    cvtsd2ss xmm0, [opt16+OP_EPS]
    movss [rsi+20], xmm0
    cvtsd2ss xmm1, [opt16+OP_WD]
    mulss xmm1, [rsi+16]
    movss [rsi+24], xmm1
    xor dword [rsi+16], 0x80000000  ; -lr and -lr*wd, for the fmas
    xor dword [rsi+24], 0x80000000
    mov r12d, 1
.bc:
    movsd xmm0, [opt16+OP_B1]
    call math_log
    cvtsi2sd xmm1, r12
    mulsd xmm0, xmm1
    call math_exp
    movsd xmm1, [c_one]
    subsd xmm1, xmm0
    movsd xmm0, [c_one]
    divsd xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    lea rsi, [ac]
    movss [rsi+r12*8+20], xmm0  ; bc1 at 28 + 8(t-1)
    movsd xmm0, [opt16+OP_B2]
    call math_log
    cvtsi2sd xmm1, r12
    mulsd xmm0, xmm1
    call math_exp
    movsd xmm1, [c_one]
    subsd xmm1, xmm0
    movsd xmm0, [c_one]
    divsd xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    lea rsi, [ac]
    movss [rsi+r12*8+24], xmm0  ; bc2
    inc r12d
    cmp r12d, 2
    jbe .bc

    mov rsi, [w0]
    mov rdi, [g0]
    mov r13, [mdl+MD_NDEC]
    xor r14d, r14d              ; mismatches
    xor r12d, r12d
.e:
    cmp r12, rbx
    jae .ed
    vmovss xmm0, [rdi+r12*4]    ; g
    vmovss xmm4, [rsi+r12*4]    ; p
    vxorps xmm1, xmm1, xmm1     ; m
    vxorps xmm2, xmm2, xmm2     ; v
    lea r8, [ac+28]             ; this step's bc1, bc2
    mov r9d, 2
.t:
    lea rcx, [ac]
    vmulss xmm1, xmm1, [rcx]
    vfmadd231ss xmm1, xmm0, [rcx+8]
    vmulss xmm3, xmm0, xmm0
    vmulss xmm2, xmm2, [rcx+4]
    vfmadd231ss xmm2, xmm3, [rcx+12]
    vmulss xmm3, xmm2, [r8+4]
    vsqrtss xmm3, xmm3, xmm3
    vaddss xmm3, xmm3, [rcx+20]
    vmulss xmm5, xmm1, [r8]
    vdivss xmm5, xmm5, xmm3
    cmp r12, r13
    jae .nod
    vfmadd231ss xmm4, xmm4, [rcx+24]    ; p - lr*wd*p
.nod:
    vfmadd231ss xmm4, xmm5, [rcx+16]    ; p - lr*u
    ; m and v go to bf16 and come back that way next step
    vmovd eax, xmm1
    mov edx, eax
    shr edx, 16
    and edx, 1
    lea eax, [rax+rdx+0x7fff]
    shr eax, 16
    mov r10d, eax
    shl eax, 16
    vmovd xmm1, eax
    vmovd eax, xmm2
    mov edx, eax
    shr edx, 16
    and edx, 1
    lea eax, [rax+rdx+0x7fff]
    shr eax, 16
    mov r11d, eax
    shl eax, 16
    vmovd xmm2, eax
    add r8, 8
    dec r9d
    jnz .t
    vmovd eax, xmm4
    mov rdx, [u]
    cmp eax, [rdx+r12*4]
    jne .bad
    cmp r10w, [r15+r12*2]
    jne .bad
    lea rdx, [r15+rbx*2]
    cmp r11w, [rdx+r12*2]
    je .ok
.bad:
    inc r14d
.ok:
    inc r12
    jmp .e
.ed:
    mov rcx, r15
    call mem_free
    test r14d, r14d
    check z, "adamw16, two steps: weights, m and v the same bits as the cpu"
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; xmm0 = mean loss of a forward pass over the batch
loss:
    sub rsp, 40
    call model_zero
    lea rcx, [mb]
    mov edx, FW_LOSS
    call model_fwd
    call model_loss
    divsd xmm0, [ldiv]
    add rsp, 40
    ret

section .rdata
align 8
opt     dq 1e-2, 0.9, 0.95, 1e-8, 0.1, 1.0     ; lr b1 b2 eps wd clip
opt16   dq 1e-2, 0.9, 0.95, 1e-8, 0.1, 0.0     ; no clipping, so g goes in as it is
c_1em6  dq 1e-6
c_one   dq 1.0
