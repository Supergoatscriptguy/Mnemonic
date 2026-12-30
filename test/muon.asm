; muon=1: two optimizer steps on a tiny model from random gradients, against the same
; math on the cpu with every bf16 rounding redone (the matmuls only differ in the
; order they add). E and the norm weights go through adam as before (checked on the
; first step). then the first step again, bit for bit. all of it once with one layer,
; and once with two under fp8 keeping only E's bf16 copy (the second layer's offsets,
; and the fp8 weight copies following muon's step). and one layer with f32 moments
; (muon=1 without adam16).
; then the settings on top (muon_ema, muon_wd, muon_cautious, muon_wd_end, matrix_lr):
; with muon_steps=0 nothing but elementwise math and one sum is left, so the cpu can
; be bit for bit, the sum added in the order sumsq and colsum add it
; uses: gpu\cuda gpu\kernels model\model
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "test/check.inc"

TD    equ 128                   ; and QD = KVD = TD (2 heads, 2 kv heads of 64)
TF    equ 384                   ; so the gate and up blocks are tall
TV    equ 512
E     equ TV * TD
QKV   equ 3 * TD
LSIZE equ TD * (QKV + TD + 3 * TF)
NDMAX equ E + 2 * LSIZE         ; room for two layers, [ndec] and [np] are the run's
NPMAX equ NDMAX + 5 * TD
NKMAX equ TF * TD
SMAX  equ TD

section .rdata
align 8
section .data
align 8
opt     dq 1e-2, 0.9, 0.95, 1e-8, 0.1, 1.0      ; lr, b1, b2, eps, wd, clip
section .rdata
align 8
c_gstd  dq 1e-2                 ; big enough that clipping kicks in
c_beta  dd 0.95
c_one   dd 1.0
c_eps6  dd 1.0e-6
c_eps7  dd 1.0e-7
c_na    dd 3.4445
c_nb    dd -4.7750
c_nc    dd 2.0315
c_mscl  dq 0.2
c_done  dq 1.0
opt0    dq 1e-2, 0.9, 0.95, 1e-8, 0.1, 0.0      ; no clipping: its factor comes from a sum
c_beta0 dq 0.85
c_beta1 dq 0.95
c_bstp  dq 300.0
c_bmom  dd 0.85, 0.9, 0.95      ; mom(t) at steps 0, 150 and 450 of a 300 step warmup
c_wdf   dq 1.0, 0.85, 0.55      ; and 1 - t/1000 there
steps   dq 0, 150, 450
align 8
; name, ema, nesterov, cautious, falling wd, muon_wd (0: wd), matrix_lr, the
; schedule's multiplier
%macro case 8
    dq %1, %2, %3, %4, %5
    dq __?float64?__(%6), __?float64?__(%7), __?float64?__(%8)
%endmacro
CS_NAME equ 0
CS_EMA  equ 8
CS_NEST equ 16
CS_CAUT equ 24
CS_END  equ 32
CS_WD   equ 40
CS_MLR  equ 48
CS_MULT equ 56
CS_SIZE equ 64
cases:
    case n_off, 0, 1, 0, 0, 0.0, 0.0, 1.0
    case n_ema, 1, 1, 0, 0, 0.0, 0.0, 1.0
    case n_emap, 1, 0, 0, 0, 0.0, 0.0, 1.0
    case n_wd, 0, 1, 0, 0, 8.0, 0.0, 1.0
    case n_caut, 0, 1, 1, 0, 8.0, 0.0, 1.0
    case n_caut1, 0, 1, 1, 0, 0.0, 0.0, 1.0
    case n_end, 0, 1, 0, 1, 8.0, 0.0, 1.0
    case n_end1, 0, 1, 0, 1, 0.0, 0.0, 1.0
    case n_mlr, 0, 1, 0, 0, 0.0, 0.02, 0.5
casex:
    case n_all, 1, 1, 1, 1, 8.0, 0.02, 0.5
    dq 0
n_off   db "all off", 0
n_ema   db "muon_ema", 0
n_emap  db "muon_ema without nesterov", 0
n_wd    db "muon_wd", 0
n_caut  db "muon_wd, cautious", 0
n_caut1 db "cautious on plain wd", 0
n_end   db "muon_wd falling", 0
n_end1  db "wd falling", 0
n_mlr   db "matrix_lr, square, tall and wide", 0
n_all   db "all of them", 0
s_case  db "    ", 0
m_bits  db "weights and momentum bit for bit at steps 0, 150 and 450", 0
m_tabs  db "E and the norms: the same bytes as with everything off", 0
m_both  db "the cautious mask fell both ways", 0

align 16
c_abs   dd 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff
; (offset, rows, cols) of every muon block
blocks  dq E,                   TD, TD          ; q
        dq E + TD*TD,           TD, TD          ; k
        dq E + 2*TD*TD,         TD, TD          ; v
        dq E + QKV*TD,          TD, TD          ; o
        dq E + (QKV+TD)*TD,     TF, TD          ; gate
        dq E + (QKV+TD+TF)*TD,  TF, TD          ; up
        dq E + (QKV+TD+2*TF)*TD, TD, TF         ; down
NBLOCKS equ 7

section .bss
alignb 16
hg      resd NPMAX * 2          ; the two steps' gradients, the second at [phg2]
hw0     resd NPMAX              ; weights before
hw1     resd NPMAX              ; after step 1, from the gpu
hw2     resd NPMAX              ; after step 2
hwx     resd NPMAX              ; after, from the cpu
hm      resd NPMAX              ; the cpu's momentum, bf16 values
hmg     resd NDMAX - E          ; the gpu's, muon params only (bf16 or f32)
f32m    resd 1                  ; 1 = adam16=0
hbf     resw NPMAX
nl      resq 1
ndec    resq 1
np      resq 1
nbf     resq 1                  ; params with a bf16 copy
phg2    resq 1
loff    resq 1                  ; the layer a block is in, as a param offset
htok    resw 2 * 65
mb      resb MB_SIZE
pg      resq 1                  ; the step being redone: its gradient,
pw      resq 1                  ; the weights it started from,
pa      resq 1                  ; and what the gpu made of them
adamon  resd 1
gx      resd NKMAX
gy      resd NKMAX
gr      resd NKMAX
ga      resd SMAX * SMAX
gt      resd SMAX * SMAX
gb      resd SMAX * SMAX
rng     resb RNG_SIZE
coef    resd 1                  ; clip factor, f32
nlrwd   resd 1                  ; -lr wd
nlrsc   resd 1
worst   resq 1
; what the reference does
r_ema   resd 1
r_nest  resd 1
r_caut  resd 1
r_mom   resd 1                  ; this step's momentum, f32
r_wd    resq 1                  ; this step's decay
r_mlr   resq 1                  ; matrix_lr * multiplier, 0 = lr * 0.2 sqrt(long side)
r_steps resq 1
ndecay  resq 1                  ; weights the cautious mask decayed,
nheld   resq 1                  ; and the ones it didn't
nlrsc_  resd 1
nwd_    resd 1
acc     resd 256                ; sumsq's threads, one block of them
red     resd 8
hoff    resd NPMAX              ; step 0 with everything off
hprev   resd NPMAX
hnow    resd NPMAX
bad     resq 1

section .text

global start
start:
    sub rsp, 40
    call lib_init
    call gpu_init
    xor ecx, ecx
    call pool_init
    call model_config           ; no config: the muon defaults
    call plain_ref
    say "one layer", 13, 10
    mov ecx, 1
    call run
    say "two layers, fp8 with only E's bf16 copy", 13, 10
    mov dword [mdl_fp8], 1
    mov dword [mdl_bfall], 0
    mov ecx, 2
    call run
    say "one layer, f32 moments", 13, 10
    mov dword [mdl_fp8], 0
    mov dword [mdl_bfall], 1
    mov dword [f32m], 1
    mov ecx, 1
    call run
    say "muon's settings, muon_steps=0", 13, 10
    mov dword [f32m], 0
    call offstep
    lea rsi, [cases]
.cs:
    cmp qword [rsi+CS_NAME], 0
    je .f32
    call piece
    add rsi, CS_SIZE
    jmp .cs
.f32:
    say "  f32 moments", 13, 10
    mov dword [f32m], 1
    call offstep
    lea rsi, [casex]
    call piece
    jmp t_done

; the reference as the plain muon=1 runs want it
plain_ref:
    mov dword [r_ema], 0
    mov dword [r_nest], 1
    mov dword [r_caut], 0
    mov eax, [c_beta]
    mov [r_mom], eax
    mov rax, [opt+OP_WD]
    mov [r_wd], rax
    mov qword [r_mlr], 0
    mov qword [r_steps], 5
    ret

; ecx = layers. the model, its weights and two gradients
setup:
    push rbx
    sub rsp, 32
    mov [nl], rcx
    imul rax, rcx, LSIZE
    add rax, E
    mov [ndec], rax
    lea rcx, [rcx*2+1]
    imul rcx, rcx, TD
    add rax, rcx
    mov [np], rax
    mov [nbf], rax
    cmp dword [mdl_fp8], 0
    je .allbf
    mov qword [nbf], E
.allbf:
    lea rdx, [hg]
    lea rax, [rdx+rax*4]
    mov [phg2], rax
    lea rdi, [hm]               ; momentum starts from zero again
    mov ecx, NPMAX
    xor eax, eax
    rep stosd
    mov rax, [nl]
    mov [mdl+MD_L], rax
    mov qword [mdl+MD_D], TD
    mov qword [mdl+MD_H], 2
    mov qword [mdl+MD_KVH], 2
    mov qword [mdl+MD_F], TF
    mov qword [mdl+MD_V], TV
    mov qword [mdl+MD_T], 64
    mov qword [mdl+MD_B], 2
    mov dword [mdl_fast], 1
    mov eax, [f32m]
    xor eax, 1
    mov [mdl_adam16], eax
    mov dword [mdl_muon], 1
    mov ecx, 2
    call model_setup
    mov rax, [np]
    cmp qword [mdl+MD_NP], rax
    check e, "param count as expected"
    mov ecx, 7
    call model_init

    ; two random gradients, the same each time
    lea rcx, [rng]
    mov edx, 5
    call rng_seed
    xor ebx, ebx
.g:
    lea rcx, [rng]
    call rng_normal
    mulsd xmm0, [c_gstd]
    cvtsd2ss xmm0, xmm0
    lea rax, [hg]
    movss [rax+rbx*4], xmm0
    inc ebx
    mov rax, [np]
    add rax, rax
    cmp rbx, rax
    jb .g
    add rsp, 32
    pop rbx
    ret

; ecx = layers
run:
    push rbx
    sub rsp, 32
    call setup
    lea rcx, [hw0]
    call get_w
    lea rcx, [hg]
    mov edx, 1
    call gpu_step
    lea rcx, [hw1]
    call get_w

    lea rax, [hg]
    mov [pg], rax
    lea rax, [hw0]
    mov [pw], rax
    lea rax, [hw1]
    mov [pa], rax
    mov dword [adamon], 1
    call reference
    call worst_block
    ; newton-schulz blows up the accumulation order in the tiny singular values
    close_to 0.0, 2e-2, "muon blocks vs the cpu: worst |diff| / |step|"

    ; adam's side: E and the norms
    xorpd xmm0, xmm0
    xor ecx, ecx
    mov rdx, E
    call maxdiff
    mov rcx, [ndec]
    mov rdx, [np]
    sub rdx, rcx
    call maxdiff
    close_to 0.0, 1e-6, "adam on E and the norms matches the cpu (max abs diff)"

    ; the bf16 copy follows the new weights
    lea rcx, [hbf]
    mov rdx, [d_bf]
    mov r8, [nbf]
    add r8, r8
    call gpu_down
    xor ecx, ecx
    xor ebx, ebx                ; mismatches
.bfc:
    lea rax, [hw1]
    mov eax, [rax+rcx*4]
    mov edx, eax
    shr edx, 16
    and edx, 1
    lea eax, [rax+rdx+0x7fff]
    shr eax, 16
    lea rdx, [hbf]
    cmp ax, [rdx+rcx*2]
    je .bfok
    inc ebx
.bfok:
    inc ecx
    cmp rcx, [nbf]
    jb .bfc
    test ebx, ebx
    check z, "the bf16 copy is the new weights rounded"
    cmp dword [mdl_fp8], 0
    je .nof8
    call fp8_follows
.nof8:

    ; a second step, so the momentum and its nesterov term are in it
    mov rcx, [phg2]
    mov edx, 2
    call gpu_step
    lea rcx, [hw2]
    call get_w
    mov rax, [phg2]
    mov [pg], rax
    lea rax, [hw1]
    mov [pw], rax
    lea rax, [hw2]
    mov [pa], rax
    mov dword [adamon], 0
    call reference
    call worst_block
    close_to 0.0, 2e-2, "a second step, with momentum in it"

    cmp dword [f32m], 0
    jne .mom32
    lea rcx, [hmg]
    mov rdx, [d_adm]
    add rdx, E * 2
    mov r8, [ndec]
    sub r8, E
    add r8, r8
    call gpu_down
    xor ecx, ecx
    xor ebx, ebx                ; values more than one bf16 step apart
.mc:
    lea rax, [hmg]
    movzx eax, word [rax+rcx*2]
    lea rdx, [hm]
    mov edx, [rdx+rcx*4+E*4]
    shr edx, 16
    sub eax, edx
    cdq
    xor eax, edx
    sub eax, edx
    cmp eax, 1
    jbe .mcok
    inc ebx
.mcok:
    inc ecx
    mov rax, [ndec]
    sub rax, E
    cmp rcx, rax
    jb .mc
    test ebx, ebx
    check z, "muon's momentum matches the cpu"
    jmp .momdone
.mom32:
    lea rcx, [hmg]
    mov rdx, [d_adm]
    add rdx, E * 4
    mov r8, [ndec]
    sub r8, E
    shl r8, 2
    call gpu_down
    xorps xmm2, xmm2            ; max |diff|
    xorps xmm3, xmm3            ; max |cpu|
    xor ecx, ecx
    mov rax, [ndec]
    sub rax, E
.mf:
    lea rdx, [hm]
    movss xmm1, [rdx+rcx*4+E*4]
    lea rdx, [hmg]
    movss xmm0, [rdx+rcx*4]
    subss xmm0, xmm1
    andps xmm0, [c_abs]
    andps xmm1, [c_abs]
    pmaxud xmm2, xmm0           ; as integers, so a nan sticks
    pmaxud xmm3, xmm1
    inc rcx
    cmp rcx, rax
    jb .mf
    divss xmm2, xmm3
    cvtss2sd xmm0, xmm2
    close_to 0.0, 1e-5, "muon's f32 momentum matches the cpu (max diff / max)"
.momdone:

    ; and it's deterministic
    mov rcx, [d_params]
    lea rdx, [hw0]
    mov r8, [np]
    shl r8, 2
    call gpu_up
    call model_adam0
    lea rcx, [hg]
    mov edx, 1
    call gpu_step
    lea rcx, [hwx]              ; reused, the reference is done with it
    call get_w
    lea rsi, [hwx]
    lea rdi, [hw1]
    mov rcx, [np]
    repe cmpsd
    check e, "the same step twice: the same weights, bit for bit"
    add rsp, 32
    pop rbx
    ret

; the fp8 copies are what the forward reads: after a step its loss has to be the
; same as after making them again from the new weights
fp8_follows:
    push rbx
    sub rsp, 48                 ; [rsp+32] = the loss
    xor ebx, ebx
.t:
    mov eax, ebx
    imul eax, eax, 37
    and eax, TV - 1
    lea rdx, [htok]
    mov [rdx+rbx*2], ax
    inc ebx
    cmp ebx, 2 * 65
    jb .t
    mov ecx, 4096
    call gpu_alloc
    mov [mb+MB_TOK], rax
    mov rcx, rax
    lea rdx, [htok]
    mov r8d, 2 * 65 * 2
    call gpu_up
    mov qword [mb+MB_B], 2
    mov qword [mb+MB_T], 64
    mov eax, __?float32?__(0.0078125)
    mov [mb+MB_SCALE], eax
    call floss
    movsd [rsp+32], xmm0
    call model_cast
    call floss
    movq rax, xmm0
    cmp rax, [rsp+32]
    check e, "fp8 copies follow muon's step (same loss as after model_cast)"
    add rsp, 48
    pop rbx
    ret

floss:
    sub rsp, 40
    call model_zero
    lea rcx, [mb]
    mov edx, FW_LOSS
    call model_fwd
    call model_loss
    add rsp, 40
    ret

; rcx = the gradient, rdx = the step number
gpu_step:
    lea r8, [opt]
gpu_step_with:                  ; r8 = the settings
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rdx
    mov rsi, r8
    mov rdx, rcx
    mov rcx, [d_grad]
    mov r8, [np]
    shl r8, 2
    call gpu_up
    mov rcx, rsi
    mov rdx, rbx
    call model_step
    call gpu_sync
    add rsp, 40
    pop rsi
    pop rbx
    ret

; a fresh model and its step 0 with every setting off, into hoff
offstep:
    sub rsp, 40
    mov ecx, 1
    call setup
    lea rcx, [hw0]
    call get_w
    mov qword [mn_steps], 0
    mov dword [mn_ema], 0
    mov dword [mn_nest], 1
    mov dword [mn_caut], 0
    mov dword [mn_wdend], 0
    mov qword [mn_wd], 0
    mov qword [mn_matlr], 0
    lea rcx, [hg]
    mov edx, 1
    lea r8, [opt0]
    call gpu_step_with
    lea rcx, [hoff]
    call get_w
    add rsp, 40
    ret

; rsi = a case. three steps from the same start, each redone on the cpu
piece:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rcx, [s_case]
    call print_z
    mov rcx, [rsi+CS_NAME]
    call print_z
    say 13, 10
    mov eax, [rsi+CS_EMA]
    mov [mn_ema], eax
    mov [r_ema], eax
    mov eax, [rsi+CS_NEST]
    mov [mn_nest], eax
    mov [r_nest], eax
    mov eax, [rsi+CS_CAUT]
    mov [mn_caut], eax
    mov [r_caut], eax
    mov eax, [rsi+CS_END]
    mov [mn_wdend], eax
    mov rax, [rsi+CS_WD]
    mov [mn_wd], rax
    mov rax, [rsi+CS_MLR]
    mov [mn_matlr], rax
    mov rax, [rsi+CS_MULT]
    mov [mn_mult], rax
    movsd xmm0, [rsi+CS_MLR]
    mulsd xmm0, [rsi+CS_MULT]
    movsd [r_mlr], xmm0
    mov rax, [c_beta0]
    mov [mn_beta0], rax
    mov rax, [c_beta1]
    mov [mn_beta], rax
    mov rax, [c_bstp]
    mov [mn_bsteps], rax
    mov qword [mn_total], 1000
    mov qword [mn_steps], 0
    mov qword [r_steps], 0
    xor eax, eax
    mov [bad], rax
    mov [ndecay], rax
    mov [nheld], rax

    ; back to the start
    mov rcx, [d_params]
    lea rdx, [hw0]
    mov r8, [np]
    shl r8, 2
    call gpu_up
    call model_cast
    call model_adam0
    lea rdi, [hm]
    mov ecx, NPMAX
    xor eax, eax
    rep stosd

    xor ebx, ebx
.step:
    lea rcx, [hprev]
    call get_w
    ; what the step should use
    mov eax, [c_beta]
    cmp dword [r_ema], 0
    je .mom
    lea rax, [c_bmom]
    mov eax, [rax+rbx*4]
.mom:
    mov [r_mom], eax
    movsd xmm0, [rsi+CS_WD]
    xorpd xmm1, xmm1
    ucomisd xmm0, xmm1
    jne .own
    movsd xmm0, [opt0+OP_WD]
.own:
    cmp dword [rsi+CS_END], 0
    je .wd
    lea rax, [c_wdf]
    mulsd xmm0, [rax+rbx*8]
.wd:
    movsd [r_wd], xmm0
    ; the two gradients by turns, so the momentum has something to average
    lea rcx, [hg]
    test ebx, 1
    jz .g
    mov rcx, [phg2]
.g:
    mov [pg], rcx
    lea rax, [steps]
    mov rdx, [rax+rbx*8]
    inc rdx
    lea r8, [opt0]
    call gpu_step_with
    lea rcx, [hnow]
    call get_w
    lea rax, [hprev]
    mov [pw], rax
    mov dword [adamon], 0
    call reference_with0
    call count_bad
    test ebx, ebx
    jnz .next
    ; E and the norms don't see any of this
    push rsi
    lea rsi, [hnow]
    lea rdi, [hoff]
    mov ecx, E
    repe cmpsd
    sete al
    mov rcx, [ndec]
    lea rsi, [hnow]
    lea rsi, [rsi+rcx*4]
    lea rdi, [hoff]
    lea rdi, [rdi+rcx*4]
    mov rcx, [np]
    sub rcx, [ndec]
    repe cmpsd
    sete dl
    pop rsi
    and al, dl
    movzx ecx, al
    lea rdx, [m_tabs]
    call t_ok
.next:
    inc ebx
    cmp ebx, 3
    jb .step

    cmp qword [bad], 0
    sete cl
    movzx ecx, cl
    lea rdx, [m_bits]
    call t_ok
    cmp dword [r_caut], 0
    je .out
    cmp qword [ndecay], 0
    setne al
    cmp qword [nheld], 0
    setne cl
    and cl, al
    movzx ecx, cl
    lea rdx, [m_both]
    call t_ok
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

reference_with0:
    push rbx
    sub rsp, 32
    ; reference() reads lr and clip from [opt]: borrow it for opt0's
    mov rbx, [opt+OP_CLIP]
    mov qword [opt+OP_CLIP], 0
    call reference
    mov [opt+OP_CLIP], rbx
    add rsp, 32
    pop rbx
    ret

; adds to [bad] every muon weight of hnow that isn't hwx's bits, and every momentum
; value on the card that isn't hm's
count_bad:
    push rsi
    push rdi
    sub rsp, 40
    lea rcx, [hmg]
    mov rdx, [d_adm]
    mov r8, [ndec]
    sub r8, E
    cmp dword [f32m], 0
    je .bf
    add rdx, E * 4
    shl r8, 2
    jmp .down
.bf:
    add rdx, E * 2
    add r8, r8
.down:
    call gpu_down
    mov rcx, E
    lea rsi, [hnow]
    lea rdi, [hwx]
.w:
    mov eax, [rsi+rcx*4]
    cmp eax, [rdi+rcx*4]
    je .wok
    inc qword [bad]
.wok:
    inc rcx
    cmp rcx, [ndec]
    jb .w
    xor ecx, ecx
    lea rsi, [hmg]
    lea rdi, [hm]
.m:
    cmp dword [f32m], 0
    jne .m32
    movzx eax, word [rsi+rcx*2]
    mov edx, [rdi+rcx*4+E*4]
    shr edx, 16
    jmp .mc
.m32:
    mov eax, [rsi+rcx*4]
    mov edx, [rdi+rcx*4+E*4]
.mc:
    cmp eax, edx
    je .mok
    inc qword [bad]
.mok:
    inc rcx
    mov rax, [ndec]
    sub rax, E
    cmp rcx, rax
    jb .m
    add rsp, 40
    pop rdi
    pop rsi
    ret

; rcx = floats, rdx = count. xmm0 = the sum of their squares, added like muon_block
; does it: sumsq's 256 blocks of 256 threads (each warp by butterfly, the warps in
; order), then colsum over the blocks
gsumsq:
    xor r8d, r8d                ; block
    pxor xmm0, xmm0             ; colsum's
.b:
    xor r9d, r9d                ; thread
.t:
    pxor xmm1, xmm1
    mov eax, r8d
    shl eax, 8
    add eax, r9d
.i:
    cmp rax, rdx
    jae .id
    movss xmm2, [rcx+rax*4]
    vfmadd231ss xmm1, xmm2, xmm2
    add rax, 65536
    jmp .i
.id:
    lea rax, [acc]
    movss [rax+r9*4], xmm1
    inc r9d
    cmp r9d, 256
    jb .t
    ; a butterfly ends with every lane at the pairwise tree's sum, lane 0 will do
    xor r9d, r9d                ; warp
.wp:
    mov r10d, 16
.o:
    xor r11d, r11d
.l:
    mov eax, r9d
    shl eax, 5
    add eax, r11d
    push rdx
    mov edx, eax
    add edx, r10d
    push rcx
    lea rcx, [acc]
    movss xmm1, [rcx+rax*4]
    addss xmm1, [rcx+rdx*4]
    movss [rcx+rax*4], xmm1
    pop rcx
    pop rdx
    inc r11d
    cmp r11d, r10d
    jb .l
    shr r10d, 1
    jnz .o
    mov eax, r9d
    shl eax, 5
    lea r10, [acc]
    mov eax, [r10+rax*4]
    lea r10, [red]
    mov [r10+r9*4], eax
    inc r9d
    cmp r9d, 8
    jb .wp
    movss xmm1, [red]
    mov eax, 1
.r:
    lea r10, [red]
    addss xmm1, [r10+rax*4]
    inc eax
    cmp eax, 8
    jb .r
    addss xmm0, xmm1
    inc r8d
    cmp r8d, 256
    jb .b
    ret

; xmm0 = the worst muon block's |gpu - cpu| / |cpu step|
worst_block:
    push rbx
    sub rsp, 32
    xorpd xmm0, xmm0
    movsd [worst], xmm0
    mov qword [loff], 0
.layer:
    xor ebx, ebx
.blk:
    imul rax, rbx, 24
    lea rcx, [blocks]
    add rcx, rax
    mov rax, [rcx+8]
    imul rax, [rcx+16]
    mov rdx, rax                ; elements
    mov rcx, [rcx]              ; offset
    add rcx, [loff]
    call block_err
    movsd xmm1, [worst]
    ucomisd xmm1, xmm1          ; a nan stays
    jp .nx
    maxsd xmm1, xmm0            ; and a new one gets in
    movsd [worst], xmm1
.nx:
    inc ebx
    cmp ebx, NBLOCKS
    jb .blk
    add qword [loff], LSIZE
    imul rax, [nl], LSIZE
    cmp [loff], rax
    jb .layer
    movsd xmm0, [worst]
    add rsp, 32
    pop rbx
    ret

; rcx = host buffer for the weights
get_w:
    sub rsp, 40
    mov rdx, [d_params]
    mov r8, [np]
    shl r8, 2
    call gpu_down
    add rsp, 40
    ret

; xmm0 = f64 -> eax = it rounded to bf16, as f32 bits
rbf:
    cvtsd2ss xmm0, xmm0
rbf32:                          ; or from xmm0 = f32
    movd eax, xmm0
    mov edx, eax
    shr edx, 16
    and edx, 1
    lea eax, [rax+rdx+0x7fff]
    and eax, 0xffff0000
    ret

; rcx = a, r8 = stride a (bytes), rdx = b, r9 = stride b, r10d = len.
; xmm0 = their dot product in f64
dot:
    xorpd xmm0, xmm0
.l:
    cvtss2sd xmm1, [rcx]
    cvtss2sd xmm2, [rdx]
    mulsd xmm1, xmm2
    addsd xmm0, xmm1
    add rcx, r8
    add rdx, r9
    dec r10d
    jnz .l
    ret

; the whole step into hwx, from [pg] and the weights at [pw]
reference:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    ; clip factor from |g|^2, in f32 like the kernel
    xorpd xmm0, xmm0
    xor ecx, ecx
    mov rax, [pg]
.n:
    cvtss2sd xmm1, [rax+rcx*4]
    mulsd xmm1, xmm1
    addsd xmm0, xmm1
    inc ecx
    cmp rcx, [np]
    jb .n
    cvtsd2ss xmm0, xmm0
    sqrtss xmm0, xmm0
    addss xmm0, [c_eps6]
    movss xmm1, [c_one]
    cmp qword [opt+OP_CLIP], 0
    je .coef
    cvtsd2ss xmm1, [opt+OP_CLIP]
    divss xmm1, xmm0
    minss xmm1, [c_one]
.coef:
    movss [coef], xmm1
    ; -lr wd
    cvtsd2ss xmm0, [opt+OP_LR]
    cvtsd2ss xmm1, [opt+OP_WD]
    mulss xmm0, xmm1
    pxor xmm1, xmm1
    subss xmm1, xmm0
    movss [nlrwd], xmm1
    mov rsi, [pw]
    lea rdi, [hwx]
    mov rcx, [np]
    rep movsd
    mov qword [loff], 0
.layer:
    xor ebx, ebx
.b:
    imul rax, rbx, 24
    lea rcx, [blocks]
    add rcx, rax
    mov rdx, [rcx+8]
    mov r8, [rcx+16]
    mov rcx, [rcx]
    add rcx, [loff]
    call ref_block
    inc ebx
    cmp ebx, NBLOCKS
    jb .b
    add qword [loff], LSIZE
    imul rax, [nl], LSIZE
    cmp [loff], rax
    jb .layer
    cmp dword [adamon], 0       ; ref_adam only does step 1
    je .done
    xor ecx, ecx
    mov rdx, E
    mov r8d, 1                  ; E decays, the norms don't
    call ref_adam
    mov rcx, [ndec]
    mov rdx, [np]
    sub rdx, rcx
    xor r8d, r8d
    call ref_adam
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = first param, rdx = count, r8d = decay. adamw16 step 1 (m, v from zero)
ref_adam:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 8
    mov rbx, rcx
    lea rsi, [rcx+rdx]          ; end
    mov r12d, r8d
    ; bias corrections for t = 1: 1/(1-b)
    movsd xmm5, [c_done]
    subsd xmm5, [opt+OP_B1]
    movsd xmm4, [c_done]
    divsd xmm4, xmm5
    cvtsd2ss xmm4, xmm4         ; bc1
    movsd xmm5, [c_done]
    subsd xmm5, [opt+OP_B2]
    movsd xmm3, [c_done]
    divsd xmm3, xmm5
    cvtsd2ss xmm3, xmm3         ; bc2
.p:
    cmp rbx, rsi
    jae .done
    mov rax, [pg]
    movss xmm0, [rax+rbx*4]
    mulss xmm0, [coef]          ; g
    cvtsd2ss xmm1, [opt+OP_B1]
    movss xmm5, [c_one]
    subss xmm5, xmm1
    mulss xmm5, xmm0            ; m = (1-b1) g
    movaps xmm1, xmm0
    mulss xmm1, xmm0            ; g^2
    cvtsd2ss xmm2, [opt+OP_B2]
    movss xmm0, [c_one]
    subss xmm0, xmm2
    mulss xmm1, xmm0            ; v = (1-b2) g^2
    mulss xmm1, xmm3            ; vhat
    sqrtss xmm1, xmm1
    cvtsd2ss xmm2, [opt+OP_EPS]
    addss xmm1, xmm2
    mulss xmm5, xmm4            ; mhat
    divss xmm5, xmm1
    lea rax, [hwx]
    movss xmm0, [rax+rbx*4]
    test r12d, r12d
    jz .nd
    movaps xmm1, xmm0
    vfmadd231ss xmm0, xmm1, [nlrwd]
.nd:
    cvtsd2ss xmm1, [opt+OP_LR]
    pxor xmm2, xmm2
    subss xmm2, xmm1
    vfmadd231ss xmm0, xmm5, xmm2        ; p - lr mhat / (sqrt vhat + eps)
    movss [rax+rbx*4], xmm0
    inc rbx
    jmp .p
.done:
    add rsp, 8
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = offset, rdx = rows, r8 = cols. momentum, newton-schulz, apply.
; r14 = short side, r15 = long side
ref_block:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp, 56                 ; [rsp+32] = elements, [rsp+40] = iteration
    mov rbx, rcx
    mov r12, rdx
    mov r13, r8
    mov r14, rdx
    mov r15, r8
    cmp rdx, r8
    jbe .dims
    mov r14, r8
    mov r15, rdx
.dims:
    mov rax, r12
    imul rax, r13
    mov [rsp+32], rax
    ; m = beta m + g, or beta m + (1-beta) g with ema (kept in bf16), x from before
    ; the rounding: g + beta m, or g + beta (m - g), or m without nesterov
    xor ecx, ecx
.x:
    mov rax, [pg]
    lea rax, [rax+rbx*4]
    movss xmm2, [rax+rcx*4]
    mulss xmm2, [coef]                  ; g
    lea r8, [hm]
    lea r8, [r8+rbx*4]
    movss xmm1, [r8+rcx*4]
    movaps xmm0, xmm2
    cmp dword [r_ema], 0
    je .sum
    movss xmm0, [c_one]
    subss xmm0, [r_mom]
    mulss xmm0, xmm2                    ; (1-beta) g
.sum:
    vfmadd231ss xmm0, xmm1, [r_mom]
    movaps xmm4, xmm0
    call rbf32
    cmp dword [f32m], 0
    je .bfm
    movd eax, xmm4
.bfm:
    mov [r8+rcx*4], eax
    cmp dword [r_nest], 0
    jne .nest
    movaps xmm2, xmm4
    jmp .xs
.nest:
    cmp dword [r_ema], 0
    jne .look
    vfmadd231ss xmm2, xmm4, [r_mom]
    jmp .xs
.look:
    movaps xmm0, xmm4
    subss xmm0, xmm2
    vfmadd231ss xmm2, xmm0, [r_mom]
.xs:
    lea rax, [gr]
    movss [rax+rcx*4], xmm2
    inc ecx
    cmp rcx, [rsp+32]
    jb .x
    lea rcx, [gr]
    mov rdx, [rsp+32]
    call gsumsq
    movss xmm3, xmm0
    sqrtss xmm3, xmm3
    addss xmm3, [c_eps7]
    movss xmm4, [c_one]
    divss xmm4, xmm3            ; 1/|x|
    xor ecx, ecx
.u:
    lea rax, [gr]
    movss xmm0, [rax+rcx*4]
    mulss xmm0, xmm4
    call rbf32
    lea rdx, [gx]
    mov [rdx+rcx*4], eax
    inc ecx
    cmp rcx, [rsp+32]
    jb .u

    mov qword [rsp+40], 0
.it:
    mov rax, [rsp+40]
    cmp rax, [r_steps]
    jae .upd
    ; A = gram matrix of the short side
    xor esi, esi                ; i
.ai:
    xor edi, edi                ; j
.aj:
    cmp r12, r13
    ja .at
    ; rows i and j of X
    mov rax, rsi
    imul rax, r13
    lea rcx, [gx]
    lea rcx, [rcx+rax*4]
    mov rax, rdi
    imul rax, r13
    lea rdx, [gx]
    lea rdx, [rdx+rax*4]
    mov r8d, 4
    mov r9d, 4
    mov r10d, r13d
    jmp .ad
.at:
    ; columns i and j
    lea rcx, [gx]
    lea rcx, [rcx+rsi*4]
    lea rdx, [gx]
    lea rdx, [rdx+rdi*4]
    lea r8, [r13*4]
    mov r9, r8
    mov r10d, r12d
.ad:
    call dot
    call rbf
    mov rcx, rsi
    imul rcx, r14
    add rcx, rdi
    lea rdx, [ga]
    mov [rdx+rcx*4], eax
    ; T = cA + bI
    movd xmm0, eax
    mulss xmm0, [c_nc]
    cmp rsi, rdi
    jne .td
    movss xmm0, [c_nc]
    movd xmm1, eax
    vfmadd213ss xmm0, xmm1, [c_nb]
.td:
    call rbf32
    lea rdx, [gt]
    mov [rdx+rcx*4], eax
    inc edi
    cmp rdi, r14
    jb .aj
    inc esi
    cmp rsi, r14
    jb .ai
    ; B = T A^T
    xor esi, esi
.bi:
    xor edi, edi
.bj:
    mov rax, rsi
    imul rax, r14
    lea rcx, [gt]
    lea rcx, [rcx+rax*4]
    mov rax, rdi
    imul rax, r14
    lea rdx, [ga]
    lea rdx, [rdx+rax*4]
    mov r8d, 4
    mov r9d, 4
    mov r10d, r14d
    call dot
    call rbf
    mov rcx, rsi
    imul rcx, r14
    add rcx, rdi
    lea rdx, [gb]
    mov [rdx+rcx*4], eax
    inc edi
    cmp rdi, r14
    jb .bj
    inc esi
    cmp rsi, r14
    jb .bi
    ; X' = aX + B X, or aX + X B^T for a tall one. rows rsi, cols rdi
    xor esi, esi
.yi:
    xor edi, edi
.yj:
    cmp r12, r13
    ja .yt
    ; row i of B with column j of X
    mov rax, rsi
    imul rax, r14
    lea rcx, [gb]
    lea rcx, [rcx+rax*4]
    lea rdx, [gx]
    lea rdx, [rdx+rdi*4]
    mov r8d, 4
    lea r9, [r13*4]
    mov r10d, r14d
    jmp .yd
.yt:
    ; row i of X with row j of B
    mov rax, rsi
    imul rax, r13
    lea rcx, [gx]
    lea rcx, [rcx+rax*4]
    mov rax, rdi
    imul rax, r14
    lea rdx, [gb]
    lea rdx, [rdx+rax*4]
    mov r8d, 4
    mov r9d, 4
    mov r10d, r14d
.yd:
    call dot
    mov rcx, rsi
    imul rcx, r13
    add rcx, rdi
    lea rax, [gx]
    movss xmm1, [rax+rcx*4]
    mulss xmm1, [c_na]
    cvtss2sd xmm1, xmm1
    addsd xmm0, xmm1
    call rbf
    lea rdx, [gy]
    mov [rdx+rcx*4], eax
    inc edi
    cmp rdi, r13
    jb .yj
    inc esi
    cmp rsi, r12
    jb .yi
    lea rsi, [gy]
    lea rdi, [gx]
    mov rcx, [rsp+32]
    rep movsd
    inc qword [rsp+40]
    jmp .it
.upd:
    ; -lr 0.2 sqrt(long side), or with matrix_lr its own lr sqrt(max(1, rows/cols))
    ; and X as it is. -lr wd either way, with the lr that's in use
    cmp qword [r_mlr], 0
    jne .mlr
    cvtsi2sd xmm0, r15
    sqrtsd xmm0, xmm0
    mulsd xmm0, [c_mscl]
    cvtsd2ss xmm0, xmm0
    cvtsd2ss xmm1, [opt+OP_LR]
    jmp .rates
.mlr:
    cvtsi2sd xmm2, r12
    cvtsi2sd xmm0, r13
    divsd xmm2, xmm0
    maxsd xmm2, [c_done]
    sqrtsd xmm2, xmm2
    mulsd xmm2, [r_mlr]
    cvtsd2ss xmm1, xmm2
    movss xmm0, [c_one]
.rates:
    mulss xmm0, xmm1
    pxor xmm2, xmm2
    subss xmm2, xmm0
    movss [nlrsc], xmm2
    cvtsd2ss xmm0, [r_wd]
    mulss xmm0, xmm1
    pxor xmm2, xmm2
    subss xmm2, xmm0
    movss [nlrwd], xmm2
    xor ecx, ecx
.w:
    lea rax, [hwx]
    lea rax, [rax+rbx*4]
    movss xmm0, [rax+rcx*4]
    movaps xmm2, xmm0
    lea rdx, [gx]
    movss xmm1, [rdx+rcx*4]
    cmp dword [r_caut], 0
    je .dec
    movaps xmm3, xmm1
    mulss xmm3, xmm0                    ; the old w
    pxor xmm4, xmm4
    comiss xmm3, xmm4
    jae .dec
    inc qword [nheld]
    jmp .st
.dec:
    inc qword [ndecay]
    vfmadd231ss xmm0, xmm2, [nlrwd]     ; w - lr wd w
.st:
    vfmadd231ss xmm0, xmm1, [nlrsc]
    movss [rax+rcx*4], xmm0
    inc ecx
    cmp rcx, [rsp+32]
    jb .w
    add rsp, 56
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = offset, rdx = count. xmm0 = |gpu - cpu| / |cpu - before| over those params
block_err:
    xorpd xmm0, xmm0
    xorpd xmm1, xmm1
    lea r8, [rcx*4]
    mov r9, [pa]
    add r9, r8
    lea r10, [hwx]
    add r10, r8
    mov r11, [pw]
    add r11, r8
    xor ecx, ecx
.l:
    cvtss2sd xmm2, [r9+rcx*4]
    cvtss2sd xmm3, [r10+rcx*4]
    cvtss2sd xmm4, [r11+rcx*4]
    subsd xmm2, xmm3
    mulsd xmm2, xmm2
    addsd xmm0, xmm2
    subsd xmm3, xmm4
    mulsd xmm3, xmm3
    addsd xmm1, xmm3
    inc ecx
    cmp rcx, rdx
    jb .l
    divsd xmm0, xmm1
    sqrtsd xmm0, xmm0
    ret

; rcx = offset, rdx = count, xmm0 = max so far. xmm0 = max |gpu - cpu|
maxdiff:
    lea r8, [rcx*4]
    lea r9, [hw1]
    add r9, r8
    lea r10, [hwx]
    add r10, r8
    xor ecx, ecx
.l:
    cvtss2sd xmm1, [r9+rcx*4]
    cvtss2sd xmm2, [r10+rcx*4]
    subsd xmm1, xmm2
    movq rax, xmm1
    btr rax, 63
    movq xmm1, rax
    ucomisd xmm0, xmm0          ; keep a nan once there is one
    jp .n
    maxsd xmm0, xmm1
.n:
    inc ecx
    cmp rcx, rdx
    jb .l
    ret
