; stage 5 test: the fast kernels against the naive ones.
;  - gemm_tc in every layout the model uses, against mm_ref. a transposed operand
;    has to give exactly the same bits as the plain one: same values, same
;    fragments, same order of adds
;  - flash attention forward and backward against the naive attention kernels
;  - a whole small model, fast path against naive path, and the fast path twice,
;    tensor by tensor. gradient accumulation, and fp8 with only E's bf16 copy
; bin\model long runs attention at T 2048 (24/8 heads) and a small model at
; T 4096 with recompute instead. ~1.5 GB of card memory, test.bat runs both
; uses: gpu\cuda gpu\kernels model\model
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "test/check.inc"

extern ptx_gemm, ptx_gemm_end, ptx_attn, ptx_attn_end, ptx_ops, ptx_ops_end

GM equ 640                      ; like a qkv weight gradient: 640 x 384, k over tokens
GN equ 384
GK equ 2048

section .rdata
kn_ref  db "mm_ref", 0
kn_tc   db "gemm_tc", 0
align 8
c_tol   dq 1e-4
c_one   dq 1.0

section .bss
alignb 8
kl      resb KL_SIZE
f_ref   resq 1
f_tc    resq 1
rng     resb RNG_SIZE
ha      resq 1                  ; A [M][K]
hat     resq 1                  ; A^T [K][M]
hb      resq 1                  ; B [N][K]
hbt     resq 1                  ; B^T [K][N]
hr      resq 1                  ; R [M][N] f32
hc      resq 1
hd      resq 1
da      resq 1
dat     resq 1
db_     resq 1
dbt     resq 1
dr      resq 1
dc      resq 1
dd_     resq 1
dpart   resq 1
f_split resq 1

section .text

global start
start:
    sub rsp, 40
    call lib_init
    call gpu_init
    lea rcx, [ptx_gemm]
    lea rdx, [ptx_gemm_end]
    sub rdx, rcx
    call gpu_module
    mov rbx, rax
    mov rcx, rbx
    lea rdx, [kn_ref]
    call gpu_func
    mov [f_ref], rax
    mov rcx, rbx
    lea rdx, [kn_tc]
    call gpu_func
    mov [f_tc], rax
    lea rcx, [rng]
    mov edx, 5
    call rng_seed
    call t_gemm
    cmp qword [argc], 2
    jb .short
    mov rax, [argv+8]
    cmp dword [rax], 'long'
    jne .short
    mov ecx, 1
    mov edx, 2048
    mov r8d, 24
    mov r9d, 8
    call ashape
    call t_attn
    call t_long
    jmp t_done
.short:
    mov ecx, 2
    mov edx, 256
    mov r8d, 6
    mov r9d, 2
    call ashape
    call t_attn
    call t_whole
    call t_efp8
    say "all of it again with untied=1 embed_norm=1", 13, 10
    mov qword [mdl+MD_UNTIED], 1
    mov qword [mdl+MD_ENORM], 1
    call t_whole
    call t_efp8
    call t_tabs
    jmp t_done

; ecx = B, edx = T, r8d = query heads, r9d = kv heads, for t_attn
ashape:
    mov [xb], rcx
    mov [xt], rdx
    mov [xh], r8
    mov [xkv], r9
    mov rax, rcx
    imul rax, rdx
    mov [xm], rax
    mov rax, r8
    shl rax, 6
    mov [xqd], rax
    mov r10, r9
    shl r10, 6
    mov [xkd], r10
    lea rax, [rax+r10*2]
    mov [xqkv], rax
    imul rax, [xm]
    mov [n_qkv], rax            ; M x QKV values
    mov rax, [xm]
    imul rax, [xqd]
    mov [n_qd], rax
    mov rax, [xm]
    imul rax, [xkd]
    mov [n_kd], rax
    mov rax, [xm]
    imul rax, r8
    mov [n_mh], rax
    mov rax, rcx
    imul rax, r8
    imul rax, rdx
    mov [n_row], rax            ; B H T score rows
    imul rax, rdx
    mov [n_s], rax              ; B H T T
    shr rdx, 6
    mov [n_gy], rdx
    ret

; rcx = kernel, rdx = a, r8 = b, r9 = c, then on the stack r, flags. GM x GN x GK
mm:
    push rbx
    sub rsp, 32
    lea rbx, [kl]
    mov [rbx+KL_FUNC], rcx
    mov [rbx+KL_ARGS], rdx
    mov [rbx+KL_ARGS+8], r8
    mov [rbx+KL_ARGS+16], r9
    mov qword [rbx+KL_ARGS+24], GM
    mov qword [rbx+KL_ARGS+32], GN
    mov qword [rbx+KL_ARGS+40], GK
    mov rax, [rsp+80]
    mov [rbx+KL_ARGS+48], rax
    mov rax, [rsp+88]
    mov [rbx+KL_ARGS+56], rax
    cmp rcx, [f_tc]
    je .tc
    grid GN / 16, GM / 16, 16, 16
    jmp .go
.tc:
    grid GN / 128, GM / 128, 256, 1
.go:
    mov rcx, rbx
    call gpu_launch
    call gpu_sync
    add rsp, 32
    pop rbx
    ret

; same bytes in both device buffers? rcx = one, rdx = other, r8 = bytes. zf set if so
same:
    push rsi
    push rdi
    push rbx
    sub rsp, 32
    mov rbx, r8
    mov rsi, rdx
    mov rdx, rcx
    mov rcx, [hc]
    mov r8, rbx
    call gpu_down
    mov rcx, [hd]
    mov rdx, rsi
    mov r8, rbx
    call gpu_down
    mov rsi, [hc]
    mov rdi, [hd]
    mov rcx, rbx
    repe cmpsb
    lea rsp, [rsp+32]           ; add would clobber zf
    pop rbx
    pop rdi
    pop rsi
    ret

; dd_ full of nan bits
%macro poison 0
    mov rcx, [dd_]
    mov edx, 0x7fc00001
    mov r8d, GM * GN
    CU cuMemsetD32
%endmacro

; max |c - d| / max |d| over n floats of hc, hd -> xmm0
relerr:
    vxorps xmm2, xmm2, xmm2
    vxorps xmm3, xmm3, xmm3
    mov eax, 0x7fffffff
    vmovd xmm5, eax
    mov r8, [hc]
    mov r9, [hd]
    xor eax, eax
.c:
    vmovss xmm0, [r8+rax*4]
    vmovss xmm1, [r9+rax*4]
    vsubss xmm0, xmm0, xmm1
    vandps xmm0, xmm0, xmm5
    vandps xmm1, xmm1, xmm5
    vpmaxud xmm2, xmm2, xmm0    ; as integers: a nan's bits are above inf's, so it sticks
    vpmaxud xmm3, xmm3, xmm1
    inc rax
    cmp rax, rcx
    jb .c
    vcvtss2sd xmm2, xmm2, xmm2
    vcvtss2sd xmm3, xmm3, xmm3
    vdivsd xmm0, xmm2, xmm3
    ret

; r8d = f32 bits -> r8w = bf16, nearest even
bf16:
    mov r10d, r8d
    shr r10d, 16
    and r10d, 1
    add r8d, 0x7fff
    add r8d, r10d
    shr r8d, 16
    ret

; rcx = host buffer, edx = count: random bf16 in [-1, 1)
rand_bf16:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov esi, edx
    xor edi, edi
.r:
    cmp edi, esi
    jae .done
    lea rcx, [rng]
    call rng_float
    addsd xmm0, xmm0
    subsd xmm0, [c_one]
    cvtsd2ss xmm0, xmm0
    movd r8d, xmm0
    call bf16
    mov [rbx+rdi*2], r8w
    inc edi
    jmp .r
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = src [rows][cols] u16, rdx = dst [cols][rows], r8d = rows, r9d = cols
transpose:
    push rbx
    xor r10d, r10d
.r:
    cmp r10d, r8d
    jae .done
    xor r11d, r11d
.c:
    cmp r11d, r9d
    jae .rn
    mov eax, r10d
    imul eax, r9d
    add eax, r11d
    movzx ebx, word [rcx+rax*2]
    mov eax, r11d
    imul eax, r8d
    add eax, r10d
    mov [rdx+rax*2], bx
    inc r11d
    jmp .c
.rn:
    inc r10d
    jmp .r
.done:
    pop rbx
    ret

%macro dup 3                    ; device dst, host src, bytes
    mov rcx, %3
    call gpu_alloc
    mov [%1], rax
    mov rcx, rax
    mov rdx, [%2]
    mov r8, %3
    call gpu_up
%endmacro

; a gemm call with the two stack args: kernel, a, b, c, r, flags
%macro MMT 6
    mov rax, %5
    mov [rsp+32], rax
    mov qword [rsp+40], %6
    mov rcx, [%1]
    mov rdx, [%2]
    mov r8, [%3]
    mov r9, [%4]
    call mm
%endmacro

t_gemm:
    push rbx
    push rsi
    push rdi
    sub rsp, 64
    say "matmul layouts, ", "640x384x2048", 13, 10
    mov ecx, GM * GK * 2
    call mem_alloc
    mov [ha], rax
    mov ecx, GM * GK * 2
    call mem_alloc
    mov [hat], rax
    mov ecx, GN * GK * 2
    call mem_alloc
    mov [hb], rax
    mov ecx, GN * GK * 2
    call mem_alloc
    mov [hbt], rax
    mov ecx, GM * GN * 4
    call mem_alloc
    mov [hr], rax
    mov ecx, GM * GN * 4
    call mem_alloc
    mov [hc], rax
    mov ecx, GM * GN * 4
    call mem_alloc
    mov [hd], rax
    mov rcx, [ha]
    mov edx, GM * GK
    call rand_bf16
    mov rcx, [hb]
    mov edx, GN * GK
    call rand_bf16
    mov rcx, [ha]
    mov rdx, [hat]
    mov r8d, GM
    mov r9d, GK
    call transpose
    mov rcx, [hb]
    mov rdx, [hbt]
    mov r8d, GN
    mov r9d, GK
    call transpose
    ; R: random f32
    xor ebx, ebx
.rr:
    lea rcx, [rng]
    call rng_float
    cvtsd2ss xmm0, xmm0
    mov rax, [hr]
    movss [rax+rbx*4], xmm0
    inc ebx
    cmp ebx, GM * GN
    jb .rr
    dup da, ha, GM * GK * 2
    dup dat, hat, GM * GK * 2
    dup db_, hb, GN * GK * 2
    dup dbt, hbt, GN * GK * 2
    dup dr, hr, GM * GN * 4
    mov ecx, GM * GN * 4
    call gpu_alloc
    mov [dc], rax
    mov ecx, GM * GN * 4
    call gpu_alloc
    mov [dd_], rax

    ; the reference, plain layout, into dd. then the tensor cores into dc
    MMT f_ref, da, db_, dd_, 0, 0
    MMT f_tc, da, db_, dc, 0, 0
    mov rcx, [hc]
    mov rdx, [dc]
    mov r8d, GM * GN * 4
    call gpu_down
    mov rcx, [hd]
    mov rdx, [dd_]
    mov r8d, GM * GN * 4
    call gpu_down
    mov ecx, GM * GN
    call relerr
    movsd [rsp+48], xmm0
    movsd xmm1, [c_tol]
    comisd xmm1, xmm0           ; tol > err, so a nan fails
    seta cl
    movzx ecx, cl
    lea rdx, [m_nt]
    movsd xmm2, [rsp+48]
    call t_okf

    ; every other layout has to match the plain one exactly. dc = plain, dd = test,
    ; refilled with nan bits each time so a kernel that writes nothing can't pass
    poison
    MMT f_tc, da, dbt, dd_, 0, MM_TB
    mov rcx, [dc]
    mov rdx, [dd_]
    mov r8d, GM * GN * 4
    call same
    check e, "gemm_tc, B stored [K][N] (dx = dy W): same bits as the plain layout"
    poison
    MMT f_tc, dat, dbt, dd_, 0, MM_TA | MM_TB
    mov rcx, [dc]
    mov rdx, [dd_]
    mov r8d, GM * GN * 4
    call same
    check e, "gemm_tc, both stored [K][..] (dW = dy^T x): same bits"
    poison
    MMT f_tc, dat, db_, dd_, 0, MM_TA
    mov rcx, [dc]
    mov rdx, [dd_]
    mov r8d, GM * GN * 4
    call same
    check e, "gemm_tc, A stored [K][M]: same bits"
    ; mm_ref reads the transposed layouts in the same k order, so it can't change either
    MMT f_ref, da, db_, dc, 0, 0
    poison
    MMT f_ref, dat, dbt, dd_, 0, MM_TA | MM_TB
    mov rcx, [dc]
    mov rdx, [dd_]
    mov r8d, GM * GN * 4
    call same
    check e, "mm_ref, transposed layouts: same bits"

    ; C = R + A B^T, against mm_ref doing the same
    MMT f_ref, da, db_, dd_, [dr], 0
    MMT f_tc, da, db_, dc, [dr], 0
    mov rcx, [hc]
    mov rdx, [dc]
    mov r8d, GM * GN * 4
    call gpu_down
    mov rcx, [hd]
    mov rdx, [dd_]
    mov r8d, GM * GN * 4
    call gpu_down
    mov ecx, GM * GN
    call relerr
    movsd [rsp+48], xmm0
    movsd xmm1, [c_tol]
    comisd xmm1, xmm0
    seta cl
    movzx ecx, cl
    lea rdx, [m_r]
    movsd xmm2, [rsp+48]
    call t_okf
    ; in place: dd = R, then dd += A B^T. same as with R separate
    mov rcx, [dd_]
    mov rdx, [hr]
    mov r8d, GM * GN * 4
    call gpu_up
    MMT f_tc, da, db_, dd_, [dd_], 0
    mov rcx, [dc]
    mov rdx, [dd_]
    mov r8d, GM * GN * 4
    call same
    check e, "gemm_tc accumulating in place (R = C): same bits as R separate"

    ; bf16 out = the f32 result rounded
    MMT f_tc, da, db_, dc, 0, 0
    MMT f_tc, da, db_, dd_, 0, MM_BF
    mov rcx, [hc]
    mov rdx, [dc]
    mov r8d, GM * GN * 4
    call gpu_down
    mov rcx, [hd]
    mov rdx, [dd_]
    mov r8d, GM * GN * 2
    call gpu_down
    mov rsi, [hc]
    mov rdi, [hd]
    xor ecx, ecx
    xor ebx, ebx                ; mismatches
.bf:
    mov r8d, [rsi+rcx*4]
    call bf16
    cmp r8w, [rdi+rcx*2]
    je .bfok
    inc ebx
.bfok:
    inc ecx
    cmp ecx, GM * GN
    jb .bf
    test ebx, ebx
    check z, "gemm_tc bf16 out = its f32 out rounded, bit for bit"

    ; split k: 4 slices of the k tiles into partials, splitsum adds them and R
    lea rcx, [ptx_ops]
    lea rdx, [ptx_ops_end]
    sub rdx, rcx
    call gpu_module
    mov rcx, rax
    lea rdx, [kn_split]
    call gpu_func
    mov [f_split], rax
    mov ecx, 4 * GM * GN * 4
    call gpu_alloc
    mov [dpart], rax
    lea rbx, [kl]
    mov rax, [f_tc]
    mov [rbx+KL_FUNC], rax
    mov rax, [dat]
    mov [rbx+KL_ARGS], rax
    mov rax, [dbt]
    mov [rbx+KL_ARGS+8], rax
    mov rax, [dpart]
    mov [rbx+KL_ARGS+16], rax
    mov qword [rbx+KL_ARGS+24], GM
    mov qword [rbx+KL_ARGS+32], GN
    mov qword [rbx+KL_ARGS+40], GK
    mov qword [rbx+KL_ARGS+48], 0
    mov qword [rbx+KL_ARGS+56], MM_TA | MM_TB
    grid GN / 128, GM / 128, 256, 1
    mov dword [rbx+KL_GZ], 4
    mov rcx, rbx
    call gpu_launch
    mov rax, [f_split]
    mov [rbx+KL_FUNC], rax
    mov rax, [dc]
    mov [rbx+KL_ARGS], rax
    mov rax, [dr]
    mov [rbx+KL_ARGS+8], rax
    mov rax, [dpart]
    mov [rbx+KL_ARGS+16], rax
    mov qword [rbx+KL_ARGS+24], GM * GN
    mov qword [rbx+KL_ARGS+32], 4
    grid GM * GN / 256, 1, 256, 1
    mov rcx, rbx
    call gpu_launch
    call gpu_sync
    MMT f_ref, da, db_, dd_, [dr], 0
    mov rcx, [hc]
    mov rdx, [dc]
    mov r8d, GM * GN * 4
    call gpu_down
    mov rcx, [hd]
    mov rdx, [dd_]
    mov r8d, GM * GN * 4
    call gpu_down
    mov ecx, GM * GN
    call relerr
    movsd [rsp+48], xmm0
    movsd xmm1, [c_tol]
    comisd xmm1, xmm0
    seta cl
    movzx ecx, cl
    lea rdx, [m_split]
    movsd xmm2, [rsp+48]
    call t_okf
    add rsp, 64
    pop rdi
    pop rsi
    pop rbx
    ret

section .rdata
m_nt db "gemm_tc 640x384x2048 matches mm_ref", 0
m_r  db "gemm_tc with R (C = R + A B^T) matches mm_ref", 0
m_split db "gemm_tc split k in 4 (dW layout) + splitsum with R matches mm_ref", 0
kn_split db "splitsum", 0

; ---- flash attention against the naive kernels, same bf16 q, k, v and dy
section .bss
alignb 8
xb      resq 1                  ; see ashape
xt      resq 1
xh      resq 1
xkv     resq 1
xm      resq 1
xqd     resq 1
xkd     resq 1
xqkv    resq 1
n_qkv   resq 1
n_qd    resq 1
n_kd    resq 1
n_mh    resq 1
n_row   resq 1
n_s     resq 1
n_gy    resq 1

section .rdata
kn_dot  db "att_dot", 0
kn_sm   db "att_softmax", 0
kn_mix  db "att_mix", 0
kn_ds   db "att_ds", 0
kn_dkv  db "att_dkv", 0
kn_ffwd db "flash_fwd", 0
kn_d    db "attn_d", 0
kn_fdq  db "flash_dq", 0
kn_fdkv db "flash_dkv", 0
align 8
c_ascale dd 0.125               ; 1/sqrt(64)
c_one32  dd 1.0
c_atol   dq 2e-2
c_ltol   dq 1e-3

section .bss
alignb 8
f_dot   resq 1
f_sm    resq 1
f_mix   resq 1
f_ds    resq 1
f_dkv   resq 1
f_ffwd  resq 1
f_d     resq 1
f_fdq   resq 1
f_fdkv  resq 1
aqkv    resq 1                  ; device
ady     resq 1
ay1     resq 1                  ; naive
ay2     resq 1                  ; flash
alse1   resq 1
alse2   resq 1
as1     resq 1
as2     resq 1
adq1    resq 1
adq2    resq 1
aD      resq 1
hx      resq 1                  ; host scratch
hy      resq 1

section .text

%macro getk 2
    mov rcx, rbx
    lea rdx, [%1]
    call gpu_func
    mov [%2], rax
%endmacro

; launch kl as it is: ecx, edx, r8d = grid, r9d = block x
agrid:
    sub rsp, 40
    lea rax, [kl]
    mov [rax+KL_GX], ecx
    mov [rax+KL_GY], edx
    mov [rax+KL_GZ], r8d
    mov [rax+KL_BX], r9d
    mov dword [rax+KL_BY], 1
    mov dword [rax+KL_BZ], 1
    lea rcx, [kl]
    call gpu_launch
    call gpu_sync
    add rsp, 40
    ret

%macro ka 2
    mov rax, %2
    mov [kl+KL_ARGS+%1*8], rax
%endmacro
%macro kf 2
    mov eax, [%2]
    mov [kl+KL_ARGS+%1*8], rax
%endmacro
%macro kfn 1
    mov rax, [%1]
    mov [kl+KL_FUNC], rax
%endmacro

; B, T, H, KVH, hd, bf for the naive kernels, slots 3-8
nargs:
    ka 3, [xb]
    ka 4, [xt]
    ka 5, [xh]
    ka 6, [xkv]
    ka 7, 64
    ka 8, 1
    ret

; rcx = device bf16 a, rdx = device bf16 b, r8d = count. xmm0 = max |a - b| / max |b|
bferr:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov rdi, rdx
    mov ebx, r8d
    mov rcx, [hx]
    mov rdx, rsi
    lea r8, [rbx*2]
    call gpu_down
    mov rcx, [hy]
    mov rdx, rdi
    lea r8, [rbx*2]
    call gpu_down
    mov r8, [hx]
    mov r9, [hy]
    vxorps xmm2, xmm2, xmm2
    vxorps xmm3, xmm3, xmm3
    mov eax, 0x7fffffff
    vmovd xmm5, eax
    xor ecx, ecx
.c:
    movzx eax, word [r8+rcx*2]
    shl eax, 16
    vmovd xmm0, eax
    movzx eax, word [r9+rcx*2]
    shl eax, 16
    vmovd xmm1, eax
    vsubss xmm0, xmm0, xmm1
    vandps xmm0, xmm0, xmm5
    vandps xmm1, xmm1, xmm5
    vpmaxud xmm2, xmm2, xmm0
    vpmaxud xmm3, xmm3, xmm1
    inc ecx
    cmp ecx, ebx
    jb .c
    vcvtss2sd xmm2, xmm2, xmm2
    vcvtss2sd xmm3, xmm3, xmm3
    vdivsd xmm0, xmm2, xmm3
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; the same over some columns of the dqkv rows (XQKV bf16 each): rcx = a, rdx = b,
; r8d = first column, r9d = columns
secerr:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rsi, rcx
    mov rdi, rdx
    mov r12d, r8d
    mov r13d, r9d
    mov rcx, [hx]
    mov rdx, rsi
    mov r8, [n_qkv]
    add r8, r8
    call gpu_down
    mov rcx, [hy]
    mov rdx, rdi
    mov r8, [n_qkv]
    add r8, r8
    call gpu_down
    mov r8, [hx]
    mov r9, [hy]
    vxorps xmm2, xmm2, xmm2
    vxorps xmm3, xmm3, xmm3
    mov eax, 0x7fffffff
    vmovd xmm5, eax
    xor ebx, ebx                ; row
.r:
    xor ecx, ecx
.c:
    mov eax, ebx
    imul eax, [xqkv]
    add eax, r12d
    add eax, ecx
    movzx r10d, word [r8+rax*2]
    shl r10d, 16
    vmovd xmm0, r10d
    movzx r10d, word [r9+rax*2]
    shl r10d, 16
    vmovd xmm1, r10d
    vsubss xmm0, xmm0, xmm1
    vandps xmm0, xmm0, xmm5
    vandps xmm1, xmm1, xmm5
    vpmaxud xmm2, xmm2, xmm0
    vpmaxud xmm3, xmm3, xmm1
    inc ecx
    cmp ecx, r13d
    jb .c
    inc ebx
    cmp ebx, [xm]
    jb .r
    vcvtss2sd xmm2, xmm2, xmm2
    vcvtss2sd xmm3, xmm3, xmm3
    vdivsd xmm0, xmm2, xmm3
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; xmm0 = the error, rdx = name, %1 = the bar
%macro aok 1
    movsd [rsp+32], xmm0
    movsd xmm1, [%1]
    comisd xmm1, xmm0
    seta cl
    movzx ecx, cl
    movsd xmm2, [rsp+32]
    call t_okf
%endmacro

; threads (a qword in memory), launched in blocks of 256
%macro run1d 1
    mov rcx, %1
    add rcx, 255
    shr rcx, 8
    mov edx, 1
    mov r8d, 1
    mov r9d, 256
    call agrid
%endmacro

t_attn:
    push rbx
    push rsi
    sub rsp, 56
    say "attention, B "
    mov rcx, [xb]
    call print_dec
    say " x T "
    mov rcx, [xt]
    call print_dec
    say ", "
    mov rcx, [xh]
    call print_dec
    say " query heads over "
    mov rcx, [xkv]
    call print_dec
    say " kv heads", 13, 10
    lea rcx, [ptx_attn]
    lea rdx, [ptx_attn_end]
    sub rdx, rcx
    call gpu_module
    mov rbx, rax
    getk kn_dot, f_dot
    getk kn_sm, f_sm
    getk kn_mix, f_mix
    getk kn_ds, f_ds
    getk kn_dkv, f_dkv
    getk kn_ffwd, f_ffwd
    getk kn_d, f_d
    getk kn_fdq, f_fdq
    getk kn_fdkv, f_fdkv

    mov rcx, [n_qkv]
    shl rcx, 2
    call mem_alloc
    mov [hx], rax
    mov rcx, [n_qkv]
    shl rcx, 2
    call mem_alloc
    mov [hy], rax
%macro dal 3
    mov rcx, %2
    imul rcx, %3
    call gpu_alloc
    mov [%1], rax
%endmacro
    dal aqkv, [n_qkv], 2
    dal ady, [n_qd], 2
    dal ay1, [n_qd], 2
    dal ay2, [n_qd], 2
    dal alse1, [n_mh], 4
    dal alse2, [n_mh], 4
    dal as1, [n_s], 4
    dal as2, [n_s], 4
    dal adq1, [n_qkv], 2
    dal adq2, [n_qkv], 2
    dal aD, [n_mh], 4

    ; q, k, v in [-2, 2): random bf16 in [-1, 1) with the exponent bumped by one
    mov rcx, [hx]
    mov rdx, [n_qkv]
    call rand_bf16
    mov rsi, [hx]
    xor ecx, ecx
.dbl:
    test word [rsi+rcx*2], 0x7fff
    jz .zero
    add word [rsi+rcx*2], 0x0080
.zero:
    inc ecx
    cmp rcx, [n_qkv]
    jb .dbl
    mov rcx, [aqkv]
    mov rdx, [hx]
    mov r8, [n_qkv]
    add r8, r8
    call gpu_up
    mov rcx, [hx]
    mov rdx, [n_qd]
    call rand_bf16
    mov rcx, [ady]
    mov rdx, [hx]
    mov r8, [n_qd]
    add r8, r8
    call gpu_up

    ; naive forward
    kfn f_dot
    ka 0, [aqkv]
    ka 1, [aqkv]
    ka 2, [as1]
    call nargs
    kf 9, c_ascale
    ka 10, 0
    run1d [n_s]
    kfn f_sm
    ka 0, [as1]
    ka 1, [alse1]
    ka 2, [n_row]
    ka 3, [xt]
    ka 4, 0
    run1d [n_row]
    kfn f_mix
    ka 0, [as1]
    ka 1, [aqkv]
    ka 2, [ay1]
    call nargs
    kf 9, c_one32
    ka 10, 0
    run1d [n_qd]
    ; flash forward
    kfn f_ffwd
    ka 0, [aqkv]
    ka 1, [ay2]
    ka 2, [alse2]
    ka 3, [xt]
    ka 4, [xh]
    ka 5, [xkv]
    kf 6, c_ascale
    mov ecx, [xh]
    mov edx, [n_gy]
    mov r8d, [xb]
    mov r9d, 128
    call agrid

    mov rcx, [ay2]
    mov rdx, [ay1]
    mov r8, [n_qd]
    call bferr
    lea rdx, [m_ay]
    aok c_atol
    mov rcx, [hc]
    mov rdx, [alse2]
    mov r8, [n_mh]
    shl r8, 2
    call gpu_down
    mov rcx, [hd]
    mov rdx, [alse1]
    mov r8, [n_mh]
    shl r8, 2
    call gpu_down
    mov rcx, [n_mh]
    call relerr
    lea rdx, [m_alse]
    aok c_ltol

    ; naive backward: P again, dP, dS, dq, dk, dv
    kfn f_dot
    ka 0, [aqkv]
    ka 1, [aqkv]
    ka 2, [as1]
    call nargs
    kf 9, c_ascale
    ka 10, 0
    run1d [n_s]
    kfn f_sm
    ka 0, [as1]
    ka 1, [alse1]
    ka 2, [n_row]
    ka 3, [xt]
    ka 4, 1
    run1d [n_row]
    kfn f_dot
    ka 0, [ady]
    ka 1, [aqkv]
    ka 2, [as2]
    call nargs
    kf 9, c_one32
    ka 10, 1
    run1d [n_s]
    kfn f_ds
    ka 0, [as1]
    ka 1, [as2]
    ka 2, [n_row]
    ka 3, [xt]
    run1d [n_row]
    kfn f_mix
    ka 0, [as2]
    ka 1, [aqkv]
    ka 2, [adq1]
    call nargs
    kf 9, c_ascale
    ka 10, 1
    run1d [n_qd]
    kfn f_dkv
    ka 0, [as1]
    ka 1, [as2]
    ka 2, [aqkv]
    ka 3, [ady]
    ka 4, [adq1]
    ka 5, [xb]
    ka 6, [xt]
    ka 7, [xh]
    ka 8, [xkv]
    ka 9, 64
    ka 10, 1
    kf 11, c_ascale
    run1d [n_kd]

    ; flash backward
    kfn f_d
    ka 0, [ady]
    ka 1, [ay2]
    ka 2, [aD]
    ka 3, [xm]
    ka 4, [xt]
    ka 5, [xh]
    run1d [n_mh]
    kfn f_fdq
    ka 0, [aqkv]
    ka 1, [ady]
    ka 2, [alse2]
    ka 3, [aD]
    ka 4, [adq2]
    ka 5, [xt]
    ka 6, [xh]
    ka 7, [xkv]
    kf 8, c_ascale
    mov ecx, [xh]
    mov edx, [n_gy]
    mov r8d, [xb]
    mov r9d, 128
    call agrid
    kfn f_fdkv
    mov ecx, [xkv]
    mov edx, [n_gy]
    mov r8d, [xb]
    mov r9d, 128
    call agrid

    mov rcx, [adq2]
    mov rdx, [adq1]
    xor r8d, r8d
    mov r9d, [xqd]
    call secerr
    lea rdx, [m_adq]
    aok c_atol
    mov rcx, [adq2]
    mov rdx, [adq1]
    mov r8d, [xqd]
    mov r9d, [xkd]
    call secerr
    lea rdx, [m_adk]
    aok c_atol
    mov rcx, [adq2]
    mov rdx, [adq1]
    mov r8d, [xqd]
    add r8d, [xkd]
    mov r9d, [xkd]
    call secerr
    lea rdx, [m_adv]
    aok c_atol
    add rsp, 56
    pop rsi
    pop rbx
    ret

section .rdata
m_ay   db "flash_fwd y matches the naive attention (max err / max)", 0
m_alse db "flash_fwd lse matches", 0
m_adq  db "flash_dq matches the naive backward", 0
m_adk  db "flash_dkv dk matches", 0
m_adv  db "flash_dkv dv matches", 0

; ---- the whole model: fast path against the naive one, both on bf16 activations.
; same weights, same tokens. then the fast path twice: same bits (no atomics anywhere)
WB equ 2
WT equ 128
WM equ WB * WT

section .rdata
align 8
c_wg8lo dq 1e-3                 ; it's ~0.05
m_wg8   db "the fp8 matmuls ran: |g_fp8 - g_bf16| / |g_bf16| over everything is above 1e-3", 0
c_lg    dq 0.15
c_llo   dq 1e-4
m_le    db "fp8_logits: the output matrix's gradient vs fp8 alone, between 1e-4 and 0.15", 0
m_lg    db "fp8_logits: its logits vs the bf16 matmul's, |a - b| / |a| under 0.15", 0
m_ll    db "fp8_logits: the other gradients vs fp8 alone, between 1e-4 and 0.15", 0

section .bss
alignb 8
wmb     resb MB_SIZE
wtok    resq 1
wsort   resq 1
wg1     resq 1
wg2     resq 1
wloss   resq 1
wmb2    resb MB_SIZE
wg3     resq 1
wg4     resq 1
wg5     resq 1
wg6     resq 1
lg0     resq 1
wm      resq 1

section .text

; rcx = host buffer: forward + backward with whatever mdl_fast says, the gradient
; lands there, xmm0 = mean loss
wrun:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    call model_zero
    lea rcx, [wmb]
    mov edx, FW_GRAD
    call model_fwd
    lea rcx, [wmb]
    call model_bwd
    mov rcx, rbx
    mov rdx, [d_grad]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    call model_loss
    cvtsi2sd xmm1, qword [wm]
    divsd xmm0, xmm1
    add rsp, 32
    pop rbx
    ret

; rsi, rdi = gradient buffers, rcx = first param, rdx = end.
; xmm0 = |rdi - rsi| / |rsi|
gdist:
    xorpd xmm2, xmm2
    xorpd xmm3, xmm3
.g:
    cvtss2sd xmm0, [rsi+rcx*4]
    cvtss2sd xmm1, [rdi+rcx*4]
    subsd xmm1, xmm0
    mulsd xmm1, xmm1
    addsd xmm2, xmm1
    mulsd xmm0, xmm0
    addsd xmm3, xmm0
    inc rcx
    cmp rcx, rdx
    jb .g
    divsd xmm2, xmm3
    sqrtsd xmm0, xmm2
    ret

; xmm0 = a distance, rcx = the check's name: between c_llo and c_lg
between:
    sub rsp, 40
    mov rdx, rcx
    movsd xmm2, xmm0
    movsd xmm1, [c_lg]
    comisd xmm1, xmm0
    seta cl
    comisd xmm0, [c_llo]
    seta al
    and cl, al
    movzx ecx, cl
    call t_okf
    add rsp, 40
    ret

; rax = a host copy of wmb's logits (M x V f32)
wlogits:
    push rbx
    sub rsp, 32
    lea rcx, [wmb]
    mov edx, FW_LOGITS
    call model_fwd
    mov rcx, [mdl+MD_M]
    imul rcx, [mdl+MD_V]
    shl rcx, 2
    call mem_alloc
    mov rbx, rax
    mov rcx, rax
    mov rdx, [d_logits]
    mov r8, [mdl+MD_M]
    imul r8, [mdl+MD_V]
    shl r8, 2
    call gpu_down
    mov rax, rbx
    add rsp, 32
    pop rbx
    ret

; fp8_logits on top of fp8
t_fp8l:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    mov dword [mdl_fp8], 1
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [wg6], rax
    mov rcx, [wg1]
    call wrun                       ; fp8 alone
    call wlogits                    ; fp8 layers, bf16 logits matmul
    mov [lg0], rax
    mov dword [mdl_fp8l], 1
    call model_cast                 ; the output matrix's fp8 copies
    ; the loss at init is ln V whatever the output matrix holds, so compare the
    ; logits: a copy of the wrong table (E for U) is off by more than its size
    call wlogits
    mov rsi, [lg0]
    mov rdi, rax
    xor ecx, ecx
    mov rdx, [mdl+MD_M]
    imul rdx, [mdl+MD_V]
    call gdist
    movsd xmm2, xmm0
    movsd xmm1, [c_lg]
    comisd xmm1, xmm0
    seta cl
    movzx ecx, cl
    lea rdx, [m_lg]
    call t_okf
    mov rcx, [wg2]
    call wrun
    movsd [rsp+32], xmm0
    say "  loss fp8_logits "
    movsd xmm0, [rsp+32]
    mov edx, 5
    call print_fixed
    say 13, 10
    movsd xmm0, [rsp+32]
    subsd xmm0, [wloss]
    close_to 0.0, 2e-2, "fp8_logits loss = naive loss (abs diff)"

    mov dword [mdl_mxref], 1
    mov rcx, [wg6]
    call wrun
    mov dword [mdl_mxref], 0
    mov dword [tc_each], 0
    mov rcx, [wg6]
    mov rdx, [wg2]
    lea r8, [lim_acc]
    cmp qword [mdl+MD_UNTIED], 0
    je .lr
    lea r8, [lim_mx]
.lr:
    lea r9, [s_lref]
    call tcmp

    ; the output matrix's gradient on its own (E, or U: the table right before the
    ; layers), and everything after it: the big one would hide it
    mov rsi, [wg1]
    mov rdi, [wg2]
    mov rcx, [mdl+MD_V]
    imul rcx, [mdl+MD_D]
    neg rcx
    add rcx, [mdl+MD_LOFF]
    mov rdx, [mdl+MD_LOFF]
    call gdist
    lea rcx, [m_le]
    call between
    mov rcx, [mdl+MD_LOFF]
    mov rdx, [mdl+MD_NP]
    call gdist
    lea rcx, [m_ll]
    call between
    ; between is only there to say it ran, per tensor is where a fault would show
    mov rcx, [wg1]
    mov rdx, [wg2]
    lea r8, [lim_ll]
    lea r9, [s_ll]
    call tcmp

    mov dword [mdl_streams], 2
    mov ebx, 3
.two:
    mov rcx, [wg6]
    call wrun
    mov rsi, [wg2]
    mov rdi, [wg6]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    repe cmpsb
    jne .twodone
    dec ebx
    jnz .two
.twodone:
    check e, "fp8_logits on two streams, 3 runs: the same gradients, bit for bit"
    mov dword [mdl_streams], 1
    mov dword [mdl_fp8], 0
    mov dword [mdl_fp8l], 0

    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret

t_whole:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    say "whole model, 2 layers, d 128, T 128, vocab 512", 13, 10
    mov qword [mdl+MD_L], 2
    mov qword [mdl+MD_D], 128
    mov qword [mdl+MD_H], 2
    mov qword [mdl+MD_KVH], 1
    mov qword [mdl+MD_F], 384
    mov qword [mdl+MD_V], 512
    mov qword [mdl+MD_T], WT
    mov qword [mdl+MD_B], WB
    mov qword [mdl+MD_NAIVE], 1
    mov rax, __?float64?__(10000.0)
    mov [mdl+MD_ROPE], rax
    mov dword [mdl_fast], 1         ; so setup checks the shapes
    mov dword [mdl_fp8], 1          ; loads and sets up the fp8 side too, used at the end
    mov dword [mdl_fp8l], 1         ; and E's fp8 copies with the bigger scratch
    mov dword [mdl_bfall], 1        ; and keeps the bf16 copies the bf16 runs need
    mov ecx, 2
    call model_setup
    mov ecx, 11
    call model_init
    mov dword [mdl_fp8], 0
    mov dword [mdl_fp8l], 0

    lea rcx, [wmb]
    call wbatch
    lea rcx, [wmb2]
    call wbatch
    call tensors

    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [wg1], rax
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [wg2], rax
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [wg3], rax
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [wg4], rax
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [wg5], rax

    mov dword [mdl_fast], 0
    mov rcx, [wg1]
    call wrun
    movsd [wloss], xmm0
    mov dword [mdl_fast], 1
    mov rcx, [wg2]
    call wrun
    movsd [rsp+40], xmm0
    say "  loss naive "
    movsd xmm0, [wloss]
    mov edx, 5
    call print_fixed
    say ", fast "
    movsd xmm0, [rsp+40]
    mov edx, 5
    call print_fixed
    say 13, 10
    movsd xmm0, [rsp+40]
    subsd xmm0, [wloss]
    close_to 0.0, 2e-3, "fast loss = naive loss (abs diff)"

    ; tensor by tensor. one number over everything is mostly the embedding and the
    ; big matrices: a norm's gradient can be all zeros and hardly move it
    mov dword [tc_each], 1
    mov rcx, [wg1]
    mov rdx, [wg2]
    lea r8, [lim_fast]
    lea r9, [s_fast]
    call tcmp

    ; and the fast path again: not a bit different
    mov rcx, [wg1]
    call wrun
    mov rsi, [wg1]
    mov rdi, [wg2]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    repe cmpsb
    check e, "fast path twice: the same gradients, bit for bit"

    ; weight gradients on a second stream beside the dx chain: only the order on
    ; the gpu changes, so it has to be the same bits. a few times, a race would
    ; show up as a difference sooner or later
    mov dword [mdl_streams], 2
    mov ebx, 3
.two:
    mov rcx, [wg1]
    call wrun
    mov rsi, [wg1]
    mov rdi, [wg2]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    repe cmpsb
    jne .twodone
    dec ebx
    jnz .two
.twodone:
    check e, "two streams, 3 runs: the same gradients, bit for bit"
    mov dword [mdl_streams], 1

    lea rcx, [s_acc]
    call accum

    ; mxfp8: the layers' matmuls in fp8. close to bf16 (wg2 still has its gradients)
    ; but not equal, and still the same bits every time, on either stream setup
    mov dword [mdl_fp8], 1
    mov rcx, [wg1]
    call wrun
    movsd [rsp+32], xmm0
    say "  loss fp8 "
    movsd xmm0, [rsp+32]
    mov edx, 5
    call print_fixed
    say 13, 10
    movsd xmm0, [rsp+32]
    subsd xmm0, [wloss]
    close_to 0.0, 2e-2, "fp8 loss = naive loss (abs diff)"
    mov rsi, [wg2]
    mov rdi, [wg1]
    xorpd xmm2, xmm2
    xorpd xmm3, xmm3
    xor ecx, ecx
.g8:
    cvtss2sd xmm0, [rsi+rcx*4]
    cvtss2sd xmm1, [rdi+rcx*4]
    subsd xmm1, xmm0
    mulsd xmm1, xmm1
    addsd xmm2, xmm1
    mulsd xmm0, xmm0
    addsd xmm3, xmm0
    inc rcx
    cmp rcx, [mdl+MD_NP]
    jb .g8
    divsd xmm2, xmm3
    sqrtsd xmm0, xmm2
    movsd [rsp+40], xmm0
    comisd xmm0, [c_wg8lo]       ; not equal: then the fp8 matmuls never ran
    seta cl
    movzx ecx, cl
    lea rdx, [m_wg8]
    movsd xmm2, [rsp+40]
    call t_okf
    mov dword [tc_each], 1
    mov rcx, [wg2]
    mov rdx, [wg1]
    lea r8, [lim_fp8]
    lea r9, [s_fp8]
    call tcmp
    mov rcx, [wg2]
    call wrun
    mov rsi, [wg1]
    mov rdi, [wg2]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    repe cmpsb
    check e, "fp8 twice: the same gradients, bit for bit"
    mov dword [mdl_streams], 2
    mov ebx, 3
.two8:
    mov rcx, [wg2]
    call wrun
    mov rsi, [wg1]
    mov rdi, [wg2]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    repe cmpsb
    jne .two8done
    dec ebx
    jnz .two8
.two8done:
    check e, "fp8 on two streams, 3 runs: the same gradients, bit for bit"
    ; accumulation on two streams, the way large runs it
    lea rcx, [s_acc8]
    call accum
    ; every weight gradient here has few enough tiles to split its k. with no gpu
    ; to fill nothing splits, and gemm_mx adds into R = C itself
    mov ebx, [gpu_nsm]
    mov dword [gpu_nsm], 0
    mov rcx, [wg3]
    call wrun
    mov dword [tc_each], 0
    mov rcx, [wg1]
    mov rdx, [wg3]
    lea r8, [lim_uns]
    lea r9, [s_uns]
    call tcmp
    lea rcx, [s_accu]
    call accum
    mov [gpu_nsm], ebx
    mov dword [mdl_streams], 1
    call t_fp8l
    mov dword [mdl_fp8], 0

    ; everything above runs the norms, rope, swiglu and the loss in their bf16
    ; branches, on both sides. against their f32 ones (es 4, what test\grad checks
    ; with finite differences): the same weights and batch, set up again in f32
    mov dword [mdl_fast], 0
    mov rcx, [wg2]
    call wrun                   ; naive, bf16 activations
    mov ecx, 4
    call model_setup
    mov ecx, 11
    call model_init
    mov rcx, [wg1]
    call wrun                   ; naive, f32
    mov dword [tc_each], 1
    mov rcx, [wg1]
    mov rdx, [wg2]
    lea r8, [lim_32]
    lea r9, [s_32]
    call tcmp
    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- tensor by tensor
MAXTEN equ 64

section .rdata
align 8
; limits on |g - ref| / |ref| by kind, about twice what an RTX 5070 Ti gives (the
; same bits every run). measured, worst layer:
;   fast vs naive   2.2e-3 4.0e-3 3.3e-3 4.2e-3 4.3e-3 3.8e-3 4.6e-3 1.4e-3
;   fp8 vs bf16     0.036  0.068  0.068  0.077  0.077  0.068  0.085  0.030
;   accumulation and unsplit: 4e-7 at worst, sums and add order only
;   bf16 vs f32    3.4e-3 4.9e-3 5.1e-3 6.0e-3 5.8e-3 5.0e-3 6.0e-3 3.4e-3
;   fp8_logits     0.034  0.059  0.049  0.059  0.048  0.055  0.063  0.030
;   fp8_logits gemm_mx vs mm_mx: 2.4e-7 at worst, held to lim_acc
;        embedding  wqkv    wo      w1/w3   w2      attn norm  mlp norm  final norm  output table (untied)
lim_fast dq 4.5e-3,   8.0e-3, 6.6e-3, 8.4e-3, 8.6e-3, 7.6e-3,    9.3e-3,   2.8e-3, 4.0e-4
lim_fp8  dq 0.072,    0.136,  0.137,  0.155,  0.154,  0.136,     0.170,    0.061, 3.0e-3
lim_acc  dq 1e-6,     1e-6,   1e-6,   1e-6,   1e-6,   1e-6,      1e-6,     1e-6, 1e-6
lim_uns  dq 1e-6,     1e-6,   1e-6,   1e-6,   1e-6,   1e-6,      1e-6,     1e-6, 1e-6
; bin\model long, T 4096. measured: 1.7e-3 3.0e-3 2.5e-3 3.4e-3 3.5e-3 3.0e-3 3.8e-3
; 4.2e-4, and fp8 0.029 0.067 0.066 0.070 0.070 0.070 0.075 0.010
lim_fl   dq 3.4e-3,   6.0e-3, 5.1e-3, 6.8e-3, 7.0e-3, 6.0e-3,    7.7e-3,   8.5e-4, 3.4e-3
lim_fl8  dq 0.058,    0.135,  0.133,  0.141,  0.141,  0.140,     0.150,    0.021, 0.058
lim_32   dq 6.8e-3,   9.8e-3, 1.0e-2, 1.2e-2, 1.2e-2, 1.0e-2,    1.2e-2,   6.8e-3, 4.7e-3
lim_ll   dq 0.068,    0.118,  0.099,  0.119,  0.097,  0.111,     0.126,    0.061, 0.068
; gemm_mx against mm_mx's plain fma sum. tied they agree to 2e-7. untied, a few rows
; of x come out of the tensor cores up to 3.1e-3 off (their block-scaled mma isn't
; exact for every input: mm_mx matched the same sum done on the cpu, gemm_mx didn't)
lim_mx   dq 6.5e-3,   6.5e-3, 6.5e-3, 6.5e-3, 6.5e-3, 6.5e-3,    6.5e-3,   6.5e-3, 6.5e-3
c_acl    dq 1e-6
s_32     db "bf16 activations vs f32 (naive both)", 0
s_lref   db "fp8_logits, gemm_mx vs mm_mx", 0
s_ll     db "fp8_logits vs fp8", 0
s_fast   db "fast vs naive", 0
s_fp8    db "fp8 vs bf16", 0
s_acc    db "2 micro-batches vs the sum of each alone", 0
s_acc8   db "the same in fp8, two streams", 0
s_accu   db "the same with the fp8 weight gradients unsplit", 0
s_uns    db "fp8 weight gradients unsplit vs split", 0
s_lfast  db "T 4096, fast vs naive", 0
s_lfp8   db "T 4096, fp8 vs bf16", 0
tk_emb   db ", embedding", 0
tk_qkv   db "wqkv", 0
tk_o     db "wo", 0
tk_13    db "w1/w3", 0
tk_2     db "w2", 0
tk_n1    db "attn norm", 0
tk_n2    db "mlp norm", 0
tk_nf    db ", final norm", 0
tk_u     db ", output table", 0
s_layer  db ", layer ", 0
s_worst  db ", worst tensor", 0
align 8
tk_names dq tk_emb, tk_qkv, tk_o, tk_13, tk_2, tk_n1, tk_n2, tk_nf, tk_u

section .bss
alignb 8
ntens    resq 1
t_off    resq MAXTEN
t_cnt    resq MAXTEN
t_kind   resq MAXTEN
t_lay    resq MAXTEN
tc_each  resd 1                 ; 1 = a line per tensor, 0 = just the worst
tc_off   resq 1
tname    resb 256

section .text

; where every tensor sits in the parameters, for the model that's set up
%macro tadd 3                   ; kind, layer, count (rax is taken)
    mov rcx, [ntens]
    lea rax, [t_off]
    mov rdx, [tc_off]
    mov [rax+rcx*8], rdx
    lea rax, [t_cnt]
    mov rdx, %3
    mov [rax+rcx*8], rdx
    add [tc_off], rdx
    lea rax, [t_kind]
    mov qword [rax+rcx*8], %1
    lea rax, [t_lay]
    mov [rax+rcx*8], %2
    inc qword [ntens]
%endmacro
tensors:
    push rbx
    mov qword [ntens], 0
    mov qword [tc_off], 0
    mov r8, [mdl+MD_V]
    imul r8, [mdl+MD_D]
    tadd 0, r8, r8
    cmp qword [mdl+MD_UNTIED], 0
    je .nou
    mov r8, [mdl+MD_V]
    imul r8, [mdl+MD_D]
    tadd 8, r8, r8
.nou:
    xor ebx, ebx
.l:
    cmp rbx, [mdl+MD_L]
    jae .norms
    mov r8, [mdl+MD_QKV]
    imul r8, [mdl+MD_D]
    tadd 1, rbx, r8
    mov r8, [mdl+MD_QD]
    imul r8, [mdl+MD_D]
    tadd 2, rbx, r8
    mov r8, [mdl+MD_F]
    imul r8, [mdl+MD_D]
    add r8, r8
    tadd 3, rbx, r8
    mov r8, [mdl+MD_F]
    imul r8, [mdl+MD_D]
    tadd 4, rbx, r8
    inc rbx
    jmp .l
.norms:
    xor ebx, ebx
.n:
    cmp rbx, [mdl+MD_L]
    jae .nf
    tadd 5, rbx, [mdl+MD_D]
    tadd 6, rbx, [mdl+MD_D]
    inc rbx
    jmp .n
.nf:
    tadd 7, rbx, [mdl+MD_D]
    pop rbx
    ret

; rcx = the reference gradient, rdx = the one under test, r8 = the limits by kind,
; r9 = what it is. |g - ref| / |ref| for every tensor on its own
tcmp:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64                 ; [rsp+32] this error, [rsp+40] worst, [rsp+48] its tensor
    mov rsi, rcx
    mov rdi, rdx
    mov r12, r8
    mov r13, r9
    xor ebx, ebx
    mov r14d, 1                 ; all passed
    xor r15d, r15d              ; the worst so far
    mov qword [rsp+40], 0
.t:
    cmp rbx, [ntens]
    jae .end
    lea rax, [t_off]
    mov r8, [rax+rbx*8]
    lea rax, [t_cnt]
    mov r9, [rax+rbx*8]
    add r9, r8
    xorpd xmm2, xmm2
    xorpd xmm3, xmm3
.e:
    cvtss2sd xmm0, [rsi+r8*4]
    cvtss2sd xmm1, [rdi+r8*4]
    subsd xmm1, xmm0
    mulsd xmm1, xmm1
    addsd xmm2, xmm1
    mulsd xmm0, xmm0
    addsd xmm3, xmm0
    inc r8
    cmp r8, r9
    jb .e
    ; both all zeros is a match, not 0/0
    xorpd xmm0, xmm0
    addsd xmm3, xmm0
    ucomisd xmm2, xmm0
    jne .div
    jp .div
    jmp .got
.div:
    divsd xmm2, xmm3
    sqrtsd xmm0, xmm2
.got:
    movsd [rsp+32], xmm0
    ; over its limit? a nan is
    lea rax, [t_kind]
    mov rax, [rax+rbx*8]
    movsd xmm1, [r12+rax*8]
    comisd xmm1, xmm0
    ja .in
    xor r14d, r14d
    mov r15, rbx
    movsd [rsp+40], xmm0
    jmp .show
.in:
    test r14d, r14d
    jz .show
    comisd xmm0, [rsp+40]
    jbe .show
    movsd [rsp+40], xmm0
    mov r15, rbx
.show:
    cmp dword [tc_each], 0
    je .next
    mov rcx, rbx
    mov rdx, r13
    call tensor_name
    lea rax, [t_kind]
    mov rax, [rax+rbx*8]
    movsd xmm1, [r12+rax*8]
    movsd xmm2, [rsp+32]
    comisd xmm1, xmm2
    seta cl
    movzx ecx, cl
    lea rdx, [tname]
    call t_okf
.next:
    inc rbx
    jmp .t
.end:
    cmp dword [tc_each], 0
    jne .out
    mov rcx, r15
    mov rdx, r13
    call tensor_name
    mov ecx, r14d
    lea rdx, [tname]
    movsd xmm2, [rsp+40]
    call t_okf
.out:
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = tensor, rdx = title -> tname
tensor_name:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    lea rcx, [tname]
    call fmt_str
    mov rcx, rax
    lea rax, [t_kind]
    mov rax, [rax+rbx*8]
    test rax, rax
    jz .kind
    cmp rax, 7                  ; no layer for the final norm or U
    jae .kind
    lea rdx, [s_layer]
    call fmt_str
    mov rcx, rax
    lea rax, [t_lay]
    mov rdx, [rax+rbx*8]
    call fmt_dec
    mov byte [rax], ' '
    lea rcx, [rax+1]
.kind:
    lea rax, [t_kind]
    mov rax, [rax+rbx*8]
    lea rdx, [tk_names]
    mov rdx, [rdx+rax*8]
    call fmt_str
    mov byte [rax], 0
    add rsp, 32
    pop rbx
    ret

; rcx = a micro-batch to fill: random tokens for the model that's set up, their
; sort, both on the gpu
wbatch:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rdi, rcx
    mov rax, [mdl+MD_M]
    mov [wm], rax
    mov ecx, 65536
    call mem_alloc
    mov [wtok], rax
    mov ecx, 65536
    call mem_alloc
    mov [wsort], rax
    mov rsi, [mdl+MD_T]
    inc rsi
    imul rsi, [mdl+MD_B]
    xor ebx, ebx
.tok:
    lea rcx, [rng]
    call rng_next
    and eax, 511
    mov rdx, [wtok]
    mov [rdx+rbx*2], ax
    inc rbx
    cmp rbx, rsi
    jb .tok
    mov rcx, [wtok]
    mov rdx, [mdl+MD_B]
    mov r8, [mdl+MD_T]
    mov r9, [wsort]
    call model_sort
    mov [rdi+MB_NU], rax
    mov ecx, 65536
    call gpu_alloc
    mov [rdi+MB_TOK], rax
    mov rcx, rax
    mov rdx, [wtok]
    mov r8d, 65536
    call gpu_up
    mov ecx, 65536
    call gpu_alloc
    mov [rdi+MB_POS], rax
    mov rcx, [wm]
    lea rdx, [rax+rcx*4]
    mov [rdi+MB_UTOK], rdx
    lea rdx, [rax+rcx*8]
    mov [rdi+MB_UST], rdx
    mov rcx, rax
    mov rdx, [wsort]
    mov r8d, 65536
    call gpu_up
    mov rax, [mdl+MD_B]
    mov [rdi+MB_B], rax
    mov rax, [mdl+MD_T]
    mov [rdi+MB_T], rax
    cvtsi2sd xmm1, qword [wm]
    movsd xmm0, [c_one]
    divsd xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    movd [rdi+MB_SCALE], xmm0
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = out, edx = which batches (1 wmb, 2 wmb2, 3 both, without a zero in
; between). xmm0 = the loss sum
grads:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    mov esi, edx
    call model_zero
    test esi, 1
    jz .b
    lea rcx, [wmb]
    mov edx, FW_GRAD
    call model_fwd
    lea rcx, [wmb]
    call model_bwd
.b:
    test esi, 2
    jz .d
    lea rcx, [wmb2]
    mov edx, FW_GRAD
    call model_fwd
    lea rcx, [wmb2]
    call model_bwd
.d:
    mov rcx, rbx
    mov rdx, [d_grad]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    call model_loss
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = title. accumulation: two micro-batches into one d_grad (scale 1/2M, as the
; trainer does it) against the two on their own, added here
accum:
    push rbx
    push rsi
    sub rsp, 56
    mov rsi, rcx
    mov eax, [wmb+MB_SCALE]
    mov [rsp+48], eax
    movd xmm0, eax
    mulss xmm0, [c_halff]
    movd [wmb+MB_SCALE], xmm0
    movd [wmb2+MB_SCALE], xmm0
    mov rcx, [wg3]
    mov edx, 1
    call grads
    movsd [rsp+32], xmm0
    mov rcx, [wg4]
    mov edx, 2
    call grads
    addsd xmm0, [rsp+32]
    movsd [rsp+32], xmm0
    mov rcx, [wg5]
    mov edx, 3
    call grads
    subsd xmm0, [rsp+32]
    divsd xmm0, [rsp+32]
    movq rax, xmm0
    btr rax, 63
    movq xmm0, rax
    movsd [rsp+40], xmm0
    mov rax, [wg3]
    mov rdx, [wg4]
    xor ecx, ecx
.add:
    movss xmm0, [rax+rcx*4]
    addss xmm0, [rdx+rcx*4]
    movss [rax+rcx*4], xmm0
    inc rcx
    cmp rcx, [mdl+MD_NP]
    jb .add
    mov dword [tc_each], 0
    mov rcx, [wg3]
    mov rdx, [wg5]
    lea r8, [lim_acc]
    mov r9, rsi
    call tcmp
    movsd xmm2, [rsp+40]
    movsd xmm1, [c_acl]
    comisd xmm1, xmm2
    seta cl
    movzx ecx, cl
    lea rdx, [m_accl]
    call t_okf
    mov eax, [rsp+48]
    mov [wmb+MB_SCALE], eax
    mov [wmb2+MB_SCALE], eax
    add rsp, 56
    pop rsi
    pop rbx
    ret

section .rdata
align 4
c_halff  dd 0.5
m_accl   db "and their loss sums add up (relative)", 0

; ---- fp8 keeping only E's bf16 copy, what the trainer runs (above, every matrix
; has one). the layers' matmuls mustn't miss it and adamw goes in two launches:
; two steps of each have to agree bit for bit
section .rdata
align 8
opt      dq 1e-2, 0.9, 0.95, 1e-8, 0.1, 1.0      ; lr b1 b2 eps wd clip
m_eg     db "fp8 with only E in bf16: the same gradients, bit for bit", 0
m_ew     db "two adam16 steps in two launches: the same weights, bit for bit", 0
m_em     db "and the same m and v", 0
m_fw     db "two f32 adamw steps in two launches: the same weights, bit for bit", 0
m_fm     db "and the same m", 0
m_fv     db "and the same v", 0

section .bss
alignb 8
eg       resq 2                 ; gradients of the first step, weights and m, v after
ep       resq 2                 ; the second. [0] every matrix in bf16, [1] E only
em       resq 2
ev       resq 2                 ; only with f32 moments, adam16's v sits behind m
escr     resq 1

section .text

; ecx = slot
efp_run:
    push rbx
    sub rsp, 32
    mov ebx, ecx
    mov ecx, 2
    call model_setup
    mov ecx, 11
    call model_init
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    lea rdx, [eg]
    mov [rdx+rbx*8], rax
    mov rcx, rax
    call wrun
    lea rcx, [opt]
    mov edx, 1
    call model_step
    mov rcx, [escr]
    call wrun
    lea rcx, [opt]
    mov edx, 2
    call model_step
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    lea rdx, [ep]
    mov [rdx+rbx*8], rax
    mov rcx, rax
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    lea rdx, [em]
    mov [rdx+rbx*8], rax
    mov rcx, rax
    mov rdx, [d_adm]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    cmp dword [mdl_adam16], 0
    jne .done
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    lea rdx, [ev]
    mov [rdx+rbx*8], rax
    mov rcx, rax
    mov rdx, [d_adv]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
.done:
    add rsp, 32
    pop rbx
    ret

%macro sameb 2                  ; a pair of host buffers, the check's name
    mov rsi, [%1]
    mov rdi, [%1+8]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    repe cmpsb
    sete cl
    movzx ecx, cl
    lea rdx, [%2]
    call t_ok
%endmacro

t_efp8:
    push rsi
    push rdi
    sub rsp, 40
    say "fp8 with only E's bf16 copy, adam16 and then without", 13, 10
    mov dword [mdl_fast], 1
    mov dword [mdl_fp8], 1
    mov dword [mdl_adam16], 1
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [escr], rax
    mov dword [mdl_bfall], 1
    xor ecx, ecx
    call efp_run
    mov dword [mdl_bfall], 0
    mov ecx, 1
    call efp_run
    sameb eg, m_eg
    sameb ep, m_ew
    sameb em, m_em
    ; the same split with f32 moments, what the chat fine-tunes run (adam16=0)
    mov dword [mdl_adam16], 0
    mov dword [mdl_bfall], 1
    xor ecx, ecx
    call efp_run
    mov dword [mdl_bfall], 0
    mov ecx, 1
    call efp_run
    sameb ep, m_fw
    sameb em, m_fm
    sameb ev, m_fv
    mov dword [mdl_bfall], 1
    mov dword [mdl_fp8], 0
    add rsp, 40
    pop rdi
    pop rsi
    ret

; ---- the tables' own adam settings on the card's path: bf16, fp8 with the tables'
; bf16 copies, adam16 (and muon's compact v). one step each, against the plain one
; launch. the values themselves are test\grad's job, here it's where they land
section .rdata
align 8
thi      dq 3e-2
m_tsame  db "tables at the run's own settings: the same weights, m, v and bf16 copy, bit for bit", 0
m_te     db "another lr for E moves E and nothing else", 0
m_tu     db "another lr for U moves U and nothing else", 0

section .bss
alignb 8
tp       resq 4                 ; per variant: the weights, then m and v, then bf16
tsz      resq 3                 ; bytes of each

section .text

; ecx = variant: 0 no tables, 1 tables like the run, 2 E's lr up, 3 U's
trun:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ebx, ecx
    mov ecx, 11
    call model_init
    xor eax, eax
    test ebx, ebx
    setnz al
    mov [mdl_tabs], eax
    lea rsi, [opt]
    lea rdi, [tabs+TB_E]
    mov ecx, 5
    rep movsq
    lea rsi, [opt]
    lea rdi, [tabs+TB_U]
    mov ecx, 5
    rep movsq
    mov rax, [thi]
    cmp ebx, 2
    jne .u
    mov [tabs+TB_E+OP_LR], rax
.u:
    cmp ebx, 3
    jne .g
    mov [tabs+TB_U+OP_LR], rax
.g:
    mov rcx, [wg1]
    call wrun
    lea rcx, [opt]
    mov edx, 1
    call model_step
    mov dword [mdl_tabs], 0
    mov rax, [tsz]
    add rax, [tsz+8]
    add rax, [tsz+16]
    mov rcx, rax
    call mem_alloc
    lea rdx, [tp]
    mov [rdx+rbx*8], rax
    mov rsi, rax
    mov rcx, rsi
    mov rdx, [d_params]
    mov r8, [tsz]
    call gpu_down
    add rsi, [tsz]
    mov rcx, rsi
    mov rdx, [d_adm]
    mov r8, [tsz+8]
    call gpu_down
    add rsi, [tsz+8]
    mov rcx, rsi
    mov rdx, [d_bf]
    mov r8, [tsz+16]
    call gpu_down
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = variant, rdx = first param, r8 = how many, r9d = 1 if they should differ
; from variant 0, else 0. eax = 1 if that's how it is
tcmpw:
    push rsi
    push rdi
    lea rax, [tp]
    mov rsi, [rax]
    mov rdi, [rax+rcx*8]
    lea rsi, [rsi+rdx*4]
    lea rdi, [rdi+rdx*4]
    mov rcx, r8
    repe cmpsd
    setne al
    movzx eax, al
    cmp eax, r9d
    sete al
    movzx eax, al
    pop rdi
    pop rsi
    ret


; variant %1: E should differ if %2, U if %3, and the layers and norms not at all
%macro moved 4
    mov ecx, %1
    xor edx, edx
    mov r8, rsi
    mov r9d, %2
    call tcmpw
    mov ebx, eax
    mov ecx, %1
    mov rdx, rsi
    mov r8, rsi
    mov r9d, %3
    call tcmpw
    and ebx, eax
    mov ecx, %1
    mov rdx, [mdl+MD_LOFF]
    mov r8, [mdl+MD_NP]
    sub r8, rdx
    xor r9d, r9d
    call tcmpw
    and ebx, eax
    mov ecx, ebx
    lea rdx, [%4]
    call t_ok
%endmacro

t_tabs:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    call model_config           ; for muon's defaults, the shape goes over it
    mov qword [mdl+MD_L], 2
    mov qword [mdl+MD_D], 128
    mov qword [mdl+MD_H], 2
    mov qword [mdl+MD_KVH], 1
    mov qword [mdl+MD_F], 384
    mov qword [mdl+MD_V], 512
    mov qword [mdl+MD_T], WT
    mov qword [mdl+MD_B], WB
    mov qword [mdl+MD_UNTIED], 1
    mov qword [mdl+MD_ENORM], 1
    mov dword [mdl_fast], 1
    mov dword [mdl_fp8], 1
    mov dword [mdl_adam16], 1
    mov dword [mdl_bfall], 0
    mov dword [mdl_streams], 1
    xor edi, edi                ; muon off, then on
.m:
    say "the tables' own adam, muon="
    mov ecx, edi
    call print_dec
    say 13, 10
    mov [mdl_muon], edi
    mov ecx, 2
    call model_setup
    lea rcx, [wmb]
    call wbatch
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    mov [tsz], rcx
    call mem_alloc
    mov [wg1], rax
    mov rax, [mdl+MD_NP]
    add rax, [mdl_nv]
    add rax, rax
    mov [tsz+8], rax
    mov rax, [mdl+MD_LOFF]      ; what has a bf16 copy under fp8
    add rax, rax
    mov [tsz+16], rax
    xor ebx, ebx
.v:
    mov ecx, ebx
    call trun
    inc ebx
    cmp ebx, 4
    jb .v
    mov rsi, [tp]
    mov rdi, [tp+8]
    mov rcx, [tsz]
    add rcx, [tsz+8]
    add rcx, [tsz+16]
    repe cmpsb
    sete cl
    movzx ecx, cl
    lea rdx, [m_tsame]
    call t_ok
    mov rsi, [mdl+MD_V]
    imul rsi, [mdl+MD_D]
    moved 2, 1, 0, m_te
    moved 3, 0, 1, m_tu
    inc edi
    cmp edi, 2
    jb .m
    mov dword [mdl_muon], 0
    mov dword [mdl_fp8], 0
    mov dword [mdl_adam16], 0
    mov dword [mdl_bfall], 1
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- long rows: T 4096, fast against naive, fp8, and recompute (long.cfg's long
; phase). small, so the naive attention scores fit
t_long:
    push rsi
    push rdi
    sub rsp, 40
    say "whole model, 2 layers, d 128, T 4096, vocab 512", 13, 10
    mov qword [mdl+MD_L], 2
    mov qword [mdl+MD_D], 128
    mov qword [mdl+MD_H], 2
    mov qword [mdl+MD_KVH], 1
    mov qword [mdl+MD_F], 384
    mov qword [mdl+MD_V], 512
    mov qword [mdl+MD_T], 4096
    mov qword [mdl+MD_B], 1
    mov qword [mdl+MD_NAIVE], 1
    mov rax, __?float64?__(10000.0)
    mov [mdl+MD_ROPE], rax
    mov dword [mdl_fast], 1
    mov dword [mdl_fp8], 1
    mov dword [mdl_bfall], 1
    mov ecx, 2
    call model_setup
    mov ecx, 11
    call model_init
    mov dword [mdl_fp8], 0
    lea rcx, [wmb]
    call wbatch
    call tensors
%macro wga 1
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [%1], rax
%endmacro
    wga wg1
    wga wg2
    wga wg3
    wga wg4
    wga wg5
    mov dword [mdl_fast], 0
    mov rcx, [wg1]
    call wrun
    mov dword [mdl_fast], 1
    mov rcx, [wg2]
    call wrun
    mov dword [tc_each], 1
    mov rcx, [wg1]
    mov rdx, [wg2]
    lea r8, [lim_fl]
    lea r9, [s_lfast]
    call tcmp
    mov dword [mdl_fp8], 1
    mov rcx, [wg3]
    call wrun
    mov rcx, [wg2]
    mov rdx, [wg3]
    lea r8, [lim_fl8]
    lea r9, [s_lfp8]
    call tcmp
    mov dword [mdl_recomp], 1
    mov ecx, 2
    call model_setup
    mov ecx, 11
    call model_init
    mov rcx, [wg5]
    call wrun
    mov dword [mdl_fp8], 0
    mov rcx, [wg4]
    call wrun
    mov rsi, [wg2]
    mov rdi, [wg4]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    repe cmpsb
    check e, "recompute=1: the same bf16 gradients as without, bit for bit"
    mov rsi, [wg3]
    mov rdi, [wg5]
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    repe cmpsb
    check e, "recompute=1: the same fp8 gradients as without, bit for bit"
    mov dword [mdl_recomp], 0
    add rsp, 40
    pop rdi
    pop rsi
    ret
