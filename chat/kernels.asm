; cpu kernels for inference: matrix x vector in f32, int8 and int4, and exp for
; 8 floats at a time. the int ones quantize the vector to int8 (groups of 32) and
; take int8 dot products 32 at a time, three ways depending on the cpu:
;   2: AVX-VNNI-INT8  vpdpbssd, signed x signed, one instruction
;   1: AVX-VNNI       vpdpbusd wants unsigned x signed: |w| and x * sign(w)
;   0: AVX2           the same trick with vpmaddubsw + vpmaddwd (no overflow:
;                     both sides stay within +-127, so a pair is at most 32258)
; the int32 sums are exact, and the float work after them is the same code on
; every path, so all three give the same bits
; everything runs over the thread pool, rows split between threads
; mv_run is one vector. mm_run is up to MAXB of them in one trip over the matrix, four at a
; time, with exactly mv_run's arithmetic for each: one vector on its own mostly waits for
; the weights to come out of ram
default rel
bits 64
%include "lib.inc"
%include "chat/model.inc"

MAXCOLS equ 8192
MMROWS  equ 8                   ; rows per block in mm_run

section .rdata
align 32
ones16   times 16 dw 1
nib      times 32 db 0x0f
eights   times 32 db 8
; exp: 2^n * e^r, with the cephes polynomial for e^r on [-ln2/2, ln2/2]
c_hi     dd 88.3762626647949
c_lo     dd -88.3762626647949
c_log2e  dd 1.44269504088896341
c_ln2hi  dd 0.693359375
c_ln2lo  dd -2.12194440e-4
c_p0     dd 1.9875691500E-4
c_p1     dd 1.3981999507E-3
c_p2     dd 8.3334519073E-3
c_p3     dd 4.1665795894E-2
c_p4     dd 1.6666665459E-1
c_p5     dd 5.0000001201E-1
c_one    dd 1.0
c_127i   dd 127
s_vnni8  db "avx-vnni-int8", 0
s_vnni   db "avx-vnni", 0
s_avx2   db "avx2", 0
k_kernel db "kernel", 0
e_avx2   db "this needs a cpu with AVX2 and FMA", 0

section .bss
alignb 64
mv_xq    resb MAXCOLS           ; the vector, quantized
mv_xs    resd MAXCOLS / 32      ; its group scales
mv_xneg  resb MAXCOLS           ; -8 sum(x) per group, 8 lanes each (int4 only)
mv_mx    resq 1
mv_x     resq 1
mv_y     resq 1
kpath    resq 1
mvq8     resq 1                 ; row functions for the path in use
mvq4     resq 1
; mm_run's vectors, quantized. four side by side: 32 bytes of the first, 32 of the second...
alignb 64
mm_xq    resb MAXB * MAXCOLS
mm_xneg  resb MAXB * MAXCOLS
mm_xs    resd MAXB * MAXCOLS / 32
mm_mx    resq 1
mm_x     resq 1                 ; the f32 ones, and bytes from one to the next
mm_xstep resq 1
mm_y     resq 1
mm_ystep resq 1
mm_n     resq 1
mm_fns   resq 1                 ; four row functions, for 1 to 4 vectors
mmq8     resq 1
mmq4     resq 1

section .text

; y[row] for rows [rdx, r8) of mv_mx: the par_for callback signature
; (rcx = ctx, rdx = first, r8 = end, r9 = thread)

; 32 int8 weights in %2 (a ymm) . 32 int8 activations at %3 -> 8 int32 in %1.
; path %4. scratch ymm14, ymm15, and ymm13 holds 16-bit ones on the avx2 path
%macro DOT 4
%if %4 == 2
    vpxor %1, %1, %1
    {vex} vpdpbssd %1, %2, %3
%elif %4 == 1
    vmovdqu ymm14, %3
    vpsignb ymm15, %2, %2
    vpsignb ymm14, ymm14, %2
    vpxor %1, %1, %1
    {vex} vpdpbusd %1, ymm15, ymm14
%else
    vmovdqu ymm14, %3
    vpsignb ymm15, %2, %2
    vpsignb ymm14, ymm14, %2
    vpmaddubsw ymm14, ymm15, ymm14
    vpmaddwd %1, ymm14, ymm13
%endif
%endmacro

; the int4 version: %2 holds the stored nibbles, 0..15, unsigned. q - 8 is what they
; mean, and (q - 8).x = q.x - 8 sum(x), so the lanes start at mv_xneg's -8 sum(x)
; (%4, per group and lane, made once per vector) and no sign trick is needed. the
; lanes come out exactly as DOT's would
%macro DOTU 5                   ; dst, nibbles, activations, -8 sum(x), path
%if %5 == 2
    vmovdqu %1, %4
    {vex} vpdpbssd %1, %2, %3
%elif %5 == 1
    vmovdqu %1, %4
    {vex} vpdpbusd %1, %2, %3
%else
    vpmaddubsw ymm14, %2, %3    ; 15 * 127 * 2 fits in 16 bits
    vpmaddwd ymm14, ymm14, ymm13
    vpaddd %1, ymm14, %4
%endif
%endmacro

; ymm0 -> xmm0 = the sum of its 8 floats, always in the same order
%macro HSUM 0
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm1, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 1
    vaddss xmm0, xmm0, xmm1
%endmacro

; int8 weights, a scale per row: y = scale[row] * sum_g xs[g] * (w_g . xq_g)
%macro MVQ8 1
mvq8_%1:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    mov rbx, rdx
    mov r12, r8
    mov rsi, [mv_mx]
    mov r13, [rsi+MX_C]
    vmovdqu ymm13, [ones16]
.row:
    cmp rbx, r12
    jae .done
    mov rdi, rbx
    imul rdi, r13
    add rdi, [rsi+MX_Q]
    lea r9, [mv_xq]
    lea r10, [mv_xs]
    ; two groups a step into two sums, so the fmas don't wait on each other
    vxorps ymm0, ymm0, ymm0
    vxorps ymm5, ymm5, ymm5
    mov rcx, r13
    shr rcx, 6
    jz .odd
.g:
    vmovdqu ymm1, [rdi]
    vmovdqu ymm6, [rdi+32]
    DOT ymm2, ymm1, [r9], %1
    DOT ymm7, ymm6, [r9+32], %1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm7, ymm7
    vbroadcastss ymm3, [r10]
    vbroadcastss ymm8, [r10+4]
    vfmadd231ps ymm0, ymm2, ymm3
    vfmadd231ps ymm5, ymm7, ymm8
    add rdi, 64
    add r9, 64
    add r10, 8
    dec rcx
    jnz .g
.odd:
    test r13, 32
    jz .sum
    vmovdqu ymm1, [rdi]
    DOT ymm2, ymm1, [r9], %1
    vcvtdq2ps ymm2, ymm2
    vbroadcastss ymm3, [r10]
    vfmadd231ps ymm0, ymm2, ymm3
.sum:
    vaddps ymm0, ymm0, ymm5
    HSUM
    mov rax, [rsi+MX_S]
    vmulss xmm0, xmm0, [rax+rbx*4]
    mov rax, [mv_y]
    vmovss [rax+rbx*4], xmm0
    inc rbx
    jmp .row
.done:
    vzeroupper
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
%endmacro

; int4 weights, a scale per group: y = sum_g xs[g] ws[g] * (w_g . xq_g). the 16
; packed bytes of a group unpack to 32 nibbles: low ones are weights 0-15, high ones
; 16-31. they're stored + 8, DOTU takes that back out
%macro MVQ4 1
mvq4_%1:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    mov rbx, rdx
    mov r12, r8
    mov rsi, [mv_mx]
    mov r13, [rsi+MX_C]
    vmovdqu ymm13, [ones16]
    vmovdqu ymm12, [nib]
.row:
    cmp rbx, r12
    jae .done
    mov rdi, rbx
    imul rdi, r13
    shr rdi, 1
    add rdi, [rsi+MX_Q]
    mov r11, rbx
    imul r11, r13
    shr r11, 3                  ; row * groups * 4 bytes
    add r11, [rsi+MX_S]
    lea r9, [mv_xq]
    lea r10, [mv_xs]
    lea rax, [mv_xneg]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm5, ymm5, ymm5
    mov rcx, r13
    shr rcx, 6
    jz .odd
.g:
    vmovdqu xmm1, [rdi]
    vmovdqu xmm6, [rdi+16]
    vpsrlw xmm2, xmm1, 4
    vpsrlw xmm7, xmm6, 4
    vinserti128 ymm1, ymm1, xmm2, 1
    vinserti128 ymm6, ymm6, xmm7, 1
    vpand ymm1, ymm1, ymm12
    vpand ymm6, ymm6, ymm12
    DOTU ymm2, ymm1, [r9], [rax], %1
    DOTU ymm7, ymm6, [r9+32], [rax+32], %1
    add rax, 64
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm7, ymm7
    vmovss xmm4, [r10]
    vmulss xmm4, xmm4, [r11]
    vbroadcastss ymm3, xmm4
    vmovss xmm9, [r10+4]
    vmulss xmm9, xmm9, [r11+4]
    vbroadcastss ymm8, xmm9
    vfmadd231ps ymm0, ymm2, ymm3
    vfmadd231ps ymm5, ymm7, ymm8
    add rdi, 32
    add r9, 64
    add r10, 8
    add r11, 8
    dec rcx
    jnz .g
.odd:
    test r13, 32
    jz .sum
    vmovdqu xmm1, [rdi]
    vpsrlw xmm2, xmm1, 4
    vinserti128 ymm1, ymm1, xmm2, 1
    vpand ymm1, ymm1, ymm12
    DOTU ymm2, ymm1, [r9], [rax], %1
    vcvtdq2ps ymm2, ymm2
    vmovss xmm4, [r10]
    vmulss xmm4, xmm4, [r11]
    vbroadcastss ymm3, xmm4
    vfmadd231ps ymm0, ymm2, ymm3
.sum:
    vaddps ymm0, ymm0, ymm5
    HSUM
    mov rax, [mv_y]
    vmovss [rax+rbx*4], xmm0
    inc rbx
    jmp .row
.done:
    vzeroupper
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
%endmacro

MVQ8 0
MVQ8 1
MVQ8 2
MVQ4 0
MVQ4 1
MVQ4 2

; f32 weights and vector, plain fma. the reference, and the f32 model format
mvf32:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    mov rbx, rdx
    mov r12, r8
    mov rsi, [mv_mx]
    mov r13, [rsi+MX_C]
.row:
    cmp rbx, r12
    jae .done
    mov rdi, rbx
    imul rdi, r13
    shl rdi, 2
    add rdi, [rsi+MX_Q]
    mov r9, [mv_x]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm4, ymm4, ymm4
    mov rcx, r13
    shr rcx, 4
.k:
    vmovups ymm1, [rdi]
    vfmadd231ps ymm0, ymm1, [r9]
    vmovups ymm2, [rdi+32]
    vfmadd231ps ymm4, ymm2, [r9+32]
    add rdi, 64
    add r9, 64
    dec rcx
    jnz .k
    vaddps ymm0, ymm0, ymm4
    HSUM
    mov rax, [mv_y]
    vmovss [rax+rbx*4], xmm0
    inc rbx
    jmp .row
.done:
    vzeroupper
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- the same for %2 vectors at once (1 to 4). rows [rdx, r8) of mm_mx times the four that
; start at vector rcx. sum v (even groups) is ymm0-3, v+4 (odd groups) ymm4-7
%macro MMIN 0
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov rbx, rdx
    mov r12, r8
    mov rsi, [mm_mx]
    mov r13, [rsi+MX_C]
    mov r15, [mm_ystep]
    lea rbp, [r15+r15*2]
    mov r14, r15
    imul r14, rcx
    add r14, [mm_y]
    lea r14, [r14+rdx*4]        ; y of the first vector, this row
%endmacro

%macro MMOUT 0
    vzeroupper
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
%endmacro

%macro MMZERO 1
%assign v 0
%rep %1
%assign u v+4
    vxorps ymm%[v], ymm%[v], ymm%[v]
    vxorps ymm%[u], ymm%[u], ymm%[u]
%assign v v+1
%endrep
%endmacro

; both halves of every sum, then HSUM's order. into y, times xmm8 if %2
%macro MMSUM 2
%assign v 0
%rep %1
%assign u v+4
    vaddps ymm%[v], ymm%[v], ymm%[u]
    vextractf128 xmm9, ymm%[v], 1
    vaddps xmm%[v], xmm%[v], xmm9
    vmovhlps xmm9, xmm9, xmm%[v]
    vaddps xmm%[v], xmm%[v], xmm9
    vshufps xmm9, xmm%[v], xmm%[v], 1
    vaddss xmm%[v], xmm%[v], xmm9
%if %2
    vmulss xmm%[v], xmm%[v], xmm8
%endif
%assign v v+1
%endrep
    vmovss [r14], xmm0
%if %1 > 1
    vmovss [r14+r15], xmm1
%endif
%if %1 > 2
    vmovss [r14+r15*2], xmm2
%endif
%if %1 > 3
    vmovss [r14+rbp], xmm3
%endif
    add r14, 4
%endmacro

; group %3 (0 or 1) of the step, int8: the weights once, then every vector's dot product
%macro MMG8 3                   ; path, vectors, group
    vmovdqu ymm8, [rdi+%3*32]
%if %1 != 2
    vpsignb ymm9, ymm8, ymm8
%endif
%assign v 0
%rep %2
%assign u v+%3*4
%if %1 == 2
    vpxor ymm10, ymm10, ymm10
    {vex} vpdpbssd ymm10, ymm8, [r9+%3*128+v*32]
%else
    vmovdqu ymm11, [r9+%3*128+v*32]
    vpsignb ymm11, ymm11, ymm8
%if %1 == 1
    vpxor ymm10, ymm10, ymm10
    {vex} vpdpbusd ymm10, ymm9, ymm11
%else
    vpmaddubsw ymm11, ymm9, ymm11
    vpmaddwd ymm10, ymm11, ymm13
%endif
%endif
    vcvtdq2ps ymm10, ymm10
    vbroadcastss ymm12, [r10+%3*16+v*4]
    vfmadd231ps ymm%[u], ymm10, ymm12
%assign v v+1
%endrep
%endmacro

%macro MMQ8 2                   ; path, vectors
mmq8_%1_%2:
    MMIN
    vmovdqu ymm13, [ones16]
    imul r11, rcx, MAXCOLS
    lea rax, [mm_xq]
    add rax, r11                ; this four's activations
    shr r11, 3
    lea rcx, [mm_xs]
    add r11, rcx                ; and their scales
.row:
    cmp rbx, r12
    jae .done
    mov rdi, rbx
    imul rdi, r13
    add rdi, [rsi+MX_Q]
    mov r9, rax
    mov r10, r11
    MMZERO %2
    mov rcx, r13
    shr rcx, 6
    jz .odd
.g:
    MMG8 %1, %2, 0
    MMG8 %1, %2, 1
    add rdi, 64
    add r9, 256
    add r10, 32
    dec rcx
    jnz .g
.odd:
    test r13, 32
    jz .sum
    MMG8 %1, %2, 0
.sum:
    mov rcx, [rsi+MX_S]
    vmovss xmm8, [rcx+rbx*4]
    MMSUM %2, 1
    inc rbx
    jmp .row
.done:
    MMOUT
%endmacro

; int4: the nibbles unpacked once, the lanes start at every vector's own -8 sum(x). the
; four activation scales are multiplied with the group's in one go and spread out after
%macro MMG4 3
    vmovdqu xmm8, [rdi+%3*16]
    vpsrlw xmm10, xmm8, 4
    vinserti128 ymm8, ymm8, xmm10, 1
    vpand ymm8, ymm8, ymm12
    vbroadcastss ymm9, [r11+%3*4]
    vbroadcastf128 ymm11, [r10+%3*16]
    vmulps ymm9, ymm9, ymm11
%assign v 0
%rep %2
%assign u v+%3*4
    DOTU ymm10, ymm8, [r9+%3*128+v*32], [rax+%3*128+v*32], %1
    vcvtdq2ps ymm10, ymm10
    vpermilps ymm11, ymm9, v*0x55
    vfmadd231ps ymm%[u], ymm10, ymm11
%assign v v+1
%endrep
%endmacro

%macro MMQ4 2
mmq4_%1_%2:
    MMIN
    sub rsp, 24
    vmovdqu ymm13, [ones16]
    vmovdqu ymm12, [nib]
    imul rcx, rcx, MAXCOLS
    lea rax, [mm_xq]
    add rax, rcx
    mov [rsp], rax
    lea rax, [mm_xneg]
    add rax, rcx
    mov [rsp+8], rax
    shr rcx, 3
    lea rax, [mm_xs]
    add rax, rcx
    mov [rsp+16], rax
.row:
    cmp rbx, r12
    jae .done
    mov rdi, rbx
    imul rdi, r13
    mov r11, rdi
    shr rdi, 1
    add rdi, [rsi+MX_Q]
    shr r11, 3
    add r11, [rsi+MX_S]
    mov r9, [rsp]
    mov rax, [rsp+8]
    mov r10, [rsp+16]
    MMZERO %2
    mov rcx, r13
    shr rcx, 6
    jz .odd
.g:
    MMG4 %1, %2, 0
    MMG4 %1, %2, 1
    add rdi, 32
    add r9, 256
    add rax, 256
    add r10, 32
    add r11, 8
    dec rcx
    jnz .g
.odd:
    test r13, 32
    jz .sum
    MMG4 %1, %2, 0
.sum:
    MMSUM %2, 0
    inc rbx
    jmp .row
.done:
    add rsp, 24
    MMOUT
%endmacro

%assign p 0
%rep 3
%assign n 1
%rep 4
MMQ8 %[p], %[n]
MMQ4 %[p], %[n]
%assign n n+1
%endrep
%assign p p+1
%endrep

; f32, straight from the vectors
%macro MMF32 1
mmf32_%1:
    MMIN
    mov r10, [mm_xstep]
    mov rax, r10
    imul rax, rcx
    add rax, [mm_x]
    lea r11, [r10+r10*2]
.row:
    cmp rbx, r12
    jae .done
    mov rdi, rbx
    imul rdi, r13
    shl rdi, 2
    add rdi, [rsi+MX_Q]
    mov r9, rax
    MMZERO %1
    mov rcx, r13
    shr rcx, 4
.k:
    vmovups ymm8, [rdi]
    vmovups ymm9, [rdi+32]
    vfmadd231ps ymm0, ymm8, [r9]
    vfmadd231ps ymm4, ymm9, [r9+32]
%if %1 > 1
    vfmadd231ps ymm1, ymm8, [r9+r10]
    vfmadd231ps ymm5, ymm9, [r9+r10+32]
%endif
%if %1 > 2
    vfmadd231ps ymm2, ymm8, [r9+r10*2]
    vfmadd231ps ymm6, ymm9, [r9+r10*2+32]
%endif
%if %1 > 3
    vfmadd231ps ymm3, ymm8, [r9+r11]
    vfmadd231ps ymm7, ymm9, [r9+r11+32]
%endif
    add rdi, 64
    add r9, 64
    dec rcx
    jnz .k
    MMSUM %1, 0
    inc rbx
    jmp .row
.done:
    MMOUT
%endmacro
MMF32 1
MMF32 2
MMF32 3
MMF32 4

section .rdata
align 8
q8fns dq mvq8_0, mvq8_1, mvq8_2
q4fns dq mvq4_0, mvq4_1, mvq4_2
mq8fns:
%assign p 0
%rep 3
    dq mmq8_%[p]_1, mmq8_%[p]_2, mmq8_%[p]_3, mmq8_%[p]_4
%assign p p+1
%endrep
mq4fns:
%assign p 0
%rep 3
    dq mmq4_%[p]_1, mmq4_%[p]_2, mmq4_%[p]_3, mmq4_%[p]_4
%assign p p+1
%endrep
mf32fns  dq mmf32_1, mmf32_2, mmf32_3, mmf32_4
section .text

; picks the dot product path from cpuid, or kernel=avx2 / kernel=vnni / kernel=vnni8
; (to check the paths against each other). rax = its name
global kern_pick
kern_pick:
    sub rsp, 40
    mov eax, [cpu_feat]
    and eax, F_AVX2 | F_FMA
    cmp eax, F_AVX2 | F_FMA
    je .ok
    lea rcx, [e_avx2]
    call fatal
.ok:
    xor eax, eax
    test dword [cpu_feat], F_AVXVNNI
    jz .n
    mov eax, 1
    test dword [cpu_feat], F_VNNIINT8
    jz .n
    mov eax, 2
.n:
    mov [kpath], rax
    lea rcx, [k_kernel]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .set
    cmp dword [rax], 'avx2'
    jne .v
    mov qword [kpath], 0
    jmp .set
.v:
    cmp byte [rax+4], '8'       ; vnni8
    je .v8
    mov qword [kpath], 1
    jmp .set
.v8:
    mov qword [kpath], 2
.set:
    mov rcx, [kpath]
    call kern_set
    call kern_name
    add rsp, 40
    ret

; ecx = path (0 avx2, 1 avx-vnni, 2 avx-vnni-int8). for tests, which check them
; against each other
global kern_set
kern_set:
    mov eax, ecx
    mov [kpath], rax
    lea rcx, [q8fns]
    mov rdx, [rcx+rax*8]
    mov [mvq8], rdx
    lea rcx, [q4fns]
    mov rdx, [rcx+rax*8]
    mov [mvq4], rdx
    shl eax, 5
    lea rcx, [mq8fns]
    lea rdx, [rcx+rax]
    mov [mmq8], rdx
    lea rcx, [mq4fns]
    lea rdx, [rcx+rax]
    mov [mmq4], rdx
    ret

; rax = the name of the path in use
global kern_name
kern_name:
    lea rax, [s_avx2]
    cmp qword [kpath], 1
    jb .done
    lea rax, [s_vnni]
    je .done
    lea rax, [s_vnni8]
.done:
    ret

; rcx = matrix (MX_*), rdx = x (f32, cols), r8 = y (f32, rows). y = W x, on every thread.
; the row kernels use xmm6-15 as scratch without saving them, so nothing can be kept
; there across this (or eng_step and the rest of the engine)
global mv_run
mv_run:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    mov [mv_mx], rcx
    mov [mv_x], rdx
    mov [mv_y], r8
    lea rcx, [mvf32]
    cmp qword [rbx+MX_T], QT_F32
    je .go
    mov rcx, rdx
    mov rdx, [rbx+MX_C]
    lea r8, [mv_xq]
    lea r9, [mv_xs]
    call qx_vec
    mov rcx, [mvq8]
    cmp qword [rbx+MX_T], QT_Q8
    je .go
    mov rcx, [rbx+MX_C]
    lea rdx, [mv_xq]
    lea r8, [mv_xneg]
    mov r10d, 32
    call xneg
    mov rcx, [mvq4]
.go:
    ; chunks of rows: about 8 per thread, at least 4 rows each
    mov rax, [rbx+MX_R]
    mov r9, [nthreads]
    shl r9, 3
    xor edx, edx
    div r9
    mov r9d, 4
    cmp rax, r9
    cmovb rax, r9
    mov r9, rax
    xor edx, edx
    mov r8, [rbx+MX_R]
    call par_for
    add rsp, 32
    pop rbx
    ret

; rcx = matrix, rdx = f32 vector, r8d = which one of the batch it is. gets it ready for mm_run
; (a f32 matrix takes them as they are). different vectors can go on different threads.
; trashes xmm6-15, and so does mm_run
global mm_put
mm_put:
    push rbx
    push rsi
    sub rsp, 40
    cmp qword [rcx+MX_T], QT_F32
    je .out
    mov rbx, rcx
    mov eax, r8d
    and eax, 3                  ; its place in the four
    and r8d, -4
    imul r9, r8, MAXCOLS
    mov rsi, rax
    shl rsi, 5
    add rsi, r9                 ; where its first 32 bytes go
    shr r9, 3
    lea r9, [r9+rax*4]
    lea rax, [mm_xs]
    add r9, rax
    lea r8, [mm_xq]
    add r8, rsi
    mov rcx, rdx
    mov rdx, [rbx+MX_C]
    mov r10d, 128
    mov r11d, 16
    call qx_step
    cmp qword [rbx+MX_T], QT_Q4
    jne .out
    lea rdx, [mm_xq]
    add rdx, rsi
    lea r8, [mm_xneg]
    add r8, rsi
    mov rcx, [rbx+MX_C]
    mov r10d, 128
    call xneg
.out:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; Y = W X for the [rsp+48] vectors that went through mm_put. rcx = matrix, rdx = the f32
; vectors, r8 = bytes from one to the next, r9 = y, [rsp+40] = bytes from one y to the next
global mm_run
mm_run:
    mov rax, [rsp+40]
    mov r10, [rsp+48]
    push rbx
    sub rsp, 32
    mov rbx, rcx
    mov [mm_mx], rcx
    mov [mm_x], rdx
    mov [mm_xstep], r8
    mov [mm_y], r9
    mov [mm_ystep], rax
    mov [mm_n], r10
    lea rcx, [mf32fns]
    mov rax, [rbx+MX_T]
    cmp eax, QT_Q8
    cmove rcx, [mmq8]
    cmp eax, QT_Q4
    cmove rcx, [mmq4]
    mov [mm_fns], rcx
    ; about 8 chunks per thread again, in whole blocks
    mov rax, [rbx+MX_R]
    mov r9, [nthreads]
    shl r9, 3
    xor edx, edx
    div r9
    lea r9, [rax+MMROWS-1]
    and r9, -MMROWS
    mov r8d, MMROWS
    cmp r9, r8
    cmovb r9, r8
    lea rcx, [mmrows]
    xor edx, edx
    mov r8, [rbx+MX_R]
    call par_for
    add rsp, 32
    pop rbx
    ret

; par_for callback, rows [rdx, r8). a few rows at a time, those stay in the cache for all
; the vectors
mmrows:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rbx, rdx
    mov r12, r8
.block:
    cmp rbx, r12
    jae .done
    lea rsi, [rbx+MMROWS]
    cmp rsi, r12
    cmova rsi, r12
    xor edi, edi                ; vector
.four:
    mov rax, [mm_n]
    sub rax, rdi
    jbe .next
    mov ecx, 4
    cmp rax, rcx
    cmova rax, rcx
    mov r9, [mm_fns]
    mov rcx, rdi
    mov rdx, rbx
    mov r8, rsi
    call [r9+rax*8-8]
    add edi, 4
    jmp .four
.next:
    mov rbx, rsi
    jmp .block
.done:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; mv_xneg: -8 sum(x) for every group of mv_xq, split into the lanes a dot product
; makes (lane i sums bytes 4i..4i+3). for DOTU
; rcx = cols, rdx = the int8s, r8 = where it goes, r10 = bytes from group to group in both
xneg:
    shr rcx, 5
    vmovdqu ymm1, [eights]
    vmovdqu ymm2, [ones16]
    vpxor ymm3, ymm3, ymm3
.g:
    vpmaddubsw ymm0, ymm1, [rdx]
    vpmaddwd ymm0, ymm0, ymm2
    vpsubd ymm0, ymm3, ymm0
    vmovdqu [r8], ymm0
    add rdx, r10
    add r8, r10
    dec rcx
    jnz .g
    vzeroupper
    ret

; ymm0 = e^ymm0, for 8 floats (relative error around 1e-7). uses ymm1-5
global exp8
exp8:
    vbroadcastss ymm1, [c_hi]
    vminps ymm0, ymm0, ymm1
    vbroadcastss ymm1, [c_lo]
    vmaxps ymm0, ymm0, ymm1
    vbroadcastss ymm1, [c_log2e]
    vmulps ymm1, ymm0, ymm1
    vroundps ymm1, ymm1, 0      ; n = round(x log2 e)
    vbroadcastss ymm2, [c_ln2hi]
    vfnmadd231ps ymm0, ymm1, ymm2
    vbroadcastss ymm2, [c_ln2lo]
    vfnmadd231ps ymm0, ymm1, ymm2   ; r = x - n ln2, in two steps for precision
    vbroadcastss ymm3, [c_p0]
    vbroadcastss ymm2, [c_p1]
    vfmadd213ps ymm3, ymm0, ymm2
    vbroadcastss ymm2, [c_p2]
    vfmadd213ps ymm3, ymm0, ymm2
    vbroadcastss ymm2, [c_p3]
    vfmadd213ps ymm3, ymm0, ymm2
    vbroadcastss ymm2, [c_p4]
    vfmadd213ps ymm3, ymm0, ymm2
    vbroadcastss ymm2, [c_p5]
    vfmadd213ps ymm3, ymm0, ymm2
    vmulps ymm4, ymm0, ymm0
    vbroadcastss ymm2, [c_one]
    vaddps ymm5, ymm0, ymm2
    vfmadd231ps ymm5, ymm3, ymm4    ; 1 + r + r^2 p(r)
    vcvtps2dq ymm1, ymm1
    vpbroadcastd ymm2, [c_127i]
    vpaddd ymm1, ymm1, ymm2
    vpslld ymm1, ymm1, 23           ; 2^n
    vmulps ymm0, ymm5, ymm1
    ret
