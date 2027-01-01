; the model on the cpu, one token at a time. same math as the gpu forward pass
; (model/model.asm): rmsnorm, qkv, rope, grouped-query attention over a kv cache,
; the output projection, rmsnorm, swiglu, and the logits from the output table (the
; embedding again, unless the model is untied).
; the matrices go through mv_run (kernels.asm), the rest is plain avx2 here.
; tokens that are known already go up to batch= at a time (eng_feed, eng_eval), and so can
; a few replies to the same prompt (lanes). pass does those, with eng_step's arithmetic in
; eng_step's order, so the numbers are the same to the last bit (test\infer compares them)
; uses: chat\quant chat\kernels
default rel
bits 64
%include "lib.inc"
%include "chat/model.inc"

section .rdata
e_file   db "not a model file: ", 0
e_cut    db "that model file is shorter than its header says: ", 0
k_batch  db "batch", 0
c_eps    dd 1e-5
c_one    dd 1.0
c_neg    dd -1.0
align 8
c_oned   dq 1.0

section .bss
alignb 8
global eng
eng      resb EN_SIZE
cur_l    resq 1                 ; for the attention callback
cur_t    resq 1
scale    resd 1                 ; 1/sqrt(hd)
global samp_temp, samp_topp, samp_rep
samp_temp resq 1                ; f64
samp_topp resq 1                ; f64
samp_rep  resq 1                ; f64, repetition penalty, 1 = none
; a pass: up to MAXB tokens through the layers together
global eng_batch, eng_blog
eng_batch resq 1                ; the most at once. 1 = eng_step for everything
pn       resq 1                 ; tokens in this one
ptok     resd MAXB
ppos     resq MAXB              ; their positions
pk       resq MAXB              ; a lane's own k rows (layer 0) and v rows
pv       resq MAXB
split    resq 1                 ; keys before this one are in the kv cache, the rest in pk
wn       resq 1                 ; how many need logits
wlist    resd MAXB              ; and which ones
wout     resq 1                 ; where those go, [wn][V]
cur_n    resq 1                 ; this layer's norm weights
pper     resq 1                 ; attention: tokens that go together
pgrps    resq 1
srow     resq 1                 ; bytes in a row of scores
px       resq 1                 ; the buffers, eng_step's with a row per token. 0 = not there yet
pxn      resq 1
pqkv     resq 1
py       resq 1
phb      resq 1
pg       resq 1
ptmp     resq 1
patt     resq 1
eng_blog resq 1
ptgt     resd MAXB              ; eng_eval's targets
pnll     resq MAXB
; lanes: replies that go on from the same prompt, each with k and v rows of its own from
; split on
global lane_pos, lane_probs
lane_pos resq MAXLANE           ; where each one is, 0 = nothing in it
lane_kv  resq 1
lane_size resq 1                ; bytes per lane, k then v
lane_rows resq 1                ; how many it holds per layer. 0 = no lanes
lane_probs resq 1               ; samp_from's scratch, [lanes][V]

section .text

; rdi = MX_* to fill, rsi = where it starts, rcx = rows, rdx = cols, r8 = QT_*.
; rax = where the next tensor starts
global eng_mx
eng_mx:
    mov [rdi+MX_Q], rsi
    mov [rdi+MX_R], rcx
    mov [rdi+MX_C], rdx
    mov [rdi+MX_T], r8
    mov rax, rcx
    imul rax, rdx
    cmp r8d, QT_Q4
    jne .s
    shr rax, 1
.s:
    add rax, 63
    and rax, -64
    add rax, rsi
    mov [rdi+MX_S], rax         ; (not used for f32)
    push rsi
    sub rsp, 32
    call mf_size
    add rsp, 32
    pop rsi
    add rax, rsi
    ret

; rcx = bytes. zeroed, aligned
%macro buf 2                    ; field, float count (a register or constant)
    mov rcx, %2
    shl rcx, 2
    add rcx, 64
    call mem_alloc
    mov [eng+%1], rax
%endmacro

; rcx = path. maps the model file and sets up everything. eax = 1, or dies
global eng_load
eng_load:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48
    mov rbx, rcx
    call file_map
    test rax, rax
    jz .bad
    mov [eng+EN_BASE], rax
    mov [eng+EN_BYTES], rdx
    mov r12, rax
    ; the magic and MF_U have to agree, see model.inc
    mov rax, [r12+MF_MAGIC]
    mov rcx, MF_MAGIC_V
    cmp rax, rcx
    je .m1
    mov rcx, MF_MAGIC2_V
    cmp rax, rcx
    jne .bad
    cmp qword [r12+MF_U], 0
    je .bad
    jmp .magic
.m1:
    cmp qword [r12+MF_U], 0
    jne .bad
.magic:
    mov rax, [r12+MF_L]
    mov [eng+EN_L], rax
    mov rax, [r12+MF_D]
    mov [eng+EN_D], rax
    mov rax, [r12+MF_H]
    mov [eng+EN_H], rax
    mov rax, [r12+MF_KVH]
    mov [eng+EN_KVH], rax
    mov rax, [r12+MF_HD]
    mov [eng+EN_HD], rax
    cmp rax, 64                 ; attention keeps a head in 8 ymm registers
    jne .bad
    mov rax, [r12+MF_F]
    mov [eng+EN_F], rax
    mov rax, [r12+MF_V]
    mov [eng+EN_V], rax
    mov rax, [r12+MF_T]
    mov [eng+EN_T], rax
    mov rax, [r12+MF_QT]
    mov [eng+EN_QT], rax
    mov rax, [r12+MF_TOKHASH]
    mov [eng+EN_TOKHASH], rax
    mov rax, [eng+EN_H]
    imul rax, [eng+EN_HD]
    mov [eng+EN_QD], rax
    mov rcx, [eng+EN_KVH]
    imul rcx, [eng+EN_HD]
    mov [eng+EN_KVD], rcx
    lea rax, [rax+rcx*2]
    mov [eng+EN_QKV], rax
    cvtsi2sd xmm0, qword [eng+EN_HD]
    sqrtsd xmm0, xmm0
    movsd xmm1, [c_oned]
    divsd xmm1, xmm0
    cvtsd2ss xmm1, xmm1
    movss [scale], xmm1

    ; the tensors, in file order
    lea rsi, [r12+MF_SIZE]
    lea rdi, [eng+EN_E]
    mov rcx, [eng+EN_V]
    mov rdx, [eng+EN_D]
    mov r8, [eng+EN_QT]
    call eng_mx
    mov rsi, rax
    cmp qword [r12+MF_U], 0
    jne .untied
    mov rcx, [eng+EN_E+MX_Q]    ; tied, the same matrix
    mov [eng+EN_U+MX_Q], rcx
    mov rcx, [eng+EN_E+MX_S]
    mov [eng+EN_U+MX_S], rcx
    mov rcx, [eng+EN_E+MX_R]
    mov [eng+EN_U+MX_R], rcx
    mov rcx, [eng+EN_E+MX_C]
    mov [eng+EN_U+MX_C], rcx
    mov rcx, [eng+EN_E+MX_T]
    mov [eng+EN_U+MX_T], rcx
    jmp .tables
.untied:
    sub rax, r12
    cmp rax, [r12+MF_U]
    jne .bad
    lea rdi, [eng+EN_U]
    mov rcx, [eng+EN_V]
    mov rdx, [eng+EN_D]
    mov r8, [eng+EN_QT]
    call eng_mx
    mov rsi, rax
.tables:
    mov rcx, [eng+EN_L]
    imul rcx, 4 * MX_SIZE
    mov r13, rsi
    call mem_alloc
    mov rsi, r13
    mov [eng+EN_LAYERS], rax
    mov rdi, rax
    xor r13d, r13d
.layer:
    cmp r13, [eng+EN_L]
    jae .norms
    mov rcx, [eng+EN_QKV]
    mov rdx, [eng+EN_D]
    mov r8, [eng+EN_QT]
    call eng_mx
    mov rsi, rax
    add rdi, MX_SIZE
    mov rcx, [eng+EN_D]
    mov rdx, [eng+EN_QD]
    mov r8, [eng+EN_QT]
    call eng_mx
    mov rsi, rax
    add rdi, MX_SIZE
    mov rcx, [eng+EN_F]
    add rcx, rcx
    mov rdx, [eng+EN_D]
    mov r8, [eng+EN_QT]
    call eng_mx
    mov rsi, rax
    add rdi, MX_SIZE
    mov rcx, [eng+EN_D]
    mov rdx, [eng+EN_F]
    mov r8, [eng+EN_QT]
    call eng_mx
    mov rsi, rax
    add rdi, MX_SIZE
    inc r13
    jmp .layer
.norms:
    mov [eng+EN_NORMS], rsi
    ; nothing's been read past the header yet. the file has to get to the last of these
    mov rax, [eng+EN_L]
    lea rax, [rax*2+1]
    imul rax, [eng+EN_D]
    lea rax, [rsi+rax*4]
    sub rax, r12
    cmp rax, [eng+EN_BYTES]
    ja .cut

    ; kv cache and working buffers
    mov rax, [eng+EN_L]
    imul rax, [eng+EN_T]
    imul rax, [eng+EN_KVD]
    mov r13, rax
    buf EN_KC, r13
    buf EN_VC, r13
    mov rax, [eng+EN_T]
    imul rax, [eng+EN_HD]
    mov r13, rax
    buf EN_ROPE, r13
    buf EN_X, [eng+EN_D]
    mov rax, [eng+EN_F]
    add rax, [eng+EN_D]
    mov r13, rax
    buf EN_XN, r13
    buf EN_QKVB, [eng+EN_QKV]
    buf EN_Y, [eng+EN_QD]
    mov rax, [eng+EN_F]
    add rax, rax
    mov r13, rax
    buf EN_HB, r13
    buf EN_G, [eng+EN_F]
    buf EN_LOGITS, [eng+EN_V]
    buf EN_PROBS, [eng+EN_V]
    buf EN_TMP, [eng+EN_D]
    ; a row of scores per head, padded: exp8 reads and writes up to 7 past the
    ; last one, which without the padding lands in the next head's row (another thread's)
    mov rax, [eng+EN_T]
    add rax, 8
    imul rax, [eng+EN_H]
    mov r13, rax
    buf EN_ATT, r13

    ; rope table [t][i] = (cos, sin) of t * base^(-2i/hd), in f64 then f32, like the gpu's
    mov rdi, [eng+EN_ROPE]
    xor ebx, ebx
.t:
    cmp rbx, [eng+EN_T]
    jae .ready
    xor esi, esi
.i:
    mov rax, [eng+EN_HD]
    shr rax, 1
    cmp rsi, rax
    jae .tn
    movsd xmm0, [r12+MF_ROPE]
    call math_log
    lea rax, [rsi*2]
    cvtsi2sd xmm1, rax
    cvtsi2sd xmm2, qword [eng+EN_HD]
    divsd xmm1, xmm2
    mulsd xmm0, xmm1
    xorpd xmm1, xmm1
    subsd xmm1, xmm0
    movapd xmm0, xmm1
    call math_exp
    cvtsi2sd xmm1, rbx
    mulsd xmm0, xmm1
    movsd [rsp+32], xmm0
    call math_cos
    cvtsd2ss xmm0, xmm0
    mov rax, rbx
    imul rax, [eng+EN_HD]
    lea rax, [rax+rsi*2]
    movss [rdi+rax*4], xmm0
    mov [rsp+40], rax
    movsd xmm0, [rsp+32]
    call math_sin
    cvtsd2ss xmm0, xmm0
    mov rax, [rsp+40]
    movss [rdi+rax*4+4], xmm0
    inc rsi
    jmp .i
.tn:
    inc rbx
    jmp .t
.ready:
    mov qword [eng+EN_POS], 0
    lea rcx, [k_batch]
    mov edx, MAXB
    call cfg_int
    mov edx, 1
    cmp rax, rdx
    cmovl rax, rdx
    mov edx, MAXB
    cmp rax, rdx
    cmova rax, rdx
    mov [eng_batch], rax
    mov qword [px], 0           ; another model's don't fit
    mov qword [lane_rows], 0
    mov eax, 1
    add rsp, 48
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.cut:
    lea rcx, [e_cut]
    jmp .no
.bad:
    lea rcx, [e_file]
.no:
    call print_z
    mov rcx, rbx
    call fatal

; a message of rdx tokens at rcx, <|user|> first, that r8 tokens of reply room come
; after. it's capped so that its exchange is still there next turn: T less that, T/8 for
; what a reply usually says, T/16 for the follow-up and 7 (<|bos|>, the turn markers of
; both, both ends). that's 1143 tokens at 2048, 567 at 1024, older exchanges give way to
; it. over that the middle goes, what's asked is usually at the start or the end.
; rax = the tokens it has now, rdx = how many were dropped
global msg_fit
msg_fit:
    push rsi
    push rdi
    mov rax, [eng+EN_T]
    mov r9, rax
    shr r9, 3
    sub rax, r9
    shr r9, 1
    sub rax, r9
    sub rax, r8
    sub rax, 7                  ; the most it can be
    xor r9d, r9d
    cmp rdx, rax
    jbe .fits
    mov r9, rdx
    sub r9, rax                 ; dropped
    mov r10, rax
    shr r10, 1                  ; kept from the start
    lea rdi, [rcx+r10*2]
    lea rsi, [rdi+r9*2]
    mov rcx, rax
    sub rcx, r10                ; and from the end
    rep movsw
    mov rdx, rax
.fits:
    mov rax, rdx
    mov rdx, r9
    pop rdi
    pop rsi
    ret

; empty the kv cache (a new conversation)
global eng_reset
eng_reset:
    mov qword [eng+EN_POS], 0
    ret

; rcx = src, rdx = weight, r8 = dst, r9 = n (a multiple of 8).
; dst = src * rstd * w, rstd = 1/sqrt(mean(src^2) + 1e-5)
rmsnorm:
    vxorps ymm0, ymm0, ymm0
    xor eax, eax
.ss:
    vmovups ymm1, [rcx+rax*4]
    vfmadd231ps ymm0, ymm1, ymm1
    add rax, 8
    cmp rax, r9
    jb .ss
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm1, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 1
    vaddss xmm0, xmm0, xmm1
    vcvtsi2ss xmm1, xmm1, r9
    vdivss xmm0, xmm0, xmm1
    vaddss xmm0, xmm0, [c_eps]
    vsqrtss xmm0, xmm0, xmm0
    vmovss xmm1, [c_one]
    vdivss xmm0, xmm1, xmm0
    vbroadcastss ymm0, xmm0
    xor eax, eax
.n:
    vmulps ymm1, ymm0, [rcx+rax*4]
    vmulps ymm1, ymm1, [rdx+rax*4]
    vmovups [r8+rax*4], ymm1
    add rax, 8
    cmp rax, r9
    jb .n
    vzeroupper
    ret

; rcx = dst, rdx = src, r8 = n: dst += src
addv:
    xor eax, eax
.a:
    vmovups ymm0, [rcx+rax*4]
    vaddps ymm0, ymm0, [rdx+rax*4]
    vmovups [rcx+rax*4], ymm0
    add rax, 8
    cmp rax, r8
    jb .a
    vzeroupper
    ret

; ecx = token, rdx = where its embedding row goes, as f32
global embed
embed:
    push rbx
    push rsi
    push rdi
    mov rdi, rdx
    mov r8, [eng+EN_D]
    mov rsi, [eng+EN_E+MX_Q]
    mov rax, [eng+EN_QT]
    cmp eax, QT_F32
    jne .q8
    mov rax, rcx
    imul rax, r8
    lea rsi, [rsi+rax*4]
    mov rcx, r8
    rep movsd
    jmp .done
.q8:
    cmp eax, QT_Q8
    jne .q4
    mov rax, rcx
    imul rax, r8
    add rsi, rax
    mov rax, [eng+EN_E+MX_S]
    movss xmm1, [rax+rcx*4]
    xor eax, eax
.b:
    movsx edx, byte [rsi+rax]
    cvtsi2ss xmm0, edx
    mulss xmm0, xmm1
    movss [rdi+rax*4], xmm0
    inc rax
    cmp rax, r8
    jb .b
    jmp .done
.q4:
    mov rax, rcx
    imul rax, r8
    shr rax, 1
    add rsi, rax                ; packed row
    mov rbx, rcx
    imul rbx, r8
    shr rbx, 3
    add rbx, [eng+EN_E+MX_S]    ; its group scales
    xor eax, eax                ; element
.g:
    movss xmm1, [rbx]
    xor ecx, ecx
.j:
    movzx edx, byte [rsi+rcx]
    and edx, 15
    sub edx, 8
    cvtsi2ss xmm0, edx
    mulss xmm0, xmm1
    lea r9, [rax+rcx]
    movss [rdi+r9*4], xmm0
    movzx edx, byte [rsi+rcx]
    shr edx, 4
    sub edx, 8
    cvtsi2ss xmm0, edx
    mulss xmm0, xmm1
    movss [rdi+r9*4+64], xmm0
    inc ecx
    cmp ecx, 16
    jb .j
    add rsi, 16
    add rbx, 4
    add rax, 32
    cmp rax, r8
    jb .g
.done:
    pop rdi
    pop rsi
    pop rbx
    ret

; rotary embedding on the q and k heads at rcx, position rdx
rope:
    mov r8, rdx
    mov rax, [eng+EN_H]
    add rax, [eng+EN_KVH]
    imul rax, [eng+EN_HD]       ; floats to go over, in pairs
    mov rdx, [eng+EN_ROPE]
    imul r8, [eng+EN_HD]
    lea rdx, [rdx+r8*4]         ; this position's (cos, sin) pairs
    mov r9, [eng+EN_HD]
    xor r10d, r10d              ; float index
    xor r11d, r11d              ; pair within the head
.p:
    cmp r10, rax
    jae .done
    movss xmm0, [rdx+r11*8]     ; cos
    movss xmm1, [rdx+r11*8+4]   ; sin
    movss xmm2, [rcx+r10*4]     ; x0
    movss xmm3, [rcx+r10*4+4]   ; x1
    movss xmm4, xmm2
    mulss xmm4, xmm0
    movss xmm5, xmm3
    mulss xmm5, xmm1
    subss xmm4, xmm5            ; x0 cos - x1 sin
    mulss xmm2, xmm1
    mulss xmm3, xmm0
    addss xmm2, xmm3            ; x0 sin + x1 cos
    movss [rcx+r10*4], xmm4
    movss [rcx+r10*4+4], xmm2
    add r10, 2
    inc r11
    lea r8, [r11*2]
    cmp r8, r9
    jb .p
    xor r11d, r11d              ; next head
    jmp .p
.done:
    ret

; one key's score, not summed yet: %1 = q (ymm8-15) * the 64 floats at [%2]
%macro KEY 2
    vmulps %1, ymm8, [%2]
    vfmadd231ps %1, ymm9, [%2+32]
    vfmadd231ps %1, ymm10, [%2+64]
    vfmadd231ps %1, ymm11, [%2+96]
    vfmadd231ps %1, ymm12, [%2+128]
    vfmadd231ps %1, ymm13, [%2+160]
    vfmadd231ps %1, ymm14, [%2+192]
    vfmadd231ps %1, ymm15, [%2+224]
%endmacro

; par_for callback: heads [rdx, r8) of attention at layer cur_l, position cur_t
atthead:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rbx, rdx
    mov r12, r8
.h:
    cmp rbx, r12
    jae .done
    ; this head's query, its kv head's cache rows, its score row
    mov rax, [eng+EN_H]
    xor edx, edx
    div qword [eng+EN_KVH]
    mov rcx, rax                ; group size
    mov rax, rbx
    xor edx, edx
    div rcx                     ; kv head
    imul rax, [eng+EN_HD]
    mov r13, [cur_l]
    imul r13, [eng+EN_T]
    imul r13, [eng+EN_KVD]
    add r13, rax                ; float offset of k/v row 0 for this head
    mov r14, [eng+EN_KVD]
    shl r14, 2                  ; row stride, bytes
    mov rsi, rbx
    imul rsi, [eng+EN_HD]
    shl rsi, 2
    add rsi, [eng+EN_QKVB]      ; q
    mov rdi, [eng+EN_T]
    add rdi, 8
    imul rdi, rbx
    shl rdi, 2
    add rdi, [eng+EN_ATT]       ; scores
    mov r15, [cur_t]
    inc r15                     ; keys

    ; scores s_j = q . k_j * scale, and their max. heads are 64 wide (eng_load checks),
    ; so q lives in ymm8-15 and four keys go at once: four fma chains side by side
    ; instead of one waiting on itself
    vmovups ymm8, [rsi]
    vmovups ymm9, [rsi+32]
    vmovups ymm10, [rsi+64]
    vmovups ymm11, [rsi+96]
    vmovups ymm12, [rsi+128]
    vmovups ymm13, [rsi+160]
    vmovups ymm14, [rsi+192]
    vmovups ymm15, [rsi+224]
    mov r8, [eng+EN_KC]
    lea r8, [r8+r13*4]
    vbroadcastss xmm6, [scale]
    mov r9d, 0xff800000
    vmovd xmm7, r9d
    vbroadcastss xmm7, xmm7     ; max, 4 lanes
    xor r10d, r10d
.s4:
    lea rax, [r10+4]
    cmp rax, r15
    ja .s1
    lea r9, [r8+r14*2]
    KEY ymm0, r8
    KEY ymm1, r8+r14
    KEY ymm2, r9
    KEY ymm3, r9+r14
    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2    ; lo half: keys 0-3 over dims 0-3 of each 8, hi: 4-7
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmulps xmm0, xmm0, xmm6
    vmovups [rdi+r10*4], xmm0
    vmaxps xmm7, xmm7, xmm0
    lea r8, [r8+r14*4]
    add r10, 4
    jmp .s4
.s1:
    cmp r10, r15
    jae .sm
    KEY ymm0, r8
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, xmm6
    vmovss [rdi+r10*4], xmm0
    vmaxss xmm7, xmm7, xmm0
    add r8, r14
    inc r10
    jmp .s1
.sm:
    vshufps xmm0, xmm7, xmm7, 0x4e
    vmaxps xmm7, xmm7, xmm0
    vshufps xmm0, xmm7, xmm7, 0xb1
    vmaxps xmm7, xmm7, xmm0
    ; p_j = exp(s_j - max), 8 at a time. the extra lanes past t just go unused
    vbroadcastss ymm8, xmm7
    xor r10d, r10d
.e:
    cmp r10, r15
    jae .es
    vmovups ymm0, [rdi+r10*4]
    vsubps ymm0, ymm0, ymm8
    call exp8
    vmovups [rdi+r10*4], ymm0
    add r10, 8
    jmp .e
.es:
    ; their sum, always in the same order: 8 lanes over the full blocks, the rest one by one
    vxorps ymm9, ymm9, ymm9
    xor r10d, r10d
.sv:
    lea rax, [r10+8]
    cmp rax, r15
    ja .sf
    vaddps ymm9, ymm9, [rdi+r10*4]
    add r10, 8
    jmp .sv
.sf:
    vextractf128 xmm0, ymm9, 1
    vaddps xmm9, xmm9, xmm0
    vhaddps xmm9, xmm9, xmm9
    vhaddps xmm9, xmm9, xmm9
.st:
    cmp r10, r15
    jae .sd
    vaddss xmm9, xmm9, [rdi+r10*4]
    inc r10
    jmp .st
.sd:
    vmovss xmm0, [c_one]
    vdivss xmm6, xmm0, xmm9
    ; y = sum_j p_j v_j / sum, one key at a time into all 64 outputs (ymm8-15)
    mov rdx, [eng+EN_VC]
    lea rdx, [rdx+r13*4]
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    vxorps ymm10, ymm10, ymm10
    vxorps ymm11, ymm11, ymm11
    vxorps ymm12, ymm12, ymm12
    vxorps ymm13, ymm13, ymm13
    vxorps ymm14, ymm14, ymm14
    vxorps ymm15, ymm15, ymm15
    xor r10d, r10d
.v:
    vbroadcastss ymm0, [rdi+r10*4]
    vfmadd231ps ymm8, ymm0, [rdx]
    vfmadd231ps ymm9, ymm0, [rdx+32]
    vfmadd231ps ymm10, ymm0, [rdx+64]
    vfmadd231ps ymm11, ymm0, [rdx+96]
    vfmadd231ps ymm12, ymm0, [rdx+128]
    vfmadd231ps ymm13, ymm0, [rdx+160]
    vfmadd231ps ymm14, ymm0, [rdx+192]
    vfmadd231ps ymm15, ymm0, [rdx+224]
    add rdx, r14
    inc r10
    cmp r10, r15
    jb .v
    vbroadcastss ymm0, xmm6
    mov rax, rbx
    shl rax, 8                  ; 64 floats per head
    add rax, [eng+EN_Y]
    vmulps ymm8, ymm8, ymm0
    vmovups [rax], ymm8
    vmulps ymm9, ymm9, ymm0
    vmovups [rax+32], ymm9
    vmulps ymm10, ymm10, ymm0
    vmovups [rax+64], ymm10
    vmulps ymm11, ymm11, ymm0
    vmovups [rax+96], ymm11
    vmulps ymm12, ymm12, ymm0
    vmovups [rax+128], ymm12
    vmulps ymm13, ymm13, ymm0
    vmovups [rax+160], ymm13
    vmulps ymm14, ymm14, ymm0
    vmovups [rax+192], ymm14
    vmulps ymm15, ymm15, ymm0
    vmovups [rax+224], ymm15
    inc rbx
    jmp .h
.done:
    vzeroupper
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; g = silu(a) * b, a = hb[0..F), b = hb[F..2F). rcx = hb, rdx = g
swiglu:
    push rbx
    mov r8, rdx
    mov rdx, [eng+EN_F]
    lea rdx, [rcx+rdx*4]
    xor ebx, ebx
.l:
    vmovups ymm6, [rcx+rbx*4]
    vxorps ymm0, ymm0, ymm0
    vsubps ymm0, ymm0, ymm6
    call exp8                   ; e^-a
    vbroadcastss ymm1, [c_one]
    vaddps ymm0, ymm0, ymm1
    vdivps ymm0, ymm1, ymm0     ; sigmoid
    vmulps ymm0, ymm6, ymm0
    vmulps ymm0, ymm0, [rdx+rbx*4]
    vmovups [r8+rbx*4], ymm0
    add rbx, 8
    cmp rbx, [eng+EN_F]
    jb .l
    vzeroupper
    pop rbx
    ret

; ecx = token, edx = 1 to compute the logits. runs it through the model at the
; next position and adds it to the kv cache. trashes xmm6-15 (see mv_run)
global eng_step
eng_step:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov r12d, edx
    mov rdx, [eng+EN_X]
    call embed
    mov rax, [eng+EN_POS]
    mov [cur_t], rax
    mov rsi, [eng+EN_LAYERS]
    xor r13d, r13d
.layer:
    cmp r13, [eng+EN_L]
    jae .final
    mov [cur_l], r13
    ; the norm weights of this layer
    mov rbx, r13
    imul rbx, [eng+EN_D]
    shl rbx, 3                  ; 2 D floats per layer
    add rbx, [eng+EN_NORMS]
    mov rcx, [eng+EN_X]
    mov rdx, rbx
    mov r8, [eng+EN_XN]
    mov r9, [eng+EN_D]
    call rmsnorm
    mov rcx, rsi
    mov rdx, [eng+EN_XN]
    mov r8, [eng+EN_QKVB]
    call mv_run
    mov rcx, [eng+EN_QKVB]
    mov rdx, [cur_t]
    call rope
    ; k and v into the cache at this position
    mov rax, [cur_l]
    imul rax, [eng+EN_T]
    add rax, [cur_t]
    imul rax, [eng+EN_KVD]
    shl rax, 2
    mov rcx, [eng+EN_QD]
    shl rcx, 2
    add rcx, [eng+EN_QKVB]
    mov rdi, [eng+EN_KC]
    add rdi, rax
    push rsi
    mov rsi, rcx
    mov rcx, [eng+EN_KVD]
    rep movsd
    mov rdi, [eng+EN_VC]
    add rdi, rax
    mov rcx, [eng+EN_KVD]
    rep movsd                   ; v follows k in the qkv row
    pop rsi
    ; attention, a few heads per thread
    lea rcx, [atthead]
    xor edx, edx
    mov r8, [eng+EN_H]
    mov r9d, 1
    call par_for
    lea rcx, [rsi+MX_SIZE]
    mov rdx, [eng+EN_Y]
    mov r8, [eng+EN_TMP]
    call mv_run
    mov rcx, [eng+EN_X]
    mov rdx, [eng+EN_TMP]
    mov r8, [eng+EN_D]
    call addv
    mov rdx, [eng+EN_D]
    lea rdx, [rbx+rdx*4]
    mov rcx, [eng+EN_X]
    mov r8, [eng+EN_XN]
    mov r9, [eng+EN_D]
    call rmsnorm
    lea rcx, [rsi+2*MX_SIZE]
    mov rdx, [eng+EN_XN]
    mov r8, [eng+EN_HB]
    call mv_run
    mov rcx, [eng+EN_HB]
    mov rdx, [eng+EN_G]
    call swiglu
    lea rcx, [rsi+3*MX_SIZE]
    mov rdx, [eng+EN_G]
    mov r8, [eng+EN_TMP]
    call mv_run
    mov rcx, [eng+EN_X]
    mov rdx, [eng+EN_TMP]
    mov r8, [eng+EN_D]
    call addv
    add rsi, 4 * MX_SIZE
    inc r13
    jmp .layer
.final:
    inc qword [eng+EN_POS]
    test r12d, r12d
    jz .done
    mov rbx, [eng+EN_L]
    imul rbx, [eng+EN_D]
    shl rbx, 3
    add rbx, [eng+EN_NORMS]
    mov rcx, [eng+EN_X]
    mov rdx, rbx
    mov r8, [eng+EN_XN]
    mov r9, [eng+EN_D]
    call rmsnorm
    lea rcx, [eng+EN_U]
    mov rdx, [eng+EN_XN]
    mov r8, [eng+EN_LOGITS]
    call mv_run
.done:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- many tokens at once

%macro pbuf 2                   ; which, floats per token
    mov rcx, %2
    imul rcx, 4 * MAXB
    call mem_alloc
    mov [%1], rax
%endmacro

; the buffers, the first time they're needed
bufs:
    sub rsp, 40
    cmp qword [px], 0
    jne .out
    pbuf pxn, [eng+EN_D]
    pbuf pqkv, [eng+EN_QKV]
    pbuf py, [eng+EN_QD]
    mov rcx, [eng+EN_F]
    add rcx, rcx
    pbuf phb, rcx
    pbuf pg, [eng+EN_F]
    pbuf ptmp, [eng+EN_D]
    pbuf eng_blog, [eng+EN_V]
    ; scores: padded like eng_step's, and in the last 8 their max (4 lanes) and 1/sum
    mov rcx, [eng+EN_T]
    add rcx, 16
    lea rax, [rcx*4]
    mov [srow], rax
    imul rcx, [eng+EN_H]
    pbuf patt, rcx
    pbuf px, [eng+EN_D]
.out:
    add rsp, 40
    ret

; %1 = buffer %2, token %3's row of %4 floats
%macro ROW 4
    mov %1, %4
    imul %1, %3
    shl %1, 2
    add %1, %2
%endmacro

; rcx = callback, rdx = its ctx, r8 = tokens, one each. a few aren't worth waking anyone for
each:
    mov r9d, 1
    cmp r8, 4
    jae par_for
    mov rax, rcx
    mov rcx, rdx
    xor edx, edx
    xor r9d, r9d
    jmp rax

; the callbacks: the body in between, for every token rbx of [rdx, r8). rsi = ctx, the matrix
; that comes next, rdi and r12 are free
%macro TOKENS 0
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rsi, rcx
    mov rbx, rdx
    mov r13, r8
.n:
    cmp rbx, r13
    jae .done
%endmacro
%macro ENDTOK 0
    inc rbx
    jmp .n
.done:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
%endmacro

; into the layer: x (the token's embedding, or what the last layer adds to it), normed
p_in:
    TOKENS
    ROW rdi, [px], rbx, [eng+EN_D]
    cmp qword [cur_l], 0
    jne .add
    lea rax, [ptok]
    mov ecx, [rax+rbx*4]
    mov rdx, rdi
    call embed
    jmp .norm
.add:
    mov rcx, rdi
    ROW rdx, [ptmp], rbx, [eng+EN_D]
    mov r8, [eng+EN_D]
    call addv
.norm:
    mov rcx, rdi
    mov rdx, [cur_n]
    ROW rdi, [pxn], rbx, [eng+EN_D]
    mov r8, rdi
    mov r9, [eng+EN_D]
    call rmsnorm
    mov rcx, rsi
    mov rdx, rdi
    mov r8d, ebx
    call mm_put
    ENDTOK

; rope, then k and v into the cache
p_kv:
    TOKENS
    ROW rsi, [pqkv], rbx, [eng+EN_QKV]
    mov rcx, rsi
    lea rax, [ppos]
    mov rdx, [rax+rbx*8]
    call rope
    mov rax, [eng+EN_QD]
    lea rsi, [rsi+rax*4]        ; k, then v
    lea rax, [ppos]
    mov rax, [rax+rbx*8]
    cmp rax, [split]
    jae .own
    mov rdx, [cur_l]
    imul rdx, [eng+EN_T]
    mov r8, [eng+EN_KC]
    mov r9, [eng+EN_VC]
    jmp .copy
.own:
    sub rax, [split]
    mov rdx, [cur_l]
    imul rdx, [lane_rows]
    lea r8, [pk]
    mov r8, [r8+rbx*8]
    lea r9, [pv]
    mov r9, [r9+rbx*8]
.copy:
    add rax, rdx
    imul rax, [eng+EN_KVD]
    lea rdi, [r8+rax*4]
    mov rcx, [eng+EN_KVD]
    rep movsd
    lea rdi, [r9+rax*4]
    mov rcx, [eng+EN_KVD]
    rep movsd
    ENDTOK

; the attention's output, on to Wo
p_out:
    TOKENS
    mov rcx, rsi
    ROW rdx, [py], rbx, [eng+EN_QD]
    mov r8d, ebx
    call mm_put
    ENDTOK

; x + that, normed for the ffn
p_ff:
    TOKENS
    ROW rdi, [px], rbx, [eng+EN_D]
    mov rcx, rdi
    ROW rdx, [ptmp], rbx, [eng+EN_D]
    mov r8, [eng+EN_D]
    call addv
    mov rcx, rdi
    mov rax, [eng+EN_D]
    mov rdx, [cur_n]
    lea rdx, [rdx+rax*4]
    ROW rdi, [pxn], rbx, [eng+EN_D]
    mov r8, rdi
    mov r9, [eng+EN_D]
    call rmsnorm
    mov rcx, rsi
    mov rdx, rdi
    mov r8d, ebx
    call mm_put
    ENDTOK

p_gate:
    TOKENS
    mov rcx, [eng+EN_F]
    add rcx, rcx
    ROW rcx, [phb], rbx, rcx
    ROW rdi, [pg], rbx, [eng+EN_F]
    mov rdx, rdi
    call swiglu
    mov rcx, rsi
    mov rdx, rdi
    mov r8d, ebx
    call mm_put
    ENDTOK

; after the last layer, for the ones that need logits ([rdx, r8) of wlist)
p_last:
    TOKENS
    lea rax, [wlist]
    mov eax, [rax+rbx*4]
    ROW rdi, [px], rax, [eng+EN_D]
    mov rcx, rdi
    ROW rdx, [ptmp], rax, [eng+EN_D]
    mov r8, [eng+EN_D]
    call addv
    mov rcx, rdi
    mov rdx, [cur_n]
    ROW rdi, [pxn], rbx, [eng+EN_D]
    mov r8, rdi
    mov r9, [eng+EN_D]
    call rmsnorm
    mov rcx, rsi
    mov rdx, rdi
    mov r8d, ebx
    call mm_put
    ENDTOK

; keys [r10, r15) of one head's rows from r8 on, against the query in ymm8-15: their scores
; into the row at rdi, the max so far is xmm7. fours counted from key 0 and the rest one by
; one, like atthead, they don't add up in the same order. r14 = row stride, xmm6 = scale
keys:
.s4:
    lea rax, [r10+4]
    cmp rax, r15
    ja .s1
    lea r9, [r8+r14*2]
    KEY ymm0, r8
    KEY ymm1, r8+r14
    KEY ymm2, r9
    KEY ymm3, r9+r14
    vhaddps ymm0, ymm0, ymm1
    vhaddps ymm2, ymm2, ymm3
    vhaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmulps xmm0, xmm0, xmm6
    vmovups [rdi+r10*4], xmm0
    vmaxps xmm7, xmm7, xmm0
    lea r8, [r8+r14*4]
    add r10, 4
    jmp .s4
.s1:
    cmp r10, r15
    jae .out
    KEY ymm0, r8
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, xmm6
    vmovss [rdi+r10*4], xmm0
    vmaxss xmm7, xmm7, xmm0
    add r8, r14
    inc r10
    jmp .s1
.out:
    ret

; y (ymm8-15) += p_j v_j for keys [r10, r15), rows from rdx on, p in the row at rdi
vals:
    cmp r10, r15
    jae .out
.v:
    vbroadcastss ymm0, [rdi+r10*4]
    vfmadd231ps ymm8, ymm0, [rdx]
    vfmadd231ps ymm9, ymm0, [rdx+32]
    vfmadd231ps ymm10, ymm0, [rdx+64]
    vfmadd231ps ymm11, ymm0, [rdx+96]
    vfmadd231ps ymm12, ymm0, [rdx+128]
    vfmadd231ps ymm13, ymm0, [rdx+160]
    vfmadd231ps ymm14, ymm0, [rdx+192]
    vfmadd231ps ymm15, ymm0, [rdx+224]
    add rdx, r14
    inc r10
    cmp r10, r15
    jb .v
.out:
    ret

%macro LOAD64 1
    vmovups ymm8, [%1]
    vmovups ymm9, [%1+32]
    vmovups ymm10, [%1+64]
    vmovups ymm11, [%1+96]
    vmovups ymm12, [%1+128]
    vmovups ymm13, [%1+160]
    vmovups ymm14, [%1+192]
    vmovups ymm15, [%1+224]
%endmacro
%macro STORE64 1
    vmovups [%1], ymm8
    vmovups [%1+32], ymm9
    vmovups [%1+64], ymm10
    vmovups [%1+96], ymm11
    vmovups [%1+128], ymm12
    vmovups [%1+160], ymm13
    vmovups [%1+192], ymm14
    vmovups [%1+224], ymm15
%endmacro

; par_for callback, attention for a pass. an item is one kv head and pper tokens: all the
; heads that share its rows go over them together, KBLOCK keys at a time, so those come out
; of ram once and not for every head and token. the sums are atthead's
KBLOCK equ 16
AT_ITEM equ 32
AT_END  equ 40
AT_B0   equ 48
AT_B1   equ 56
AT_K    equ 64                  ; this kv head in the cache, this layer
AT_V    equ 72
AT_OWN  equ 80                  ; and in a lane's rows, bytes in
AT_HEAD equ 88                  ; its first head
AT_HN   equ 96                  ; how many it has
AT_KEY  equ 104
AT_MAX  equ 112
AT_LEFT equ 120
AT_PAD  equ 128                 ; where a score row's last 8 are

; rdi = token rbx's score row for the first head, r12 = its row in %1 (%2 floats a token)
%macro HEAD0 2
    mov rdi, [eng+EN_H]
    imul rdi, rbx
    add rdi, [rsp+AT_HEAD]
    imul rdi, [srow]
    add rdi, [patt]
    mov rax, [rsp+AT_HEAD]
    shl rax, 6
    mov r12, %2
    imul r12, rbx
    add r12, rax
    shl r12, 2
    add r12, %1
    mov rax, [rsp+AT_HN]
    mov [rsp+AT_LEFT], rax
%endmacro
; the head after it, %1 if there is one
%macro NEXTHEAD 1
    add rdi, [srow]
    add r12, 256
    dec qword [rsp+AT_LEFT]
    jnz %1
%endmacro

p_att:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp, 136
    mov [rsp+AT_ITEM], rdx
    mov [rsp+AT_END], r8
    mov r14, [eng+EN_KVD]
    shl r14, 2
    mov rbp, [srow]
    sub rbp, 32                 ; (the last 8 floats of a score row)
    lea rsi, [ppos]
.item:
    mov rax, [rsp+AT_ITEM]
    cmp rax, [rsp+AT_END]
    jae .done
    xor edx, edx
    div qword [pgrps]
    mov r13, rax                ; kv head
    imul rdx, [pper]
    mov [rsp+AT_B0], rdx
    add rdx, [pper]
    cmp rdx, [pn]
    cmova rdx, [pn]
    mov [rsp+AT_B1], rdx
    mov rcx, r13
    imul rcx, [eng+EN_HD]
    mov rax, [cur_l]
    imul rax, [eng+EN_T]
    imul rax, [eng+EN_KVD]
    add rax, rcx
    shl rax, 2
    mov rdx, [eng+EN_KC]
    add rdx, rax
    mov [rsp+AT_K], rdx
    add rax, [eng+EN_VC]
    mov [rsp+AT_V], rax
    mov rax, [cur_l]
    imul rax, [lane_rows]
    imul rax, [eng+EN_KVD]
    add rax, rcx
    shl rax, 2
    mov [rsp+AT_OWN], rax
    mov rax, [eng+EN_H]
    xor edx, edx
    div qword [eng+EN_KVH]
    mov [rsp+AT_HN], rax
    imul rax, r13
    mov [rsp+AT_HEAD], rax

    ; nothing seen yet, and the most keys anyone has in the cache
    mov r9d, 0xff800000
    vmovd xmm7, r9d
    vbroadcastss xmm7, xmm7
    vxorps ymm8, ymm8, ymm8
    xor r13d, r13d
    mov rbx, [rsp+AT_B0]
.init:
    HEAD0 [py], [eng+EN_QD]
.i1:
    vmovups [rdi+rbp], xmm7
%assign i 0
%rep 8
    vmovups [r12+i*32], ymm8
%assign i i+1
%endrep
    NEXTHEAD .i1
    mov rax, [rsi+rbx*8]
    inc rax
    cmp rax, r13
    cmova r13, rax
    inc rbx
    cmp rbx, [rsp+AT_B1]
    jb .init
    cmp r13, [split]
    cmova r13, [split]
    mov [rsp+AT_MAX], r13

    ; scores of the keys in the cache
    vbroadcastss xmm6, [scale]
    xor r13d, r13d
.kb:
    cmp r13, [rsp+AT_MAX]
    jae .kown
    mov rbx, [rsp+AT_B0]
.kt:
    mov r15, [rsi+rbx*8]
    inc r15
    cmp r15, [split]
    cmova r15, [split]
    cmp r13, r15
    jae .ktn
    lea rax, [r13+KBLOCK]
    cmp r15, rax
    cmova r15, rax
    HEAD0 [pqkv], [eng+EN_QKV]
.kh:
    LOAD64 r12
    vmovups xmm7, [rdi+rbp]
    mov r8, r13
    imul r8, r14
    add r8, [rsp+AT_K]
    mov r10, r13
    call keys
    vmovups [rdi+rbp], xmm7
    NEXTHEAD .kh
.ktn:
    inc rbx
    cmp rbx, [rsp+AT_B1]
    jb .kt
    add r13, KBLOCK
    jmp .kb
    ; and of a lane's own
.kown:
    mov rbx, [rsp+AT_B0]
.ot:
    mov r15, [rsi+rbx*8]
    inc r15
    cmp r15, [split]
    jbe .otn
    HEAD0 [pqkv], [eng+EN_QKV]
.oh:
    LOAD64 r12
    vmovups xmm7, [rdi+rbp]
    lea r8, [pk]
    mov r8, [r8+rbx*8]
    add r8, [rsp+AT_OWN]
    mov r10, [split]
    call keys
    vmovups [rdi+rbp], xmm7
    NEXTHEAD .oh
.otn:
    inc rbx
    cmp rbx, [rsp+AT_B1]
    jb .ot

    ; softmax, every head's by itself
    mov rbx, [rsp+AT_B0]
.st:
    mov r15, [rsi+rbx*8]
    inc r15
    HEAD0 [py], [eng+EN_QD]
.sh:
    vmovups xmm7, [rdi+rbp]
    vshufps xmm0, xmm7, xmm7, 0x4e
    vmaxps xmm7, xmm7, xmm0
    vshufps xmm0, xmm7, xmm7, 0xb1
    vmaxps xmm7, xmm7, xmm0
    vbroadcastss ymm8, xmm7
    xor r10d, r10d
.e:
    vmovups ymm0, [rdi+r10*4]
    vsubps ymm0, ymm0, ymm8
    call exp8
    vmovups [rdi+r10*4], ymm0
    add r10, 8
    cmp r10, r15
    jb .e
    vxorps ymm9, ymm9, ymm9
    xor r10d, r10d
.sv:
    lea rax, [r10+8]
    cmp rax, r15
    ja .sf
    vaddps ymm9, ymm9, [rdi+r10*4]
    add r10, 8
    jmp .sv
.sf:
    vextractf128 xmm0, ymm9, 1
    vaddps xmm9, xmm9, xmm0
    vhaddps xmm9, xmm9, xmm9
    vhaddps xmm9, xmm9, xmm9
.sr:
    cmp r10, r15
    jae .sd
    vaddss xmm9, xmm9, [rdi+r10*4]
    inc r10
    jmp .sr
.sd:
    vmovss xmm0, [c_one]
    vdivss xmm0, xmm0, xmm9
    vmovss [rdi+rbp+16], xmm0
    NEXTHEAD .sh
    inc rbx
    cmp rbx, [rsp+AT_B1]
    jb .st

    ; the values, the same way as the keys
    xor r13d, r13d
.vb:
    cmp r13, [rsp+AT_MAX]
    jae .vown
    mov rbx, [rsp+AT_B0]
.vt:
    mov r15, [rsi+rbx*8]
    inc r15
    cmp r15, [split]
    cmova r15, [split]
    cmp r13, r15
    jae .vtn
    lea rax, [r13+KBLOCK]
    cmp r15, rax
    cmova r15, rax
    HEAD0 [py], [eng+EN_QD]
.vh:
    LOAD64 r12
    mov rdx, r13
    imul rdx, r14
    add rdx, [rsp+AT_V]
    mov r10, r13
    call vals
    STORE64 r12
    NEXTHEAD .vh
.vtn:
    inc rbx
    cmp rbx, [rsp+AT_B1]
    jb .vt
    add r13, KBLOCK
    jmp .vb
.vown:
    mov rbx, [rsp+AT_B0]
.wt:
    HEAD0 [py], [eng+EN_QD]
.wh:
    LOAD64 r12
    lea rdx, [pv]
    mov rdx, [rdx+rbx*8]
    add rdx, [rsp+AT_OWN]
    mov r10, [split]
    mov r15, [rsi+rbx*8]
    inc r15
    call vals                  ; (none, without lanes)
    vbroadcastss ymm0, [rdi+rbp+16]
%assign i 8
%rep 8
    vmulps ymm%[i], ymm%[i], ymm0
%assign i i+1
%endrep
    STORE64 r12
    NEXTHEAD .wh
    inc rbx
    cmp rbx, [rsp+AT_B1]
    jb .wt
    inc qword [rsp+AT_ITEM]
    jmp .item
.done:
    vzeroupper
    add rsp, 136
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; matrix %1 times what's in %2 (%3 floats a row) into %4 (%5 a row), %6 of them
%macro MM 6
    mov rcx, %1
    mov rdx, %2
    mov r8, %3
    shl r8, 2
    mov r9, %4
    mov rax, %5
    shl rax, 2
    mov [rsp+32], rax
    mov rax, %6
    mov [rsp+40], rax
    call mm_run
%endmacro
%macro EACH 3                   ; callback, ctx, how many
    lea rcx, [%1]
    mov rdx, %2
    mov r8, %3
    call each
%endmacro

; the pn tokens in ptok at the positions in ppos through all the layers. the ones in wlist
; get their logits, into wout. order matters: a token sees the ones in front of it in
; the same pass, their k and v are in the cache by the time attention looks
pass:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48
    ; attention: about 2 items per thread, but never more than 8 tokens in one
    mov rax, [pn]
    imul rax, [eng+EN_KVH]
    mov rcx, [nthreads]
    add rcx, rcx
    xor edx, edx
    div rcx
    mov ecx, 1
    cmp rax, rcx
    cmovb rax, rcx
    mov ecx, 8
    cmp rax, rcx
    cmova rax, rcx
    mov [pper], rax
    mov rcx, rax
    mov rax, [pn]
    lea rax, [rax+rcx-1]
    xor edx, edx
    div rcx
    mov [pgrps], rax

    mov rsi, [eng+EN_LAYERS]
    mov rax, [eng+EN_NORMS]
    mov [cur_n], rax
    xor r13d, r13d
.layer:
    mov [cur_l], r13
    EACH p_in, rsi, [pn]
    MM rsi, [pxn], [eng+EN_D], [pqkv], [eng+EN_QKV], [pn]
    EACH p_kv, 0, [pn]
    lea rcx, [p_att]
    xor edx, edx
    mov r8, [eng+EN_KVH]
    imul r8, [pgrps]
    mov r9d, 1
    call par_for
    lea rdi, [rsi+MX_SIZE]
    EACH p_out, rdi, [pn]
    MM rdi, [py], [eng+EN_QD], [ptmp], [eng+EN_D], [pn]
    add rdi, MX_SIZE
    EACH p_ff, rdi, [pn]
    mov rbx, [eng+EN_F]
    add rbx, rbx
    MM rdi, [pxn], [eng+EN_D], [phb], rbx, [pn]
    add rdi, MX_SIZE
    EACH p_gate, rdi, [pn]
    MM rdi, [pg], [eng+EN_F], [ptmp], [eng+EN_D], [pn]
    lea rsi, [rdi+MX_SIZE]
    mov rax, [eng+EN_D]
    shl rax, 3
    add [cur_n], rax
    inc r13
    cmp r13, [eng+EN_L]
    jb .layer
    cmp qword [wn], 0
    je .done
    lea rdi, [eng+EN_U]
    EACH p_last, rdi, [wn]
    MM rdi, [pxn], [eng+EN_D], [wout], [eng+EN_V], [wn]
.done:
    add rsp, 48
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = u16 tokens, rdx = how many: the next pass has them at the next positions, all in
; the cache. bit 15 (the training files' mark) doesn't count
known:
    push rsi
    mov rsi, rcx
    mov [pn], rdx
    mov rax, [eng+EN_T]
    mov [split], rax
    mov r9, [eng+EN_POS]
    lea r10, [ptok]
    lea r11, [ppos]
    xor ecx, ecx
.n:
    movzx eax, word [rsi+rcx*2]
    and eax, 0x7fff
    mov [r10+rcx*4], eax
    lea rax, [r9+rcx]
    mov [r11+rcx*8], rax
    inc rcx
    cmp rcx, rdx
    jb .n
    pop rsi
    ret

; rcx = u16 tokens, rdx = how many, r8d = 1 to get the last one's logits. runs them through
; the model, the same as eng_step for each of them, just a lot faster.
; eax = 0 if stop_flag came up, EN_POS says how far it got. trashes xmm6-15
global eng_feed
eng_feed:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rsi, rcx
    mov rbx, rdx
    mov r12d, r8d
.n:
    xor eax, eax
    cmp dword [stop_flag], 0
    jne .out
    test rbx, rbx
    jz .fed
    mov rdi, [eng_batch]
    cmp rdi, rbx
    cmova rdi, rbx
    xor eax, eax                ; logits in this one?
    cmp rdi, rbx
    cmove eax, r12d
    cmp rdi, 1
    ja .many
    movzx ecx, word [rsi]
    and ecx, 0x7fff
    mov edx, eax
    call eng_step
    jmp .next
.many:
    mov [wn], rax
    lea eax, [rdi-1]
    mov [wlist], eax
    mov rax, [eng+EN_LOGITS]
    mov [wout], rax
    call bufs
    mov rcx, rsi
    mov rdx, rdi
    call known
    call pass
    add [eng+EN_POS], rdi
.next:
    lea rsi, [rsi+rdi*2]
    sub rbx, rdi
    jmp .n
.fed:
    mov eax, 1
.out:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

p_nll:
    TOKENS
    lea rax, [ptgt]
    mov ecx, [rax+rbx*4]
    ROW rdx, [eng_blog], rbx, [eng+EN_V]
    call nll
    lea rax, [pnll]
    movsd [rax+rbx*8], xmm0
    ENDTOK

; a row of EN_T + 1 tokens from an empty cache: -log p of every token from the ones before
; it, added to the f64 at rdx in order. rcx = the tokens (u16), r8d = 1 if only the ones
; with bit 15 count. rax = how many did
global eng_eval
eng_eval:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    mov rsi, rcx
    mov rdi, rdx
    xor r12d, r12d
    mov r13d, r8d
    xor r13d, 1
    shl r13d, 15                ; or'd in, everything counts
    call eng_reset
    cmp qword [eng_batch], 1
    je .one
    call bufs
.pass:
    mov rbx, [eng+EN_T]
    sub rbx, [eng+EN_POS]
    jz .done
    cmp rbx, [eng_batch]
    cmova rbx, [eng_batch]
    mov rcx, rsi
    mov rdx, rbx
    call known
    lea r8, [wlist]
    lea r9, [ptgt]
    xor ecx, ecx
    xor r14d, r14d
.t:
    movzx eax, word [rsi+rcx*2+2]
    mov edx, eax
    or edx, r13d
    test edx, 0x8000
    jz .no
    and eax, 0x7fff
    mov [r8+r14*4], ecx
    mov [r9+r14*4], eax
    inc r14
.no:
    inc rcx
    cmp rcx, rbx
    jb .t
    mov [wn], r14
    mov rax, [eng_blog]
    mov [wout], rax
    call pass
    add [eng+EN_POS], rbx
    lea rsi, [rsi+rbx*2]
    test r14, r14
    jz .pass
    EACH p_nll, 0, r14
    lea rax, [pnll]
    movsd xmm0, [rdi]
    xor ecx, ecx
.sum:
    addsd xmm0, [rax+rcx*8]
    inc rcx
    cmp rcx, r14
    jb .sum
    movsd [rdi], xmm0
    add r12, r14
    jmp .pass
    ; batch=1, the plain way
.one:
    movzx ebx, word [rsi+2]
    mov eax, ebx
    or eax, r13d
    xor edx, edx
    test eax, 0x8000
    setnz dl
    mov r14d, edx
    movzx ecx, word [rsi]
    and ecx, 0x7fff
    call eng_step
    test r14d, r14d
    jz .skip
    and ebx, 0x7fff
    mov ecx, ebx
    call eng_nll
    addsd xmm0, [rdi]
    movsd [rdi], xmm0
    inc r12
.skip:
    add rsi, 2
    mov rax, [eng+EN_POS]
    cmp rax, [eng+EN_T]
    jb .one
.done:
    mov rax, r12
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- lanes

; rcx = how many (up to MAXLANE), rdx = tokens a reply can have after the prompt.
; eax = 0 if there isn't enough memory, then there are none
global eng_lanes
eng_lanes:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    lea rsi, [rdx+4]            ; up to 3 of the prompt's come along, see lane_save
    mov rax, [eng+EN_T]
    cmp rsi, rax
    cmova rsi, rax
    mov rax, rsi
    imul rax, [eng+EN_KVD]
    imul rax, [eng+EN_L]
    shl rax, 3
    mov [lane_size], rax
    imul rcx, rax
    call mem_try
    mov [lane_kv], rax
    test rax, rax
    jz .out
    mov rcx, rbx
    imul rcx, [eng+EN_V]
    shl rcx, 2
    call mem_try
    mov [lane_probs], rax
    test rax, rax
    jz .out
    mov [lane_rows], rsi
    mov eax, 1
.out:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rows [rdx, r8) of every layer between the kv cache and lane rcx, r9d = 0 to the lane, 1 back
lane_copy:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    imul rcx, [lane_size]
    add rcx, [lane_kv]
    mov r10, rcx                ; k
    mov r11, [lane_size]
    shr r11, 1
    add r11, r10                ; v
    mov rbx, rdx
    sub rdx, [split]
    mov r12, [eng+EN_KVD]
    imul rbx, r12
    imul rdx, r12
    lea r10, [r10+rdx*4]
    lea r11, [r11+rdx*4]
    mov r13, [eng+EN_KC]
    lea r13, [r13+rbx*4]
    mov r14, [eng+EN_VC]
    lea r14, [r14+rbx*4]
    mov rax, r8
    imul rax, r12
    sub rax, rbx                ; floats per layer
    jbe .done
    mov r15, [eng+EN_L]
.l:
    mov rsi, r13
    mov rdi, r10
    test r9d, r9d
    jz .k
    xchg rsi, rdi
.k:
    mov rcx, rax
    rep movsd
    mov rsi, r14
    mov rdi, r11
    test r9d, r9d
    jz .v
    xchg rsi, rdi
.v:
    mov rcx, rax
    rep movsd
    mov rcx, [eng+EN_T]
    imul rcx, r12
    lea r13, [r13+rcx*4]
    lea r14, [r14+rcx*4]
    mov rcx, [lane_rows]
    imul rcx, r12
    lea r10, [r10+rcx*4]
    lea r11, [r11+rcx*4]
    dec r15
    jnz .l
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = lane, rdx = tokens in the prompt: what the cache has after it is the lane's now.
; with nothing after it the lane starts there. attention goes in fours of keys, so it also
; gets the prompt's last few when that isn't a multiple of 4
global lane_save
lane_save:
    push rbx
    sub rsp, 32
    mov ebx, ecx
    cmp qword [lane_rows], 0
    je .out
    and rdx, -4
    mov [split], rdx
    mov r8, [eng+EN_POS]
    lea rax, [lane_pos]
    mov qword [rax+rbx*8], 0
    mov rcx, r8
    sub rcx, rdx
    cmp rcx, [lane_rows]
    ja .out                     ; doesn't fit
    mov [rax+rbx*8], r8
    mov rcx, rbx
    xor r9d, r9d
    call lane_copy
.out:
    add rsp, 32
    pop rbx
    ret

; ecx = lane, rdx = tokens in its prompt. its rows go back in the cache, as if it had been
; the only one. eax = 0 if it has none
global lane_back
lane_back:
    push rbx
    sub rsp, 32
    mov ecx, ecx
    lea rax, [lane_pos]
    mov rbx, [rax+rcx*8]
    xor eax, eax
    test rbx, rbx
    jz .out
    and rdx, -4
    mov [split], rdx
    mov r8, rbx
    mov r9d, 1
    call lane_copy
    mov [eng+EN_POS], rbx
    mov eax, 1
.out:
    add rsp, 32
    pop rbx
    ret

; the next token of a few lanes at once. rcx = which lanes (u32), rdx = their tokens (u32),
; r8 = how many, r9 = tokens in their prompt. the logits go to eng_blog, a row each in the
; order of the list. trashes xmm6-15
global lane_step
lane_step:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov rdi, rdx
    mov rbx, r8
    and r9, -4
    mov [split], r9
    call bufs
    mov [pn], rbx
    mov [wn], rbx
    mov rax, [eng_blog]
    mov [wout], rax
    xor ecx, ecx
.n:
    mov r8d, [rsi+rcx*4]
    mov eax, [rdi+rcx*4]
    lea rdx, [ptok]
    mov [rdx+rcx*4], eax
    lea rdx, [wlist]
    mov [rdx+rcx*4], ecx
    lea rdx, [lane_pos]
    mov rax, [rdx+r8*8]
    inc qword [rdx+r8*8]
    lea rdx, [ppos]
    mov [rdx+rcx*8], rax
    imul r8, [lane_size]
    add r8, [lane_kv]
    lea rdx, [pk]
    mov [rdx+rcx*8], r8
    mov rax, [lane_size]
    shr rax, 1
    add r8, rax
    lea rdx, [pv]
    mov [rdx+rcx*8], r8
    inc rcx
    cmp rcx, rbx
    jb .n
    call pass
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = the token that came next. xmm0 = -log p(it) under the current logits (f64).
; trashes xmm6-15
global eng_nll
eng_nll:
    mov rdx, [eng+EN_LOGITS]
; the same under the logits at rdx
nll:
    push rbx
    push rsi
    sub rsp, 56
    mov ebx, ecx
    mov rsi, rdx
    call lmax
    vmovss [rsp+32], xmm7
    ; sum of exp(l - max)
    vbroadcastss ymm8, xmm7
    vxorps ymm9, ymm9, ymm9
    xor eax, eax
.e:
    vmovups ymm0, [rsi+rax*4]
    vsubps ymm0, ymm0, ymm8
    call exp8
    vaddps ymm9, ymm9, ymm0
    add rax, 8
    cmp rax, [eng+EN_V]
    jb .e
    vmovaps ymm0, ymm9
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm1, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 1
    vaddss xmm0, xmm0, xmm1
    vzeroupper
    cvtss2sd xmm0, xmm0
    call math_log
    cvtss2sd xmm1, [rsp+32]
    addsd xmm0, xmm1            ; lse
    cvtss2sd xmm1, [rsi+rbx*4]
    subsd xmm0, xmm1
    add rsp, 56
    pop rsi
    pop rbx
    ret

; rsi = logits. xmm7 = their max (ymm8 scratch)
lmax:
    mov r8d, 0xff800000
    vmovd xmm7, r8d
    vbroadcastss ymm7, xmm7
    xor eax, eax
.m:
    vmaxps ymm7, ymm7, [rsi+rax*4]
    add rax, 8
    cmp rax, [eng+EN_V]
    jb .m
    vextractf128 xmm8, ymm7, 1
    vmaxps xmm7, xmm7, xmm8
    vmovhlps xmm8, xmm8, xmm7
    vmaxps xmm7, xmm7, xmm8
    vshufps xmm8, xmm7, xmm7, 1
    vmaxss xmm7, xmm7, xmm8
    ret

; rcx = u16 tokens, rdx = how many. llama.cpp's repetition penalty: every token in
; the list counts once however often it's there, a positive logit is divided by
; samp_rep and a negative one multiplied. goes on the logits before samp_pick
global samp_penalize, pen_from
samp_penalize:
    mov r8, [eng+EN_LOGITS]
; on the logits at r8
pen_from:
    vcvtsd2ss xmm1, xmm1, [samp_rep]
    vxorps xmm2, xmm2, xmm2
    xor r9d, r9d
.t:
    cmp r9, rdx
    jae .done
    movzx eax, word [rcx+r9*2]
    xor r10d, r10d
.seen:
    cmp r10, r9
    jae .new
    cmp [rcx+r10*2], ax
    je .next
    inc r10
    jmp .seen
.new:
    vmovss xmm0, [r8+rax*4]
    vcomiss xmm0, xmm2
    ja .pos
    vmulss xmm0, xmm0, xmm1
    jmp .put
.pos:
    vdivss xmm0, xmm0, xmm1
.put:
    vmovss [r8+rax*4], xmm0
.next:
    inc r9
    jmp .t
.done:
    ret

; rcx = rng. eax = the next token from the logits: temperature samp_temp (0 = the
; most likely one), then top-p samp_topp among the 64 likeliest. the probabilities
; come from the softmax over the whole vocab. trashes xmm6-15
global samp_pick, samp_from
samp_pick:
    mov rdx, [eng+EN_LOGITS]
    mov r8, [eng+EN_PROBS]
; from the logits at rdx, with r8 = [V] floats of scratch. on any thread
samp_from:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48 + 512
%define topv rsp+48             ; the likeliest ones
%define topi rsp+48+256         ; and which they are
    mov r12, rcx
    mov rsi, rdx
    mov rdi, r8
    call lmax
    xorpd xmm0, xmm0
    comisd xmm0, [samp_temp]
    jb .soft
    ; greedy: the first one that equals the max
    xor eax, eax
.am:
    vucomiss xmm7, [rsi+rax*4]
    je .done
    inc rax
    cmp rax, [eng+EN_V]
    jb .am
    xor eax, eax                ; only if the logits are nan
    jmp .done
.soft:
    ; p = exp((l - max) / temp), all of them
    movsd xmm0, [samp_temp]
    cvtsd2ss xmm0, xmm0
    vmovss xmm1, [c_one]
    vdivss xmm0, xmm1, xmm0
    vmovss [rsp+32], xmm0
    vbroadcastss ymm8, xmm7
    vxorps ymm9, ymm9, ymm9
    xor ebx, ebx
.p:
    vmovups ymm0, [rsi+rbx*4]
    vsubps ymm0, ymm0, ymm8
    vbroadcastss ymm1, [rsp+32]
    vmulps ymm0, ymm0, ymm1
    call exp8
    vmovups [rdi+rbx*4], ymm0
    vaddps ymm9, ymm9, ymm0
    add rbx, 8
    cmp rbx, [eng+EN_V]
    jb .p
    vmovaps ymm0, ymm9
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm1, xmm0
    vaddps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 1
    vaddss xmm0, xmm0, xmm1
    vzeroupper
    vmovss [rsp+36], xmm0       ; total
    ; the 64 largest, descending (insertion; most never get past the last one)
    xor ebx, ebx                ; kept
    xor ecx, ecx
.k:
    cmp rcx, [eng+EN_V]
    jae .kept
    test ecx, 7                 ; most eights have nothing for the list
    jnz .k1
    cmp ebx, 64
    jb .k1
    vbroadcastss ymm1, [topv+63*4]
    vcmpltps ymm1, ymm1, [rdi+rcx*4]
    vptest ymm1, ymm1
    jnz .k1
    add rcx, 8
    jmp .k
.k1:
    vmovss xmm0, [rdi+rcx*4]
    cmp ebx, 64
    jb .ins
    lea rax, [topv]
    comiss xmm0, [rax+63*4]
    jbe .nk
    dec ebx
.ins:
    mov edx, ebx
.sh:
    test edx, edx
    jz .put
    lea rax, [topv]
    comiss xmm0, [rax+rdx*4-4]
    jbe .put
    mov r8d, [rax+rdx*4-4]
    mov [rax+rdx*4], r8d
    lea rax, [topi]
    mov r8d, [rax+rdx*4-4]
    mov [rax+rdx*4], r8d
    dec edx
    jmp .sh
.put:
    lea rax, [topv]
    movss [rax+rdx*4], xmm0
    lea rax, [topi]
    mov [rax+rdx*4], ecx
    inc ebx
.nk:
    inc rcx
    jmp .k
.kept:
    vzeroupper
    ; the smallest top set whose probability reaches top_p
    cvtss2sd xmm2, [rsp+36]
    mulsd xmm2, [samp_topp]     ; top_p, in unnormalized units
    xorpd xmm3, xmm3            ; running sum
    xor r13d, r13d
    lea rax, [topv]
.c:
    cvtss2sd xmm0, [rax+r13*4]
    addsd xmm3, xmm0
    inc r13
    cmp r13d, ebx
    jae .draw
    comisd xmm3, xmm2
    jb .c
.draw:
    movsd [rsp+40], xmm3
    mov rcx, r12
    call rng_float
    mulsd xmm0, [rsp+40]
    xor ecx, ecx
    lea rax, [topv]
.w:
    lea rdx, [rcx+1]
    cmp rdx, r13
    jae .got                    ; the last one takes whatever rounding left
    cvtss2sd xmm1, [rax+rcx*4]
    subsd xmm0, xmm1
    xorpd xmm1, xmm1
    comisd xmm0, xmm1
    jb .got
    inc rcx
    jmp .w
.got:
    lea rax, [topi]
    mov eax, [rax+rcx*4]
.done:
    add rsp, 48 + 512
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
