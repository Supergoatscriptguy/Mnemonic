; the chat engine on the gpu. it goes after eng_load (the weights come out of the mapped
; model file, f32, q8 or q4) and has the cpu engine's shape: gc_step is eng_step, the
; logits land in EN_LOGITS and the position is EN_POS, so the sampler and everything
; around it don't notice.
; a run is R rows, each one token of some conversation at some position. a step is one
; row, a prompt is many. every kernel works on a row by itself, and attention finds the
; other tokens in the kv cache, so a token gets the same bits however the text was cut up.
; the matmuls and the attention have a fast and a naive kernel (gfast=0, and always in f32),
; the rest are the trainer's.
; needs gpu\cuda gpu\kernels chat\engine
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "chat/model.inc"
%include "chat/geng.inc"

extern ptx_ops, ptx_ops_end, ptx_gemm, ptx_gemm_end, ExitProcess

FEEDR  equ 1024                 ; rows in a run when it's one person chatting
HEADR  equ 256                  ; rows of logits at once
STAGE  equ 32 << 20             ; pinned memory the weights go up through
ALLROW equ 1 << 30              ; embed and xent think in blocks of T+1 tokens. this T
                                ; makes a run one block
OTHERS equ 2560 << 20           ; what the desktop and the driver get to keep, if gpu_mem=
                                ; doesn't say
THIN   equ 1 << 18              ; numbers in a matmul's result. gemm_tc is faster from here on
MM_BF  equ 4                    ; mm_ref: bf16 out
MM_F32 equ 8                    ; f32 in

section .rdata
ptx_geng:
    incbin "chat/geng.ptx"
ptx_geng_end:
k_gpu    db "gpu", 0
k_prec   db "gprec", 0
k_fast   db "gfast", 0
k_mem    db "gpu_mem", 0
e_prec   db "gprec= is bf16 or f32, not ", 0
e_rows   db "gc_run: more rows than gc_open made room for", 0
e_place  db "gc_run: a row past the end of the context, or in a slot there isn't", 0
e_head   db "gc_head: more rows than there is room for, or than the run had", 0
kn_embed db "embed", 0
kn_rms   db "rmsnorm", 0
kn_rope  db "rope", 0
kn_swi   db "swiglu", 0
kn_xent  db "xent", 0
kn_mm    db "mm_ref", 0
kn_put   db "kv_put", 0
kn_ref   db "kv_ref", 0
kn_att   db "kv_att", 0
kn_thin  db "gemm_thin", 0
kn_tc    db "gemm_tc", 0
align 8
fl_ops   dq kn_embed, f_embed, kn_rms, f_rms, kn_rope, f_rope, kn_swi, f_swi, kn_xent, f_xent, 0
fl_gemm  dq kn_mm, f_mm, kn_tc, f_tc, 0
fl_geng  dq kn_put, f_put, kn_ref, f_ref, kn_att, f_att, kn_thin, f_thin, 0
c_one    dq 1.0
c_mb     dq 9.5367431640625e-07
align 32
ones     times 8 dd 1
almost   times 8 dd 0x7fff
low4     times 8 dd 15
eight    times 8 dd 8

section .data
global gc_fast
gc_fast  dd 1                   ; 0 = naive kernels only. before gc_open, like the next two

section .bss
alignb 8
global gc_on, gc_f32, gc_limit, gc_tok, gc_put, gc_pages, gc_npg, gc_bytes, gc_w, gc_e
gc_on    resd 1                 ; gpu=1
gc_f32   resd 1                 ; 1 = weights, activations and cache in f32, to be compared
                                ; with the cpu
gc_limit resq 1                 ; the most we may take on the card, 0 = all of it but OTHERS
gc_bytes resq 1                 ; what we took
; a run's rows, filled in by whoever calls gc_run
gc_tok   resq 1                 ; u16 [R+1], the extra one is the last row's target (gc_eval)
gc_put   resq 1                 ; u32 [R][2], slot and position
gc_pages resq 1                 ; u32 [slots][T/64], where each conversation's pages are
gc_npg   resq 1                 ; pages in all

; device buffers. gc_open puts their sizes in bsz, same order
bufs:
gc_w     resq 1                 ; the head's table (E, or U when untied) and the layers'
                                ; matrices, bf16 (or f32)
gc_e     resq 1                 ; E in f32 for the input rows. tied in f32 mode it's gc_w's
d_nrm    resq 1                 ; norm weights
d_kv     resq 1                 ; the cache: [L][pages][...], see geng.ptx
d_x      resq 1                 ; residual stream, f32 [R][D]
d_xn     resq 1                 ; normed [R][D]
d_rs     resq 1                 ; rmsnorm wants to save these for a backward pass
d_qkv    resq 1                 ; [R][QKV]
d_y      resq 1                 ; attention out [R][QD]
d_h      resq 1                 ; [R][2F]
d_g      resq 1                 ; [R][F]
d_logits resq 1                 ; f32 [HEADR][V]
d_loss   resq 1                 ; f32 [R]
d_in     resq 1                 ; what a run needs to know, see gc_run
NBUF     equ ($ - bufs) / 8
bsz      resq NBUF

h_in     resq 2                 ; pinned, two so the next run can be filled in while one goes up
ev_in    resq 2                 ; it has gone up
half     resq 1                 ; whose turn it was
h_loss   resq 1                 ; pinned, only ever comes down
h_log    resq 1                 ; pinned logits, what EN_LOGITS points at
cpulog   resq 1                 ; what it pointed at before
jtmp     resq 1                 ; jobs that go behind the others
; this run's part of d_in
u_rot    resq 1                 ; f32 [R][32][2], each row's own cos and sin
u_put    resq 1                 ; gc_put
u_jobs   resq 1                 ; kv_att's jobs, the single rows first
u_pages  resq 1
u_tok    resq 1
jw       resq 1                 ; jobs of one row
jr       resq 1                 ; and of more

slots    resq 1
maxr     resq 1                 ; most rows in a run
headr    resq 1                 ; most rows of logits
tp       resq 1                 ; T / 64, pages a full conversation has
untied   resq 1                 ; 1 = E only embeds, the logits come from U
pgb      resq 1                 ; bytes of one, in one layer
esz      resq 1                 ; bytes of an activation, 2 or 4
bf       resq 1                 ; 1 = bf16
fast     resq 1
mmf      resq 1                 ; mm_ref's flags: f32 out
mmbf     resq 1                 ; and activation type out
sz_qkv   resq 1                 ; bytes of a layer's matrices
sz_o     resq 1
sz_13    resq 1
sz_2     resq 1
R        resq 1                 ; rows in this run
scale    resd 1                 ; 1/sqrt(hd)
strm     resq 1
f_embed  resq 1
f_rms    resq 1
f_rope   resq 1
f_swi    resq 1
f_xent   resq 1
global f_put, f_ref, f_att, f_mm, f_thin, f_tc    ; for test\geng
f_mm     resq 1
f_put    resq 1
f_ref    resq 1
f_att    resq 1
f_thin   resq 1
f_tc     resq 1
kl       resb KL_SIZE
stage    resq 1
alignb 32
row      resd 8192              ; one row of weights as f32, so no matrix is wider

section .text

%macro func 1
    mov rax, [%1]
    mov [kl+KL_FUNC], rax
%endmacro

%macro arg 2                    ; n, anything mov rax can take
    mov rax, %2
    mov [kl+KL_ARGS+%1*8], rax
%endmacro

; ecx = threads, 256 to a block
lin:
    lea ecx, [rcx+255]
    shr ecx, 8
    mov edx, 1
    mov r8d, 256
    mov r9d, 1
; ecx = grid x, edx = grid y, r8d = block x, r9d = block y
launch:
    mov [kl+KL_GX], ecx
    mov [kl+KL_GY], edx
    mov dword [kl+KL_GZ], 1
    mov [kl+KL_BX], r8d
    mov [kl+KL_BY], r9d
    mov dword [kl+KL_BZ], 1
    mov rax, [strm]
    mov [kl+KL_STREAM], rax
    lea rcx, [kl]
    jmp gpu_launch

; C = R + A B^T: a, b, c, r, rows, n, k, flags
%macro MM 8
    arg 0, %1
    arg 1, %2
    arg 2, %3
    arg 3, %5
    arg 4, %6
    arg 5, %7
    arg 6, %4
    arg 7, %8
    call mm
%endmacro
mm:
    cmp qword [fast], 0
    je .ref
    mov ecx, [kl+KL_ARGS+24]
    add ecx, 15
    and ecx, -16                ; rows
    mov edx, [kl+KL_ARGS+32]
    cmp ecx, 16
    jbe .thin
    mov eax, ecx
    imul rax, rdx
    cmp rax, THIN
    jae .tc
.thin:
    func f_thin
    mov [kl+KL_ARGS+24], rcx
    mov eax, ecx
    shr eax, 4
    mov ecx, edx
    shr ecx, 3
    mov edx, eax
    mov r8d, 32
    mov r9d, 1
    jmp launch
.tc:
    func f_tc
    add ecx, 127
    and ecx, -128
    mov [kl+KL_ARGS+24], rcx
    mov eax, ecx
    shr eax, 7
    mov ecx, edx
    shr ecx, 7
    mov edx, eax
    mov r8d, 256
    mov r9d, 1
    jmp launch
.ref:
    func f_mm
    mov ecx, [kl+KL_ARGS+32]
    add ecx, 15
    shr ecx, 4
    mov edx, [kl+KL_ARGS+24]
    add edx, 15
    shr edx, 4
    mov r8d, 16
    mov r9d, 16
    jmp launch

; the options every program with gpu=1 has: gprec=f32 for full precision, gfast=0 for the
; naive kernels, gpu_mem= the most MB we may take on the card (the driver takes 200 or so
; more for itself). eax = 1 if it is gpu=1, the driver is up then
global gc_opts
gc_opts:
    sub rsp, 40
    lea rcx, [k_gpu]
    xor edx, edx
    call cfg_int
    mov [gc_on], eax
    test eax, eax
    jz .done
    lea rcx, [k_prec]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .fast
    cmp dword [rax], 'f32'      ; and the 0 after it
    je .f32
    mov rdx, rax
    cmp dword [rax], 'bf16'
    jne .bad
    cmp byte [rax+4], 0
    je .fast
.bad:
    lea rcx, [e_prec]
    call cfg_refuse
.f32:
    mov dword [gc_f32], 1
.fast:
    lea rcx, [k_fast]
    mov edx, 1
    call cfg_int
    mov [gc_fast], eax
    lea rcx, [k_mem]
    xor edx, edx
    call cfg_int
    xor ecx, ecx
    test rax, rax
    cmovs rax, rcx
    shl rax, 20
    mov [gc_limit], rax
    call gpu_init
    mov eax, 1
.done:
    add rsp, 40
    ret

; the way in for a program with one conversation, after eng_load. eax = 1 with gpu=1, then
; the model is on the card and gc_step, gc_feed and gc_eval are the ones to call
global gc_pick
gc_pick:
    sub rsp, 40
    call gc_opts
    test eax, eax
    jz .done
    mov ecx, 1
    mov edx, FEEDR
    xor r8d, r8d
    call gc_open
    mov eax, 1
.done:
    add rsp, 40
    ret

; rcx = ptx, rdx = its end, r8 = (name, slot) pairs, 0 after the last
funcs:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, r8
    sub rdx, rcx
    call gpu_module
    mov rbx, rax
.f:
    mov rdx, [rsi]
    test rdx, rdx
    jz .done
    mov rcx, rbx
    call gpu_func
    mov rdx, [rsi+8]
    mov [rdx], rax
    add rsi, 16
    jmp .f
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret

%macro want 2                   ; buffer, bytes (not in rax: it's scratch)
    mov rax, %2
    mov [bsz+%1-bufs], rax
%endmacro

; ecx = conversations, edx = most rows in a run, r8d = pages of 64 tokens for all of them
; together (0 = a full context each). the model eng_load loaded, on the card. gpu_init has
; to have run. there can be fewer pages than asked for, gc_npg, when they don't fit in what
; we may take, but always enough for one full context
global gc_open
gc_open:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov ecx, ecx
    mov edx, edx
    mov [slots], rcx
    mov [maxr], rdx
    mov r14d, r8d               ; pages
    mov eax, HEADR
    cmp rdx, rax
    cmova rdx, rax
    cmp rdx, rcx                ; everybody can want some at once
    cmovb rdx, rcx
    mov [headr], rdx
    mov r13d, 2                 ; es
    xor eax, eax
    mov ecx, MM_BF
    cmp dword [gc_f32], 0
    je .es
    mov r13d, 4
    mov eax, MM_F32
    mov ecx, MM_F32
.es:
    mov [esz], r13
    mov [mmf], rax
    mov [mmbf], rcx
    xor eax, eax
    cmp r13d, 2
    sete al
    mov [bf], rax
    xor eax, eax
    mov rcx, [eng+EN_U+MX_Q]
    cmp rcx, [eng+EN_E+MX_Q]
    setne al
    mov [untied], rax
    mov rax, [eng+EN_T]
    add rax, 63
    shr rax, 6
    mov [tp], rax
    imul rax, [slots]
    test r14, r14
    cmovz r14, rax
    ; the tensor core matmuls want everything in 128s (k in 32s), and bf16
    xor ecx, ecx
    cmp dword [gc_fast], 0
    je .fast
    cmp r13d, 2
    jne .fast
    mov rax, [eng+EN_QKV]
    or rax, [eng+EN_D]
    or rax, [eng+EN_F]
    or rax, [eng+EN_V]
    or rax, [eng+EN_QD]
    test eax, 127
    setz cl
.fast:
    mov [fast], rcx
    mov rcx, [eng+EN_KVD]       ; k and v, 64 positions
    imul rcx, r13
    shl rcx, 7
    mov [pgb], rcx
    cvtsi2sd xmm0, qword [eng+EN_HD]
    sqrtsd xmm0, xmm0
    movsd xmm1, [c_one]
    divsd xmm1, xmm0
    cvtsd2ss xmm1, xmm1
    movss [scale], xmm1

    ; the matrices
    mov rbx, [eng+EN_D]
    mov rcx, rbx
    imul rcx, r13               ; D * es
    mov rax, [eng+EN_QKV]
    imul rax, rcx
    mov [sz_qkv], rax
    mov rdx, [eng+EN_QD]
    imul rdx, rcx
    mov [sz_o], rdx
    add rax, rdx
    mov rdx, [eng+EN_F]
    imul rdx, rcx
    mov [sz_2], rdx
    add rax, rdx
    add rdx, rdx
    mov [sz_13], rdx
    add rax, rdx
    imul rax, [eng+EN_L]
    imul rcx, [eng+EN_V]
    lea rcx, [rax+rcx]
    want gc_w, rcx
    mov rcx, [eng+EN_V]
    imul rcx, rbx
    shl rcx, 2
    cmp dword [gc_f32], 0
    je .e
    cmp qword [untied], 0
    jne .e
    xor ecx, ecx                ; gc_w has it as it is
.e:
    want gc_e, rcx
    mov rcx, [eng+EN_L]
    lea rcx, [rcx*2+1]
    imul rcx, rbx
    shl rcx, 2
    want d_nrm, rcx
    want d_kv, 0                ; the pages come last
    ; the work buffers. the tensor core matmuls go in tiles of up to 128 rows and read
    ; and write whole ones, so everything they touch is rounded up to that. flash style
    ; attention loads 64 rows of qkv from wherever a job starts, that's 63 more
    mov r12, [maxr]
    add r12, 127
    and r12, -128
    mov rcx, r12
    imul rcx, rbx
    shl rcx, 2
    want d_x, rcx
    mov rcx, r12
    imul rcx, rbx
    imul rcx, r13
    want d_xn, rcx
    lea rcx, [r12*4]
    want d_rs, rcx
    want d_loss, rcx
    lea rcx, [r12+64]
    imul rcx, [eng+EN_QKV]
    imul rcx, r13
    want d_qkv, rcx
    mov rcx, r12
    imul rcx, [eng+EN_QD]
    imul rcx, r13
    want d_y, rcx
    mov rcx, r12
    imul rcx, [eng+EN_F]
    imul rcx, r13
    want d_g, rcx
    add rcx, rcx
    want d_h, rcx
    mov r15, [headr]
    add r15, 127
    and r15, -128
    imul r15, [eng+EN_V]
    shl r15, 2                  ; the pinned logits are as big
    want d_logits, r15
    mov rcx, [slots]
    imul rcx, [tp]
    imul rax, [maxr], 256 + 8 + 16 + 2
    lea rcx, [rax+rcx*4+64]
    want d_in, rcx

    ; what all that takes, and pages for the rest. how much the card has left isn't something
    ; we can ask: the driver doesn't count what other programs hold (it called 14.7 GB free
    ; when there were 2) and windows would say yes to anything and start paging. so it's a
    ; setting, and the default is for a card with nothing else on it
    xor ebx, ebx
    xor ecx, ecx
    lea rdx, [bsz]
.sum:
    add rbx, [rdx+rcx*8]
    inc ecx
    cmp ecx, NBUF
    jb .sum
    mov rsi, [gc_limit]
    test rsi, rsi
    jnz .limit
    mov rsi, [gpu_vram]
    mov eax, OTHERS             ; (a sub would take it for a negative number)
    sub rsi, rax
.limit:
    mov rdi, [pgb]
    imul rdi, [eng+EN_L]        ; a page in all the layers
    xor edx, edx
    mov rax, rsi
    sub rax, rbx
    cmovs rax, rdx
    div rdi
    cmp rax, r14
    cmova rax, r14
    mov [gc_npg], rax
    mov rcx, rax
    imul rcx, rdi
    want d_kv, rcx
    lea rax, [rbx+rcx]
    mov [gc_bytes], rax
    mov rax, [gc_npg]
    cmp rax, [tp]
    jae .fits
    say "the model needs "
    mov rcx, [tp]
    imul rcx, rdi
    add rcx, rbx
    call mb
    say " MB on the card with one conversation, and we may take "
    mov rcx, rsi
    call mb
    say " (gpu_mem=)", 13, 10
    call con_restore
    mov ecx, 1
    call ExitProcess
.fits:
    lea rsi, [bufs]
    xor ebx, ebx
.al:
    mov rcx, [rsi+NBUF*8+rbx*8] ; bsz follows
    test rcx, rcx
    jz .aln
    call take
    mov [rsi+rbx*8], rax
.aln:
    inc ebx
    cmp ebx, NBUF
    jb .al
    cmp qword [bsz+gc_e-bufs], 0
    jne .kv0
    mov rax, [gc_w]             ; E is E
    mov [gc_e], rax
.kv0:
    ; no nans in the cache, ever: a key that's masked out still gets multiplied by 0
    mov rcx, [d_kv]
    xor edx, edx
    mov r8, [bsz+d_kv-bufs]
    shr r8, 2
    CU cuMemsetD32

    mov rcx, [bsz+d_in-bufs]
    call gpu_host
    mov [h_in], rax
    mov rcx, [bsz+d_in-bufs]
    call gpu_host
    mov [h_in+8], rax
    mov rcx, [bsz+d_loss-bufs]
    call gpu_host
    mov [h_loss], rax
    mov rcx, [maxr]
    lea rcx, [rcx*2+16]
    call mem_alloc
    mov [gc_tok], rax
    mov rcx, [maxr]
    shl rcx, 3
    call mem_alloc
    mov [gc_put], rax
    mov rcx, [maxr]
    lea rcx, [rcx*8+16]         ; two rows a job at least
    call mem_alloc
    mov [jtmp], rax
    mov rcx, [slots]
    imul rcx, [tp]
    mov rbx, rcx
    shl rcx, 2
    call mem_alloc
    mov [gc_pages], rax
    ; everybody starts with their own pages, in order, if there are that many
    cmp rbx, [gc_npg]
    cmova rbx, [gc_npg]
.pg:
    dec rbx
    mov [rax+rbx*4], ebx
    jnz .pg
    mov rcx, r15
    call gpu_host
    mov [h_log], rax
    mov rcx, [eng+EN_LOGITS]
    mov [cpulog], rcx
    mov [eng+EN_LOGITS], rax

    cmp qword [f_att], 0
    jne .loaded
    lea rcx, [ptx_ops]
    lea rdx, [ptx_ops_end]
    lea r8, [fl_ops]
    call funcs
    lea rcx, [ptx_gemm]
    lea rdx, [ptx_gemm_end]
    lea r8, [fl_gemm]
    call funcs
    lea rcx, [ptx_geng]
    lea rdx, [ptx_geng_end]
    lea r8, [fl_geng]
    call funcs
    ; our own stream: the default one can't be recorded into a graph later on
    lea rcx, [strm]
    mov edx, 1                  ; CU_STREAM_NON_BLOCKING
    CU cuStreamCreate
    lea rcx, [ev_in]
    xor edx, edx
    CU cuEventCreate
    lea rcx, [ev_in+8]
    xor edx, edx
    CU cuEventCreate
.loaded:

    ; the weights
    mov ecx, STAGE
    call gpu_host
    mov [stage], rax
    cmp qword [bsz+gc_e-bufs], 0
    je .w
    lea rsi, [eng+EN_E]
    mov rcx, [gc_e]
    mov edx, 4
    call upmx
.w:
    lea rsi, [eng+EN_U]
    mov rcx, [gc_w]
    mov rdx, r13
    call upmx
    mov rsi, [eng+EN_LAYERS]
    mov rbx, [eng+EN_L]
    shl rbx, 2
.mx:
    mov rcx, rax
    mov rdx, r13
    call upmx
    add rsi, MX_SIZE
    dec rbx
    jnz .mx
    mov rcx, [d_nrm]
    mov rdx, [eng+EN_NORMS]
    mov r8, [bsz+d_nrm-bufs]
    call gpu_up
    call gpu_sync
    mov rcx, [stage]
    CU cuMemFreeHost
    mov qword [eng+EN_POS], 0
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = bytes. rax = that much of the card, or it says why not and we're done
take:
    sub rsp, 56
    mov rdx, rcx
    lea rcx, [rsp+40]
    call [cuMemAlloc]
    test eax, eax
    jnz .no
    mov rax, [rsp+40]
    add rsp, 56
    ret
.no:
    say "the card has no room for the "
    mov rcx, [gc_bytes]
    call mb
    say " MB we want. is something else on it? gpu_mem= is the most MB we take, batch= how many go at once", 13, 10
    call con_restore
    mov ecx, 1
    call ExitProcess

; rcx = bytes, printed as MB
mb:
    sub rsp, 40
    cvtsi2sd xmm0, rcx
    mulsd xmm0, [c_mb]
    xor edx, edx
    call print_fixed
    add rsp, 40
    ret

; everything gc_open allocated goes back, and EN_LOGITS is the cpu's again
global gc_close
gc_close:
    push rbx
    push rsi
    sub rsp, 40
    call gpu_sync
    lea rsi, [bufs]
    xor ebx, ebx
.f:
    cmp qword [rsi+NBUF*8+rbx*8], 0
    je .n
    mov rcx, [rsi+rbx*8]
    call gpu_free
.n:
    inc ebx
    cmp ebx, NBUF
    jb .f
    mov rcx, [h_in]
    CU cuMemFreeHost
    mov rcx, [h_in+8]
    CU cuMemFreeHost
    mov rcx, [h_loss]
    CU cuMemFreeHost
    mov rcx, [h_log]
    CU cuMemFreeHost
    mov rcx, [gc_tok]
    call mem_free
    mov rcx, [gc_put]
    call mem_free
    mov rcx, [gc_pages]
    call mem_free
    mov rcx, [jtmp]
    call mem_free
    mov rax, [cpulog]
    mov [eng+EN_LOGITS], rax
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rsi = a matrix (MX_*), rcx = where it goes on the card, edx = 2 for bf16 there, 4 for
; f32. rax = the end of it
upmx:
    push rbx
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 32
    mov r12, rcx
    mov r13d, edx
    mov r14, [rsi+MX_C]
    imul r14, r13               ; a row there
    mov rdi, [stage]
    xor ebx, ebx
.r:
    mov rcx, rbx
    call frow                   ; rax = the row in f32
    mov rcx, [rsi+MX_C]
    cmp r13d, 2
    je .round
    push rsi
    mov rsi, rax
    rep movsd
    pop rsi
    jmp .next
.round:
    ; f32 to bf16, nearest even: add 0x7fff plus the last bit that stays, drop 16 bits
    xor edx, edx
    vmovdqa ymm3, [ones]
    vmovdqa ymm4, [almost]
.b:
    vmovdqu ymm0, [rax+rdx*4]
    vpsrld ymm1, ymm0, 16
    vpand ymm1, ymm1, ymm3
    vpaddd ymm0, ymm0, ymm1
    vpaddd ymm0, ymm0, ymm4
    vpsrld ymm0, ymm0, 16
    vextracti128 xmm1, ymm0, 1
    vpackusdw xmm0, xmm0, xmm1
    vmovdqu [rdi+rdx*2], xmm0
    add rdx, 8
    cmp rdx, rcx
    jb .b
    vzeroupper
    add rdi, r14
.next:
    inc rbx
    cmp rbx, [rsi+MX_R]
    jae .send
    lea rax, [rdi+r14]          ; does the next one still fit?
    sub rax, [stage]
    cmp rax, STAGE
    jbe .r
.send:
    mov rcx, r12
    mov rdx, [stage]
    mov r8, rdi
    sub r8, rdx
    add r12, r8
    mov rdi, rdx
    call gpu_up
    cmp rbx, [rsi+MX_R]
    jb .r
    mov rax, r12
    add rsp, 32
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rbx
    ret

; rsi = a matrix, rcx = row. rax = that row in f32: straight from the file, or worked out
; the way the cpu engine's embed does it (q times its scale)
frow:
    mov r8, [rsi+MX_C]
    mov rax, rcx
    imul rax, r8
    mov rdx, [rsi+MX_Q]
    mov r9, [rsi+MX_S]
    cmp qword [rsi+MX_T], QT_Q8
    je .q8
    ja .q4
    lea rax, [rdx+rax*4]
    ret
.q8:
    add rdx, rax
    vbroadcastss ymm1, [r9+rcx*4]
    lea r10, [row]
    xor eax, eax
.b:
    vpmovsxbd ymm0, [rdx+rax]
    vcvtdq2ps ymm0, ymm0
    vmulps ymm0, ymm0, ymm1
    vmovups [r10+rax*4], ymm0
    add rax, 8
    cmp rax, r8
    jb .b
    jmp .done
.q4:
    mov r10, rax
    shr r10, 3
    add r9, r10                 ; its group scales, 4 bytes per 32
    shr rax, 1
    add rdx, rax                ; and its packed weights
    vmovdqa ymm4, [low4]
    vmovdqa ymm5, [eight]
    lea r10, [row]
    xor eax, eax
.g:
    vbroadcastss ymm3, [r9]
%assign i 0
%rep 2                          ; byte j has weight j low and j + 16 high
    vpmovzxbd ymm0, [rdx+i*8]
    vpsrld ymm1, ymm0, 4
    vpand ymm0, ymm0, ymm4
    vpsubd ymm0, ymm0, ymm5
    vpsubd ymm1, ymm1, ymm5
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vmulps ymm0, ymm0, ymm3
    vmulps ymm1, ymm1, ymm3
    vmovups [r10+rax*4+i*32], ymm0
    vmovups [r10+rax*4+i*32+64], ymm1
%assign i i+1
%endrep
    add r9, 4
    add rdx, 16
    add rax, 32
    cmp rax, r8
    jb .g
.done:
    vzeroupper
    lea rax, [row]
    ret

; rcx = x, rdx = norm weight, r8 = rows. into d_xn
rmsnorm:
    sub rsp, 40
    func f_rms
    arg 0, rcx
    arg 1, rdx
    arg 2, [d_xn]
    arg 3, [d_rs]
    arg 4, r8
    arg 5, [eng+EN_D]
    arg 6, [bf]
    lea ecx, [r8+7]             ; a warp per row
    shr ecx, 3
    mov edx, 1
    mov r8d, 256
    mov r9d, 1
    call launch
    add rsp, 40
    ret

; ecx = rows. runs gc_tok[r] at gc_put[r] through all the layers, for every r, and leaves
; the residual stream in d_x for gc_head. k and v go in the cache first and attention
; looks at positions up to its own, so rows of one conversation can come in one run, in
; any order. it only queues all that. the arrays are the caller's again when it returns
global gc_run
gc_run:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov ecx, ecx
    test ecx, ecx
    jz .out
    cmp rcx, [maxr]
    jbe .rows
    lea rcx, [e_rows]
    call fatal
.rows:
    mov [R], rcx
    ; the block to fill in, once the copy from it is through
    mov ebx, [half]
    xor ebx, 1
    mov [half], rbx
    lea rax, [ev_in]
    mov rcx, [rax+rbx*8]
    CU cuEventSynchronize
    lea rax, [h_in]
    mov r12, [rax+rbx*8]
    mov rdi, r12
    mov r13, [d_in]
    sub r13, r12                ; from an address in it to the one on the card
    lea rax, [rdi+r13]
    mov [u_rot], rax
    mov rdx, [gc_put]
    mov r8, [eng+EN_ROPE]
    xor ebx, ebx
.rot:
    mov eax, [rdx+rbx*8]
    cmp eax, GC_NOBODY
    je .nr
    mov esi, [rdx+rbx*8+4]
    cmp rax, [slots]
    jae .place
    cmp rsi, [eng+EN_T]
    jae .place
    shl rsi, 8                  ; 32 pairs
    add rsi, r8
    mov ecx, 32
    rep movsq
    jmp .rn
.place:
    lea rcx, [e_place]
    call fatal
.nr:
    add rdi, 256
.rn:
    inc rbx
    cmp rbx, [R]
    jb .rot
    lea rax, [rdi+r13]
    mov [u_put], rax
    mov rsi, rdx
    mov rcx, [R]
    rep movsq
    lea rax, [rdi+r13]
    mov [u_jobs], rax
    call jobs
    lea rax, [rdi+r13]
    mov [u_pages], rax
    mov rsi, [gc_pages]
    mov rcx, [slots]
    imul rcx, [tp]
    rep movsd
    lea rax, [rdi+r13]
    mov [u_tok], rax
    mov rsi, [gc_tok]
    mov rcx, [R]
    inc rcx
    rep movsw
    mov rcx, [d_in]
    mov rdx, r12
    mov r8, rdi
    sub r8, r12
    mov r9, [strm]
    CU cuMemcpyHtoDAsync
    mov rax, [half]
    lea rcx, [ev_in]
    mov rcx, [rcx+rax*8]
    mov rdx, [strm]
    CU cuEventRecord

    func f_embed
    arg 0, [d_x]
    arg 1, [gc_e]
    arg 2, [u_tok]
    arg 3, [R]
    arg 4, ALLROW
    arg 5, [eng+EN_D]
    mov rcx, [R]
    imul rcx, [eng+EN_D]
    call lin

    mov rsi, [gc_w]
    mov rax, [eng+EN_V]
    imul rax, [eng+EN_D]
    imul rax, [esz]
    add rsi, rax                ; the layer's matrices
    mov rdi, [d_nrm]            ; its norms
    mov r12, [d_kv]             ; its cache
    mov r13, [eng+EN_F]
    add r13, r13
    xor ebx, ebx
.layer:
    mov rcx, [d_x]
    mov rdx, rdi
    mov r8, [R]
    call rmsnorm
    MM [d_xn], rsi, [d_qkv], 0, [R], [eng+EN_QKV], [eng+EN_D], [mmbf]
    add rsi, [sz_qkv]
    func f_rope
    arg 0, [d_qkv]
    arg 1, [u_rot]
    arg 2, [R]
    arg 3, [R]                  ; so row m reads line m of the table
    arg 4, 64
    mov r14, [eng+EN_H]
    add r14, [eng+EN_KVH]
    arg 5, r14
    arg 6, [eng+EN_QKV]
    arg 7, [bf]
    arg 8, 0
    mov rcx, [R]
    imul rcx, r14
    shl rcx, 5
    call lin
    call attend
    MM [d_y], rsi, [d_x], [d_x], [R], [eng+EN_D], [eng+EN_QD], [mmf]
    add rsi, [sz_o]
    mov rcx, [d_x]
    mov rdx, [eng+EN_D]
    lea rdx, [rdi+rdx*4]
    mov r8, [R]
    call rmsnorm
    MM [d_xn], rsi, [d_h], 0, [R], r13, [eng+EN_D], [mmbf]
    add rsi, [sz_13]
    func f_swi
    arg 0, [d_h]
    arg 1, [d_g]
    arg 2, [R]
    arg 3, [eng+EN_F]
    arg 4, [bf]
    mov rcx, [R]
    imul rcx, [eng+EN_F]
    call lin
    MM [d_g], rsi, [d_x], [d_x], [R], [eng+EN_D], [eng+EN_F], [mmf]
    add rsi, [sz_2]
    mov rax, [eng+EN_D]
    lea rdi, [rdi+rax*8]
    mov rax, [pgb]
    imul rax, [gc_npg]
    add r12, rax
    inc ebx
    cmp rbx, [eng+EN_L]
    jb .layer
.out:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; the rows as kv_att's jobs, to rdi: rows after each other that are one conversation's next
; tokens go together, the ones that are alone come first. a job ends where a page does, past
; that its first rows would sit through keys they can't see
jobs:
    push rbx
    mov rsi, [gc_put]
    mov r9, [jtmp]
    mov [jw], rdi
    xor ebx, ebx
.job:
    mov eax, [rsi+rbx*8]
    mov ecx, 1
    cmp eax, GC_NOBODY
    je .next
    mov edx, [rsi+rbx*8+4]
.more:
    lea r10, [rbx+rcx]
    cmp r10, [R]
    jae .end
    lea r11d, [rdx+rcx]
    test r11d, 63
    jz .end
    cmp [rsi+r10*8], eax
    jne .end
    cmp [rsi+r10*8+4], r11d
    jne .end
    inc ecx
    jmp .more
.end:
    cmp ecx, 1
    jne .many
    mov r8, rdi
    add rdi, 16
    jmp .put
.many:
    mov r8, r9
    add r9, 16
.put:
    mov [r8], ebx
    mov [r8+4], ecx
    mov [r8+8], eax
    mov [r8+12], edx
.next:
    add rbx, rcx
    cmp rbx, [R]
    jb .job
    mov rax, rdi
    sub rax, [jw]
    shr rax, 4
    mov [jw], rax
    mov rsi, [jtmp]
    mov rcx, r9
    sub rcx, rsi
    shr rcx, 3
    mov rax, rcx
    shr rax, 1
    mov [jr], rax
    rep movsq
    pop rbx
    ret

; r12 = this layer's cache. the rows' k and v go in, then y = attention over it
attend:
    push rbx
    sub rsp, 32
    func f_put
    arg 0, [d_qkv]
    arg 1, r12
    arg 2, [u_pages]
    arg 3, [u_put]
    arg 4, [R]
    arg 5, [tp]
    arg 6, [eng+EN_H]
    arg 7, [eng+EN_KVH]
    arg 8, [bf]
    mov rcx, [R]
    imul rcx, [eng+EN_KVD]
    imul rcx, [esz]
    shr rcx, 1                  ; k and v, 4 bytes a thread
    call lin
    arg 0, [d_qkv]
    arg 1, [d_y]
    arg 2, r12
    arg 3, [u_pages]
    arg 5, [tp]
    arg 6, [eng+EN_H]
    arg 7, [eng+EN_KVH]
    mov eax, [scale]
    mov [kl+KL_ARGS+8*8], rax
    cmp qword [fast], 0
    je .ref
    func f_att
    mov rbx, [jw]
    test rbx, rbx
    jz .read
    arg 4, [u_jobs]
    mov ecx, [eng+EN_KVH]
    mov edx, ebx
    mov r8d, 32
    mov r9d, 1
    call launch
.read:
    mov edx, [jr]
    test edx, edx
    jz .done
    shl rbx, 4
    add rbx, [u_jobs]
    arg 4, rbx
    mov ecx, [eng+EN_H]
    mov r8d, 128
    mov r9d, 1
    call launch
    jmp .done
.ref:
    func f_ref
    arg 4, [u_put]
    arg 9, [bf]
    mov rax, [tp]
    shl eax, 8
    mov [kl+KL_SMEM], eax       ; a score per position
    mov ecx, [eng+EN_H]
    mov edx, [R]
    mov r8d, 64
    mov r9d, 1
    call launch
    mov dword [kl+KL_SMEM], 0
.done:
    add rsp, 32
    pop rbx
    ret

; ecx = first row, edx = how many (HEADR at most, or a row for every conversation if that's
; more). their logits, into d_logits from row 0
global gc_head
gc_head:
    push rbx
    push rsi
    sub rsp, 40
    mov ecx, ecx
    mov ebx, edx
    lea rax, [rcx+rbx]
    cmp rax, [R]
    ja .bad
    cmp rbx, [headr]
    jbe .rows
.bad:
    lea rcx, [e_head]
    call fatal
.rows:
    imul rcx, [eng+EN_D]
    shl rcx, 2
    add rcx, [d_x]
    mov rdx, [eng+EN_L]
    imul rdx, [eng+EN_D]
    shl rdx, 3
    add rdx, [d_nrm]            ; the final norm, after two per layer
    mov r8, rbx
    call rmsnorm
    MM [d_xn], [gc_w], [d_logits], 0, rbx, [eng+EN_V], [eng+EN_D], [mmf]
    add rsp, 40
    pop rsi
    pop rbx
    ret

; ecx = rows. waits, and brings that many rows of logits to EN_LOGITS
global gc_fetch
gc_fetch:
    sub rsp, 40
    mov r8d, ecx
    imul r8, [eng+EN_V]
    shl r8, 2
    mov rcx, [h_log]
    mov rdx, [d_logits]
    mov r9, [strm]
    CU cuMemcpyDtoHAsync
    mov rcx, [strm]
    CU cuStreamSynchronize
    add rsp, 40
    ret

; eng_step on the card: ecx = token, edx = 1 for its logits
global gc_step
gc_step:
    push rbx
    sub rsp, 32
    mov ebx, edx
    mov rax, [gc_tok]
    mov [rax], cx
    mov rax, [gc_put]
    mov dword [rax], 0
    mov rdx, [eng+EN_POS]
    mov [rax+4], edx
    mov ecx, 1
    call gc_run
    inc qword [eng+EN_POS]
    test ebx, ebx
    jz .done
    xor ecx, ecx
    mov edx, 1
    call gc_head
    mov ecx, 1
    call gc_fetch
.done:
    add rsp, 32
    pop rbx
    ret

; rcx = u16 tokens, rdx = how many, r8d = 1 for the last one's logits. the same as a
; gc_step for each, in as few runs as they fit in. eax = 1, or 0 if ctrl+c came: then
; EN_POS says how many made it in, and there are no logits. what's in hist is up to the caller
global gc_feed
gc_feed:
    push rbx
    push rsi
    push r12
    push r13
    sub rsp, 40
    mov rsi, rcx
    mov r12, rdx
    mov r13d, r8d
    xor ebx, ebx                ; rows in the last run
.run:
    test r12, r12
    jz .fed
    xor eax, eax
    cmp dword [stop_flag], 0
    jne .done
    mov rbx, [maxr]
    cmp rbx, r12
    cmova rbx, r12
    mov rdx, [gc_tok]
    mov r8, [gc_put]
    mov r9, [eng+EN_POS]
    xor ecx, ecx
.r:
    mov ax, [rsi+rcx*2]
    mov [rdx+rcx*2], ax
    mov dword [r8+rcx*8], 0
    mov [r8+rcx*8+4], r9d
    inc r9
    inc rcx
    cmp rcx, rbx
    jb .r
    mov ecx, ebx
    call gc_run
    add [eng+EN_POS], rbx
    lea rsi, [rsi+rbx*2]
    sub r12, rbx
    jmp .run
.fed:
    test r13d, r13d
    jz .ok
    test ebx, ebx
    jz .ok
    lea ecx, [rbx-1]
    mov edx, 1
    call gc_head
    mov ecx, 1
    call gc_fetch
.ok:
    mov eax, 1
.done:
    add rsp, 40
    pop r13
    pop r12
    pop rsi
    pop rbx
    ret

; rcx = T+1 tokens, rdx = an f64 the losses get added to, r8d = 1 if only the ones with
; MASKBIT are targets. a full context from an empty cache. rax = targets
global gc_eval
gc_eval:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov rsi, rcx
    mov [rsp+32], rdx
    or r8d, 2                   ; no gradient
    mov [rsp+40], r8
    xor r12d, r12d              ; position
    xor r15d, r15d              ; targets
.run:
    mov rbx, [eng+EN_T]
    sub rbx, r12
    jz .done
    cmp rbx, [maxr]
    cmova rbx, [maxr]
    mov rdx, [gc_tok]
    mov r8, [gc_put]
    mov ax, [rsi+r12*2]
    mov [rdx], ax
    xor ecx, ecx
.r:
    mov dword [r8+rcx*8], 0
    lea r9, [r12+rcx]
    mov [r8+rcx*8+4], r9d
    movzx eax, word [rsi+r9*2+2]    ; the next one, this row's target
    inc rcx
    mov [rdx+rcx*2], ax
    shr eax, 15
    test dword [rsp+40], 1
    jnz .cnt
    mov eax, 1
.cnt:
    add r15, rax
    cmp rcx, rbx
    jb .r
    call gpu_sync               ; xent adds to what's there. the memset isn't on our stream
    mov rcx, [d_loss]
    xor edx, edx
    mov r8, rbx
    CU cuMemsetD32
    call gpu_sync
    mov ecx, ebx
    call gc_run
    xor r13d, r13d              ; row
.h:
    mov r14, rbx
    sub r14, r13
    cmp r14, [headr]
    cmova r14, [headr]
    mov ecx, r13d
    mov edx, r14d
    call gc_head
    func f_xent
    arg 0, [d_logits]
    arg 1, 0
    mov rcx, [u_tok]
    lea rcx, [rcx+r13*2]
    arg 2, rcx
    mov rcx, [d_loss]
    lea rcx, [rcx+r13*4]
    arg 3, rcx
    arg 4, ALLROW
    arg 5, [eng+EN_V]
    arg 6, 0
    arg 7, [bf]
    arg 8, [rsp+40]
    mov ecx, r14d
    mov edx, 1
    mov r8d, 256
    mov r9d, 1
    call launch
    add r13, r14
    cmp r13, rbx
    jb .h
    mov rcx, [h_loss]
    mov rdx, [d_loss]
    lea r8, [rbx*4]
    mov r9, [strm]
    CU cuMemcpyDtoHAsync
    mov rcx, [strm]
    CU cuStreamSynchronize
    mov rdx, [h_loss]
    mov rax, [rsp+32]
    movsd xmm0, [rax]
    xor ecx, ecx
.s:
    cvtss2sd xmm1, [rdx+rcx*4]
    addsd xmm0, xmm1
    inc rcx
    cmp rcx, rbx
    jb .s
    movsd [rax], xmm0
    add r12, rbx
    jmp .run
.done:
    mov [eng+EN_POS], r12
    mov rax, r15
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
