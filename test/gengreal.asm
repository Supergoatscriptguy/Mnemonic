; the gpu chat engine on a real model, against the cpu engine and the trainer. too slow
; and too big for test.bat (that's test\geng). needs the f32 model file.
;   bin\gengreal make              the cpu's side, once: scratch\geng.ref. no gpu
;   bin\gengreal                   the card against it, in f32 and in bf16
;   bin\gengreal prec=bf16 rows=8  only one of them, and the loss on the first 8 rows
;   bin\gengreal ck=x.ckpt         a full context against the trainer's forward pass with
;                                  that checkpoint's weights, naive and fast kernels
; gfast=0 for the naive kernels (f32 always has those), model= and tok= for another model and a .tok file with rows of its context
; uses: gpu\cuda gpu\kernels model\model chat\quant chat\kernels chat\engine chat\geng
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "chat/model.inc"
%include "chat/geng.inc"
%include "tokenizer/tok.inc"
%include "train/train.inc"
%include "test/check.inc"

NP    equ 33                    ; prompts
NG    equ 8                     ; replies. the last two aren't, they're NFIX: the text of the
NFIX  equ 5364                  ; row in val.tok where bf16 was furthest off so far (0.265, the
                                ; trainer's forward pass is too)
GL    equ 100                   ; their length

section .rdata
k_make   db "make", 0
k_model  db "model", 0
k_ref    db "ref", 0
k_tok    db "tok", 0
k_prec   db "prec", 0
k_rows   db "rows", 0
k_ck     db "ck", 0
k_thr    db "threads", 0
k_fast   db "gfast", 0
d_model  db "models\mnemonic-f32.mnm", 0
d_ref    db "scratch\geng.ref", 0
d_tok    db "datasets\chat\val.tok", 0
e_tok    db "can't read the .tok file", 0
e_ref    db "no reference from this model, run it with make first", 0
e_ck     db "not a checkpoint of this model", 0
align 8
c_f32tol dq 1e-4                ; what test\infer allows, relative
; how far off bf16 can be. it rounds to 8 bits: evenly spread over a binade that's 0.17%
; rms on every number, and a product of two has it twice. floor_ works out what that makes
; of a logit in the last matmul alone. there are 4 more matmuls per layer in front of it. if
; each of them adds as much, and they don't know of each other, it's sqrt(4L + 1) times that,
; rms. and we look at 10^8 logits, the largest of so many is 6 times the rms. that makes
; 6 sqrt(4L + 1) of floor_'s, 48 for the 126M. they do know of each other a bit (what one layer
; is off by goes through all the others), so the limit on max |diff| is twice that. the worst
; known is NFIX with 45, the prompts here stay under 23
c_round  dq 0.00235
c_lim    dq 12.0
c_big    dq -1e30
; prompt lengths: around the page and job edges, and whatever. 0 = the whole context
plen     dd 1, 2, 3, 7, 16, 31, 33, 63, 64, 65, 66, 100, 127, 128, 129, 150, 191, 192
         dd 193, 255, 256, 257, 300, 383, 400, 511, 512, 513, 640, 700, 800, 1000, 0
m_f32a   db "f32, prompts: max |diff| / max |logit|", 0
m_f32b   db "f32, along the replies: the same", 0
m_bfa    db "bf16, prompts: max |diff| / what the last matmul alone is off by, rms", 0
m_bfb    db "bf16, along the replies: the same", 0

section .bss
alignb 8
rtok     resq 1                 ; the .tok file's tokens
chat     resq 1                 ; its flag
path     resq 1
; the reference: these, then the logits, f32 [NP + NG * GL][V]
ref      resq 1
RF_BYTES equ 0                  ; the model file's size + RF_LOG, to tell them apart
RF_PRED  equ 8                  ; f64 [NP + NG * GL], how far off the last matmul alone should
                                ; be, rms
RF_GLEN  equ RF_PRED + (NP + NG * GL) * 8  ; u32 [NG], prompt lengths
RF_GN    equ RF_GLEN + NG * 4   ; u32 [NG], reply lengths
RF_GTOK  equ RF_GN + NG * 4     ; u16 [NG][GL]
RF_LOG   equ 16384
unit     resq 1                 ; what t_rel is counted in, 0 = the largest logit
bflim    resq 1
nrows    resq 1
elogn    resq 1                 ; the naive engine's
s_max    resq 1                 ; stat's results
s_sq     resq 1
s_top    resq 1
t_max    resq 1                 ; and the worst ones over a whole pass
t_rel    resq 1
flips    resq 1
seen     resq 1
elog     resq 1                 ; the fast engine's logits for a whole context
tlog     resq 1
ckp      resq 1                 ; the checkpoint's params
hpar     resq 1
hids     resq 1
xkeep    resq 1
untied   resq 1                 ; from the checkpoint
enorm    resq 1
vd       resq 1                 ; numbers in a table
loff     resq 1
mb       resb MB_SIZE

section .text

global start
start:
    sub rsp, 56
    call lib_init
    call cfg_args
    lea rcx, [k_thr]
    mov edx, 6
    call cfg_int
    mov ecx, eax
    call pool_init
    call kern_pick
    lea rcx, [k_model]
    lea rdx, [d_model]
    call cfg_str
    mov rcx, rax
    call eng_load
    lea rcx, [k_tok]
    lea rdx, [d_tok]
    call cfg_str
    mov rcx, rax
    call file_map
    test rax, rax
    jnz .tok
    lea rcx, [e_tok]
    call fatal
.tok:
    lea rcx, [rax+TF_SIZE]
    mov [rtok], rcx
    mov rcx, [rax+TF_NTOK]
    push rax
    mov rax, rcx
    xor edx, edx
    div qword [eng+EN_T]
    mov [nrows], rax
    pop rax
    mov rcx, [eng+EN_L]
    lea rcx, [rcx*4+1]
    cvtsi2sd xmm0, rcx
    sqrtsd xmm0, xmm0
    mulsd xmm0, [c_lim]
    movsd [bflim], xmm0
    mov rax, [rax+TF_FLAGS]
    and eax, 1
    mov [chat], rax
    lea rcx, [k_ref]
    lea rdx, [d_ref]
    call cfg_str
    mov [path], rax
    cmp qword [argc], 2
    jb .check
    mov rax, [argv+8]
    cmp dword [rax], 'make'
    jne .check
    call make
    xor ecx, ecx
    call ExitProcess
.check:
    call gpu_init
    lea rcx, [k_ck]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .cpu
    mov rcx, rax
    call trainer
    jmp t_done
.cpu:
    mov rcx, [path]
    call file_map
    test rax, rax
    jz .noref
    mov [ref], rax
    mov rcx, [eng+EN_BYTES]
    add rcx, RF_LOG
    cmp [rax+RF_BYTES], rcx
    je .have
.noref:
    lea rcx, [e_ref]
    call fatal
.have:
    lea rcx, [k_prec]
    xor edx, edx
    call cfg_str
    mov [rsp+40], rax
    test rax, rax
    jz .f32
    cmp word [rax], 'f3'
    jne .bf
.f32:
    mov dword [gc_f32], 1
    call against
.bf:
    mov rax, [rsp+40]
    test rax, rax
    jz .b
    cmp word [rax], 'bf'
    jne t_done
.b:
    mov dword [gc_f32], 0
    lea rcx, [k_fast]
    mov edx, 1
    call cfg_int
    mov [gc_fast], eax
    call against
    jmp t_done

; ecx = prompt. rax = its tokens, edx = how many. every one from another row
prompt:
    lea rax, [plen]
    mov edx, [rax+rcx*4]
    test edx, edx
    jnz .len
    mov edx, [eng+EN_T]
.len:
    imul ecx, ecx, 37
    imul rcx, [eng+EN_T]
    mov rax, [rtok]
    lea rax, [rax+rcx*2]
    ret

; ecx = reply. rax = the tokens before it: a row of the chat file up to an <|assistant|>,
; its first, second or third
opening:
    cmp ecx, NG - 2
    jb .chat
    mov eax, NFIX
    xor edx, edx
    div qword [nrows]
    mov ecx, edx
    jmp .row
.chat:
    imul ecx, ecx, 11
    add ecx, 1500
.row:
    imul rcx, [eng+EN_T]
    mov rax, [rtok]
    lea rax, [rax+rcx*2]
    ret

; rcx = a prompt, edx = its length, all of them but the last without logits, on the cpu
cpufeed:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov edi, edx
    call eng_reset
    lea edx, [rdi-1]
    xor r8d, r8d
    call eng_feed
    movzx ecx, word [rsi+rdi*2-2]
    and ecx, MASKBIT - 1
    mov edx, 1
    call eng_step               ; the last one like this, floor_ looks at what it leaves
    add [seen], rdi
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; what the cpu says, into the reference file
make:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48
    call time_now
    mov [rsp+40], rax
    mov rcx, [eng+EN_V]
    imul rcx, 4 * (NP + NG * GL)
    add rcx, RF_LOG
    mov r13, rcx
    call mem_alloc
    mov [ref], rax
    lea r12, [rax+RF_LOG]       ; the next logits
    mov rcx, [eng+EN_BYTES]
    add rcx, RF_LOG
    mov [rax+RF_BYTES], rcx
    xor ebx, ebx
.p:
    mov ecx, ebx
    call prompt
    mov rcx, rax
    call cpufeed
    call floor_
    mov rax, [ref]
    movsd [rax+RF_PRED+rbx*8], xmm0
    call .keep
    inc ebx
    cmp ebx, NP
    jb .p

    xor ebx, ebx
.g:
    mov ecx, ebx
    call opening
    mov rsi, rax
    imul edi, ebx, GL
    sub edi, (NG - 2) * GL - 1  ; the text we take as it is: 100 tokens after the first one,
    cmp ebx, NG - 2             ; and the 100 after those
    jae .found
    mov eax, ebx
    shr eax, 1
    inc eax                     ; which <|assistant|>
    xor ecx, ecx
    mov rdx, [eng+EN_T]
    shr rdx, 1
    xor edi, edi
.find:
    cmp word [rsi+rcx*2], TOK_ASSIST
    jne .fn
    lea edi, [rcx+1]
    dec eax
    jz .found
.fn:
    inc rcx
    cmp rcx, rdx
    jb .find
.found:
    mov rax, [ref]
    mov [rax+RF_GLEN+rbx*4], edi
    mov rcx, rsi
    mov edx, edi
    call cpufeed
    xor edi, edi
.r:
    call floor_
    imul ecx, ebx, GL
    add ecx, edi
    mov rax, [ref]
    movsd [rax+RF_PRED+NP*8+rcx*8], xmm0
    call .keep
    mov rcx, [eng+EN_LOGITS]
    call best
    cmp ebx, NG - 2
    jb .own
    mov rdx, [ref]
    mov ecx, [rdx+RF_GLEN+rbx*4]
    add ecx, edi
    movzx eax, word [rsi+rcx*2]
    and eax, MASKBIT - 1
.own:
    imul ecx, ebx, GL
    add ecx, edi
    mov rdx, [ref]
    mov [rdx+RF_GTOK+rcx*2], ax
    inc edi
    cmp ebx, NG - 2
    jae .len
    cmp eax, SPECIAL0
    jae .over
.len:
    cmp edi, GL
    jae .over
    mov ecx, eax
    mov edx, 1
    call eng_step
    inc qword [seen]
    jmp .r
.over:
    mov rax, [ref]
    mov [rax+RF_GN+rbx*4], edi
    ; the reply's place is GL rows, however long it got
    mov eax, GL
    sub eax, edi
    imul rax, [eng+EN_V]
    lea r12, [r12+rax*4]
    inc ebx
    cmp ebx, NG
    jb .g

    mov rcx, [path]
    call file_create
    mov rbx, rax
    mov rcx, rbx
    mov rdx, [ref]
    mov r8, r13
    call file_write
    mov rcx, rbx
    call file_close
    say "  "
    mov rcx, [seen]
    call print_dec
    say " tokens on the cpu, "
    mov rcx, [rsp+40]
    call time_since
    cvtsi2sd xmm1, qword [seen]
    divsd xmm1, xmm0
    movapd xmm0, xmm1
    mov edx, 1
    call print_fixed
    say " tok/s", 13, 10
    add rsp, 48
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.keep:
    push rsi
    push rdi
    mov rsi, [eng+EN_LOGITS]
    mov rdi, r12
    mov rcx, [eng+EN_V]
    rep movsd
    mov r12, rdi
    pop rdi
    pop rsi
    ret

; how far bf16 should put a logit off in the last matmul alone, if every product is off
; by a random c_round of itself: rms over the vocab. the layers before it add to that.
; right after an eng_step with logits. (floor is an instruction to nobody but nasm)
floor_:
    push rbx
    mov r8, [eng+EN_XN]
    mov r9, [eng+EN_U+MX_Q]
    xorpd xmm0, xmm0
    xor ebx, ebx
.v:
    xor ecx, ecx
.d:
    movss xmm1, [r8+rcx*4]
    mulss xmm1, [r9+rcx*4]
    cvtss2sd xmm1, xmm1
    mulsd xmm1, xmm1
    addsd xmm0, xmm1
    inc rcx
    cmp rcx, [eng+EN_D]
    jb .d
    lea r9, [r9+rcx*4]
    inc rbx
    cmp rbx, [eng+EN_V]
    jb .v
    cvtsi2sd xmm1, rbx
    divsd xmm0, xmm1
    sqrtsd xmm0, xmm0
    mulsd xmm0, [c_round]
    pop rbx
    ret

; rcx = logits. eax = the first largest, what temperature 0 picks. xmm0 = how far the
; second is behind
best:
    movsd xmm1, [c_big]
    cvtsd2ss xmm1, xmm1
    movss xmm2, xmm1
    xor eax, eax
    xor edx, edx
.l:
    movss xmm0, [rcx+rdx*4]
    comiss xmm0, xmm1
    jbe .two
    movss xmm2, xmm1
    movss xmm1, xmm0
    mov eax, edx
    jmp .n
.two:
    maxss xmm2, xmm0
.n:
    inc rdx
    cmp rdx, [eng+EN_V]
    jb .l
    cvtss2sd xmm0, xmm1
    cvtss2sd xmm2, xmm2
    subsd xmm0, xmm2
    ret

; rcx = ours, rdx = the reference, r8 = how many. s_max = the largest |difference|, s_sq =
; their squares' sum, s_top = the largest |reference|. keeps t_max and t_rel up to date, that
; one in [unit]s
stat:
    mov rax, 0x7fffffffffffffff
    movq xmm5, rax
    xorpd xmm2, xmm2
    xorpd xmm3, xmm3
    xorpd xmm4, xmm4
    xor eax, eax
.l:
    cvtss2sd xmm0, [rcx+rax*4]
    cvtss2sd xmm1, [rdx+rax*4]
    subsd xmm0, xmm1
    andpd xmm0, xmm5
    andpd xmm1, xmm5
    maxsd xmm4, xmm1
    ucomisd xmm0, xmm2          ; a nan goes in and stays
    jp .n
    maxsd xmm0, xmm2
.n:
    movapd xmm2, xmm0
    cvtss2sd xmm0, [rcx+rax*4]
    cvtss2sd xmm1, [rdx+rax*4]
    subsd xmm0, xmm1
    mulsd xmm0, xmm0
    addsd xmm3, xmm0
    inc rax
    cmp rax, r8
    jb .l
    movsd [s_max], xmm2
    movsd [s_sq], xmm3
    movsd [s_top], xmm4
    ucomisd xmm2, [t_max]
    jp .m
    ja .m
    jmp .r
.m:
    movsd [t_max], xmm2
.r:
    cmp qword [unit], 0
    je .top
    movsd xmm4, [unit]
.top:
    divsd xmm2, xmm4
    ucomisd xmm2, [t_rel]
    jp .t
    ja .t
    ret
.t:
    movsd [t_rel], xmm2
    ret

; the card in this precision against the reference
against:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 72
    mov ecx, 1
    mov edx, 1024
    xor r8d, r8d
    call gc_open
    say 13, 10, "  "
    cmp dword [gc_f32], 0
    je .bf
    say "f32"
    jmp .on
.bf:
    say "bf16, "
    cmp dword [gc_fast], 0
    je .slow
    say "fast kernels"
    jmp .on
.slow:
    say "naive kernels"
.on:
    say ", "
    mov rcx, [gc_bytes]
    shr rcx, 20
    call print_dec
    say " MB on the card", 13, 10
    say "  tokens  max|logit|  max|diff|   rms diff    last matmul's share   top two apart   choice", 13, 10
    xorpd xmm0, xmm0
    movsd [t_max], xmm0
    movsd [t_rel], xmm0
    mov r12, [ref]
    add r12, RF_LOG
    xor ebx, ebx
.p:
    mov qword [eng+EN_POS], 0
    mov ecx, ebx
    call prompt
    mov rcx, rax
    mov edi, edx
    mov r8d, 1
    call gc_feed
    say "  "
    mov rcx, rdi
    call print_dec
    mov ecx, ebx
    call .unit
    mov rcx, [eng+EN_LOGITS]
    mov rdx, r12
    mov r8, [eng+EN_V]
    call stat
    say 9
    movsd xmm0, [s_top]
    mov edx, 2
    call print_fixed
    say 9
    movsd xmm0, [s_max]
    mov edx, 7
    call print_fixed
    say 9
    movsd xmm0, [s_sq]
    cvtsi2sd xmm1, qword [eng+EN_V]
    divsd xmm0, xmm1
    sqrtsd xmm0, xmm0
    mov edx, 7
    call print_fixed
    say 9
    mov rax, [ref]
    movsd xmm0, [rax+RF_PRED+rbx*8]
    mov edx, 5
    call print_fixed
    say 9, 9
    mov rcx, r12
    call best
    mov r13d, eax
    mov edx, 4
    call print_fixed
    mov rcx, [eng+EN_LOGITS]
    call best
    cmp eax, r13d
    je .psame
    say 9, 9, "differs"
    jmp .pn
.psame:
    say 9, 9, "same"
.pn:
    say 13, 10
    mov rax, [eng+EN_V]
    lea r12, [r12+rax*4]
    inc ebx
    cmp ebx, NP
    jb .p
    lea rdx, [m_bfa]
    movsd xmm1, [bflim]
    cmp dword [gc_f32], 0
    je .ck
    lea rdx, [m_f32a]
    movsd xmm1, [c_f32tol]
.ck:
    call .verdict

    ; the replies, on the cpu's own text: the logits all along, and every token where
    ; ours would have been another one. up to the first of those the text is the same
    xorpd xmm0, xmm0
    movsd [t_max], xmm0
    movsd [t_rel], xmm0
    xor ebx, ebx
.g:
    mov qword [flips], 0
    mov qword [eng+EN_POS], 0
    mov ecx, ebx
    call opening
    mov rcx, rax
    mov rax, [ref]
    mov edx, [rax+RF_GLEN+rbx*4]
    mov r8d, 1
    call gc_feed
    imul eax, ebx, GL
    add eax, NP
    imul rax, [eng+EN_V]
    mov r12, [ref]
    lea r12, [r12+rax*4+RF_LOG]
    xor edi, edi
.r:
    imul ecx, ebx, GL
    lea ecx, [rcx+rdi+NP]
    call .unit
    mov rcx, [eng+EN_LOGITS]
    mov rdx, r12
    mov r8, [eng+EN_V]
    call stat
    mov rcx, r12
    call best
    mov r13d, eax
    mov rcx, [eng+EN_LOGITS]
    call best
    mov r14d, eax
    cmp eax, r13d
    je .rn
    inc qword [flips]
    say "    reply "
    lea ecx, [rbx+1]
    call print_dec
    say ", token "
    lea ecx, [rdi+1]
    call print_dec
    say ": the cpu has the two "
    cvtss2sd xmm0, [r12+r13*4]
    cvtss2sd xmm1, [r12+r14*4]
    subsd xmm0, xmm1
    mov edx, 6
    call print_fixed
    say " apart, ours "
    mov rcx, [eng+EN_LOGITS]
    cvtss2sd xmm0, [rcx+r13*4]
    cvtss2sd xmm1, [rcx+r14*4]
    subsd xmm0, xmm1
    mov edx, 6
    call print_fixed
    say " (largest error there "
    movsd xmm0, [s_max]
    mov edx, 6
    call print_fixed
    say ")", 13, 10
.rn:
    mov rax, [eng+EN_V]
    lea r12, [r12+rax*4]
    inc edi
    mov rax, [ref]
    cmp edi, [rax+RF_GN+rbx*4]
    jae .gn
    imul eax, ebx, GL
    lea eax, [rax+rdi-1]
    mov rcx, [ref]
    movzx ecx, word [rcx+RF_GTOK+rax*2]
    mov edx, 1
    call gc_step
    jmp .r
.gn:
    say "  reply "
    lea ecx, [rbx+1]
    call print_dec
    say ": "
    mov ecx, edi
    call print_dec
    say " tokens after a prompt of "
    mov rax, [ref]
    mov ecx, [rax+RF_GLEN+rbx*4]
    call print_dec
    say ", other choices: "
    mov rcx, [flips]
    call print_dec
    say 13, 10
    inc ebx
    cmp ebx, NG
    jb .g
    lea rdx, [m_bfb]
    movsd xmm1, [bflim]
    cmp dword [gc_f32], 0
    je .ck2
    lea rdx, [m_f32b]
    movsd xmm1, [c_f32tol]
.ck2:
    call .verdict

    ; the loss on the first rows
    lea rcx, [k_rows]
    xor edx, edx
    call cfg_int
    mov r12, rax
    test rax, rax
    jz .close
    xorpd xmm0, xmm0
    movsd [rsp+40], xmm0
    xor r13d, r13d
    xor ebx, ebx
    call time_now
    mov [rsp+48], rax
.e:
    mov rcx, [eng+EN_T]
    imul rcx, rbx
    mov rax, [rtok]
    lea rcx, [rax+rcx*2]
    lea rdx, [rsp+40]
    mov r8, [chat]
    call gc_eval
    add r13, rax
    inc rbx
    cmp rbx, r12
    jb .e
    mov rcx, [rsp+48]
    call time_since
    movsd [rsp+48], xmm0
    say "  loss "
    movsd xmm0, [rsp+40]
    cvtsi2sd xmm1, r13
    divsd xmm0, xmm1
    mov edx, 6
    call print_fixed
    say " over "
    mov rcx, r13
    call print_dec
    say " targets, "
    mov rax, r12
    imul rax, [eng+EN_T]
    cvtsi2sd xmm0, rax
    divsd xmm0, [rsp+48]
    mov edx, 0
    call print_fixed
    say " tok/s", 13, 10
.close:
    call gc_close
    add rsp, 72
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; ecx = which of the reference's logits: stat's unit for them
.unit:
    mov qword [unit], 0
    cmp dword [gc_f32], 0
    jne .u
    mov rax, [ref]
    mov rax, [rax+RF_PRED+rcx*8]
    mov [unit], rax
.u:
    ret
; rdx = name, xmm1 = the most t_rel may be
.verdict:
    sub rsp, 56
    mov [rsp+40], rdx
    movsd [rsp+48], xmm1
    say "  largest |diff| "
    movsd xmm0, [t_max]
    mov edx, 7
    call print_fixed
    say ", the limit for the next line: "
    movsd xmm0, [rsp+48]
    mov edx, 4
    call print_fixed
    say 13, 10
    movsd xmm2, [t_rel]
    movsd xmm1, [rsp+48]
    xor ecx, ecx
    comisd xmm1, xmm2
    seta cl
    mov rdx, [rsp+40]
    call t_okf
    add rsp, 56
    ret

; rcx = a checkpoint. one row of the .tok file, a whole context, through the engine and
; through the trainer's forward pass on the checkpoint's own weights. the trainer's
; buffers for a real model don't fit next to another job, so it gets a one layer model and
; does the layers one by one: E's first T rows are what the last layer left, and the
; tokens are 0, 1, 2... the numbers are the same as going straight through
trainer:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64
    call file_map
    test rax, rax
    jz .bad
    mov rcx, CK_MAGIC_V
    cmp [rax+CK_MAGIC], rcx
    jne .bad
    mov rcx, [eng+EN_L]
    cmp [rax+CK_L], rcx
    jne .bad
    mov rcx, [eng+EN_D]
    cmp [rax+CK_D], rcx
    jne .bad
    mov rcx, [eng+EN_T]
    cmp [rax+CK_T], rcx
    jne .bad
    mov rcx, [rax+CK_UNTIED]
    mov [untied], rcx
    mov rcx, [rax+CK_ENORM]
    mov [enorm], rcx
    mov rcx, [eng+EN_V]
    imul rcx, [eng+EN_D]
    mov [vd], rcx
    mov rdx, [untied]
    imul rdx, rcx
    add rdx, rcx
    mov [loff], rdx             ; where the layers start: after E, or after E and U
    mov rbx, [rax+CK_NP]
    add rax, CK_SIZE
    mov [ckp], rax
    ; the model file is this checkpoint's? with embed_norm=1 E's rows are normalized in it
    mov rsi, rax
    mov rdi, [eng+EN_BASE]
    add rdi, MF_SIZE
    cmp qword [enorm], 0
    je .all
    mov rcx, [eng+EN_D]
    shl rcx, 2
    call mem_alloc
    mov r12, rax
    xor r13d, r13d
    xor r14d, r14d              ; rows that are something else
.er:
    mov rcx, rsi
    mov rdx, [eng+EN_D]
    mov r8, r12
    call enorm_row
    push rsi
    mov rsi, r12
    mov rcx, [eng+EN_D]
    repe cmpsd                  ; rdi moves on with it
    pop rsi
    je .es
    inc r14d
    lea rdi, [rdi+rcx*4]
.es:
    mov rax, [eng+EN_D]
    lea rsi, [rsi+rax*4]
    inc r13
    cmp r13, [eng+EN_V]
    jb .er
    sub rbx, [vd]
    test r14d, r14d
    check z, "the model file's E is the checkpoint's, normalized"
.all:
    mov rcx, rbx
    repe cmpsd
    check e, "the model file has the checkpoint's weights"

    ; the engine's logits for all of it
    mov rax, [eng+EN_T]
    imul rax, [eng+EN_V]
    mov r15, rax                ; logits
    lea rcx, [rax*4]
    call mem_alloc
    mov [elog], rax
    lea rcx, [r15*4]
    call mem_alloc
    mov [elogn], rax
    lea rcx, [r15*4]
    call mem_alloc
    mov [tlog], rax
    mov dword [gc_fast], 0
    mov rdi, [elogn]
    call .ours
    mov dword [gc_fast], 1
    mov rdi, [elog]
    call .ours

%macro shape 2
    mov rax, [eng+%2]
    mov [mdl+%1], rax
%endmacro
    mov qword [mdl+MD_L], 1
    shape MD_D, EN_D
    shape MD_H, EN_H
    shape MD_KVH, EN_KVH
    shape MD_F, EN_F
    shape MD_V, EN_V
    shape MD_T, EN_T
    mov qword [mdl+MD_B], 1
    mov qword [mdl+MD_NAIVE], 1
    mov rax, [eng+EN_BASE]
    mov rax, [rax+MF_ROPE]
    mov [mdl+MD_ROPE], rax
    mov rax, [untied]
    mov [mdl+MD_UNTIED], rax
    mov rax, [enorm]
    mov [mdl+MD_ENORM], rax
    mov dword [mdl_fast], 1     ; room for both kinds
    mov dword [mdl_adam16], 1
    mov ecx, 2
    call model_setup
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [hpar], rax
    mov rdi, rax
    mov rsi, [ckp]
    mov rcx, [loff]
    rep movsd                   ; E, and U
    mov r12, rdi                ; where the layer goes
    mov rcx, [eng+EN_T]
    lea rcx, [rcx*2+2]
    call mem_alloc
    mov [hids], rax
    xor ecx, ecx
.id:
    mov [rax+rcx*2], cx
    inc rcx
    cmp rcx, [eng+EN_T]
    jb .id
    mov rcx, [eng+EN_T]
    lea rcx, [rcx*2+2]
    call gpu_alloc
    mov [mb+MB_TOK], rax
    mov qword [mb+MB_B], 1
    mov rax, [eng+EN_T]
    mov [mb+MB_T], rax
    imul rax, [eng+EN_D]
    lea r14, [rax*4]            ; bytes of x
    mov rcx, r14
    call gpu_alloc
    mov [xkeep], rax

    mov dword [mdl_fast], 0
    call .pass
    mov rcx, [tlog]
    mov rdx, [elogn]
    mov r8, r15
    call .count
    say "  naive kernels: "
    mov rcx, rbx
    call print_dec
    say " of "
    mov rcx, r15
    call print_dec
    say " logits differ", 13, 10
    test rbx, rbx
    check e, "the trainer's forward pass, naive kernels: the same bits"
    mov dword [mdl_fast], 1
    call .pass
    mov rcx, [tlog]
    mov rdx, [elog]
    mov r8, r15
    call .count
    say "  fast kernels: "
    mov rcx, rbx
    call print_dec
    say " of "
    mov rcx, r15
    call print_dec
    say " logits differ", 13, 10
    test rbx, rbx
    check e, "the same with the fast ones"
    xorpd xmm0, xmm0
    movsd [t_max], xmm0
    movsd [t_rel], xmm0
    mov rcx, [elogn]
    mov rdx, [elog]
    mov r8, r15
    call stat
    say "  fast against naive: max |diff| "
    movsd xmm0, [s_max]
    mov edx, 5
    call print_fixed
    say ", rms "
    movsd xmm0, [s_sq]
    cvtsi2sd xmm1, r15
    divsd xmm0, xmm1
    sqrtsd xmm0, xmm0
    mov edx, 5
    call print_fixed
    say ", max |logit| "
    movsd xmm0, [s_top]
    mov edx, 2
    call print_fixed
    say 13, 10
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_ck]
    call fatal

; a whole context through the engine, the logits to rdi
.ours:
    push rbx
    sub rsp, 32
    mov ecx, 1
    mov edx, [eng+EN_T]
    xor r8d, r8d
    call gc_open
    mov rcx, [rtok]
    mov rdx, [eng+EN_T]
    xor r8d, r8d
    call gc_feed
    xor ebx, ebx
.h:
    mov ecx, ebx
    mov edx, 256
    call gc_head
    mov ecx, 256
    call gc_fetch
    mov rsi, [eng+EN_LOGITS]
    mov ecx, 256
    imul rcx, [eng+EN_V]
    rep movsd
    add ebx, 256
    cmp rbx, [eng+EN_T]
    jb .h
    call gc_close
    add rsp, 32
    pop rbx
    ret

; rbx = how many of r8 numbers at rcx and rdx differ
.count:
    xor eax, eax
    xor ebx, ebx
.c:
    mov r9d, [rcx+rax*4]
    cmp r9d, [rdx+rax*4]
    je .cn
    inc rbx
.cn:
    inc rax
    cmp rax, r8
    jb .c
    ret

; all the layers with the kernels mdl_fast says, logits to tlog. r12 = the layer's place
; in hpar, r14 = bytes of x
.pass:
    sub rsp, 40
    xor ebx, ebx
.l:
    ; the layer's matrices, its two norms, the final norm
    mov rdi, r12
    mov rsi, [loff]
    mov rcx, [mdl+MD_LSIZE]
    mov rax, rcx
    imul rax, rbx
    add rsi, rax
    shl rsi, 2
    add rsi, [ckp]
    rep movsd
    mov rax, [mdl+MD_LSIZE]
    imul rax, [eng+EN_L]
    add rax, [loff]
    shl rax, 2
    add rax, [ckp]              ; the norms
    mov rcx, [eng+EN_D]
    add rcx, rcx
    mov rsi, rcx
    imul rsi, rbx
    lea rsi, [rax+rsi*4]
    rep movsd
    mov rcx, [eng+EN_D]
    mov rsi, rcx
    imul rsi, [eng+EN_L]
    lea rsi, [rax+rsi*8]
    rep movsd
    mov rcx, [d_params]
    mov rdx, [hpar]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_up
    call model_cast
    call gpu_sync
    mov rdx, [rtok]
    test ebx, ebx
    jz .tok
    mov rcx, [d_params]         ; the f32 E is only read by embed
    mov rdx, [xkeep]
    mov r8, r14
    CU cuMemcpyDtoD
    mov rdx, [hids]
.tok:
    ; only what comes out of embed gets normalized, not what a layer left
    xor eax, eax
    test ebx, ebx
    cmovz rax, [enorm]
    mov [mdl+MD_ENORM], rax
    mov rcx, [mb+MB_TOK]
    mov r8, [eng+EN_T]
    add r8, r8
    call gpu_up
    lea rcx, [mb]
    mov edx, FW_LOGITS
    call model_fwd
    call gpu_sync
    mov rcx, [xkeep]
    mov rdx, [lp]
    mov rdx, [rdx+LP_SIZE+LP_X]
    mov r8, r14
    CU cuMemcpyDtoD
    call gpu_sync
    inc rbx
    cmp rbx, [eng+EN_L]
    jb .l
    mov rcx, [tlog]
    mov rdx, [d_logits]
    lea r8, [r15*4]
    call gpu_down
    add rsp, 40
    ret
