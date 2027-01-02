; bench <checkpoint> [fp8=1] [tok=] [forcetok=1]
; multiple choice benchmarks on a checkpoint: every choice is scored by the model's
; loss on its tokens after the question, and the lowest one is the answer. acc takes
; the total loss, acc_norm the loss per byte of the choice (the usual two). the files
; are the public parquet ones, in datasets\bench (missing ones get skipped). the
; tokenizer is the one the checkpoint's hash names, like the exports
; uses: gpu\cuda gpu\kernels model\model train\ckpt chat\tokpick tokenizer\tok tokenizer\pretok data\parquet data\snappy data\zstd
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "tokenizer/tok.inc"
%include "train/train.inc"
%include "data/parquet.inc"

extern ExitProcess, tok_pick

ROWT    equ 512                 ; tokens per scored row
MAXSEQ  equ 1 << 16
MAXROW  equ 1 << 17
MAXVAL  equ 1 << 18
MAXCH   equ 8

; task table
TA_NAME equ 0
TA_PATH equ 8
TA_KIND equ 16
TA_Q    equ 24                  ; question column (K_MC)
TA_PRE  equ 32                  ; before the question
TA_POST equ 40                  ; after it
TA_SIZE equ 48
K_MC    equ 0                   ; choices with labels, answerKey
K_HELLA equ 1
K_SCIQ  equ 2
NCOLS   equ 6

section .rdata
usage    db "usage: bench <checkpoint> [fp8=1] [tok=]", 13, 10, 0
e_hdr    db "can't read that checkpoint", 0
e_tok    db "can't load the tokenizer", 0
e_col    db "missing column: ", 0
e_full   db "too many sequences", 0
n_arce   db "arc_easy", 0
p_arce   db "datasets\bench\arc_easy.parquet", 0
n_arcc   db "arc_challenge", 0
p_arcc   db "datasets\bench\arc_challenge.parquet", 0
n_obqa   db "openbookqa", 0
p_obqa   db "datasets\bench\openbookqa.parquet", 0
n_csqa   db "commonsenseqa", 0
p_csqa   db "datasets\bench\commonsenseqa.parquet", 0
n_hella  db "hellaswag", 0
p_hella  db "datasets\bench\hellaswag.parquet", 0
n_sciq   db "sciq", 0
p_sciq   db "datasets\bench\sciq.parquet", 0
s_q      db "question", 0
s_qstem  db "question_stem", 0
s_text   db "choices.text.list.item", 0
s_label  db "choices.label.list.item", 0
s_key    db "answerKey", 0
s_act    db "activity_label", 0
s_ctxa   db "ctx_a", 0
s_ctxb   db "ctx_b", 0
s_ends   db "endings.list.element", 0
s_hlab   db "label", 0
s_supp   db "support", 0
s_corr   db "correct_answer", 0
s_d1     db "distractor1", 0
s_d2     db "distractor2", 0
s_d3     db "distractor3", 0
s_qpre   db "Question: ", 0
s_apost  db 10, "Answer:", 0
s_none   db 0
align 8
tasks    dq n_arce,  p_arce,  K_MC,    s_q,     s_qpre, s_apost
         dq n_arcc,  p_arcc,  K_MC,    s_q,     s_qpre, s_apost
         dq n_obqa,  p_obqa,  K_MC,    s_qstem, s_none, s_none
         dq n_csqa,  p_csqa,  K_MC,    s_q,     s_qpre, s_apost
         dq n_sciq,  p_sciq,  K_SCIQ,  s_q,     s_qpre, s_apost
         dq n_hella, p_hella, K_HELLA, s_q,     s_none, s_none
NTASK    equ 6
c_100    dq 100.0
c_rope   dq 10000.0

section .bss
alignb 8
ckpath   resq 1
hdr      resb CK_SIZE
pq       resb PQ_SIZEOF
ar       resb ARENA_SIZE
col      resb COL_SIZE
tctx     resq 1
; loaded columns: per row the first value (and one past the last), then (ptr, len)s
cstart   resq NCOLS
cvals    resq NCOLS
nrows    resq 1
mb       resb MB_SIZE
B        resq 1                 ; rows per micro-batch
rows     resq 1                 ; host u16, ROWT + 1 per sequence
nseq     resq 1
seqlen   resq 1                 ; u32 per sequence, its choice's bytes
loss     resq 1                 ; f64 per sequence
stok     resq 1                 ; u32 per sequence, tokens in use
maxt     resq 1                 ; longest row, ctx or ROWT
ifirst   resq 1                 ; u32 per item: first sequence, count, right answer
icount   resq 1
igold    resq 1
nitems   resq 1
hmb      resq 1                 ; host micro-batch
rgi      resq 1
seqat    resd 4096              ; which sequence each row of the batch holds
hloss    resq 1                 ; f32 per position of a micro-batch
pbuf     resb 65536             ; the question so far
plen     resq 1
ctoks    resw 65536
ntk      resq 1
cptr     resq MAXCH
clen     resq MAXCH
nch      resq 1
gold     resq 1
cbuf     resb 65536             ; cleaned up choices live here
cused    resq 1

section .text

global start
start:
    sub rsp, 40
    call lib_init
    cmp qword [argc], 2
    jae .go
    lea rcx, [usage]
    call print_z
    mov ecx, 1
    call ExitProcess
.go:
    mov rax, [argv+8]
    mov [ckpath], rax
    call cfg_args
    call setup_model
    mov rcx, [hdr+CK_TOKHASH]
    call tok_pick
    mov rsi, rax
    mov rcx, rax
    call tok_load
    test eax, eax
    jnz .tok
    lea rcx, [e_tok]
    call fatal
.tok:
    say "  tokenizer "
    mov rcx, rsi
    call print_z
    say 13, 10
    call tok_cache_new
    mov [tctx], rax
    call buffers
    xor ebx, ebx
.t:
    cmp ebx, NTASK
    jae .done
    imul rax, rbx, TA_SIZE
    lea rsi, [tasks]
    add rsi, rax
    mov rcx, [rsi+TA_PATH]
    call file_exists
    test eax, eax
    jz .next
    call run_task               ; rsi = task
.next:
    inc ebx
    jmp .t
.done:
    xor ecx, ecx
    call ExitProcess

; the model's shape comes from the checkpoint header
setup_model:
    push rbx
    sub rsp, 32
    mov rcx, [ckpath]
    call file_open
    cmp rax, -1
    je .bad
    mov rbx, rax
    mov rcx, rax
    lea rdx, [hdr]
    mov r8d, CK_SIZE
    call file_read
    cmp rax, CK_SIZE
    jne .bad
    mov rcx, rbx
    call file_close
    mov rax, CK_MAGIC_V
    cmp [hdr+CK_MAGIC], rax
    jne .bad
    call gpu_init
    xor ecx, ecx
    call pool_init
    call model_config
%macro hdrf 2
    mov rax, [hdr+%2]
    mov [mdl+%1], rax
%endmacro
    hdrf MD_L, CK_L
    hdrf MD_D, CK_D
    hdrf MD_H, CK_H
    hdrf MD_KVH, CK_KVH
    hdrf MD_F, CK_F
    hdrf MD_V, CK_V
    hdrf MD_T, CK_T
    hdrf MD_UNTIED, CK_UNTIED
    hdrf MD_ENORM, CK_ENORM
    ; rows are 512 at most, so a long ctx model needn't pay for its ctx here
    cmp qword [mdl+MD_T], 2048
    jbe .ctx
    mov qword [mdl+MD_T], 2048
.ctx:
    mov qword [mdl+MD_B], 1
    mov dword [mdl_fast], 1
    ; small moments and no saved swiglu, so a 755M fits
    mov dword [mdl_adam16], 1
    mov dword [mdl_recomp], 1
    mov ecx, 2
    call model_setup
    mov dword [ck_anyctx], 1
    mov rcx, [ckpath]
    lea rdx, [hdr]
    call ck_load
    call model_summary
    add rsp, 32
    pop rbx
    ret
.bad:
    lea rcx, [e_hdr]
    call fatal

buffers:
    push rbx
    sub rsp, 32
    ; rows of ROWT (or the context, if shorter), filling the micro-batch
    mov rax, [mdl+MD_T]
    mov ecx, ROWT
    cmp rax, rcx
    cmova rax, rcx
    mov [maxt], rax
    mov [mb+MB_T], rax
    mov rcx, rax
    mov rax, [mdl+MD_M]
    xor edx, edx
    div rcx
    mov [B], rax
    mov [mb+MB_B], rax
    mov dword [mb+MB_FLAGS], 1  ; only MASKBIT targets count
    mov ecx, MAXSEQ * (ROWT + 1) * 2
    call mem_alloc
    mov [rows], rax
    mov ecx, MAXSEQ * 4
    call mem_alloc
    mov [seqlen], rax
    mov ecx, MAXSEQ * 4
    call mem_alloc
    mov [stok], rax
    mov ecx, MAXSEQ * 8
    call mem_alloc
    mov [loss], rax
    mov ecx, MAXSEQ * 4
    call mem_alloc
    mov [ifirst], rax
    mov ecx, MAXSEQ * 4
    call mem_alloc
    mov [icount], rax
    mov ecx, MAXSEQ * 4
    call mem_alloc
    mov [igold], rax
    mov rcx, [mdl+MD_M]
    lea rcx, [rcx*4]
    call mem_alloc
    mov [hloss], rax
    ; a micro-batch of rows, T + 1 tokens each, on both sides. the most rows are
    ; the 64 token ones
    mov rcx, [mdl+MD_M]
    mov rax, rcx
    shr rax, 6
    add rcx, rax
    add rcx, rcx
    mov rbx, rcx
    call mem_alloc
    mov [hmb], rax
    mov rcx, rbx
    call gpu_alloc
    mov [mb+MB_TOK], rax
    xor ebx, ebx
.c:
    mov ecx, MAXROW * 8
    call mem_alloc
    lea rdx, [cstart]
    mov [rdx+rbx*8], rax
    mov ecx, MAXVAL * 16
    call mem_alloc
    lea rdx, [cvals]
    mov [rdx+rbx*8], rax
    inc ebx
    cmp ebx, NCOLS
    jb .c
    ; the parquet reader
    lea rcx, [ar]
    mov rdx, 1 << 32
    call arena_init
    lea rax, [ar]
    mov [col+COL_ARENA], rax
    mov ecx, ZSTD_CTX
    call mem_alloc
    mov [col+COL_ZSTD], rax
    mov rcx, rax
    call zstd_init
    add rsp, 32
    pop rbx
    ret

; rcx = column slot, rdx = column name. every value of the column, grouped by row
load_col:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r12, rcx                ; slot
    mov rsi, rdx
    lea rcx, [pq]
    call pq_leaf
    cmp rax, -1
    je .missing
    mov r13, rax                ; leaf
    imul rax, rax, LF_SIZE
    add rax, [pq+PQ_LEAF]
    mov r14d, [rax+LF_MAXDEF]
    lea rax, [cstart]
    mov r15, [rax+r12*8]        ; row starts
    xor ebx, ebx                ; rows
    xor edi, edi                ; values kept
    mov qword [rgi], 0          ; row group
.rg:
    mov rax, [rgi]
    cmp rax, [pq+PQ_NRG]
    jae .done
    lea rcx, [pq]
    lea rdx, [col]
    mov r8, rax
    mov r9, r13
    call pq_chunk
    xor ecx, ecx                ; entry
    xor r8d, r8d                ; value in this chunk
.e:
    cmp rcx, [col+COL_N]
    jae .nrg
    mov rax, [col+COL_REP]
    test rax, rax
    jz .newrow
    cmp dword [rax+rcx*4], 0
    jne .val
.newrow:
    mov [r15+rbx*8], rdi
    inc rbx
.val:
    mov rax, [col+COL_DEF]
    test rax, rax
    jz .take
    cmp [rax+rcx*4], r14d
    jne .skip
.take:
    ; (ptr, len) pairs
    mov rax, r8
    shl rax, 4
    add rax, [col+COL_VALS]
    movdqu xmm0, [rax]
    lea rdx, [cvals]
    mov rdx, [rdx+r12*8]
    mov rax, rdi
    shl rax, 4
    movdqu [rdx+rax], xmm0
    inc rdi
    inc r8
.skip:
    inc rcx
    jmp .e
.nrg:
    inc qword [rgi]
    jmp .rg
.done:
    mov [r15+rbx*8], rdi
    mov [nrows], rbx
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.missing:
    lea rcx, [e_col]
    call print_z
    mov rcx, rsi
    call fatal

; ecx = column slot, rdx = row, r8 = which value in it. rax = ptr, rdx = len
; (0, 0 if the row has no such value)
value:
    lea rax, [cstart]
    mov rax, [rax+rcx*8]
    mov r9, [rax+rdx*8]
    add r9, r8
    cmp r9, [rax+rdx*8+8]
    jae .none
    lea rax, [cvals]
    mov rax, [rax+rcx*8]
    shl r9, 4
    mov rdx, [rax+r9+8]
    mov rax, [rax+r9]
    ret
.none:
    xor eax, eax
    xor edx, edx
    ret

; ecx = column slot, rdx = row. its number of values
nvalues:
    lea rax, [cstart]
    mov rax, [rax+rcx*8]
    mov r8, [rax+rdx*8+8]
    sub r8, [rax+rdx*8]
    mov rax, r8
    ret

; rsi = task: load its columns, one sequence per choice, run them all, score
run_task:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r15, rsi
    lea rcx, [ar]
    call arena_reset
    lea rcx, [pq]
    mov rdx, [r15+TA_PATH]
    call pq_open
    test eax, eax
    jz .out
    cmp qword [r15+TA_KIND], K_HELLA
    je .hcols
    cmp qword [r15+TA_KIND], K_SCIQ
    je .scols
    xor ecx, ecx
    mov rdx, [r15+TA_Q]
    call load_col
    mov ecx, 1
    lea rdx, [s_text]
    call load_col
    mov ecx, 2
    lea rdx, [s_label]
    call load_col
    mov ecx, 3
    lea rdx, [s_key]
    call load_col
    jmp .build
.hcols:
    xor ecx, ecx
    lea rdx, [s_act]
    call load_col
    mov ecx, 1
    lea rdx, [s_ctxa]
    call load_col
    mov ecx, 2
    lea rdx, [s_ctxb]
    call load_col
    mov ecx, 3
    lea rdx, [s_ends]
    call load_col
    mov ecx, 4
    lea rdx, [s_hlab]
    call load_col
    jmp .build
.scols:
    xor ecx, ecx
    lea rdx, [s_supp]
    call load_col
    mov ecx, 1
    lea rdx, [s_q]
    call load_col
    mov ecx, 2
    lea rdx, [s_corr]
    call load_col
    mov ecx, 3
    lea rdx, [s_d1]
    call load_col
    mov ecx, 4
    lea rdx, [s_d2]
    call load_col
    mov ecx, 5
    lea rdx, [s_d3]
    call load_col
.build:
    xor eax, eax
    mov [nseq], rax
    mov [nitems], rax
    xor ebx, ebx                ; row
.row:
    cmp rbx, [nrows]
    jae .run
    mov qword [plen], 0
    mov qword [nch], 0
    mov qword [cused], 0
    mov qword [gold], -1
    mov rcx, rbx
    cmp qword [r15+TA_KIND], K_HELLA
    je .bh
    cmp qword [r15+TA_KIND], K_SCIQ
    je .bs
    call build_mc               ; r15 = task
    jmp .added
.bh:
    call build_hella
    jmp .added
.bs:
    call build_sciq
.added:
    cmp qword [gold], -1        ; no answer: leave it out
    je .nrow
    call add_item
.nrow:
    inc rbx
    jmp .row
.run:
    call run_all
    call score                  ; r15 = task
    lea rcx, [pq]
    call pq_close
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

; append rdx bytes at rcx to the question
ptext:
    push rsi
    push rdi
    mov rsi, rcx
    lea rdi, [pbuf]
    add rdi, [plen]
    add [plen], rdx
    mov rcx, rdx
    rep movsb
    pop rdi
    pop rsi
    ret

; append a zero terminated literal
plit:
    xor edx, edx
.l:
    cmp byte [rcx+rdx], 0
    je ptext
    inc rdx
    jmp .l

; a choice: rcx = ptr, rdx = len
choice:
    mov rax, [nch]
    cmp rax, MAXCH
    jae .full
    lea r8, [cptr]
    mov [r8+rax*8], rcx
    lea r8, [clen]
    mov [r8+rax*8], rdx
    inc qword [nch]
.full:
    ret

; rcx = row: question + choices with labels, gold is the one labelled answerKey
build_mc:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rbx, rcx
    mov rcx, [r15+TA_PRE]
    call plit
    xor ecx, ecx
    mov rdx, rbx
    xor r8d, r8d
    call value
    mov rcx, rax
    call ptext
    mov rcx, [r15+TA_POST]
    call plit
    mov ecx, 3                  ; the key
    mov rdx, rbx
    xor r8d, r8d
    call value
    mov rsi, rax
    mov rdi, rdx
    xor r12d, r12d
.c:
    mov ecx, 1
    mov rdx, rbx
    mov r8, r12
    call value
    test rax, rax
    jz .done
    mov rcx, rax
    call choice
    mov ecx, 2
    mov rdx, rbx
    mov r8, r12
    call value
    cmp rdx, rdi
    jne .n
    xor ecx, ecx
.cmp:
    cmp rcx, rdi
    jae .is
    mov r8b, [rsi+rcx]
    cmp r8b, [rax+rcx]
    jne .n
    inc rcx
    jmp .cmp
.is:
    mov [gold], r12
.n:
    inc r12
    jmp .c
.done:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = row. "activity: ctx_a Ctx_b" cleaned the way the usual harness does it,
; endings the same, gold from the label
build_hella:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rbx, rcx
    ; the raw context first, into cbuf
    lea rdi, [cbuf]
    xor ecx, ecx
    mov rdx, rbx
    xor r8d, r8d
    call value
    mov rsi, rax
    mov rcx, rdx
    rep movsb
    emit ": "
    mov ecx, 1
    mov rdx, rbx
    xor r8d, r8d
    call value
    mov rsi, rax
    mov rcx, rdx
    rep movsb
    mov byte [rdi], ' '
    inc rdi
    mov ecx, 2
    mov rdx, rbx
    xor r8d, r8d
    call value
    ; python's capitalize: first letter up, the rest down
    mov rsi, rax
    xor ecx, ecx
.cap:
    cmp rcx, rdx
    jae .capd
    mov al, [rsi+rcx]
    test rcx, rcx
    jnz .low
    cmp al, 'a'
    jb .put
    cmp al, 'z'
    ja .put
    sub al, 32
    jmp .put
.low:
    cmp al, 'A'
    jb .put
    cmp al, 'Z'
    ja .put
    add al, 32
.put:
    mov [rdi], al
    inc rdi
    inc rcx
    jmp .cap
.capd:
    lea rcx, [cbuf]
    mov rdx, rdi
    sub rdx, rcx
    mov [cused], rdx
    call clean                  ; into pbuf
    mov rax, [plen]
    add rax, rdx
    mov [plen], rax
    ; label
    mov ecx, 4
    mov rdx, rbx
    xor r8d, r8d
    call value
    test rax, rax
    jz .done
    movzx eax, byte [rax]
    sub eax, '0'
    mov [gold], rax
    xor r12d, r12d
.e:
    mov ecx, 3
    mov rdx, rbx
    mov r8, r12
    call value
    test rax, rax
    jz .done
    mov rcx, rax
    call clean_choice
    inc r12
    jmp .e
.done:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = text, rdx = len: cleaned into pbuf at [plen]. rdx = bytes written
clean:
    push rsi
    push rdi
    mov rsi, rcx
    lea rdi, [pbuf]
    add rdi, [plen]
    call clean_to
    pop rdi
    pop rsi
    ret

; same, but into cbuf, and it becomes a choice
clean_choice:
    push rsi
    push rdi
    push rbx
    sub rsp, 32
    mov rsi, rcx
    lea rdi, [cbuf]
    add rdi, [cused]
    mov rbx, rdi
    call clean_to
    add [cused], rdx
    mov rcx, rbx
    call choice
    add rsp, 32
    pop rbx
    pop rdi
    pop rsi
    ret

; rsi = text, rdx = len, rdi = out. strip, " [title]" -> ". ", drop [..], squeeze
; double spaces. rdx = bytes written
clean_to:
    push rbx
    lea rcx, [rsi+rdx]          ; end
    mov rbx, rdi                ; start
.lead:
    cmp rsi, rcx
    jae .end
    cmp byte [rsi], ' '
    jne .c
    inc rsi
    jmp .lead
.c:
    cmp rsi, rcx
    jae .trim
    mov al, [rsi]
    cmp al, ' '
    jne .br
    lea rax, [rsi+8]
    cmp rax, rcx
    ja .sp
    mov rax, ' [title]'
    cmp [rsi], rax
    jne .sp
    mov word [rdi], '. '
    add rdi, 2
    add rsi, 8
    jmp .c
.sp:
    ; a space after a space goes
    cmp rdi, rbx
    je .skip
    cmp byte [rdi-1], ' '
    je .skip
    mov al, ' '
    jmp .put
.br:
    cmp al, '['
    jne .put
    lea rax, [rsi+1]
.close:
    cmp rax, rcx
    jae .br1
    cmp byte [rax], ']'
    je .cut
    inc rax
    jmp .close
.cut:
    lea rsi, [rax+1]
    jmp .c
.br1:
    mov al, '['
.put:
    mov [rdi], al
    inc rdi
.skip:
    inc rsi
    jmp .c
.trim:
    cmp rdi, rbx
    je .end
    cmp byte [rdi-1], ' '
    jne .end
    dec rdi
    jmp .trim
.end:
    mov rdx, rdi
    sub rdx, rbx
    pop rbx
    ret

; rcx = row: support, then the question. the right answer's place rotates so
; ties can't favour it
build_sciq:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    xor ecx, ecx
    mov rdx, rbx
    xor r8d, r8d
    call value
    test rdx, rdx
    jz .noq
    mov rcx, rax
    call ptext
    lea rcx, [s_apost]          ; just the newline
    mov edx, 1
    call ptext
.noq:
    lea rcx, [s_qpre]
    call plit
    mov ecx, 1
    mov rdx, rbx
    xor r8d, r8d
    call value
    mov rcx, rax
    call ptext
    lea rcx, [s_apost]
    call plit
    mov rax, rbx
    and eax, 3
    mov [gold], rax
    xor edi, edi                ; place
    mov esi, 3                  ; next distractor column
.c:
    cmp rdi, [gold]
    jne .d
    mov ecx, 2
    jmp .g
.d:
    mov ecx, esi
    inc esi
.g:
    mov rdx, rbx
    xor r8d, r8d
    call value
    mov rcx, rax
    call choice
    inc edi
    cmp edi, 4
    jb .c
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; the question and each choice (with a space in front) as one row each:
; bos, question, choice (masked), padding. the question loses its start if too long
add_item:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    ; tokenize the question once
    mov rcx, [tctx]
    lea rdx, [pbuf]
    mov r8, [plen]
    lea r9, [ctoks]
    call tok_encode
    mov [ntk], rax
    mov rax, [nitems]
    mov rdx, [ifirst]
    mov rcx, [nseq]
    mov [rdx+rax*4], ecx
    mov rdx, [icount]
    mov rcx, [nch]
    mov [rdx+rax*4], ecx
    mov rdx, [igold]
    mov rcx, [gold]
    mov [rdx+rax*4], ecx
    inc qword [nitems]
    xor r12d, r12d              ; choice
.c:
    cmp r12, [nch]
    jae .done
    cmp qword [nseq], MAXSEQ
    jae .full
    ; " choice"
    lea rdi, [cbuf+32768]
    mov byte [rdi], ' '
    inc rdi
    lea rax, [cptr]
    mov rsi, [rax+r12*8]
    lea rax, [clen]
    mov rcx, [rax+r12*8]
    mov r13, rcx                ; bytes
    cmp rcx, 8192
    jbe .cl
    mov ecx, 8192
.cl:
    lea r14, [rcx+1]
    rep movsb
    mov rax, [seqlen]
    mov rcx, [nseq]
    test r13, r13
    jnz .nz
    inc r13
.nz:
    mov [rax+rcx*4], r13d
    mov rcx, [tctx]
    lea rdx, [cbuf+32768]
    mov r8, r14
    lea r9, [ctoks+65536]       ; second half of ctoks
    call tok_encode
    mov r13, rax                ; choice tokens
    mov r14, [maxt]
    lea rax, [r14-1]
    cmp r13, rax
    cmova r13, rax
    ; row
    mov rdi, [nseq]
    imul rdi, rdi, (ROWT + 1) * 2
    add rdi, [rows]
    mov word [rdi], TOK_BOS
    add rdi, 2
    ; how much of the question fits: T - e
    mov rcx, r14
    sub rcx, r13
    mov rax, [ntk]
    lea rsi, [ctoks]
    cmp rax, rcx
    jbe .q
    sub rax, rcx
    lea rsi, [rsi+rax*2]
    mov rax, rcx
.q:
    mov r15, rax                ; question tokens used
    mov rcx, rax
    rep movsw
    xor ecx, ecx
.e:
    cmp rcx, r13
    jae .pad
    lea rdx, [ctoks+65536]
    mov ax, [rdx+rcx*2]
    or ax, MASKBIT
    mov [rdi+rcx*2], ax
    inc rcx
    jmp .e
.pad:
    lea rdi, [rdi+r13*2]
    mov rax, [stok]
    mov rcx, [nseq]
    lea edx, [r15d+r13d+1]
    mov [rax+rcx*4], edx
    mov rcx, r14
    sub rcx, r15
    sub rcx, r13
    mov ax, TOK_BOS
    rep stosw
    inc qword [nseq]
    inc r12
    jmp .c
.done:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.full:
    lea rcx, [e_full]
    call fatal

; every sequence through the model, in rows of 64, 128, 256 or 512 tokens, the
; shortest that holds it, as many as fill a micro-batch. loss[s] = its choice's total
run_all:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r15d, 64                ; row length
.bk:
    mov rax, [mdl+MD_T]
    cmp r15, rax
    ja .done
    mov [mb+MB_T], r15
    mov rax, [mdl+MD_M]
    xor edx, edx
    div r15
    mov [B], rax
    mov [mb+MB_B], rax
    xor ebx, ebx                ; next sequence to look at
.batch:
    mov rdi, [hmb]
    xor r12d, r12d              ; rows filled
.fill:
    cmp r12, [B]
    jae .up
    cmp rbx, [nseq]
    jae .tail
    ; T holds T + 1 tokens. each length takes the sequences the one before
    ; couldn't (64 takes all the short ones)
    mov rax, [stok]
    mov eax, [rax+rbx*4]
    lea rcx, [r15+1]
    cmp rax, rcx
    ja .skip
    cmp r15d, 64
    je .take
    mov rcx, r15
    shr rcx, 1
    inc rcx
    cmp rax, rcx
    jbe .skip
.take:
    lea rax, [seqat]
    mov [rax+r12*4], ebx
    imul rsi, rbx, (ROWT + 1) * 2
    add rsi, [rows]
    lea rcx, [r15+1]
    rep movsw
    inc r12
.skip:
    inc rbx
    jmp .fill
.tail:
    test r12, r12
    jz .nextk
    ; unused rows: unmasked bos, no loss
    mov r13, r12
.pad:
    cmp r13, [B]
    jae .up
    lea rcx, [r15+1]
    mov ax, TOK_BOS
    rep stosw
    inc r13
    jmp .pad
.up:
    mov r8, rdi
    sub r8, [hmb]
    mov rcx, [mb+MB_TOK]
    mov rdx, [hmb]
    call gpu_up
    mov rcx, [d_loss]
    xor edx, edx
    mov r8, [mdl+MD_M]
    CU cuMemsetD32
    lea rcx, [mb]
    mov edx, FW_LOSS
    call model_fwd
    mov rcx, [hloss]
    mov rdx, [d_loss]
    mov r8, [mdl+MD_M]
    shl r8, 2
    call gpu_down
    xor r13d, r13d              ; row
.s:
    cmp r13, r12
    jae .batch
    mov rcx, r13
    imul rcx, r15
    mov rsi, [hloss]
    lea rsi, [rsi+rcx*4]
    xorpd xmm0, xmm0
    xor ecx, ecx
.sum:
    cvtss2sd xmm1, [rsi+rcx*4]
    addsd xmm0, xmm1
    inc rcx
    cmp rcx, r15
    jb .sum
    lea rax, [seqat]
    mov eax, [rax+r13*4]
    mov rcx, [loss]
    movsd [rcx+rax*8], xmm0
    inc r13
    jmp .s
.nextk:
    add r15d, r15d
    cmp r15d, ROWT
    jbe .bk
.done:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; r15 = task: accuracy, by total loss and by loss per byte
score:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    xor ebx, ebx                ; item
    xor r12d, r12d              ; right by total
    xor r13d, r13d              ; right per byte
.i:
    cmp rbx, [nitems]
    jae .print
    mov rax, [ifirst]
    mov esi, [rax+rbx*4]        ; first sequence
    mov rax, [icount]
    mov edi, [rax+rbx*4]        ; choices
    xor ecx, ecx                ; choice
    xor r8d, r8d                ; best by total
    xor r9d, r9d                ; best per byte
.c:
    cmp ecx, edi
    jae .judge
    lea eax, [rsi+rcx]
    mov rdx, [loss]
    movsd xmm0, [rdx+rax*8]
    mov rdx, [seqlen]
    cvtsi2sd xmm1, dword [rdx+rax*4]
    movapd xmm3, xmm0
    divsd xmm3, xmm1            ; per byte
    test ecx, ecx
    jz .take
    comisd xmm2, xmm0
    jbe .nt
    movapd xmm2, xmm0
    mov r8d, ecx
.nt:
    comisd xmm4, xmm3
    jbe .nc
    movapd xmm4, xmm3
    mov r9d, ecx
    jmp .nc
.take:
    movapd xmm2, xmm0
    movapd xmm4, xmm3
.nc:
    inc ecx
    jmp .c
.judge:
    mov rax, [igold]
    mov eax, [rax+rbx*4]
    cmp eax, r8d
    jne .nr
    inc r12
.nr:
    cmp eax, r9d
    jne .ni
    inc r13
.ni:
    inc rbx
    jmp .i
.print:
    say "  "
    mov rcx, [r15+TA_NAME]
    call print_z
    say ": "
    mov rcx, [nitems]
    call print_dec
    say " items, acc "
    cvtsi2sd xmm0, r12
    mulsd xmm0, [c_100]
    cvtsi2sd xmm1, qword [nitems]
    divsd xmm0, xmm1
    mov edx, 2
    call print_fixed
    say "%, acc_norm "
    cvtsi2sd xmm0, r13
    mulsd xmm0, [c_100]
    cvtsi2sd xmm1, qword [nitems]
    divsd xmm0, xmm1
    mov edx, 2
    call print_fixed
    say "%", 13, 10
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
