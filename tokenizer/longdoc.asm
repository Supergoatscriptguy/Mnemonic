; longdoc [val.tok full.tok trunc.tok [docs [long short]]]
; the long context test. val documents of at least long (4096) tokens, cut to their
; first long (bos included), with the tokens past short (2048) as the targets (MASKBIT,
; like chat files):
;   full.tok    rows of long, every target sees the whole prefix
;   trunc.tok   the same targets in short token windows 256 apart, each window's last
;               256 being targets, so a target sees short-256..short-1 tokens back
; score both with bin\train <preset> init=... eval=1 val=<file> val_ctx= val_rows=
; (val_rows as printed at the end, the same targets either way)
; uses: tokenizer\tok tokenizer\pretok
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"

extern ExitProcess

STRIDE equ 256

section .rdata
d_val    db "datasets\fineweb\val_clean.tok", 0
d_full   db "datasets\fineweb\long4096.tok", 0
d_trunc  db "datasets\fineweb\long2048.tok", 0
e_open   db "can't read the val file", 0
e_none   db "no documents that long", 0
e_short  db "shorter than its header says: ", 0
e_write  db "couldn't write", 0
e_lens   db "long and short have to be multiples of 256, long the bigger", 0

section .bss
alignb 8
p_val    resq 1
p_full   resq 1
p_trunc  resq 1
want     resq 1
vtok     resq 1                 ; tokens
vn       resq 1
full     resq 1                 ; output buffers, header first
trunc    resq 1
ndocs    resq 1                 ; taken
ltok     resq 1                 ; row length of the full file
stok     resq 1                 ; and of the windows
nwin     resq 1                 ; windows per doc
hdr      resb TF_SIZE

section .text

global start
start:
    sub rsp, 40
    call lib_init
    lea rax, [d_val]
    mov [p_val], rax
    lea rax, [d_full]
    mov [p_full], rax
    lea rax, [d_trunc]
    mov [p_trunc], rax
    mov qword [want], 200
    mov qword [ltok], 4096
    mov qword [stok], 2048
    cmp qword [argc], 4
    jb .args
    mov rax, [argv+8]
    mov [p_val], rax
    mov rax, [argv+16]
    mov [p_full], rax
    mov rax, [argv+24]
    mov [p_trunc], rax
    cmp qword [argc], 5
    jb .args
    mov rcx, [argv+32]
    call parse_int
    mov [want], rax
    cmp qword [argc], 7
    jb .args
    mov rcx, [argv+40]
    call parse_int
    mov [ltok], rax
    mov rcx, [argv+48]
    call parse_int
    mov [stok], rax
.args:
    mov rax, [ltok]
    or rax, [stok]
    test rax, STRIDE - 1
    jnz .lens
    mov rax, [ltok]
    sub rax, [stok]
    jbe .lens
    cmp qword [stok], STRIDE
    jb .lens
    xor edx, edx
    mov ecx, STRIDE
    div rcx
    mov [nwin], rax
    mov rcx, [p_val]
    call file_map
    test rax, rax
    jz .bad
    cmp rdx, TF_SIZE
    jb .bad
    mov rcx, TF_MAGIC_V
    cmp [rax+TF_MAGIC], rcx
    jne .bad
    sub rdx, TF_SIZE
    shr rdx, 1
    cmp [rax+TF_NTOK], rdx
    ja .short                   ; or collect runs off the mapping
    mov rcx, [rax+TF_NTOK]
    mov [vn], rcx
    ; keep the header, the flags say chat so only MASKBIT tokens count
    mov rsi, rax
    lea rdi, [hdr]
    mov ecx, TF_SIZE
    rep movsb
    add rax, TF_SIZE
    mov [vtok], rax
    mov qword [hdr+TF_FLAGS], 1
    mov qword [hdr+TF_BLOCK], 0

    ; room for every wanted doc, plus one bos at the end
    mov rcx, [want]
    imul rcx, [ltok]
    add rcx, rcx
    add rcx, TF_SIZE + 2
    call mem_alloc
    mov [full], rax
    mov rcx, [want]
    imul rcx, [nwin]
    imul rcx, [stok]
    add rcx, rcx
    add rcx, TF_SIZE + 2
    call mem_alloc
    mov [trunc], rax
    call collect
    cmp qword [ndocs], 0
    jne .some
    lea rcx, [e_none]
    call fatal
.some:
    ; full: its rows are the docs
    mov rcx, [full]
    mov rdx, [p_full]
    mov r8, [ndocs]
    imul r8, [ltok]
    call emit_file
    mov rcx, [trunc]
    mov rdx, [p_trunc]
    mov r8, [ndocs]
    imul r8, [nwin]
    imul r8, [stok]
    call emit_file
    mov rcx, [ndocs]
    call print_dec
    say " documents. score them with val_ctx="
    mov rcx, [ltok]
    call print_dec
    say " val_rows="
    mov rcx, [ndocs]
    call print_dec
    say " and val_ctx="
    mov rcx, [stok]
    call print_dec
    say " val_rows="
    mov rcx, [ndocs]
    imul rcx, [nwin]
    call print_dec
    say 13, 10
    xor ecx, ecx
    call ExitProcess
.bad:
    lea rcx, [e_open]
    call fatal
.lens:
    lea rcx, [e_lens]
    call fatal
.short:
    lea rcx, [e_short]
    call print_z
    mov rcx, [p_val]
    call fatal

; the first `want` docs of at least ltok tokens (bos included) into both buffers
collect:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    mov rbx, [vtok]
    xor r12d, r12d              ; token
    xor r13d, r13d              ; docs taken
.next:
    cmp r13, [want]
    jae .done
    cmp r12, [vn]
    jae .done
    ; the doc runs from its bos at r12 to the next one
    mov r14, r12
.len:
    inc r14
    cmp r14, [vn]
    jae .have
    cmp word [rbx+r14*2], TOK_BOS
    jne .len
.have:
    mov rax, r14
    sub rax, r12
    cmp rax, [ltok]
    jb .skip
    ; full block: tokens [0, ltok) of the doc, past stok masked
    mov rdi, r13
    imul rdi, [ltok]
    add rdi, rdi
    add rdi, [full]
    add rdi, TF_SIZE
    lea rsi, [rbx+r12*2]
    mov rcx, [ltok]
    rep movsw
    mov rdi, r13
    imul rdi, [ltok]
    add rdi, rdi
    add rdi, [full]
    add rdi, TF_SIZE
    mov rcx, [stok]
.m:
    or word [rdi+rcx*2], MASKBIT
    inc rcx
    cmp rcx, [ltok]
    jb .m
    ; the windows: [STRIDE (k+1), STRIDE (k+1) + stok), last STRIDE masked
    xor r8d, r8d                ; k
.w:
    mov rax, r13
    imul rax, [nwin]
    add rax, r8
    imul rax, [stok]
    add rax, rax
    add rax, [trunc]
    add rax, TF_SIZE
    mov rdi, rax
    lea rax, [r8+1]
    imul rax, rax, STRIDE
    add rax, r12
    lea rsi, [rbx+rax*2]
    mov rcx, [stok]
    rep movsw
    sub rdi, STRIDE * 2
    xor ecx, ecx
.wm:
    or word [rdi+rcx*2], MASKBIT
    inc ecx
    cmp ecx, STRIDE
    jb .wm
    inc r8d
    cmp r8, [nwin]
    jb .w
    inc r13
.skip:
    mov r12, r14
    jmp .next
.done:
    mov [ndocs], r13
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = buffer, rdx = path, r8 = tokens. the header and a last bos go around them
emit_file:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov rsi, r8
    mov word [rcx+r8*2+TF_SIZE], TOK_BOS
    inc rsi
    mov rdi, rcx
    lea rax, [hdr]
    push rsi
    push rdi
    mov rsi, rax
    mov ecx, TF_SIZE
    rep movsb
    pop rdi
    pop rsi
    mov [rbx+TF_NTOK], rsi
    mov rax, [ndocs]
    mov [rbx+TF_NDOCS], rax
    mov rcx, rdx
    call file_create
    cmp rax, -1
    je .bad
    mov rdi, rax
    mov rcx, rax
    mov rdx, rbx
    lea r8, [rsi*2+TF_SIZE]
    call file_write
    test eax, eax
    jz .bad
    mov rcx, rdi
    call file_close
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call fatal
