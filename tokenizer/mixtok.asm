; mixtok <out prefix> <tokens> <weight> <pattern> [<weight> <pattern> ...]
; one training stream out of several .tok sources, document by document, each source
; taking its share of the tokens by weight, and every document only once (by hash of
; its tokens). weight 0 means: never emit these (e.g. the val shard). the output goes
; in pieces of 256M tokens: <prefix>_000.tok, _001, ... all sources have to be from
; one tokenizer
;   bin\mixtok datasets\mix\a 850e6 0 datasets\fineweb\shard_01822.tok
;       60 datasets\fineweb\shard_000*.tok 40 datasets\dclm\*.tok
; uses: tokenizer\tok tokenizer\pretok
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"

extern ExitProcess

MAXSRC equ 16
MAXF   equ 2048
CHUNK  equ 1 << 28              ; tokens per output file
SLOTS  equ 1 << 25              ; document hashes, ~20M docs fit
FULL   equ SLOTS / 8 * 7

FNV_BASIS equ 0xcbf29ce484222325
FNV_PRIME equ 0x100000001b3

; a source
SR_WEIGHT equ 0                 ; f64
SR_NAMES  equ 8                 ; pointer array
SR_NFILES equ 16
SR_FILE   equ 24                ; next file to open
SR_BASE   equ 32                ; mapped file, 0 = none
SR_POS    equ 40                ; next token
SR_END    equ 48
SR_TOKENS equ 56                ; emitted
SR_DOCS   equ 64
SR_DUPS   equ 72
SR_SIZE   equ 80

section .rdata
usage   db "usage: mixtok <out prefix> <tokens> <weight> <pattern> [...]", 13, 10, 0
e_src   db "no files match ", 0
e_tok   db "not a .tok file: ", 0
e_short db "shorter than its header says: ", 0
e_full  db "more documents than the hash set holds", 0
e_write db "couldn't write", 0
e_there db "there's already output under that prefix, delete it or pick another", 0
e_mixed db "those two sources are from different tokenizers, one stream has to come from one", 0
s_and   db " and ", 0
d_tok   db "datasets\tokenizer.bin", 0
s_ext   db ".tok", 0
s_first db "_000.tok", 0

section .bss
alignb 8
srcs    resb SR_SIZE * MAXSRC
nsrc    resq 1
target  resq 1
total   resq 1                  ; tokens emitted
set     resq 1                  ; SLOTS u64
nset    resq 1
obuf    resq 1                  ; header + CHUNK tokens
nout    resq 1                  ; tokens in it
ndocsc  resq 1                  ; docs in it
piece   resq 1
hdr     resb TF_SIZE
path    resb 1024
mark    resq 1                  ; the sources' tokenizer

section .text

global start
start:
    sub rsp, 40
    call lib_init
    cmp qword [argc], 5
    jae .go
    lea rcx, [usage]
    call print_z
    mov ecx, 1
    call ExitProcess
.go:
    ; old pieces with higher numbers would stay behind and get trained on too
    lea rcx, [path]
    mov rdx, [argv+8]
    call fmt_str
    mov rcx, rax
    lea rdx, [s_first]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [path]
    call file_exists
    test eax, eax
    jz .clear
    lea rcx, [e_there]
    call fatal
.clear:
    mov rcx, [argv+16]
    call parse_float
    cvtsd2si rax, xmm0
    mov [target], rax
    mov ecx, SLOTS * 8
    call mem_alloc
    mov [set], rax
    mov ecx, CHUNK * 2 + TF_SIZE + 4
    call mem_alloc
    mov [obuf], rax
    call open_sources
    call marks
    call excludes
    call mix
    call finish_piece
    call report
    xor ecx, ecx
    call ExitProcess

open_sources:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ebx, 3                  ; argv index of the next weight
.s:
    lea rax, [rbx+1]
    cmp rax, [argc]
    jae .done
    cmp qword [nsrc], MAXSRC
    jae .done
    imul rsi, [nsrc], SR_SIZE
    lea rax, [srcs]
    add rsi, rax
    lea rax, [argv]
    mov rcx, [rax+rbx*8]
    call parse_float
    movsd [rsi+SR_WEIGHT], xmm0
    mov ecx, MAXF * 300
    call mem_alloc
    mov rdi, rax
    lea rax, [argv]
    mov rcx, [rax+rbx*8+8]
    mov rdx, rdi
    mov r8d, MAXF * 300
    call file_find
    test rax, rax
    jz .none
    mov [rsi+SR_NFILES], rax
    mov [rsi+SR_NAMES], rdx
    inc qword [nsrc]
    add ebx, 2
    jmp .s
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.none:
    lea rcx, [e_src]
    call print_z
    lea rax, [argv]
    mov rcx, [rax+rbx*8+8]
    call fatal

; every file's tokenizer mark, before anything gets written. ids from two
; tokenizers in one stream would be garbage, and an excluded source hashed in other
; ids wouldn't exclude a thing. a file with no mark is datasets\tokenizer.bin's
; (like bin\train reads it). files that aren't .tok are next_file's to complain about
marks:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 112                ; [rsp+32] = a header
    xor r13d, r13d              ; tokenizer.bin's hash, 0 if it can't be read
    lea rcx, [d_tok]
    call file_map
    test rax, rax
    jz .def
    cmp rdx, TKH_SIZE
    jb .unmap
    mov r13, [rax+TKH_HASH]
.unmap:
    mov rcx, rax
    call file_unmap
.def:
    xor r14d, r14d              ; the first file's name, 0 = none yet
    xor ebx, ebx                ; source
.s:
    cmp rbx, [nsrc]
    jae .done
    imul rsi, rbx, SR_SIZE
    lea rax, [srcs]
    add rsi, rax
    xor edi, edi                ; file
.f:
    cmp rdi, [rsi+SR_NFILES]
    jae .ns
    mov rcx, [rsi+SR_NAMES]
    mov r12, [rcx+rdi*8]
    inc rdi
    mov rcx, r12
    call file_open
    cmp rax, -1
    je .f
    mov r15, rax
    mov rcx, rax
    lea rdx, [rsp+32]
    mov r8d, TF_SIZE
    call file_read
    mov [rsp+96], rax
    mov rcx, r15
    call file_close
    cmp qword [rsp+96], TF_SIZE
    jne .f
    mov rax, TF_MAGIC_V
    cmp [rsp+32+TF_MAGIC], rax
    jne .f
    mov rax, [rsp+32+TF_HASH]
    test rax, rax
    jnz .has
    mov rax, r13
.has:
    test r14, r14
    jnz .cmp
    mov r14, r12
    mov [mark], rax
    jmp .f
.cmp:
    cmp rax, [mark]
    je .f
    mov rcx, r14
    call print_z
    lea rcx, [s_and]
    call print_z
    mov rcx, r12
    call print_z
    say 13, 10
    lea rcx, [e_mixed]
    call fatal
.ns:
    inc rbx
    jmp .s
.done:
    add rsp, 112
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rsi = source. maps its next file. eax = 0 when there are none left
next_file:
    push rbx
    sub rsp, 32
    mov rcx, [rsi+SR_BASE]
    test rcx, rcx
    jz .open
    call file_unmap
    mov qword [rsi+SR_BASE], 0
.open:
    mov rax, [rsi+SR_FILE]
    cmp rax, [rsi+SR_NFILES]
    jae .none
    mov rcx, [rsi+SR_NAMES]
    mov rbx, [rcx+rax*8]
    inc qword [rsi+SR_FILE]
    mov rcx, rbx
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
    ja .short                   ; or next_doc runs off the mapping
    mov [rsi+SR_BASE], rax
    ; the output takes its header from the first file opened
    cmp qword [hdr+TF_MAGIC], 0
    jne .hdr
    mov rdx, rax
    lea r8, [hdr]
    mov ecx, TF_SIZE / 8
.h:
    mov r9, [rdx+rcx*8-8]
    mov [r8+rcx*8-8], r9
    dec ecx
    jnz .h
.hdr:
    lea rcx, [rax+TF_SIZE]
    mov [rsi+SR_POS], rcx
    mov rdx, [rax+TF_NTOK]
    lea rcx, [rcx+rdx*2]
    mov [rsi+SR_END], rcx
    mov eax, 1
    add rsp, 32
    pop rbx
    ret
.none:
    xor eax, eax
    add rsp, 32
    pop rbx
    ret
.bad:
    lea rcx, [e_tok]
    call print_z
    mov rcx, rbx
    call fatal
.short:
    lea rcx, [e_short]
    call print_z
    mov rcx, rbx
    call fatal

; rsi = source. the next doc: r8 = its first token, r9 = its length (without the
; bos). eax = 0 when the source is used up
next_doc:
    sub rsp, 40
.again:
    cmp qword [rsi+SR_BASE], 0
    jz .file
    mov rax, [rsi+SR_POS]
    cmp rax, [rsi+SR_END]
    jae .file
    ; skip to the bos (only the first doc of a file starts mid-something)
    cmp word [rax], TOK_BOS
    je .at
    add rax, 2
    mov [rsi+SR_POS], rax
    jmp .again
.at:
    add rax, 2
    mov r8, rax
.len:
    cmp rax, [rsi+SR_END]
    jae .end
    cmp word [rax], TOK_BOS
    je .end
    add rax, 2
    jmp .len
.end:
    mov [rsi+SR_POS], rax
    mov r9, rax
    sub r9, r8
    shr r9, 1
    mov eax, 1
    add rsp, 40
    ret
.file:
    call next_file
    test eax, eax
    jnz .again
    add rsp, 40
    ret

; r8 = tokens, r9 = how many. rax = their hash, never 0
hash:
    mov rax, FNV_BASIS
    mov r10, FNV_PRIME
    xor edx, edx
    test r9, r9
    jz .fin
.l:
    movzx r11d, word [r8+rdx*2]
    xor rax, r11
    imul rax, r10
    inc rdx
    cmp rdx, r9
    jb .l
.fin:
    mov rdx, rax
    shr rdx, 32
    xor rax, rdx
    mov rdx, 0xd6e8feb86659fd93
    imul rax, rdx
    mov rdx, rax
    shr rdx, 32
    xor rax, rdx
    jnz .ok
    inc eax
.ok:
    ret

; rax = hash. CF = 1 if it was already there, else it goes in
seen:
    mov rdx, [set]
    mov rcx, rax
    and ecx, SLOTS - 1
.p:
    mov r10, [rdx+rcx*8]
    test r10, r10
    jz .new
    cmp r10, rax
    je .dup
    inc ecx
    and ecx, SLOTS - 1
    jmp .p
.new:
    mov [rdx+rcx*8], rax
    inc qword [nset]
    cmp qword [nset], FULL
    jae .full
    clc
    ret
.dup:
    stc
    ret
.full:
    lea rcx, [e_full]
    call fatal

; every doc of the weight 0 sources goes in the set first
excludes:
    push rbx
    push rsi
    sub rsp, 40
    xor ebx, ebx
.s:
    cmp rbx, [nsrc]
    jae .done
    imul rsi, rbx, SR_SIZE
    lea rax, [srcs]
    add rsi, rax
    inc rbx
    xorpd xmm0, xmm0
    ucomisd xmm0, [rsi+SR_WEIGHT]
    jne .s
.d:
    call next_doc
    test eax, eax
    jz .s
    call hash
    call seen
    inc qword [rsi+SR_DOCS]
    jmp .d
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; take docs from whichever source is furthest behind its share
mix:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
.pick:
    mov rax, [total]
    cmp rax, [target]
    jae .done
    xor ebx, ebx
    xor edi, edi                ; best source
    mov rsi, 0x7ff0000000000000
    movq xmm2, rsi              ; its tokens / weight
.s:
    cmp rbx, [nsrc]
    jae .got
    imul rsi, rbx, SR_SIZE
    lea rax, [srcs]
    add rsi, rax
    inc rbx
    movsd xmm1, [rsi+SR_WEIGHT]
    xorpd xmm0, xmm0
    comisd xmm1, xmm0
    jbe .s                      ; excluded or used up (weight <= 0)
    cvtsi2sd xmm0, qword [rsi+SR_TOKENS]
    divsd xmm0, xmm1
    comisd xmm2, xmm0
    jbe .s
    movapd xmm2, xmm0
    mov rdi, rsi
    jmp .s
.got:
    test rdi, rdi
    jz .done                    ; every source used up
    mov rsi, rdi
    call next_doc
    test eax, eax
    jnz .have
    mov rax, -1
    cvtsi2sd xmm0, rax
    movsd [rsi+SR_WEIGHT], xmm0
    jmp .pick
.have:
    mov r12, r8
    mov r13, r9
    call hash
    call seen
    jc .dup
    ; bos + doc into the piece, a full piece goes to disk first
    mov rax, [nout]
    lea rax, [rax+r13+1]
    cmp rax, CHUNK
    jbe .fits
    call finish_piece
    cmp r13, CHUNK - 1
    ja .pick                    ; longer than a whole piece: skip it
.fits:
    mov rdi, [obuf]
    mov rax, [nout]
    lea rdi, [rdi+rax*2+TF_SIZE]
    mov word [rdi], TOK_BOS
    add rdi, 2
    mov r8, rsi
    mov rsi, r12
    mov rcx, r13
    rep movsw
    mov rsi, r8
    lea rax, [r13+1]
    add [nout], rax
    add [total], rax
    add [rsi+SR_TOKENS], rax
    inc qword [rsi+SR_DOCS]
    inc qword [ndocsc]
    jmp .pick
.dup:
    inc qword [rsi+SR_DUPS]
    jmp .pick
.done:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; writes what's in the piece as <prefix>_NNN.tok
finish_piece:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    cmp qword [nout], 0
    je .done
    mov rbx, [obuf]
    lea rsi, [hdr]
    mov rdi, rbx
    mov ecx, TF_SIZE
    rep movsb
    mov qword [rbx+TF_FLAGS], 0
    mov qword [rbx+TF_BLOCK], 0
    mov rax, [nout]
    mov [rbx+TF_NTOK], rax
    mov rax, [ndocsc]
    mov [rbx+TF_NDOCS], rax
    lea rcx, [path]
    mov rdx, [argv+8]
    call fmt_str
    mov byte [rax], '_'
    lea rcx, [rax+1]
    mov rdx, [piece]
    mov r8d, 3
    call fmt_dec0
    mov rcx, rax
    lea rdx, [s_ext]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [path]
    call file_create
    cmp rax, -1
    je .bad
    mov rsi, rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, [nout]
    lea r8, [r8*2+TF_SIZE]
    call file_write
    test eax, eax
    jz .bad
    mov rcx, rsi
    call file_close
    say "  wrote "
    lea rcx, [path]
    call print_z
    say 13, 10
    inc qword [piece]
    mov qword [nout], 0
    mov qword [ndocsc], 0
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call fatal

report:
    push rbx
    push rsi
    sub rsp, 40
    xor ebx, ebx
.s:
    cmp rbx, [nsrc]
    jae .done
    imul rsi, rbx, SR_SIZE
    lea rax, [srcs]
    add rsi, rax
    say "  "
    mov rcx, rbx
    shl rcx, 4
    lea rax, [argv]
    mov rcx, [rax+rcx+32]       ; its pattern
    call print_z
    say ": "
    mov rcx, [rsi+SR_DOCS]
    call print_dec
    say " docs, "
    mov rcx, [rsi+SR_TOKENS]
    call print_dec
    say " tokens, "
    mov rcx, [rsi+SR_DUPS]
    call print_dec
    say " repeats skipped", 13, 10
    inc rbx
    jmp .s
.done:
    say "  total "
    mov rcx, [total]
    call print_dec
    say " tokens", 13, 10
    add rsp, 40
    pop rsi
    pop rbx
    ret
