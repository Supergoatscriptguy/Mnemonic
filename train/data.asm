; training data: every .tok file matching a pattern, in name order, read front to
; back. a row is T+1 tokens (the last one is only a target) and the next row starts
; on that last token, so every token is a target exactly once. rows never cross
; files, the few tokens left at a file's end get skipped. after the last file it
; wraps around. (file, offset) is the whole state, a checkpoint saves just that.
; rowpack's files (TF_DISJ) are different: their rows share nothing, T+1 apart
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "train/train.inc"

extern PrefetchVirtualMemory, GetFileInformationByHandle

MAXF   equ 4096
PCHUNK equ 8 << 20              ; prefetch 8M tokens (16 MB) at a time

section .rdata
e_none   db "no .tok files match the data pattern", 0
e_tok    db "not a .tok file for this vocab: ", 0
e_mixed  db "those two data files are from different tokenizers, a data set has to come from one", 0
e_valtok db "the val file and the training data are from different tokenizers, the loss would mean nothing", 0
s_and    db " and ", 0
d_tok    db "datasets\tokenizer.bin", 0
e_short  db "the val file is too short for val_batches", 0
e_block  db "packed for a different ctx: ", 0
e_cut    db "the file is shorter than its header says (cut short?): ", 0
e_part   db "rowpack didn't finish this set, delete it and pack again: ", 0

section .bss
alignb 8
global ld_nfiles, ld_file, ld_off, ld_chat, ld_ctx, ld_hash, ld_sample
ld_nfiles resq 1
ld_file   resq 1                ; file the next row comes from
ld_off    resq 1                ; and its first token
ld_chat   resq 1                ; 1 = chat files, MASKBIT marks the targets
ld_ctx    resq 1                ; the model's ctx, packed files have to match
ld_hash   resq 1                ; the tokenizer that made the data, for the checkpoint
ld_sample resq 1                ; nonzero = gen=, nothing gets read so anything goes
disj      resq 1                ; 1 = the mapped file has TF_DISJ
vchat     resq 1
keepctx   resq 1
names     resq MAXF
base      resq 1                ; mapped file, 0 = none
mapped    resq 1                ; which one
ntok      resq 1
pref      resq 1                ; prefetched up to here (tokens)
range     resq 2                ; for PrefetchVirtualMemory
vinfo     resb 64               ; BY_HANDLE_FILE_INFORMATION of the file left out
finfo     resb 64               ; and of the one being looked at

section .text

; rcx = pattern, rdx = a path to leave out (the val file), or 0
global ld_init
ld_init:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rsi, rcx
    mov rdi, rdx
    test rdx, rdx
    jz .find
    mov rcx, rdx
    lea rdx, [vinfo]
    call file_id
    test eax, eax
    jnz .find
    xor edi, edi                ; no such file, nothing to leave out (ld_val will say)
.find:
    mov ecx, MAXF * 300
    call mem_alloc
    mov rcx, rsi
    mov rdx, rax
    mov r8d, MAXF * 300
    call file_find
    ; keep the pointers, minus the excluded one. by the file itself, not its
    ; spelling: case, slashes, relative or absolute all name the same one
    xor ebx, ebx
    xor r13d, r13d
    mov r12, rdx
    mov rsi, rax
.f:
    cmp r13, rsi
    jae .fd
    test rdi, rdi
    jz .keep
    mov rcx, [r12+r13*8]
    lea rdx, [finfo]
    call file_id
    test eax, eax
    jz .keep
    mov eax, [finfo+28]         ; volume serial
    cmp eax, [vinfo+28]
    jne .keep
    mov rax, [finfo+44]         ; file index
    cmp rax, [vinfo+44]
    je .skip
.keep:
    cmp rbx, MAXF
    jae .skip
    mov rax, [r12+r13*8]
    lea r10, [names]
    mov [r10+rbx*8], rax
    inc rbx
.skip:
    inc r13
    jmp .f
.fd:
    mov [ld_nfiles], rbx
    test rbx, rbx
    jnz .have
    lea rcx, [e_none]
    call fatal
.have:
    ; every header gets checked now, not hours in when the reader gets there.
    ; one tokenizer for all of them (r12: the first one's)
    mov qword [mapped], -1
    xor esi, esi
.check:
    mov rcx, rsi
    call use
    mov rax, [ld_hash]
    test rsi, rsi
    jnz .cmp
    mov r12, rax
.cmp:
    cmp rax, r12
    je .same
    cmp qword [ld_sample], 0
    je .mixed
.same:
    inc rsi
    cmp rsi, rbx
    jb .check
    xor eax, eax
    mov [ld_file], rax
    mov [ld_off], rax
    mov qword [mapped], -1
    xor ecx, ecx
    call use
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.mixed:
    mov rcx, [names]
    call print_z
    lea rcx, [s_and]
    call print_z
    lea rax, [names]
    mov rcx, [rax+rsi*8]
    call print_z
    lea rcx, [e_mixed]
    call fatal

; rax = datasets\tokenizer.bin's hash, 0 if it can't be read
def_hash:
    sub rsp, 56
    mov qword [rsp+32], 0
    lea rcx, [d_tok]
    call file_map
    test rax, rax
    jz .done
    cmp rdx, TKH_SIZE
    jb .unmap
    mov rdx, [rax+TKH_HASH]
    mov [rsp+32], rdx
.unmap:
    mov rcx, rax
    call file_unmap
.done:
    mov rax, [rsp+32]
    add rsp, 56
    ret

; rcx = path, rdx = 52 bytes for what windows knows about it. eax = 0 if it can't
; be opened
file_id:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rdx
    call file_open
    cmp rax, -1
    je .no
    mov rbx, rax
    mov rcx, rax
    mov rdx, rsi
    call GetFileInformationByHandle
    mov esi, eax
    mov rcx, rbx
    call file_close
    mov eax, esi
    jmp .out
.no:
    xor eax, eax
.out:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = file index. maps it (unmapping the last one) and checks its header
use:
    push rbx
    sub rsp, 32
    cmp rcx, [mapped]
    je .done
    mov rbx, rcx
    mov rcx, [base]
    test rcx, rcx
    jz .map
    call file_unmap
.map:
    lea rax, [names]
    mov rcx, [rax+rbx*8]
    call mapfile
    mov [mapped], rbx
    mov qword [pref], 0
.done:
    add rsp, 32
    pop rbx
    ret

; rcx = path. maps it into base/ntok/ld_chat, dies unless it's a .tok for our vocab
mapfile:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    call file_map
    test rax, rax
    jz .bad
    cmp rdx, TF_SIZE
    jb .bad
    mov [base], rax
    mov rcx, TF_MAGIC_V
    cmp [rax+TF_MAGIC], rcx
    jne .bad
    cmp qword [rax+TF_VOCAB], VOCAB
    jne .bad
    mov rcx, [rax+TF_HASH]
    mov [ld_hash], rcx
    mov rcx, [rax+TF_NTOK]
    mov [ntok], rcx
    sub rdx, TF_SIZE
    shr rdx, 1
    cmp rcx, rdx
    ja .cut
    mov rcx, [rax+TF_FLAGS]
    test ecx, TF_PART
    jnz .part
    mov edx, ecx
    and ecx, 1
    mov [ld_chat], rcx
    and edx, TF_DISJ
    shr edx, 1
    mov [disj], rdx
    ; packed files are blocks of one ctx, rows only line up with the same one
    mov rcx, [rax+TF_BLOCK]
    test rcx, rcx
    jnz .sized
    test edx, edx
    jz .ok
.sized:
    cmp rcx, [ld_ctx]
    jne .block
.ok:
    ; an old file that doesn't say is datasets\tokenizer.bin's
    cmp qword [ld_hash], 0
    jne .hashed
    call def_hash
    mov [ld_hash], rax
.hashed:
    add rsp, 32
    pop rbx
    ret
.part:
    lea rcx, [e_part]
    call print_z
    mov rcx, rbx
    call fatal
.cut:
    lea rcx, [e_cut]
    call print_z
    mov rcx, rbx
    call fatal
.block:
    lea rcx, [e_block]
    call print_z
    mov rcx, rbx
    call fatal
.bad:
    lea rcx, [e_tok]
    call print_z
    mov rcx, rbx
    call fatal

; rcx = dst (u16), rdx = rows, r8 = T. the next rows, T+1 tokens each
global ld_rows
ld_rows:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48
    mov rdi, rcx
    mov r12, rdx
    mov r13, r8
.row:
    test r12, r12
    jz .done
    mov rcx, [ld_file]
    call use
    mov rax, [ld_off]
    cmp qword [disj], 0
    je .at
    ; a resume onto a changed file list can land mid row, go on to the next one
    add rax, r13
    xor edx, edx
    lea rcx, [r13+1]
    div rcx
    mul rcx
    mov [ld_off], rax
.at:
    lea rcx, [rax+r13+1]
    cmp rcx, [ntok]
    jbe .fits
    ; not enough left in this file: next one, from the start
    mov rax, [ld_file]
    inc rax
    xor edx, edx
    div qword [ld_nfiles]
    mov [ld_file], rdx
    mov qword [ld_off], 0
    jmp .row
.fits:
    ; keep the os reading ahead of us, a chunk at a time
    mov rax, [pref]
    sub rax, PCHUNK / 2
    cmp rcx, rax
    jl .copy
    mov rax, [pref]
    mov rdx, [base]
    lea rdx, [rdx+rax*2+TF_SIZE]
    mov [range], rdx
    mov rdx, [ntok]
    sub rdx, rax
    jbe .copy
    mov r8d, PCHUNK
    cmp rdx, r8
    cmova rdx, r8
    add [pref], rdx
    shl rdx, 1
    mov [range+8], rdx
    mov rcx, -1                 ; GetCurrentProcess
    mov edx, 1
    lea r8, [range]
    xor r9d, r9d
    call PrefetchVirtualMemory
.copy:
    mov rsi, [base]
    mov rax, [ld_off]
    lea rsi, [rsi+rax*2+TF_SIZE]
    lea rcx, [r13*2+2]
    rep movsb
    mov rax, [disj]
    add rax, r13
    add [ld_off], rax
    dec r12
    jmp .row
.done:
    add rsp, 48
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = path, rdx = dst, r8 = rows, r9 = T. the first rows of a file (validation),
; without touching the training position. rax = 1 if it's chat data
global ld_val
ld_val:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rbx, rcx
    mov rdi, rdx
    mov r12, r8
    mov r13, r9
    mov rcx, [base]
    test rcx, rcx
    jz .map
    call file_unmap
    mov qword [base], 0
    mov qword [mapped], -1
.map:
    ; a packed val file has to match its own rows, which val_ctx can make shorter
    mov rax, [ld_ctx]
    mov [keepctx], rax
    mov [ld_ctx], r13
    mov rsi, [ld_hash]          ; the training data's
    mov rcx, rbx
    call mapfile
    mov rax, [keepctx]
    mov [ld_ctx], rax
    cmp rsi, [ld_hash]
    je .tokok
    cmp qword [ld_sample], 0
    jne .tokok
    mov rcx, rbx
    call print_z
    lea rcx, [s_and]
    call print_z
    mov rcx, [names]
    call print_z
    lea rcx, [e_valtok]
    call fatal
.tokok:
    mov rax, [ld_chat]
    mov [vchat], rax
    ; rows * T, plus one for the last target, or rows * (T+1)
    mov rax, [disj]
    add rax, r13
    imul rax, r12
    sub rax, [disj]
    inc rax
    cmp rax, [ntok]
    jbe .ok
    lea rcx, [e_short]
    call fatal
.ok:
    mov rsi, [base]
    add rsi, TF_SIZE
.row:
    test r12, r12
    jz .done
    mov rbx, rsi
    lea rcx, [r13*2+2]
    rep movsb
    mov rax, [disj]
    add rax, r13
    lea rsi, [rbx+rax*2]
    dec r12
    jmp .row
.done:
    mov rcx, [base]
    call file_unmap
    mov qword [base], 0
    mov rcx, [ld_file]
    call use                    ; back to the training file (and its ld_chat)
    mov rax, [vchat]
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
