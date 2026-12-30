; bin\mixtok, cleanval and longdoc on .tok files that were cut short (they have to say
; so and stop, not crash), and the byte sizes download prints
; uses: tokenizer\tok tokenizer\pretok
; libs: winhttp.lib
%define start download_start       ; it's a program, only its fmt_size is wanted
%include "data/download.asm"
%undef start
%include "tokenizer/tok.inc"
%include "test/check.inc"

extern CreateProcessA, WaitForSingleObject, GetExitCodeProcess, CloseHandle

NTOK equ 100000                 ; what the headers promise, far more pages than a cut file has
GOOD equ 1000                   ; and the whole file's

section .rdata
s_scr    db "scratch", 0
s_dir    db "scratch\cuttest", 0
p_good   db "scratch\cuttest\good.tok", 0
p_cut    db "scratch\cuttest\cut.tok", 0
p_out    db "scratch\cuttest\out.tok", 0
p_out2   db "scratch\cuttest\out2.tok", 0
p_piece  db "scratch\cuttest\mix_000.tok", 0
mix_good db "bin\mixtok.exe scratch\cuttest\mix 500 1 scratch\cuttest\good.tok", 0
mix_cut  db "bin\mixtok.exe scratch\cuttest\mix 500 1 scratch\cuttest\cut.tok", 0
val_good db "bin\cleanval.exe scratch\cuttest\good.tok scratch\cuttest\out.tok scratch\cuttest\good.tok", 0
val_cut  db "bin\cleanval.exe scratch\cuttest\cut.tok scratch\cuttest\out.tok scratch\cuttest\good.tok", 0
val_tr   db "bin\cleanval.exe scratch\cuttest\good.tok scratch\cuttest\out.tok scratch\cuttest\cut.tok", 0
long_good db "bin\longdoc.exe scratch\cuttest\good.tok scratch\cuttest\out.tok scratch\cuttest\out2.tok 1 512 256", 0
long_cut db "bin\longdoc.exe scratch\cuttest\cut.tok scratch\cuttest\out.tok scratch\cuttest\out2.tok 1 512 256", 0
e_spawn  db "couldn't run it, build mixtok, cleanval and longdoc first", 0
n_good   db "whole file: runs", 0
n_part   db "file cut short: refused, nothing written", 0
n_head   db "header only: refused, nothing written", 0
n_stub   db "half a header: refused, nothing written", 0
n_empty  db "empty file: refused, nothing written", 0
n_train  db "cleanval, training file", 0

align 8
; bytes of the cut file, and what to call it
cuts     dq TF_SIZE + 200, n_part, TF_SIZE, n_head, 16, n_stub, 0, n_empty
NCUTS    equ 4
; a whole run, a run on the cut file
tools    dq mix_good, mix_cut, val_good, val_cut, val_good, val_tr, long_good, long_cut
NTOOLS   equ 4

section .bss
alignb 8
si_      resb 104
pi_      resb 24
cmd      resb 256
code     resd 1
tokf     resb TF_SIZE + GOOD * 2

section .text

global start
start:
    sub rsp, 40
    call lib_init
    lea rcx, [s_scr]
    call make_dir
    lea rcx, [s_dir]
    call make_dir
    call sizes
    call cut_files
    jmp t_done

%macro size 2
    lea rcx, [tbuf]
    mov rdx, %1
    call fmt_size
    expect %2
%endmacro

sizes:
    sub rsp, 40
    size 0, "0B"
    size 512, "512B"
    size 1500, "1.50KB"
    size 94500000, "94.5MB"
    size 269000000, "269MB"
    size 3200000000, "3.20GB"
    size 2000000000000, "2.00TB"
    add rsp, 40
    ret

cut_files:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    ; one document: a bos and then zeros
    mov rax, TF_MAGIC_V
    mov [tokf + TF_MAGIC], rax
    mov qword [tokf + TF_NTOK], GOOD
    mov qword [tokf + TF_NDOCS], 1
    mov qword [tokf + TF_VOCAB], VOCAB
    mov word [tokf + TF_SIZE], TOK_BOS
    lea rcx, [p_good]
    mov rdx, TF_SIZE + GOOD * 2
    call write_tok
    xor ebx, ebx                ; tool
.t:
    cmp ebx, 2                  ; cleanval's second round, same whole run
    jne .whole
    lea rcx, [n_train]
    call print_z
    say 13, 10
    jmp .c0
.whole:
    call clean
    mov eax, ebx
    shl eax, 4
    lea rdx, [tools]
    mov rcx, [rdx+rax]
    call print_z
    say 13, 10
    mov eax, ebx
    shl eax, 4
    lea rdx, [tools]
    mov rcx, [rdx+rax]
    call run
    xor ecx, ecx
    test eax, eax
    sete cl
    lea rdx, [n_good]
    call t_ok
.c0:
    mov qword [tokf + TF_NTOK], NTOK
    xor esi, esi                ; cut
.c:
    mov eax, esi
    shl eax, 4
    lea rdx, [cuts]
    mov rdx, [rdx+rax]
    lea rcx, [p_cut]
    call write_tok
    call clean
    mov eax, ebx
    shl eax, 4
    lea rdx, [tools]
    mov rcx, [rdx+rax+8]
    call run
    mov edi, eax
    lea rcx, [p_out]
    call file_exists
    mov [rsp], eax
    lea rcx, [p_piece]
    call file_exists
    or eax, [rsp]
    dec edi                     ; 1 = fatal, a crash is 0xc0000005
    or eax, edi
    xor ecx, ecx
    test eax, eax
    sete cl
    mov eax, esi
    shl eax, 4
    lea rdx, [cuts]
    mov rdx, [rdx+rax+8]
    call t_ok
    inc esi
    cmp esi, NCUTS
    jb .c
    mov qword [tokf + TF_NTOK], GOOD
    inc ebx
    cmp ebx, NTOOLS
    jb .t
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; outputs from before mustn't count, and mixtok won't write over them
clean:
    sub rsp, 40
    lea rcx, [p_out]
    call file_delete
    lea rcx, [p_out2]
    call file_delete
    lea rcx, [p_piece]
    call file_delete
    add rsp, 40
    ret

; rcx = path, rdx = bytes of tokf to put there
write_tok:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rdx
    call file_create
    mov rbx, rax
    mov rcx, rax
    lea rdx, [tokf]
    mov r8, rsi
    call file_write
    mov rcx, rbx
    call file_close
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = command line. eax = its exit code
run:
    push rbx
    sub rsp, 80
    mov rdx, rcx
    lea rcx, [cmd]
    call fmt_str                ; CreateProcess wants a writable copy
    mov byte [rax], 0
    mov dword [si_], 104
    xor ecx, ecx
    lea rdx, [cmd]
    xor r8d, r8d
    xor r9d, r9d
    mov qword [rsp+32], 0
    mov qword [rsp+40], 0x08000000  ; CREATE_NO_WINDOW
    mov qword [rsp+48], 0
    mov qword [rsp+56], 0
    lea rax, [si_]
    mov [rsp+64], rax
    lea rax, [pi_]
    mov [rsp+72], rax
    call CreateProcessA
    test eax, eax
    jnz .up
    lea rcx, [e_spawn]
    call fatal
.up:
    mov rcx, [pi_+8]
    call CloseHandle
    mov rbx, [pi_]
    mov rcx, rbx
    mov edx, 60000
    call WaitForSingleObject
    mov rcx, rbx
    lea rdx, [code]
    call GetExitCodeProcess
    mov rcx, rbx
    call CloseHandle
    mov eax, [code]
    add rsp, 80
    pop rbx
    ret
