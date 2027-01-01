; which tokenizer goes with an export (gguf, quantize) or with a model file (chat, pick).
; a checkpoint notes its hash and the export copies it, so the file that has it is the
; one. older ones note nothing and were all made with tokenizer.bin, exporting those
; with anything else needs forcetok=1
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"

global tok_pick, tok_model

section .rdata
k_tok    db "tok", 0
k_force  db "forcetok", 0
d_tok    db "datasets\tokenizer.bin", 0
d_tok2   db "datasets\tokenizer-v2.bin", 0
e_hash   db "that checkpoint was trained with a different tokenizer, pass its own with tok=", 0
e_none   db "that checkpoint's tokenizer is neither datasets\tokenizer.bin nor tokenizer-v2.bin, pass it with tok=", 0
e_old    db "that checkpoint doesn't say which tokenizer it had, the old ones all had datasets\tokenizer.bin. "
         db "forcetok=1 takes this tok= anyway", 0

section .data
e_model  db "the model needs the tokenizer with hash "
h_model  db "0000000000000000, neither datasets\tokenizer.bin nor tokenizer-v2.bin has it, pass it with tok=", 0
section .text

; rcx = the checkpoint's CK_TOKHASH. rax = the tokenizer's path, for tok_load
tok_pick:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    lea rcx, [k_tok]
    xor edx, edx
    call cfg_str
    mov rsi, rax
    test rax, rax
    jz .auto
    mov rcx, rax
    call hash_of
    test rax, rax
    jz .ok                      ; unreadable, tok_load will say so
    mov rdi, rax
    test rbx, rbx
    jz .old
    cmp rdi, rbx
    je .ok
    lea rcx, [e_hash]
    call fatal
.old:
    lea rcx, [d_tok]
    call hash_of
    cmp rax, rdi                ; the same one under another name is fine
    je .ok
    lea rcx, [k_force]
    xor edx, edx
    call cfg_int
    test rax, rax
    jnz .ok
    lea rcx, [e_old]
    call fatal
.auto:
    mov rcx, rbx
    call by_hash
    mov rsi, rax
    test rax, rax
    jnz .ok
    lea rcx, [e_none]
    call fatal
.ok:
    mov rax, rsi
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = a model file's MF_TOKHASH. rax = the tokenizer's path. tok= wins, the caller
; checks that it's the right one
tok_model:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    lea rcx, [k_tok]
    xor edx, edx
    call cfg_str
    test rax, rax
    jnz .done
    mov rcx, rbx
    call by_hash
    test rax, rax
    jnz .done
    lea rcx, [h_model]
    mov rdx, rbx
    mov r8d, 16
    call fmt_hex
    lea rcx, [e_model]
    call fatal
.done:
    add rsp, 32
    pop rbx
    ret

; rcx = a hash, 0 = none noted. rax = the tokenizer file that goes with it, or 0
by_hash:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    lea rsi, [d_tok]
    test rbx, rbx
    jz .ok
    mov rcx, rsi
    call hash_of
    cmp rax, rbx
    je .ok
    lea rsi, [d_tok2]
    mov rcx, rsi
    call hash_of
    cmp rax, rbx
    je .ok
    xor esi, esi
.ok:
    mov rax, rsi
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = a tokenizer file. rax = the hash in its header, 0 if it can't be read
hash_of:
    sub rsp, 40
    call file_map
    test rax, rax
    jz .done
    cmp rdx, TKH_SIZE
    mov edx, 0
    jb .short
    mov rdx, [rax+TKH_HASH]
.short:
    mov rax, rdx
.done:
    add rsp, 40
    ret
