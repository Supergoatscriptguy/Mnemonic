; reads scratch\restest\tiny.gguf, which test.bat has bin\gguf write from the
; trainer tests' checkpoint: the special token ids llama.cpp stops on and the size
; of the vocab. without eom a drawn <|bos|> wouldn't end a reply and nothing else
; here would notice
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "test/check.inc"

NKEYS equ 5

section .rdata
path     db "scratch\restest\tiny.gguf", 0
k_bos    db "tokenizer.ggml.bos_token_id", 0
k_eos    db "tokenizer.ggml.eos_token_id", 0
k_eot    db "tokenizer.ggml.eot_token_id", 0
k_eom    db "tokenizer.ggml.eom_token_id", 0
k_toks   db "tokenizer.ggml.tokens", 0
m_bos    db "bos_token_id is <|bos|>", 0
m_eos    db "eos_token_id is <|end|>", 0
m_eot    db "eot_token_id is <|end|>", 0
m_eom    db "eom_token_id is <|bos|>", 0
m_toks   db "a token text for every id", 0
m_open   db "the exported file is there and is gguf", 0
align 8
keys     dq k_bos, k_eos, k_eot, k_eom, k_toks
names    dq m_bos, m_eos, m_eot, m_eom, m_toks
want     dq TOK_BOS, TOK_END, TOK_END, TOK_BOS, VOCAB
; bytes per value by gguf type, 0 = string or array
sizes    db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8

section .bss
alignb 8
got      resq NKEYS             ; a u32 key's value, or the array's length

section .text

global start
start:
    sub rsp, 40
    call lib_init
    lea rdi, [got]
    mov ecx, NKEYS
    mov rax, -1
    rep stosq
    lea rcx, [path]
    call file_map
    test rax, rax
    jz .nofile
    mov rsi, rax
    lea r12, [rax+rdx]          ; end of the file
    cmp dword [rsi], 'GGUF'
    jne .nofile
    mov r13, [rsi+16]           ; keys
    add rsi, 24
.kv:
    test r13, r13
    jz .report
    cmp rsi, r12
    jae .report
    mov rbx, [rsi]              ; key length
    add rsi, 8
    ; one of ours?
    xor r14d, r14d
.which:
    lea rax, [keys]
    mov rdi, [rax+r14*8]
    xor ecx, ecx
.ch:
    cmp rcx, rbx
    je .endk
    mov al, [rsi+rcx]
    cmp al, [rdi+rcx]
    jne .next
    inc rcx
    jmp .ch
.endk:
    cmp byte [rdi+rcx], 0
    je .found
.next:
    inc r14d
    cmp r14d, NKEYS
    jb .which
.found:
    add rsi, rbx
    mov eax, [rsi]              ; type
    add rsi, 4
    cmp r14d, NKEYS
    jae .skip
    lea rdx, [got]
    cmp eax, 4                  ; u32
    jne .arr
    mov ecx, [rsi]
    mov [rdx+r14*8], rcx
    jmp .skip
.arr:
    cmp eax, 9
    jne .skip
    mov rcx, [rsi+4]
    mov [rdx+r14*8], rcx
.skip:
    cmp eax, 8
    je .str
    cmp eax, 9
    je .array
    lea rcx, [sizes]
    movzx eax, byte [rcx+rax]
    add rsi, rax
    jmp .done
.str:
    mov rax, [rsi]
    lea rsi, [rsi+rax+8]
    jmp .done
.array:
    mov eax, [rsi]              ; element type
    mov rcx, [rsi+4]
    add rsi, 12
    cmp eax, 8
    je .strs
    lea rdx, [sizes]
    movzx eax, byte [rdx+rax]
    imul rax, rcx
    add rsi, rax
    jmp .done
.strs:
    test rcx, rcx
    jz .done
    cmp rsi, r12
    jae .done
    mov rax, [rsi]
    lea rsi, [rsi+rax+8]
    dec rcx
    jmp .strs
.done:
    dec r13
    jmp .kv
.report:
    xor ebx, ebx
.r:
    lea rax, [got]
    mov rcx, [rax+rbx*8]
    lea rax, [want]
    cmp rcx, [rax+rbx*8]
    sete cl
    movzx ecx, cl
    lea rax, [names]
    mov rdx, [rax+rbx*8]
    call t_ok
    inc ebx
    cmp ebx, NKEYS
    jb .r
    jmp t_done
.nofile:
    xor ecx, ecx
    lea rdx, [m_open]
    call t_ok
    jmp t_done
