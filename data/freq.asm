; how common a word is, counted in the first part of a .docs file: in how many documents
; it shows up. the shards are shuffled, so the start of one is as good as any other part.
; pairs of Capitalized Words count too, "copper harbor" is rare even if both words aren't
default rel
bits 64
%include "lib.inc"
%include "data/docs.inc"

BITS_ equ 22

section .bss
alignb 8
global freq_docs
freq_docs resq 1                ; documents that got counted
table    resq 1                 ; u32 tag, u16 documents, u16 the last one it was in

section .text

; mixes the byte at %1, in lower case, into the hash in rax. r11 = the prime
%macro mix 1
    movzx edx, %1
    lea r10d, [rdx-'A']
    cmp r10d, 26
    jae %%low
    or edx, 0x20
%%low:
    xor rax, rdx
    imul rax, r11
%endmacro

; rcx = a mapped .docs file, rdx = bytes of text to look at
global freq_build
freq_build:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r12, rcx
    mov r13, rdx
    mov ecx, 8 << BITS_
    call mem_alloc
    mov [table], rax
    mov r15, rax
    mov r11, 0x100000001b3
    xor ebx, ebx                ; document
.doc:
    cmp rbx, [r12+DH_NDOCS]
    jae .done
    mov rax, [r12+DH_OFFS]
    add rax, r12
    mov rsi, [rax+rbx*8]
    mov rdi, [rax+rbx*8+8]
    cmp rdi, r13
    ja .done
    mov rax, [r12+DH_TEXT]
    add rax, r12
    add rsi, rax
    add rdi, rax
    inc ebx
    xor r14d, r14d              ; hash of the word before if it was capitalized
.word:
    cmp rsi, rdi
    jae .doc
    movzx ecx, byte [rsi]
    lea r8, [isword]
    cmp word [rsi], 0x80e2      ; dashes and curly quotes
    je .curly
    cmp byte [r8+rcx], 0
    jne .start
    cmp cl, ' '
    je .skip
    xor r14d, r14d
.skip:
    inc rsi
    jmp .word
.curly:
    add rsi, 3
    xor r14d, r14d
    jmp .word
.start:
    lea r9d, [rcx-'A']          ; below 26 = a capital
    mov rcx, rsi
    mov rax, 0xcbf29ce484222325
.ch:
    mix byte [rsi]
    inc rsi
    cmp rsi, rdi
    jae .end
    cmp word [rsi], 0x80e2
    je .end
    movzx edx, byte [rsi]
    cmp byte [r8+rdx], 0
    jne .ch
.end:
    push rax
    call count
    pop rax
    cmp r9d, 26
    jae .plain
    xchg rax, r14
    test rax, rax
    jz .word
    ; the pair hashes like "one two"
    xor rax, ' '
    imul rax, r11
.two:
    mix byte [rcx]
    inc rcx
    cmp rcx, rsi
    jb .two
    call count
    jmp .word
.plain:
    xor r14d, r14d
    jmp .word
.done:
    mov [freq_docs], rbx
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rax = hash, r15 = table. rdx = its slot, zf set if it's a free one
slot:
    mov rdx, rax
    shr rax, 32                 ; the tag
    or eax, 1
    and edx, (1 << BITS_) - 1
.probe:
    mov r10d, [r15+rdx*8]
    test r10d, r10d
    jz .got
    cmp r10d, eax
    je .same
    inc edx
    and edx, (1 << BITS_) - 1
    jmp .probe
.same:
    test r10d, r10d
.got:
    lea rdx, [r15+rdx*8]
    ret

; rax = hash of something in document ebx
count:
    call slot
    jnz .have
    mov [rdx], eax
    jmp .add
.have:
    cmp [rdx+6], bx
    je .done
    cmp word [rdx+4], 0xffff
    je .done
.add:
    inc word [rdx+4]
    mov [rdx+6], bx
.done:
    ret

; rcx = a word or a pair of them, rdx = its length. eax = how many of the freq_docs
; documents have it
global freq_of
freq_of:
    push r15
    mov r15, [table]
    mov r11, 0x100000001b3
    lea r8, [rcx+rdx]
    mov rax, 0xcbf29ce484222325
.ch:
    cmp rcx, r8
    jae .look
    mix byte [rcx]
    inc rcx
    jmp .ch
.look:
    call slot
    movzx eax, word [rdx+4]     ; 0 in a free one
    pop r15
    ret

section .rdata
; letters, digits, and anything that isn't ascii
global isword
isword:
%assign i 0
%rep 256
    db (i >= '0' && i <= '9') || (i >= 'A' && i <= 'Z') || (i >= 'a' && i <= 'z') || i >= 128
%assign i i+1
%endrep
