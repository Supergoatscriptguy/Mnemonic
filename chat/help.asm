; the helper: a better model in ollama that answers when the small one can't, for pickgui.
; it gets the chat the way the small model has it, with data\pick\helper.txt in front.
; every round has a thread and memory of its own, so the window can walk away from it any
; time. the request that's running then still goes on until it's done, just for nobody
; needs: ; uses: chat\live data\ollama data\json   and   ; libs: winhttp.lib
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "chat/live.inc"
%include "chat/help.inc"
%include "data/docs.inc"
%include "data/ollama.inc"

extern CreateThread, CloseHandle, PostMessageW

TIMEOUT equ 300000              ; ms for one reply, it may have to load the model first
CTX     equ 8192                ; more than any of our models has, and room for the reply

section .rdata
k_name   db "helper", 0
k_port   db "helper_port", 0
k_gpu    db "helper_gpu", 0
k_thr    db "threads", 0
s_none   db "none", 0
s_host   db "127.0.0.1", 0
s_false  db "false", 0
s_temp   db "0.8", 0
f_how    db "data\pick\helper.txt", 0

section .bss
alignb 8
global help_name, help_port
help_name resq 1                ; 0 = there's no helper
help_port resq 1
conn     resb OC_SIZE
nogpu    resq 1
threads  resq 1
lastid   resd 1

section .text

; rcx = the default for helper=
global help_init
help_init:
    push rbx
    sub rsp, 32
    mov rdx, rcx
    lea rcx, [k_name]
    call cfg_str
    mov rbx, rax
    lea rcx, [k_port]
    mov edx, 11434
    call cfg_int
    mov [help_port], rax
    lea rcx, [k_gpu]
    mov edx, 1
    call cfg_int
    test rax, rax
    jnz .gpu
    mov qword [nogpu], 1
    lea rcx, [k_thr]            ; on the cpu threads= is for the helper too
    xor edx, edx
    call cfg_int
    mov [threads], rax
.gpu:
    cmp byte [rbx], 0
    je .out
    cmp dword [rbx], 'none'
    jne .on
    cmp byte [rbx+4], 0
    je .out
.on:
    mov [help_name], rbx
    lea rcx, [conn]
    lea rdx, [s_host]
    mov r8, [help_port]
    mov r9d, API_OLLAMA
    call ollama_open            ; doesn't talk to anyone yet
.out:
    add rsp, 32
    pop rbx
    ret

; rcx = window. starts a round on the last message, ncand replies. rax = the round, the
; window gets M_HELP for each reply and has to help_drop it in the end
global help_ask
help_ask:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov r15, rcx
    mov r12, [nhist]
    imul r13, r12, OM_SIZE      ; way more messages than there can be
    add r13, J_MSGS + OM_SIZE
    imul r14, r12, MAXWORD      ; no token is longer
    imul rcx, [ncand], REPMAX
    add rcx, r13
    add rcx, r14
    call mem_alloc
    mov rbx, rax
    mov [rbx+J_HWND], r15
    inc dword [lastid]
    mov eax, [lastid]
    mov [rbx+J_ID], eax
    mov dword [rbx+J_REFS], 2
    lea rdi, [rbx+r13]
    lea rax, [rdi+r14]
    mov [rbx+J_OUT], rax
    lea rcx, [rng]
    call rng_next
    shr rax, 34
    mov [rbx+J_SEED], rax
    ; the messages, back from tokens. the first one is for the instructions
    lea r14, [rbx+J_MSGS+OM_SIZE]
    mov r15, [hist]
    mov r13d, 1                 ; after <|bos|>
.msg:
    movzx eax, word [r15+r13*2]
    inc r13
    cmp r13, r12
    jae .all                    ; the <|assistant|> that's still without a reply
    mov ecx, ROLE_USER
    mov edx, ROLE_ASSIST
    cmp eax, TOK_USER
    cmovne ecx, edx
    mov [r14+OM_ROLE], rcx
    mov [r14+OM_TEXT], rdi
.tok:
    movzx ecx, word [r15+r13*2]
    cmp ecx, SPECIAL0
    jae .end
    call tok_bytes
    mov rsi, rax
    mov ecx, edx
    rep movsb
    inc r13
    jmp .tok
.end:
    cmp ecx, TOK_END            ; one that filled the context has none
    jne .len
    inc r13
.len:
    mov rax, rdi
    sub rax, [r14+OM_TEXT]
    mov [r14+OM_LEN], rax
    add r14, OM_SIZE
    jmp .msg
.all:
    lea rax, [rbx+J_MSGS]
    sub r14, rax
    mov rax, r14
    xor edx, edx
    mov ecx, OM_SIZE
    div rcx
    mov [rbx+J_NMSG], rax
    xor ecx, ecx
    xor edx, edx
    lea r8, [ask]
    mov r9, rbx
    mov [rsp+32], rcx
    mov [rsp+40], rcx
    call CreateThread
    mov rcx, rax
    call CloseHandle
    mov rax, rbx
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = a round. whoever is the last to let go of it frees it
global help_drop
help_drop:
    mov dword [rcx+J_QUIT], 1
    lock dec dword [rcx+J_REFS]
    jz mem_free
    ret

; the round's thread, rcx = the round
ask:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rbx, rcx
    lea r12, [rbx+J_REQ]
    mov rcx, r12
    call ollama_new
    call how
    test eax, eax
    mov eax, HE_FILE
    jz .failed
    mov rax, [help_name]
    mov [r12+OL_MODEL], rax
    lea rax, [rbx+J_MSGS]
    mov [r12+OL_MSGS], rax
    mov rax, [rbx+J_NMSG]
    mov [r12+OL_NMSG], rax
    lea rax, [s_temp]
    mov [r12+OL_TEMP], rax
    lea rax, [s_false]
    mov [r12+OL_THINK], rax
    mov rax, [maxgen]
    mov [r12+OL_MAX], rax
    mov qword [r12+OL_CTX], CTX
    mov rax, [nogpu]
    mov [r12+OL_CPU], rax
    mov rax, [threads]
    mov [r12+OL_THREADS], rax
    mov qword [r12+OL_WAIT], TIMEOUT
    xor esi, esi
.r:
    cmp dword [rbx+J_QUIT], 0
    jne .done
    mov rax, [rbx+J_SEED]
    add rax, rsi
    mov [r12+OL_SEED], rax
    lea rcx, [conn]
    mov rdx, r12
    call ollama_chat
    test eax, eax
    jnz .failed
    mov rcx, [r12+OL_TEXT]
    mov rdx, [r12+OL_TLEN]
    call strip
    xor r8d, r8d
    cmp qword [r12+OL_ENDED], 0
    sete r8b
    mov ecx, REPMAX
    cmp rdx, rcx
    jbe .fits
    mov rdx, rcx
    mov r8d, 1
.fits:
    mov [rbx+J_CUT+rsi*4], r8d
    imul rcx, rsi, REPMAX
    add rcx, [rbx+J_OUT]
    mov rdi, rcx
    mov r8, rdx
    mov rdx, rax
    call plain
    sub rax, rdi
    mov [rbx+J_LEN+rsi*8], rax
    mov r9d, esi
    call .tell
    inc esi
    cmp rsi, [ncand]
    jb .r
    jmp .done
.failed:
    mov [rbx+J_ERR], eax
    cmp eax, OE_HTTP
    jne .say
    mov rsi, [r12+OL_TEXT]
    lea rdi, [rbx+J_WHY]
    mov ecx, WHYMAX - 1         ; the rest is 0
.why:
    lodsb
    test al, al
    jz .say
    stosb
    dec ecx
    jnz .why
.say:
    mov r9, -1
    call .tell
.done:
    mov rcx, r12
    call ollama_free
    mov rcx, [rbx+J_HOW]
    test rcx, rcx
    jz .drop
    call mem_free
.drop:
    mov rcx, rbx
    call help_drop
    xor eax, eax
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; r9 = lparam
.tell:
    mov rcx, [rbx+J_HWND]
    mov edx, M_HELP
    mov r8d, [rbx+J_ID]
    jmp PostMessageW

; rbx = round. the instructions, without the lines that start with #, are its first
; message. read every time, so they can be edited while pickgui runs. eax = 0 if they
; aren't there
how:
    push rsi
    push rdi
    sub rsp, 40
    lea rcx, [f_how]
    call file_read_all
    test rax, rax
    jz .out
    mov [rbx+J_HOW], rax
    mov rsi, rax
    mov rdi, rax
    cmp word [rsi], 0xbbef      ; a byte order mark
    jne .line
    add rsi, 3
.line:
    cmp byte [rsi], '#'
    jne .byte
.skip:
    lodsb
    test al, al
    jz .end
    cmp al, 10
    jne .skip
    jmp .line
.byte:
    lodsb
    test al, al
    jz .end
    cmp al, 13
    je .byte
    stosb
    cmp al, 10
    jne .byte
    jmp .line
.end:
    mov rcx, [rbx+J_HOW]
    mov rdx, rdi
    sub rdx, rcx
    call strip
    mov qword [rbx+J_MSGS+OM_ROLE], ROLE_SYSTEM
    mov [rbx+J_MSGS+OM_TEXT], rax
    mov [rbx+J_MSGS+OM_LEN], rdx
    mov eax, 1
.out:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; copies r8 bytes from rdx to rcx, with the quotes and spaces that are on a keyboard, our
; other chats have those too. rax = end
plain:
    push rsi
    push rdi
    mov rdi, rcx
    mov rsi, rdx
    add r8, rdx
.next:
    cmp rsi, r8
    jae .done
    lodsb
    cmp al, 0xc2
    je .c2
    cmp al, 0xe2
    jne .put
    cmp byte [rsi], 0x80
    jne .put
    mov cl, [rsi+1]
    mov dl, "'"
    cmp cl, 0x98
    je .three
    cmp cl, 0x99
    je .three
    mov dl, '"'
    cmp cl, 0x9c
    je .three
    cmp cl, 0x9d
    je .three
    mov dl, ' '
    cmp cl, 0xaf                ; a narrow one that doesn't break
    jne .put
.three:
    mov al, dl
    add rsi, 2
.put:
    stosb
    jmp .next
.c2:
    cmp byte [rsi], 0xa0
    jne .put
    inc rsi
    mov al, ' '
    jmp .put
.done:
    mov rax, rdi
    pop rdi
    pop rsi
    ret

; rcx = text, rdx = bytes. rax, rdx = the same without the blanks at both ends
global strip
strip:
    test rdx, rdx
    jz .done
    cmp byte [rcx], ' '
    ja .end
    inc rcx
    dec rdx
    jmp strip
.end:
    cmp byte [rcx+rdx-1], ' '
    ja .done
    dec rdx
    jmp .end
.done:
    mov rax, rcx
    ret
