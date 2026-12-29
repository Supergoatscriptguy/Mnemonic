; random questions for pickgui: what somebody else once opened a chat with, out of a chat .docs
; file. only the ones that work for any chat: one short line that asks something, no code, no
; formulas, nothing that needs a text to go with it or wants the model to be somebody else.
; the order is shuffled, the same one every time for a seed, and nothing comes twice.
; questions=<file>, or datasets\chat\questions.docs. that one is made from the full smoltalk:
;   bin\extract source=smol-magpie-ultra out=datasets\chat\questions.docs <its nine train files>
; if it's not there magpie.docs does too
; needs: ; uses: chat\quest
default rel
bits 64
%include "lib.inc"
%include "data/docs.inc"
%include "chat/quest.inc"

MINLEN  equ 15                  ; characters
MAXLEN  equ 200
MAXSEEN equ 1 << 16

section .rdata
k_file   db "questions", 0
k_seed   db "seed", 0
d_file   db "datasets\chat\questions.docs", 0
d_file2  db "datasets\chat\magpie.docs", 0
odd      db '`{}[]<>\|=_^~#*@;+":', 0
; the lists get compared with the start of a word, in lower case and with a space for
; everything that isn't a letter or a digit. an empty one ends a list
w_text   db "rewrit", 0, "rephras", 0, "reword", 0, "paraphras", 0, "proofread", 0, "summar", 0
         db "edit ", 0, "edits ", 0, "edited ", 0, "editing ", 0, "revis", 0, "grammar", 0
         db "translat", 0, "following ", 0, "below ", 0, "above ", 0, "attached ", 0, "provided ", 0
         db "sentence", 0, "paragraph", 0, "passage", 0, "text ", 0, "texts ", 0, "excerpt", 0
         db "snippet", 0, "document ", 0, "documents ", 0, "essay", 0, "draft", 0
         db "code ", 0, "coding ", 0, "programming ", 0, "program in ", 0, "python", 0, "javascript", 0
         db "java ", 0, "sql ", 0, "html", 0, "css ", 0, "script ", 0, "scripts ", 0, "function ", 0
         db "functions ", 0
         db "the role of ", 0, "the user ", 0, "ai assistant ", 0
         db "role play", 0, "roleplay", 0, "pretend ", 0, "the part of ", 0, "you to be ", 0
         db "you to act ", 0, "you to play ", 0, "you to assume ", 0, "you act as ", 0, "you be a ", 0
         db "you to become ", 0, "you to adopt ", 0, "persona ", 0
         db "assume you ", 0, "assume that you ", 0
         db 0
; only at the start
w_role   db "you are ", 0, "you re ", 0, "youre ", 0, "you will be ", 0, "you ll be ", 0, "you work ", 0
         db "you help ", 0, "your role ", 0, "act ", 0, "be a ", 0, "assume ", 0, "imagine you ", 0, "imagine that you ", 0, "imagine yourself ", 0
         db "from now on ", 0, "let s imagine you ", 0, "let us imagine you ", 0
         db "let s say you are ", 0, "let s say you re ", 0, "let s say that you are ", 0
         db "suppose you are a ", 0, "suppose you re a", 0
         db 0
; with a question mark anything goes, without one it has to start like this. no "write a
; story", what comes back is too long to keep
w_ask    db "what", 0, "how", 0, "why", 0, "when ", 0, "where", 0, "who", 0, "which ", 0, "can ", 0
         db "could ", 0, "would ", 0, "should ", 0, "will ", 0, "do ", 0, "does ", 0, "did ", 0, "is ", 0
         db "are ", 0, "was ", 0, "were ", 0, "has ", 0, "have ", 0, "if ", 0, "i ", 0, "we ", 0
         db "tell ", 0, "give ", 0, "explain ", 0, "describe ", 0, "discuss ", 0, "compare ", 0
         db "suggest ", 0, "recommend ", 0, "name ", 0, "list ", 0, "share ", 0, "teach ", 0, "show ", 0
         db "help ", 0, "let s ", 0, "please ", 0, "define ", 0
         db 0

section .bss
alignb 8
global quest_path
quest_path resq 1               ; the file it's about
docs     resq 1                 ; 0 = not open yet
nconv    resq 1
order    resq 1                 ; u32 each, shuffled up to pos
pos      resq 1
qrng     resb RNG_SIZE
seen     resq MAXSEEN           ; hashes of what we had
nseen    resq 1
low      resb MAXLEN * 3 + 16

section .text

; eax = 0 if there's a file with questions, or a QE_. can be called again when it didn't work
global quest_open
quest_open:
    push rbx
    push rsi
    sub rsp, 40
    xor eax, eax
    cmp qword [docs], 0
    jne .out
    lea rcx, [k_file]
    lea rdx, [d_file]
    call cfg_str
    mov [quest_path], rax
    mov rcx, rax
    call file_map
    test rax, rax
    jnz .mapped
    lea rcx, [d_file]
    cmp rcx, [quest_path]
    jne .nofile
    lea rcx, [d_file2]
    call file_map
    test rax, rax
    jz .nofile
    lea rcx, [d_file2]
    mov [quest_path], rcx
.mapped:
    mov rbx, rax
    mov ecx, QE_DOCS
    cmp rdx, DH_SIZE
    jb .bad
    mov rax, DOCS_MAGIC
    cmp [rbx], rax
    jne .bad
    mov rsi, [rbx+DH_NCONV]
    test rsi, rsi
    jz .bad
    cmp qword [rbx+DH_ROLES], 0
    je .bad
    mov rax, [rbx+DH_TEXT]      ; only half of it there?
    add rax, [rbx+DH_BYTES]
    cmp rax, rdx
    ja .bad
    lea rcx, [rsi*4]
    call mem_try
    mov ecx, QE_MEM
    test rax, rax
    jz .bad
    mov [order], rax
    mov [nconv], rsi
.id:
    dec rsi
    mov [rax+rsi*4], esi
    jnz .id
    call time_now
    mov rdx, rax
    lea rcx, [k_seed]
    call cfg_int
    lea rcx, [qrng]             ; not the one the replies get sampled with
    mov rdx, rax
    call rng_seed
    mov [docs], rbx
    xor eax, eax
.out:
    add rsp, 40
    pop rsi
    pop rbx
    ret
.bad:
    mov esi, ecx
    mov rcx, rbx
    call file_unmap
    mov eax, esi
    jmp .out
.nofile:
    mov eax, QE_FILE
    jmp .out

; the next question: rax = utf-8, rdx = bytes, it stays where it is. rax = 0 if there
; isn't one, edx = QE_ then
global quest_next
quest_next:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    call quest_open
    mov edx, eax
    test eax, eax
    jnz .none
.next:
    mov edx, QE_NONE
    mov rbx, [pos]
    mov rsi, [nconv]
    sub rsi, rbx
    jz .none
    lea rcx, [qrng]
    call rng_next
    xor edx, edx
    div rsi
    add rdx, rbx
    mov rax, [order]
    mov ecx, [rax+rdx*4]
    mov r8d, [rax+rbx*4]
    mov [rax+rdx*4], r8d
    mov [rax+rbx*4], ecx
    inc qword [pos]
    call quest_fits
    test eax, eax
    jnz .next
    mov rsi, rcx
    mov rdi, rdx
    ; a lot of them are in there more than once
    lea rcx, [low]
    mov rax, 0xcbf29ce484222325
    mov r8, 0x100000001b3
.hash:
    movzx edx, byte [rcx]
    inc rcx
    xor rax, rdx
    imul rax, r8
    test edx, edx
    jnz .hash
    lea rdx, [seen]
    mov rcx, [nseen]
.had:
    dec rcx
    js .new
    cmp [rdx+rcx*8], rax
    je .next
    jmp .had
.new:
    mov rcx, [nseen]
    cmp rcx, MAXSEEN
    jae .full
    mov [rdx+rcx*8], rax
    inc qword [nseen]
.full:
    mov rax, rsi
    mov rdx, rdi
    jmp .out
.none:
    xor eax, eax
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = conversation, after quest_open. does it start with something we can use? eax = QF_,
; rcx = the text, rdx = bytes
global quest_fits
quest_fits:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    mov ebx, ecx
    mov r8, [docs]
    mov rax, [r8+DH_CONVS]
    add rax, r8
    mov rcx, [rax+rbx*8]        ; first message
    mov rdx, [rax+rbx*8+8]      ; one past the last
    mov r9, [r8+DH_ROLES]
    add r9, r8
    mov eax, QF_ROLE
    cmp rcx, rdx
    jae .out
    cmp byte [r9+rcx], ROLE_USER
    jne .out
.sys:
    dec rdx
    cmp byte [r9+rdx], ROLE_SYSTEM
    je .out
    cmp rdx, rcx
    ja .sys
    mov rax, [r8+DH_OFFS]
    add rax, r8
    mov rsi, [rax+rcx*8]
    mov rdi, [rax+rcx*8+8]
    sub rdi, rsi
    add rsi, [r8+DH_TEXT]
    add rsi, r8
    ; without the blanks around it
.front:
    test rdi, rdi
    jz .len
    cmp byte [rsi], ' '
    ja .back
    inc rsi
    dec rdi
    jmp .front
.back:
    cmp byte [rsi+rdi-1], ' '
    ja .trimmed
    dec rdi
    jmp .back
.trimmed:
    mov eax, QF_LINES
    xor ecx, ecx
.line:
    cmp byte [rsi+rcx], 10
    je .out
    inc rcx
    cmp rcx, rdi
    jb .line
    cmp rdi, MAXLEN * 3
    ja .len

    ; r12 = characters, r13 = letters, r14 = digits, r15 = question marks
    xor r12d, r12d
    xor r13d, r13d
    xor r14d, r14d
    xor r15d, r15d
    lea r8, [low]
    mov byte [r8], ' '
    lea r9, [rsi+rdi]           ; end
    mov r10, rsi
.scan:
    cmp r10, r9
    jae .scanned
    movzx eax, byte [r10]
    inc r10
    inc r12d
    mov ecx, eax
    or ecx, 0x20
    lea edx, [rcx-'a']
    cmp edx, 26
    jb .letter
    lea edx, [rax-'0']
    cmp edx, 10
    jb .digit
    cmp eax, 0x80
    jae .wide
    cmp eax, ' '
    je .space
    jb .odd                     ; a tab, say
    cmp eax, 0x7f
    je .odd
    lea rdx, [odd]
.o:
    mov cl, [rdx]
    inc rdx
    cmp cl, al
    je .odd
    test cl, cl
    jnz .o
    cmp eax, '?'
    je .ask
    xor ecx, ecx                ; the one after it
    cmp r10, r9
    jae .last
    movzx ecx, byte [r10]
.last:
    cmp eax, '$'                ; money is fine, a formula isn't
    je .money
    cmp eax, '('                ; f(x), and calls
    je .paren
    cmp eax, '/'
    jne .space
    cmp cl, '/'
    jne .space
.odd:
    mov eax, QF_ODD
    jmp .out
.ask:
    inc r15d
    jmp .space
.money:
    sub ecx, '0'
    cmp ecx, 10
    jb .space
    jmp .odd
.paren:
    cmp byte [r8], ' '
    je .space
    jmp .odd
.wide:
    ; an accent, or a quote, dash or ... that's not on the keyboard
    cmp eax, 0xc3
    je .accent
    cmp eax, 0xe2
    jne .odd
    cmp byte [r10], 0x80
    jne .odd
    movzx eax, byte [r10+1]
    add r10, 2
    cmp eax, 0xa6
    je .space
    lea edx, [rax-0x93]
    cmp edx, 2
    jb .space
    lea edx, [rax-0x98]
    cmp edx, 2
    jb .space
    jmp .odd
.accent:
    inc r13d
    inc r8
    mov [r8], al
    movzx ecx, byte [r10]
    inc r10
    jmp .put
.letter:
    inc r13d
    jmp .put
.digit:
    inc r14d
    mov ecx, eax
.put:
    inc r8
    mov [r8], cl
    jmp .scan
.space:
    cmp byte [r8], ' '
    je .scan
    mov ecx, ' '
    jmp .put
.scanned:
    cmp byte [r8], ' '          ; one space at the end, too
    je .ended
    inc r8
    mov byte [r8], ' '
.ended:
    mov byte [r8+1], 0
    cmp r12d, MINLEN
    jb .len
    cmp r12d, MAXLEN
    ja .len
    mov eax, QF_DIG
    lea ecx, [r14*4]
    cmp ecx, r13d
    ja .out
    ; 1. or (2) in front, there was a whole list of them. (it has letters, so this stops)
    mov rcx, rsi
    xor r8d, r8d
    cmp byte [rcx], '('
    jne .num
    inc rcx
.num:
    movzx eax, byte [rcx]
    inc rcx
    lea edx, [rax-'0']
    cmp edx, 10
    jae .mark
    inc r8d
    jmp .num
.mark:
    test r8d, r8d
    jz .role
    cmp eax, '.'
    je .item
    cmp eax, ')'
    je .item
    cmp eax, '/'
    jne .role
.item:
    movzx edx, byte [rcx]       ; 1.5 or 24/7 is fine
    sub edx, '0'
    cmp edx, 10
    jae .words
.role:
    lea rdx, [w_role]
    mov ecx, 1
    call has
    test eax, eax
    jnz .words
    lea rdx, [w_text]
    xor ecx, ecx
    call has
    test eax, eax
    jnz .words
    test r15d, r15d
    jnz .fine
    lea rdx, [w_ask]
    mov ecx, 1
    call has
    test eax, eax
    mov eax, QF_ASK
    jz .out
.fine:
    xor eax, eax
    jmp .out
.words:
    mov eax, QF_WORDS
    jmp .out
.len:
    mov eax, QF_LEN
.out:
    mov rcx, rsi
    mov rdx, rdi
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rdx = one of the lists. eax = 1 if a word in low starts with something in there. ecx = 1:
; only look at the first word
has:
    lea r8, [low]               ; at the space in front of a word
.word:
    inc r8
    cmp byte [r8], 0
    je .no
    mov r9, rdx
.item:
    cmp byte [r9], 0
    je .next
    mov r10, r8
.c:
    mov al, [r9]
    inc r9
    test al, al
    jz .yes
    cmp al, [r10]
    lea r10, [r10+1]
    je .c
.skip:
    inc r9
    cmp byte [r9-1], 0
    jne .skip
    jmp .item
.next:
    test ecx, ecx
    jnz .no
.on:
    inc r8
    cmp byte [r8], ' '
    jne .on
    jmp .word
.yes:
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret
