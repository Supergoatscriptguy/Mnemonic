; takes a chat a teacher model wrote apart into messages, checks it, and writes it
; the way chatdocs reads it. easy going about how the markers look, strict about
; what's left once they're gone. it can only see words, not whether an answer is
; true, fits the question, or sounds like a person
default rel
bits 64
%include "lib.inc"
%include "data/docs.inc"
%include "data/convo.inc"

extern freq_of, freq_docs, isword

RUN      equ 4                  ; words in a row that count as copied from the instructions
QUOTE    equ 6                  ; and from the background text, by the user
RUNBITS  equ 14

; a word is this rare if it's in fewer than one in so many documents
RARENAME equ 650
RAREWORD equ 9000               ; one that isn't a name
RAREPAIR equ 9000               ; two capitalized ones together

section .rdata
; role, length, word
roles    db ROLE_USER, 4, "user"
         db ROLE_ASSIST, 9, "assistant"
         db ROLE_USER, 5, "human"
         db ROLE_ASSIST, 2, "ai"
         db 0
; length, word
greets   db 3, "hey", 2, "hi", 5, "hello", 4, "hiya", 4, "heya", 2, "yo", 0
selfs    db 1, "i", 2, "my", 2, "me", 4, "mine", 2, "we", 3, "our", 2, "us", 0
; a question starts with one of these if it has no question mark
asks     db 4, "what", 5, "whats", 3, "who", 4, "whos", 5, "which", 5, "where", 4, "when", 3, "how"
         db 4, "tell", 5, "guess", 0
; these ask from anywhere: i forgot who i was waiting for
marks    db 1, "?", 8, "remember", 6, "remind", 6, "forgot", 0
backs    db 4, "that", 3, "the", 0
; a question about something said before
recallw  db 8, "remember", 6, "remind", 6, "forgot", 6, "forget", 7, "earlier", 9, "mentioned", 5, "again"
         db 6, "i said", 6, "i told", 5, "did i", 0
; what can be in front of the ** that starts a **bold** one, what can't be in front of the one that
; ends it, and what comes after that
opens    db ' ', 9, "([{'", '"', 0
sums     db " 0123456789()[]{}+-*/%^=<>|&~", 9, 0
shuts    db ' ', 9, ".,;:!?)]}'", '"', 0
points   db 4, "this", 5, "these", 5, "those", 0
claimw   db 13, "you mentioned", 8, "you said", 11, "you told me", 0

section .bss
alignb 8
global convo_drops, convo_ndrops, convo_maxasst, convo_maxuser
; phrases that give a chat away, lower case. < in front: only when the assistant says it,
; >: only the user. a byte 1 stands for any number
convo_drops   resq 512
convo_ndrops  resq 1
convo_maxasst resq 1            ; longest message allowed, in bytes
convo_maxuser resq 1
runs     resq 1 << RUNBITS      ; hashes of every RUN words in the instructions

section .text

; rcx = conversation with CV_TEXT, CV_SRC and CV_GIVEN filled in, edx = 1 if it has to
; plant a detail and use it later. eax = C_OK, or what's wrong with it
global convo_parse
convo_parse:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov r15, rcx
    mov [rsp+32], edx
    xor eax, eax
    mov [r15+CV_N], rax
    mov [r15+CV_WHY], rax
    mov [r15+CV_WLEN], rax
    mov [r15+CV_NKEY], rax
    mov rcx, [r15+CV_GIVEN]
    mov rdx, rcx
.fact:
    inc rdx
    cmp byte [rdx-1], 0
    jne .fact
    dec rdx
    mov rax, rdx
    sub rax, rcx
    mov [r15+CV_FLEN], rax
    lea r8, [r15+CV_FACT]
    call lower
    mov rsi, [r15+CV_TEXT]
    mov rdi, [r15+CV_CLEAN]
    call skip_think
.line:
    cmp byte [rsi], 0
    je .eof
    ; this line is [rsi, rbx), the next one starts at r12
    mov rbx, rsi
.end:
    mov al, [rbx]
    test al, al
    jz .got
    cmp al, 10
    je .got
    inc rbx
    jmp .end
.got:
    mov r12, rbx
    test al, al
    jz .lead
    inc r12
.lead:
    cmp rsi, rbx
    jae .next
    cmp byte [rsi], ' '
    ja .trail
    inc rsi
    jmp .lead
.trail:
    cmp byte [rbx-1], ' '
    ja .text
    dec rbx
    jmp .trail
.text:
    call rule
    je .next                    ; a line of dashes
    call marker
    test eax, eax
    jz .more
    mov r13d, eax
    call close
    mov rax, [r15+CV_N]
    cmp rax, MAXMSG
    jae .shape
    mov rcx, rdi
    sub rcx, [r15+CV_CLEAN]
    mov [r15+CV_OFF+rax*4], ecx
    mov [r15+CV_ROLE+rax], r13b
    inc qword [r15+CV_N]
    call unbold
    jnz .extra
    call copy
    jmp .next
.more:
    mov rax, [r15+CV_N]
    test rax, rax
    jz .intro
    mov ecx, [r15+CV_OFF+rax*4-4]
    add rcx, [r15+CV_CLEAN]
    cmp rcx, rdi
    jne .extra                  ; the marker had a line of its own, this is the text
    call unbold
    jnz .extra
    call copy
.next:
    mov rsi, r12
    jmp .line
.intro:
    ; "here's the chat you asked for" is fine, but not if it's a message with a typo in its
    ; marker, or one like USER (turn 1):
    mov rcx, rsi
    mov rdx, rbx
    call shouted
    test eax, eax
    jnz .extra
    call labelled
    jz .next
.extra:
    ; a message is one line. more of them are lists, the teacher's own remarks, and
    ; markers it got wrong (ASSISTENT:)
    mov [r15+CV_WHY], rsi
    sub rbx, rsi
    mov [r15+CV_WLEN], rbx
    jmp .shape
.eof:
    call close
    ; now the checks
    mov r12, [r15+CV_N]
    cmp r12, 2
    jb .shape
    test r12, 1
    jnz .shape
    mov rax, [r15+CV_TURNS]     ; one or two more are fine, but some never find the end
    lea rax, [rax*2+4]
    cmp r12, rax
    ja .shape
    xor ecx, ecx
.role:
    mov eax, ecx
    and eax, 1
    inc eax                     ; user, assistant, user, ...
    cmp al, [r15+CV_ROLE+rcx]
    jne .shape
    inc ecx
    cmp rcx, r12
    jb .role
    xor ecx, ecx
    xor edx, edx
.len:
    mov eax, [r15+CV_LEN+rcx*4]
    test eax, eax
    jz .empty
    add rdx, rax
    mov r8, [convo_maxuser]
    test ecx, 1
    cmovnz r8, [convo_maxasst]
    cmp rax, r8
    ja .long
    inc ecx
    cmp rcx, r12
    jb .len
    mov [r15+CV_BYTES], rdx
    mov rcx, [r15+CV_CLEAN]
    mov rdx, rdi
    mov r8, [r15+CV_LOW]
    call lower
    call source
    call remarks
    test eax, eax
    jnz .shape
    call odd_chars
    test eax, eax
    jnz .chars
    call leaks
    test eax, eax
    jnz .leak
    call copied
    test eax, eax
    jnz .copied
    mov ecx, [rsp+32]
    call knows
    test eax, eax
    jnz .source
    call claims
    test eax, eax
    jnz .claim
    cmp dword [rsp+32], 0
    je .twice
    call recalls
    test eax, eax
    jz .nodetail
.twice:
    call repeats
    test eax, eax
    jnz .repeat
    call keys
    call tally
    xor eax, eax
    jmp .out
.shape:
    mov eax, C_SHAPE
    jmp .out
.empty:
    mov eax, C_EMPTY
    jmp .out
.long:
    mov eax, C_LONG
    jmp .out
.chars:
    mov eax, C_CHARS
    jmp .out
.leak:
    mov eax, C_LEAK
    jmp .out
.copied:
    mov eax, C_COPY
    jmp .out
.source:
    mov eax, C_SOURCE
    jmp .out
.claim:
    mov eax, C_CLAIM
    jmp .out
.nodetail:
    mov eax, C_DETAIL
    jmp .out
.repeat:
    mov eax, C_REPEAT
.out:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; thinking that ended up in the text: rsi moves past </think>
skip_think:
    mov rax, rsi
.ws:
    cmp byte [rax], 0
    je .done
    cmp byte [rax], ' '
    ja .tag
    inc rax
    jmp .ws
.tag:
    cmp dword [rax], '<thi'
    jne .done
.find:
    inc rax
    cmp byte [rax], 0
    je .done
    cmp dword [rax], '</th'
    jne .find
    cmp dword [rax+4], 'ink>'
    jne .find
    lea rsi, [rax+8]
.done:
    ret

; rsi..rbx = a line. zf set if it's nothing but dashes and the like
rule:
    mov rcx, rsi
.next:
    mov al, [rcx]
    cmp al, '-'
    je .ok
    cmp al, '*'
    je .ok
    cmp al, '='
    je .ok
    cmp al, '_'
    je .ok
    cmp al, '`'
    je .ok
    cmp al, '#'
    jne .done
.ok:
    inc rcx
    cmp rcx, rbx
    jb .next
    cmp al, al
.done:
    ret

; rsi..rbx = a line. eax = the role if it starts a message (rsi moves to its text), or 0.
; takes USER: **User:** [ASSISTANT] ### user 1: and so on. uses r13 and r14
marker:
    mov r8, rsi
    xor r13d, r13d              ; * and _ that are still open
    xor r14d, r14d              ; it has a [, 2 = and the ] too
.lead:
    cmp r8, rbx
    jae .no
    mov al, [r8]
    cmp al, '*'
    je .star
    cmp al, '_'
    je .star
    cmp al, '['
    je .bracket
    cmp al, '#'
    je .skip
    cmp al, '<'
    je .skip
    cmp al, '-'
    je .skip
    cmp al, ' '
    jne .word
    jmp .skip
.star:
    inc r13d
    jmp .skip
.bracket:
    mov r14d, 1
.skip:
    inc r8
    jmp .lead
.word:
    lea r9, [roles]
.try:
    movzx eax, byte [r9]
    test eax, eax
    jz .no
    movzx ecx, byte [r9+1]
    lea r10, [r8+rcx]
    cmp r10, rbx
    ja .other
    xor edx, edx
.cmp:
    mov r11b, [r8+rdx]
    or r11b, 0x20
    cmp r11b, [r9+rdx+2]
    jne .other
    inc edx
    cmp edx, ecx
    jb .cmp
.tail:
    cmp r10, rbx
    jae .alone
    mov r11b, [r10]
    inc r10
    cmp r11b, ':'
    je .colon
    cmp r11b, ' '
    je .tail
    cmp r14d, 2
    je .closed
    cmp r11b, ']'
    je .close
    cmp r11b, '>'
    je .tail
    cmp r11b, '*'
    je .shut
    cmp r11b, '_'
    je .shut
    sub r11b, '0'
    cmp r11b, 10
    jb .tail
.other:
    lea r9, [r9+rcx+2]
    jmp .try
.shut:
    dec r13d
    jmp .tail
.close:
    inc r14d                    ; [USER] can do without a colon
    cmp r14d, 2
    je .tail
    jmp .other
.closed:
    lea rsi, [r10-1]
    ret
.alone:
    test byte [r8], 0x20        ; a line that just says USER is a marker, "user" isn't
    jnz .no
    mov rsi, rbx
    ret
.colon:
    ; **USER:** closes after the colon. any other star is part of the text
    test r13d, r13d
    jle .space
    cmp r10, rbx
    jae .found
    cmp byte [r10], '*'
    je .bold
    cmp byte [r10], '_'
    jne .space
.bold:
    inc r10
    dec r13d
    jmp .colon
.space:
    cmp r10, rbx
    jae .found
    cmp byte [r10], ' '
    jne .found
    inc r10
    jmp .space
.found:
    mov rsi, r10
    ret
.no:
    xor eax, eax
    ret

; rcx..rdx = text. eax = 1 if there's a word of 4 capitals or more with a colon after it
; in there, rcx = where, rdx = its end
shouted:
    xor eax, eax                ; capitals in a row
.next:
    cmp rcx, rdx
    jae .no
    movzx r8d, byte [rcx]
    inc rcx
    cmp r8b, ':'
    je .colon
    sub r8d, 'A'
    cmp r8d, 26
    jae .other
    inc eax
    jmp .next
.other:
    xor eax, eax
    jmp .next
.colon:
    cmp eax, 4
    jb .other
    mov rdx, rcx
    not rax
    add rcx, rax
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; rsi..rbx = a line. zf clear if it starts with one word and a colon, with nothing between them
; but digits, signs and things in brackets
labelled:
    lea r9, [isword]
    lea rdx, [rsi+30]
    cmp rdx, rbx
    cmova rdx, rbx
    mov rcx, rsi
.lead:
    cmp rcx, rdx
    jae .no
    movzx eax, byte [rcx]
    inc rcx
    cmp byte [r9+rax], 0
    je .lead
.word:
    cmp rcx, rdx
    jae .no
    movzx eax, byte [rcx]
    inc rcx
    cmp byte [r9+rax], 0
    jne .word
.after:
    cmp al, ':'
    je .yes
    cmp al, '('
    jne .skip
.group:
    cmp rcx, rdx
    jae .no
    inc rcx
    cmp byte [rcx-1], ')'
    jne .group
.skip:
    cmp rcx, rdx
    jae .no
    movzx eax, byte [rcx]
    inc rcx
    lea r8d, [rax-'0']
    cmp r8d, 10
    jb .skip
    cmp byte [r9+rax], 0
    je .after
.no:
    cmp eax, eax
    ret
.yes:
    test esp, esp
    ret

; rsi..rbx = a message. zf clear if there's a ** in it that isn't clearly **bold**, like in 2**10,
; f(**kw) and x ** 2. copy takes them all out, and those would turn into something else
unbold:
    mov rcx, rsi
    xor r8d, r8d                ; inside `code`
    xor r10d, r10d              ; inside **bold**
.next:
    lea rdx, [rcx+1]
    cmp rdx, rbx
    jae .end
    cmp word [rcx], '**'
    je .stars
    cmp byte [rcx], '`'
    mov rcx, rdx
    jne .next
    cmp byte [rcx], '`'         ; a few in a row are one
    je .next
    xor r8d, 1
    jmp .next
.stars:
    inc rdx
    test r8d, r8d
    jz .front
    mov rax, rdx                ; only if there's another ` to end it
.close:
    cmp rax, rbx
    jae .front
    inc rax
    cmp byte [rax-1], '`'
    jne .close
    jmp .yes
.front:
    mov eax, ' '                ; what's in front of it
    cmp rcx, rsi
    je .behind
    mov al, [rcx-1]
    cmp word [rcx-3], 0x80e2    ; a curly quote or a long dash
    jne .behind
    mov al, '"'
.behind:
    mov ecx, ' '
    cmp rdx, rbx
    jae .which
    mov cl, [rdx]
    cmp word [rdx], 0x80e2
    jne .which
    mov cl, '"'
.which:
    xor r11d, r11d              ; 1 = it can start one, 2 = it can end one
    cmp cl, ' '
    jbe .ends
    lea r9, [opens]
    call among
    jne .ends
    inc r11d
.ends:
    lea r9, [sums]
    call among
    je .turn
    mov al, cl
    lea r9, [shuts]
    call among
    jne .turn
    add r11d, 2
.turn:
    lea eax, [r10+1]            ; whose turn it is. both, like in "**", is no good either
    cmp r11d, eax
    jne .out
    xor r10d, 1
    mov rcx, rdx
    jmp .next
.end:
    test r10d, r10d
.out:
    ret
.yes:
    test esp, esp
    ret

; zf set if al is one of the characters at r9
among:
    cmp al, [r9]
    je .done
    inc r9
    cmp byte [r9-1], 0
    jne among
    test esp, esp
.done:
    ret

; appends rsi..rbx at rdi without **bold**, and with plain quotes and spaces
copy:
    cmp rsi, rbx
    jae .done
    lodsb
    cmp al, '*'
    je .star
    cmp al, 0xe2
    je .e2
    cmp al, 0xc2
    je .c2
.put:
    stosb
    jmp copy
.star:
    cmp byte [rsi], '*'
    jne .put
    inc rsi
    jmp copy
.c2:
    cmp byte [rsi], 0xa0        ; no-break space
    jne .put
    inc rsi
    mov al, ' '
    jmp .put
.e2:
    cmp byte [rsi], 0x80
    jne .put
    mov cl, [rsi+1]
    mov dl, "'"
    cmp cl, 0x98
    je .plain
    cmp cl, 0x99
    je .plain
    mov dl, '"'
    cmp cl, 0x9c
    je .plain
    cmp cl, 0x9d
    je .plain
    mov dl, '-'
    cmp cl, 0x91                ; no-break hyphen
    je .plain
    mov dl, ' '
    cmp cl, 0xaf
    jne .put
.plain:
    mov al, dl
    add rsi, 2
    jmp .put
.done:
    ret

; ends the open message at rdi, if there is one
close:
    mov rax, [r15+CV_N]
    test rax, rax
    jz .done
    mov ecx, [r15+CV_OFF+rax*4-4]
    add rcx, [r15+CV_CLEAN]
.trim:
    cmp rdi, rcx
    jbe .len
    cmp byte [rdi-1], ' '
    ja .quotes
    dec rdi
    jmp .trim
.quotes:
    ; the whole message in quotes: take them off
    cmp byte [rcx], '"'
    jne .len
    cmp byte [rdi-1], '"'
    jne .len
    lea rdx, [rcx+1]
    lea r8, [rdi-1]
.in:
    cmp rdx, r8
    jae .bare
    cmp byte [rdx], '"'
    je .len                     ; they're "separate" ones
    inc rdx
    jmp .in
.bare:
    jne .len                    ; a single quote character
    inc rcx
    dec rdi
    inc dword [r15+CV_OFF+rax*4-4]
.len:
    mov rdx, rdi
    sub rdx, rcx
    mov [r15+CV_LEN+rax*4-4], edx
.done:
    ret

; rcx..rdx -> r8 in lower case, 0 terminated. same length, with dashes and dots from
; outside ascii as spaces, or they'd glue words together
lower:
.next:
    cmp rcx, rdx
    jae .done
    movzx eax, byte [rcx]
    inc rcx
    lea r9d, [rax-'A']
    cmp r9d, 26
    jb .up
    cmp al, 0xe2
    jne .put
    cmp byte [rcx], 0x80
    jne .put
    mov word [r8], '  '
    add r8, 2
    add rcx, 2
    mov al, ' '
    jmp .put
.up:
    or al, 0x20
.put:
    mov [r8], al
    inc r8
    jmp .next
.done:
    mov byte [r8], 0
    ret

; the background text, cleaned up in place like the messages, and in lower case
source:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, [r15+CV_SRC]
    mov rbx, rsi
.len:
    inc rbx
    cmp byte [rbx-1], 0
    jne .len
    dec rbx
    mov rdi, rsi
    call copy
    mov byte [rdi], 0
    mov rcx, [r15+CV_SRC]
    mov rdx, rdi
    mov rax, rdi
    sub rax, rcx
    mov [r15+CV_SLEN], rax
    mov r8, [r15+CV_SLOW]
    call lower
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = message number. rcx, rdx = its lower case text and the end of that
bounds:
    mov eax, [r15+CV_OFF+rcx*4]
    mov edx, [r15+CV_LEN+rcx*4]
    mov rcx, [r15+CV_LOW]
    add rcx, rax
    add rdx, rcx
    ret

; rcx..rdx = text, r8 = phrase, r9 = its length, a byte 1 in it is any number.
; rax = where it is as whole words and rdx = where it ends there, or rax = 0
global convo_find
convo_find:
find:
    push rbx
    push rsi
    push rdi
    lea r11, [isword]
    mov rsi, rcx
    mov rdi, rdx
    add r9, r8
    cmp r8, r9
    jae .no
.at:
    cmp rcx, rdi
    jae .no
    mov rax, rcx
    mov r10, r8
.cmp:
    cmp r10, r9
    jae .edges
    cmp rax, rdi
    jae .next
    mov bl, [r10]
    cmp bl, 1
    je .num
    cmp bl, [rax]
    jne .next
    inc r10
    inc rax
    jmp .cmp
.num:
    movzx ebx, byte [rax]
    sub ebx, '0'
    cmp ebx, 10
    jae .next
.digit:
    inc rax
    cmp rax, rdi
    jae .numend
    movzx ebx, byte [rax]
    sub ebx, '0'
    cmp ebx, 10
    jb .digit
.numend:
    inc r10
    jmp .cmp
.next:
    inc rcx
    jmp .at
.edges:
    ; not from the middle of a word, and not up to one
    cmp rcx, rsi
    je .right
    movzx ebx, byte [rcx-1]
    movzx edx, byte [r8]
    mov bl, [r11+rbx]
    test bl, [r11+rdx]
    jnz .next
.right:
    cmp rax, rdi
    jae .yes
    movzx ebx, byte [rax]
    movzx edx, byte [rax-1]
    mov bl, [r11+rbx]
    test bl, [r11+rdx]
    jnz .next
.yes:
    mov rdx, rax
    mov rax, rcx
    pop rdi
    pop rsi
    pop rbx
    ret
.no:
    xor eax, eax
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx..rdx = text, r8 = one of the lists up there. rax and rdx like find, for the first
; word of the list that's in the text
find_any:
    push rsi
    push rdi
    push r12
    sub rsp, 32
    mov rsi, rcx
    mov rdi, rdx
    mov r12, r8
.next:
    movzx r9d, byte [r12]
    test r9d, r9d
    jz .no
    lea r8, [r12+1]
    lea r12, [r8+r9]
    mov rcx, rsi
    mov rdx, rdi
    call find
    test rax, rax
    jz .next
    jmp .done
.no:
    xor eax, eax
.done:
    add rsp, 32
    pop r12
    pop rdi
    pop rsi
    ret

; rsi..rdi = lower case text. rax = the next word and rsi = its end, rax = 0 if there are no more
next_word:
    lea r11, [isword]
.skip:
    cmp rsi, rdi
    jae .none
    movzx eax, byte [rsi]
    cmp byte [r11+rax], 0
    jne .in
    inc rsi
    jmp .skip
.in:
    mov rax, rsi
.ch:
    inc rsi
    cmp rsi, rdi
    jae .done
    movzx edx, byte [rsi]
    cmp byte [r11+rdx], 0
    jne .ch
.done:
    ret
.none:
    xor eax, eax
    ret

; rcx = a word, rdx = its end. cf set if it says something, so not that, with, today, ...
content:
    push rbx
    sub rsp, 32
    sub rdx, rcx
    cmp rdx, 3
    jb .no
    call freq_of
    imul eax, eax, 10
    cmp rax, [freq_docs]        ; sets cf
    jmp .done
.no:
    clc
.done:
    lea rsp, [rsp+32]           ; keeps the flags
    pop rbx
    ret

; rcx..rdx and r8..r9 = two words. zf set if they're close enough: walk, walked, walks
same_stem:
    sub rdx, rcx
    sub r9, r8
    mov r10, rdx                ; the shorter one's length
    mov r11, r9
    cmp rdx, r9
    cmova r10, r9
    cmova r11, rdx
    xor eax, eax
.cmp:
    cmp rax, r10
    jae .short
    mov dl, [rcx+rax]
    cmp dl, [r8+rax]
    jne .end
    inc eax
    jmp .cmp
.short:
    sub r11, r10                ; all of the short one, and the other has a letter or two more
    cmp r11, 2
    jbe .yes
.end:
    cmp eax, 5
    jae .yes
    test esp, esp               ; clears zf
    ret
.yes:
    cmp eax, eax
    ret

; things in a message that aren't talk: a second marker, or a comment by the teacher in
; brackets. eax = 1 if there are any
remarks:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    xor ebx, ebx
.msg:
    mov rcx, rbx
    call bounds
    mov rax, [r15+CV_CLEAN]     ; shouted needs the capitals
    sub rax, [r15+CV_LOW]
    lea rsi, [rcx+rax]
    lea rdi, [rdx+rax]
    mov rcx, rsi
    mov rdx, rdi
    call shouted
    test eax, eax
    jnz .yes
    mov rcx, rsi
    mov rdx, rdi
    cmp byte [rsi], '('
    je .yes
    cmp byte [rsi], '['
    je .yes
    cmp byte [rdi-1], ')'
    jne .next
    lea rcx, [rdi-1]
.back:
    dec rcx
    cmp rcx, rsi
    jbe .next
    cmp byte [rcx], '('
    jne .back
    ; one that starts after the end of a sentence
    mov rax, rcx
.space:
    dec rax
    cmp byte [rax], ' '
    je .space
    cmp byte [rax], '.'
    je .yes
    cmp byte [rax], '!'
    je .yes
    cmp byte [rax], '?'
    je .yes
.next:
    inc ebx
    cmp rbx, [r15+CV_N]
    jb .msg
    xor eax, eax
    jmp .done
.yes:
    mov [r15+CV_WHY], rcx
    sub rdx, rcx
    mov [r15+CV_WLEN], rdx
    mov eax, 1
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; eax = 1 if there's something that's not latin or greek letters, everyday signs or
; punctuation. emoji, U+FFFD, box drawing, other alphabets. long dashes are fine in a
; reply, but nobody types them
odd_chars:
    push rbx
    sub rsp, 32
    xor ebx, ebx
.msg:
    mov rcx, rbx
    call bounds
    mov rax, [r15+CV_CLEAN]     ; the dashes are gone in the other one
    sub rax, [r15+CV_LOW]
    add rcx, rax
    add rdx, rax
.next:
    cmp rcx, rdx
    jae .end
    movzx eax, byte [rcx]
    inc rcx
    cmp al, 0x7f
    jb .next
    lea r8, [rcx-1]
    cmp al, 0xc2
    je .latin1
    jb .odd                     ; the middle of something
    cmp al, 0xcf
    jbe .two
    cmp al, 0xe2
    jne .odd
    mov al, [rcx]
    add rcx, 2
    cmp al, 0x80
    je .dash
    cmp al, 0x82                ; the euro
    je .next
    cmp al, 0x88                ; minus, almost equal
    je .next
    cmp al, 0x89
    je .next
    jmp .odd
.dash:
    mov al, [rcx-1]
    cmp al, 0xa6                ; three dots
    je .next
    sub al, 0x93
    cmp al, 2
    jae .odd                    ; bullets, invisible ones
    test ebx, 1
    jnz .next
    jmp .odd
.latin1:
    cmp byte [rcx], 0xa0
    jb .odd                     ; control characters
.two:
    inc rcx
    jmp .next
.odd:
    mov [r15+CV_WHY], r8
    mov qword [r15+CV_WLEN], 0  ; half a character doesn't print
    mov eax, 1
    jmp .done
.end:
    inc ebx
    cmp rbx, [r15+CV_N]
    jb .msg
    xor eax, eax
.done:
    add rsp, 32
    pop rbx
    ret

; eax = 1 if any message has one of the phrases that don't belong
leaks:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    xor ebx, ebx
.msg:
    xor esi, esi
.phrase:
    cmp rsi, [convo_ndrops]
    jae .next
    lea rax, [convo_drops]
    mov r8, [rax+rsi*8]
    inc esi
    mov al, ROLE_ASSIST
    cmp byte [r8], '<'
    je .only
    mov al, ROLE_USER
    cmp byte [r8], '>'
    jne .all
.only:
    cmp al, [r15+CV_ROLE+rbx]
    jne .phrase
    inc r8
.all:
    mov r9, r8
.len:
    inc r9
    cmp byte [r9], 0
    jne .len
    sub r9, r8
    mov rcx, rbx
    call bounds
    call find
    test rax, rax
    jz .phrase
    mov [r15+CV_WHY], rax
    sub rdx, rax
    mov [r15+CV_WLEN], rdx
    mov eax, 1
    jmp .done
.next:
    inc ebx
    cmp rbx, [r15+CV_N]
    jb .msg
    xor eax, eax
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = an instruction file's text. from now on chats that share RUN words in a row with
; it get dropped. nothing in the instructions may end up in the training data
global convo_teach
convo_teach:
    push rbx
    sub rsp, 32
    mov rdx, rcx
.len:
    inc rdx
    cmp byte [rdx-1], 0
    jne .len
    dec rdx
    mov r8d, 1
    call word_runs
    add rsp, 32
    pop rbx
    ret

; eax = 1 if a message has a run of words from the instructions
copied:
    push rbx
    sub rsp, 32
    xor ebx, ebx
.msg:
    mov rcx, rbx
    call bounds
    xor r8d, r8d
    call word_runs
    test rax, rax
    jz .next
    mov [r15+CV_WHY], rax
    sub rdx, rax
    mov [r15+CV_WLEN], rdx
    mov eax, 1
    jmp .done
.next:
    inc ebx
    cmp rbx, [r15+CV_N]
    jb .msg
    xor eax, eax
.done:
    add rsp, 32
    pop rbx
    ret

; rcx..rdx = text, r8d = 1 to remember every run of RUN words in it, 0 to look for the first
; one we know: rax = where, rdx = its end, rax = 0 if there's none. case and punctuation
; don't matter. braces and bars (from the placeholders) end a run
word_runs:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    push rbp
    sub rsp, 40
    mov rsi, rcx
    mov rdi, rdx
    mov ebp, r8d
    mov r11, 0x100000001b3
.reset:
    xor ebx, ebx                ; words in the run so far
.word:
    cmp rsi, rdi
    jae .none
    movzx eax, byte [rsi]
    lea rcx, [isword]
    cmp byte [rcx+rax], 0
    jne .in
    inc rsi
    cmp al, '{'
    je .reset
    cmp al, '}'
    je .reset
    cmp al, '|'
    je .reset
    jmp .word
.in:
    ; r12 r13 r14 r15 = the last four words, [rsp..] = where they started
    mov r12, r13
    mov r13, r14
    mov r14, r15
    movups xmm0, [rsp+8]
    mov rax, [rsp+24]
    movups [rsp], xmm0
    mov [rsp+16], rax
    mov [rsp+24], rsi
    mov r15, 0xcbf29ce484222325
.ch:
    movzx eax, byte [rsi]
    lea edx, [rax-'A']
    cmp edx, 26
    jae .low
    or al, 0x20
.low:
    xor r15, rax
    imul r15, r11
.more:
    inc rsi
    cmp rsi, rdi
    jae .end
    movzx eax, byte [rsi]
    cmp byte [rcx+rax], 0
    jne .ch
    cmp al, "'"                 ; don't = dont
    jne .end
    lea rax, [rsi+1]
    cmp rax, rdi
    jae .end
    movzx eax, byte [rax]
    cmp byte [rcx+rax], 0
    jne .more
.end:
    inc ebx
    cmp ebx, RUN
    jb .word
    mov rax, r12
    imul rax, r11
    xor rax, r13
    imul rax, r11
    xor rax, r14
    imul rax, r11
    xor rax, r15
    imul rax, r11
    or rax, 1                   ; 0 = free
    mov rdx, rax
    shr rdx, 64 - RUNBITS
    lea r8, [runs]
.probe:
    mov r9, [r8+rdx*8]
    test r9, r9
    jz .free
    cmp r9, rax
    je .have
    inc edx
    and edx, (1 << RUNBITS) - 1
    jmp .probe
.free:
    test ebp, ebp
    jz .word
    mov [r8+rdx*8], rax
    jmp .word
.have:
    test ebp, ebp
    jnz .word
    mov rax, [rsp]
    mov rdx, rsi
    jmp .done
.none:
    xor eax, eax
.done:
    add rsp, 40
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; r12..r13 = words. zf clear if a reply before message rbx has them
said:
    push rsi
    sub rsp, 32
    mov esi, 1
.next:
    cmp rsi, rbx
    jae .no
    mov rcx, rsi
    call bounds
    mov r8, r12
    mov r9, r13
    sub r9, r12
    call find
    test rax, rax
    jnz .done
    add esi, 2
    jmp .next
.no:
    xor eax, eax
.done:
    lea rsp, [rsp+32]           ; keeps the flags
    pop rsi
    ret

; r12..r13 = words. rax = where they are in the background text (lower case), or 0
in_source:
    sub rsp, 40
    mov rcx, [r15+CV_SLOW]
    mov rdx, rcx
    add rdx, [r15+CV_SLEN]
    mov r8, r12
    mov r9, r13
    sub r9, r12
    call find
    add rsp, 40
    ret

; r12..r13 = a word, rax = where it is in the background text. eax = 1 if it's a name in
; there: a capital that isn't the start of a sentence
is_name:
    sub rsp, 40
.at:
    mov rcx, rax
    sub rcx, [r15+CV_SLOW]
    add rcx, [r15+CV_SRC]
    movzx edx, byte [rcx]
    sub edx, 'A'
    cmp edx, 26
    jae .again
    mov rdx, [r15+CV_SRC]
.back:
    cmp rcx, rdx
    jbe .again
    dec rcx
    cmp byte [rcx], ' '
    je .back
    jb .again                   ; a line break
    cmp byte [rcx], '.'
    je .again
    cmp byte [rcx], '?'
    je .again
    cmp byte [rcx], '!'
    je .again
    cmp byte [rcx], '"'
    je .again
    cmp byte [rcx], ':'
    je .again
    mov eax, 1
    jmp .done
.again:
    lea rcx, [rax+1]
    mov rdx, [r15+CV_SLOW]
    add rdx, [r15+CV_SLEN]
    mov r8, r12
    mov r9, r13
    sub r9, r12
    call find
    test rax, rax
    jnz .at
.done:
    add rsp, 40
    ret

; eax = 1 if the user knows something that only a reader of the background text can know:
; a number, a name or a word from it that hardly anyone uses, or half a sentence, that the
; assistant hasn't said yet. what it can't see is a question that only makes sense
; after reading it but uses common words. ecx = 1 if the first message isn't about the text
; but has the detail in it
knows:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    cmp qword [r15+CV_SLEN], 0
    je .no
    lea ebx, [rcx*2]
    cmp rbx, [r15+CV_N]
    jae .no
    ; a question that starts with "this method" is about something only we can see
    mov rcx, rbx
    call bounds
    lea r8, [points]
    call find_any
    mov r12, rax
    mov r13, rdx
    test rax, rax
    jnz .yes
.msg:
    mov rcx, rbx
    call bounds
    mov rsi, rcx
    mov rdi, rdx
.word:
    call next_word
    test rax, rax
    jz .next
    mov r12, rax
    mov r13, rsi
    call in_source
    test rax, rax
    jz .word
    mov r14, rax
    call said
    jnz .run
    mov rcx, r12
    mov rdx, r13
    sub rdx, r12
    cmp rdx, 1                  ; 7 can come from anywhere, 44 can't
    je .run
    movzx eax, byte [r12]
    sub eax, '0'
    cmp eax, 10
    jb .yes
    cmp rdx, 2
    je .run
    call freq_of
    mov [rsp+32], eax
    imul rax, rax, RAREWORD
    cmp rax, [freq_docs]
    jb .yes
    mov eax, [rsp+32]
    imul rax, rax, RARENAME
    cmp rax, [freq_docs]
    jae .pair
    mov rax, r14
    call is_name
    test eax, eax
    jnz .yes
.pair:
    ; Copper Harbor
    mov r14, rsi
    call next_word
    test rax, rax
    jz .last
    mov r13, rsi
    mov rsi, r14
    dec rax
    cmp rax, r14
    jne .run
    mov rcx, [r15+CV_CLEAN]
    sub rcx, [r15+CV_LOW]
    call caps
    jae .run
    call in_source
    test rax, rax
    jz .run
    push r12
    push r14
    lea rdx, [r14+1]
    sub rdx, r12                ; to the second word
    lea r14, [rax+rdx-1]
    mov r12, rax
    mov rcx, [r15+CV_SRC]
    sub rcx, [r15+CV_SLOW]
    call caps
    pop r14
    pop r12
    jae .run
    call said
    jnz .run
    mov rcx, r12
    mov rdx, r13
    sub rdx, r12
    call freq_of
    imul rax, rax, RAREPAIR
    cmp rax, [freq_docs]
    jb .yes
.run:
    ; QUOTE words in a row
    mov r14, rsi
    mov dword [rsp+32], QUOTE - 1
.more:
    call next_word
    test rax, rax
    jz .last
    dec dword [rsp+32]
    jnz .more
    mov r13, rsi
    mov rsi, r14
    call in_source
    test rax, rax
    jz .word
    call said
    jz .yes
    jmp .word
.last:
    mov rsi, r14
    jmp .word
.next:
    add ebx, 2
    cmp rbx, [r15+CV_N]
    jb .msg
.no:
    xor eax, eax
    jmp .done
.yes:
    mov [r15+CV_WHY], r12
    sub r13, r12
    mov [r15+CV_WLEN], r13
    mov eax, 1
.done:
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; r12 = a word, r14 = the space before the next one, rcx = from there to the text with its
; capitals. cf set if both have one
caps:
    movzx eax, byte [r12+rcx]
    movzx edx, byte [r14+rcx+1]
    sub eax, 'A'
    sub edx, 'A'
    cmp eax, edx
    cmovb eax, edx
    cmp eax, 26                 ; a small letter or a digit is above that either way
    ret

; eax = 1 if a reply says "you mentioned ..." and none of what follows was said by the user
claims:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    mov ebx, 1
.msg:
    mov rcx, rbx
    call bounds
    mov rdi, rdx
    lea r8, [claimw]
    call find_any
    test rax, rax
    jz .next
    mov [rsp+32], rax
    mov rsi, rdx
    mov rax, rdx                ; until the clause ends
.clause:
    cmp rax, rdi
    jae .words
    mov cl, [rax]
    cmp cl, '.'
    je .words
    cmp cl, ','
    je .words
    cmp cl, '?'
    je .words
    cmp cl, '!'
    je .words
    inc rax
    jmp .clause
.words:
    mov rdi, rax
    xor r14d, r14d              ; words that say something
.word:
    call next_word
    test rax, rax
    jz .judge
    mov r12, rax
    mov r13, rsi
    mov rcx, rax
    mov rdx, rsi
    call content
    jnc .word
    mov rcx, r12
    mov rdx, r13
    lea r8, [recallw]
    call find_any
    test rax, rax
    jnz .word
    inc r14d
    call user_said
    jnz .next
    jmp .word
.judge:
    test r14d, r14d
    jz .next
    mov rax, [rsp+32]
    mov [r15+CV_WHY], rax
    sub rdi, rax
    mov [r15+CV_WLEN], rdi
    mov eax, 1
    jmp .done
.next:
    add ebx, 2
    cmp rbx, [r15+CV_N]
    jb .msg
    xor eax, eax
.done:
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; r12..r13 = a word. zf clear if the user said it, or something close, before message rbx
user_said:
    push rbx
    sub rsp, 32
.next:
    sub ebx, 1
    js .no
    test ebx, 1
    jnz .next
    mov rcx, rbx
    call has_stem
    jz .next
    jmp .done
.no:
    xor eax, eax
.done:
    lea rsp, [rsp+32]
    pop rbx
    ret

; r12..r13 = a word, rcx = message. zf clear if there's one like it in there
has_stem:
    push rsi
    push rdi
    sub rsp, 40
    call bounds
    mov rsi, rcx
    mov rdi, rdx
.next:
    call next_word
    test rax, rax
    jz .done
    mov rcx, r12
    mov rdx, r13
    mov r8, rax
    mov r9, rsi
    call same_stem
    jne .next
    test esp, esp
.done:
    lea rsp, [rsp+40]
    pop rdi
    pop rsi
    ret

; eax = 1 if the user says the detail early on and asks for it later, without saying it
; again, and the reply has it. that the detail just turns up again isn't enough, but
; nobody checks if the question fits it
recalls:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rsi, [r15+CV_FLEN]
    lea rdi, [r15+CV_FACT]
    call solid
    jnc .no
    xor ebx, ebx
    call .in
    jnz .planted
    mov ebx, 2                  ; the first or the second thing the user says
    call .in
    jz .no
.planted:
    call greeted
    jnz .no
    add ebx, 5
.reply:
    cmp rbx, [r15+CV_N]
    jae .no
    call .in
    jz .next
    ; nobody said it in the question, or in the whole exchange before that
    lea r12, [rbx-3]
.before:
    dec ebx
    call .in
    jnz .said
    cmp rbx, r12
    ja .before
    lea rbx, [r12+2]
    call asked
    test eax, eax
    jnz .done
.said:
    lea rbx, [r12+3]
.next:
    add ebx, 2
    jmp .reply
.no:
    xor eax, eax
.done:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; rdi, rsi = the detail and its length. zf clear if message rbx has it
.in:
    cmp rbx, [r15+CV_N]
    jae .past
    sub rsp, 40
    mov rcx, rbx
    call bounds
    mov r8, rdi
    mov r9, rsi
    call find
    add rsp, 40
    test rax, rax
    ret
.past:
    xor eax, eax
    ret

; rdi, rsi = the detail and its length. cf set if it has a word that isn't all over the
; place, or a number with two digits. nobody can tell "it" or "today" was remembered
solid:
    push rsi
    push rdi
    push r12
    sub rsp, 32
    mov rax, rsi
    mov rsi, rdi
    add rdi, rax
.next:
    call next_word
    test rax, rax
    jz .done                    ; cf is clear
    mov rcx, rax
    mov rdx, rsi
    sub rdx, rax
    movzx eax, byte [rcx]
    sub eax, '0'
    cmp eax, 10
    jae .word
    cmp rdx, 2
    jb .next
    stc
    jmp .done
.word:
    mov rdx, rsi
    call content
    jnc .next
.done:
    lea rsp, [rsp+32]
    pop r12
    pop rdi
    pop rsi
    ret

; rdi, rsi = the detail and its length, rbx = the message with it. zf clear if that's
; "hey <detail>" or "hello, <detail>!", which gives the assistant a name
greeted:
    push r12
    push r13
    push r14
    sub rsp, 32
    mov rcx, rbx
    call bounds
    mov r12, rcx
    mov r13, rdx
    mov r14, rsi
    push rsi
    push rdi
    mov rsi, rcx
    mov rdi, rdx
    call next_word
    mov rdx, rsi
    pop rdi
    pop rsi
    cmp rax, r12
    jne .no
    mov r12, rdx                ; after the first word
    mov rcx, rax
    lea r8, [greets]
    call find_any
    test rax, rax
    jz .no
    xor ecx, ecx                ; a comma came before it
.gap:
    lea rax, [r12+r14]
    cmp rax, r13
    ja .no
    movzx eax, byte [r12]
    cmp al, ' '
    je .skip
    cmp al, ','
    jne .cmp
    inc ecx
.skip:
    inc r12
    jmp .gap
.cmp:
    xor edx, edx
.ch:
    mov al, [rdi+rdx]
    cmp al, [r12+rdx]
    jne .no
    inc rdx
    cmp rdx, r14
    jb .ch
    add r12, r14
    cmp r12, r13
    jae .yes
    movzx eax, byte [r12]
    cmp al, "'"                 ; hey maya's here
    je .no
    test ecx, ecx
    jz .yes
    cmp al, ' '                 ; "hey, maya came by" is about her
    je .no
.yes:
    test esp, esp
    jmp .done
.no:
    xor eax, eax
.done:
    lea rsp, [rsp+32]
    pop r14
    pop r13
    pop r12
    ret

; rbx = the user's message before the reply. eax = 1 if it's a question that's about
; themselves or about something from before. it doesn't have to share a word with the
; message that has the detail in it, people ask for a latte with "what was that drink i had?"
asked:
    push rsi
    push rdi
    push r12
    sub rsp, 32
    mov rcx, rbx
    call bounds
    mov r12, rcx
    mov rsi, rcx
    mov rdi, rdx
    call next_word
    test rax, rax
    jz .done
    mov rcx, rax
    mov rdx, rsi
    mov rsi, r12
    lea r8, [asks]
    call find_any
    mov r12, rax                ; the first word asks
    test rax, rax
    jnz .about
    mov rcx, rsi
    mov rdx, rdi
    lea r8, [marks]
    call find_any
    test rax, rax
    jz .done
.about:
    mov rcx, rsi
    mov rdx, rdi
    lea r8, [selfs]
    call find_any
    test rax, rax
    jnz .yes
    mov rcx, rsi
    mov rdx, rdi
    lea r8, [recallw]
    call find_any
    test rax, rax
    jnz .yes
    test r12, r12
    jz .done
    mov rcx, rsi                ; what was the apartment number?
    mov rdx, rdi
    lea r8, [backs]
    call find_any
    test rax, rax
    jz .done
.yes:
    mov eax, 1
.done:
    add rsp, 32
    pop r12
    pop rdi
    pop rsi
    ret

; eax = 1 if somebody says the same thing twice
repeats:
    push rsi
    push rdi
    xor r8d, r8d
.a:
    lea r9, [r8+2]
.b:
    cmp r9, [r15+CV_N]
    jae .next
    mov ecx, [r15+CV_LEN+r8*4]
    cmp ecx, [r15+CV_LEN+r9*4]
    jne .no
    mov esi, [r15+CV_OFF+r8*4]
    mov edi, [r15+CV_OFF+r9*4]
    add rsi, [r15+CV_LOW]
    add rdi, [r15+CV_LOW]
    repe cmpsb
    je .yes
.no:
    add r9, 2
    jmp .b
.next:
    inc r8
    cmp r8, [r15+CV_N]
    jb .a
    xor eax, eax
    jmp .done
.yes:
    mov eax, 1
.done:
    pop rdi
    pop rsi
    ret

; rcx..rdx = text. its hash goes into CV_KEYS, if it isn't in there yet
add_key:
    mov rax, 0xcbf29ce484222325
    mov r8, 0x100000001b3
.ch:
    cmp rcx, rdx
    jae .end
    movzx r9d, byte [rcx]
    xor rax, r9
    imul rax, r8
    inc rcx
    jmp .ch
.end:
    or rax, 1
    xor ecx, ecx
.next:
    cmp rcx, [r15+CV_NKEY]
    jae .new
    cmp rax, [r15+CV_KEYS+rcx*8]
    je .done
    inc ecx
    jmp .next
.new:
    cmp ecx, MAXKEYS
    jae .done
    mov [r15+CV_KEYS+rcx*8], rax
    inc qword [r15+CV_NKEY]
.done:
    ret

; the name or thing the chat was given is a key if it's in there, and so are other names in
; chats about the user's life: capitals inside a sentence, on a word that isn't common
; (Monday is). with a background text those are the subject's
keys:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rcx, [r15+CV_LOW]
    mov rax, [r15+CV_N]
    mov edx, [r15+CV_OFF+rax*4-4]
    add rdx, rcx
    mov eax, [r15+CV_LEN+rax*4-4]
    add rdx, rax
    lea r8, [r15+CV_FACT]
    mov r9, [r15+CV_FLEN]
    call find
    test rax, rax
    jz .names
    mov rcx, rax
    call add_key
.names:
    cmp qword [r15+CV_SLEN], 0
    jne .done
    xor ebx, ebx
.msg:
    mov rcx, rbx
    call bounds
    mov rsi, rcx
    mov rdi, rdx
    mov r12, rcx
.word:
    call next_word
    test rax, rax
    jz .next
    mov rcx, rax
    sub rcx, [r15+CV_LOW]
    add rcx, [r15+CV_CLEAN]
    movzx edx, byte [rcx]
    sub edx, 'A'
    cmp edx, 26
    jae .word
    ; not the first word of a sentence
    mov rdx, rax
.back:
    cmp rdx, r12
    jbe .word
    dec rdx
    cmp byte [rdx], ' '
    je .back
    cmp byte [rdx], '.'
    je .word
    cmp byte [rdx], '?'
    je .word
    cmp byte [rdx], '!'
    je .word
    cmp byte [rdx], "'"
    je .word
    mov [rsp+32], rax
    mov rcx, rax
    mov rdx, rsi
    sub rdx, rax
    cmp rdx, 2
    jbe .word
    call freq_of
    imul eax, eax, 100
    cmp rax, [freq_docs]
    ja .word
    mov rcx, [rsp+32]
    mov rdx, rsi
    call add_key
    jmp .word
.next:
    inc ebx
    cmp rbx, [r15+CV_N]
    jb .msg
.done:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; words in the replies, and a hash of the whole chat
tally:
    push rsi
    push rdi
    sub rsp, 40
    xor edi, edi                ; words
    mov esi, 1
.msg:
    mov rcx, rsi
    call bounds
    xor r9d, r9d                ; the byte before was part of one
.byte:
    movzx eax, byte [rcx]
    cmp al, ' '
    seta al
    cmp al, r9b
    jbe .same
    inc edi
.same:
    mov r9b, al
    inc rcx
    cmp rcx, rdx
    jb .byte
    add esi, 2
    cmp rsi, [r15+CV_N]
    jb .msg
    mov [r15+CV_WORDS], rdi
    mov r8, 0xcbf29ce484222325  ; fnv-1a
    mov r9, 0x100000001b3
    xor esi, esi
.part:
    mov rcx, rsi
    call bounds
.hash:
    movzx eax, byte [rcx]
    xor r8, rax
    imul r8, r9
    inc rcx
    cmp rcx, rdx
    jb .hash
    xor r8, 10                  ; no message has a newline in it, so this is where one ends
    imul r8, r9
    inc esi
    cmp rsi, [r15+CV_N]
    jb .part
    mov [r15+CV_HASH], r8
    add rsp, 40
    pop rdi
    pop rsi
    ret

; rcx = conversation, rdx = dst. writes it for chatdocs, with the blank line after it. rax = end
global convo_write
convo_write:
    push rbx
    push rsi
    push rdi
    push r12
    push r15
    sub rsp, 32
    mov r15, rcx
    mov rdi, rdx
    xor ebx, ebx
.msg:
    cmp byte [r15+CV_ROLE+rbx], ROLE_USER
    jne .asst
    emit "user: "
    jmp .text
.asst:
    emit "assistant: "
.text:
    mov esi, [r15+CV_OFF+rbx*4]
    mov ecx, [r15+CV_LEN+rbx*4]
    add rsi, [r15+CV_CLEAN]
    rep movsb                   ; one line, so nothing in it can look like a marker
    mov al, 10
    stosb
    inc ebx
    cmp rbx, [r15+CV_N]
    jb .msg
    stosb
    mov rax, rdi
    add rsp, 32
    pop r15
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
