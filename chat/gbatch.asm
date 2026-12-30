; many conversations on the card at once: they come and go, and in every run the ones that
; are writing get their next token while new ones read their prompts alongside, so nobody
; waits for anybody. what a conversation gets doesn't depend on the others, down to the
; last bit (see geng.asm), and every one has its own random numbers.
; the kv cache is dealt out in pages of 64 tokens. a conversation comes in only when all it
; can ever need is free, so nobody runs out halfway. replies to the same prompt share the
; prompt's full pages.
; in order: gb_open, gb_add (and gb_share), gb_run over and over, gb_done gets called for
; every reply that is over.
; the tokens are drawn on the cpu by the cpu engine's sampler, over the thread pool, so
; samp_temp, samp_topp and samp_rep count here too
; needs chat\geng and what that needs
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "chat/model.inc"
%include "chat/geng.inc"
%include "chat/gbatch.inc"

PENWIN  equ 64                  ; chat's penalty window
RESERVE equ 512                 ; and the room it keeps for a reply

section .rdata
e_long   db "gb_add: a prompt that doesn't fit in the context", 0

section .data
gb_special dd SPECIAL0          ; from this token on a reply is over. the test's vocab is smaller

section .bss
alignb 8
gb_done  resq 1                 ; called with rcx = a conversation whose reply is over. unless it's
                                ; a kept one it's gone after that
gb_see   resq 1                 ; if there is one: called with rcx = a conversation, rdx = the
                                ; logits for its next token, from any thread
gb_live  resq 1                 ; conversations there are
gb_free  resq 1                 ; pages nobody has
gb_refs  resq 1                 ; -> u32 per page, how many have it
gb_wrote resq 1                 ; tokens written so far
gb_read  resq 1                 ; and read
gb_runs  resq 1
slots    resq 1
feed     resq 1                 ; most tokens read in a run
tp       resq 1                 ; pages in a full context
cvs      resq 1                 ; [slots] CV_*
ctoks    resq 1                 ; their tokens
order    resq 1                 ; -> the live ones, oldest first
wr       resq 1                 ; -> the ones that write in this run, by row
nw       resq 1
stack    resq 1                 ; u32, the free pages
probs    resq 1                 ; the sampler's scratch, a row per thread
global gb_done, gb_see, gb_special, gb_live, gb_free, gb_refs, gb_wrote, gb_read, gb_runs

section .text

; ecx = conversations at once, edx = most prompt tokens in one run, r8d = pages for all of
; them (0 = a full context each, see gc_open: it can turn out to be fewer)
global gb_open
gb_open:
    push rbx
    push rsi
    sub rsp, 40
    mov ecx, ecx
    mov edx, edx
    mov [slots], rcx
    mov [feed], rdx
    add edx, ecx
    call gc_open
    mov rax, [eng+EN_T]
    add rax, 63
    shr rax, 6
    mov [tp], rax
    xor eax, eax
    mov [gb_live], rax
    mov [gb_wrote], rax
    mov [gb_read], rax
    mov [gb_runs], rax
    imul rcx, [slots], CV_SIZE
    call mem_alloc
    mov [cvs], rax
    mov rcx, [eng+EN_T]
    lea rcx, [rcx*2+8]
    imul rcx, [slots]
    call mem_alloc
    mov [ctoks], rax
    mov rcx, [slots]
    shl rcx, 3
    call mem_alloc
    mov [order], rax
    mov rcx, [slots]
    shl rcx, 3
    call mem_alloc
    mov [wr], rax
    mov rcx, [nthreads]
    imul rcx, [eng+EN_V]
    shl rcx, 2
    call mem_alloc
    mov [probs], rax
    mov rcx, [gc_npg]
    shl rcx, 2
    call mem_alloc
    mov [gb_refs], rax
    mov rcx, [gc_npg]
    shl rcx, 2
    call mem_alloc
    mov [stack], rax
    xor ecx, ecx
.pg:
    mov [rax+rcx*4], ecx
    inc rcx
    cmp rcx, [gc_npg]
    jb .pg
    mov [gb_free], rcx
    add rsp, 40
    pop rsi
    pop rbx
    ret

global gb_close
gb_close:
    sub rsp, 40
    call gc_close
%macro drop 1
    mov rcx, [%1]
    call mem_free
%endmacro
    drop cvs
    drop ctoks
    drop order
    drop wr
    drop probs
    drop gb_refs
    drop stack
    add rsp, 40
    ret

; a new conversation, with a reply to write: rcx = its tokens (u16), up to and with the one
; the reply comes after, rdx = how many, r8 = most tokens in the reply, r9 -> its generator
; (copied), [rsp+40] = 1 to keep it for gb_more. rax = the conversation, 0 = no room now
global gb_add
gb_add:
    mov r11d, [rsp+40]
    xor r10d, r10d
    jmp seat

; another reply to the prompt of conversation rcx, that isn't over yet. rdx -> its own
; generator. rax as with gb_add. (a kept one can write over its pages later, when its
; context is full, so those aren't shared)
global gb_share
gb_share:
    mov r10, rcx
    mov r9, rdx
    mov rdx, [r10+CV_START]
    mov r8, [r10+CV_LIMIT]
    mov rcx, [r10+CV_TOKS]
    mov r11d, [r10+CV_KEEP]
    test r11d, r11d
    jz seat
    xor r10d, r10d
; r10 = who to share with, r11d = keep, the rest like gb_add
seat:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rsi, rcx
    mov r12, rdx
    mov r13, r8
    test rdx, rdx
    jz .long
    cmp rdx, [eng+EN_T]
    ja .long
    ; pages: a kept one can grow to the whole context
    mov r14, [tp]
    test r11d, r11d
    jnz .all
    lea rax, [rdx+r8]
    cmp rax, [eng+EN_T]
    cmova rax, [eng+EN_T]
    add rax, 63
    shr rax, 6
    mov r14, rax
.all:
    ; the ones we share: full pages, and none that has the prompt's last token, so nobody
    ; but the first one ever writes to them
    xor r15d, r15d
    test r10, r10
    jz .free
    lea r15, [rdx-1]
    shr r15, 6
.free:
    mov rax, r14
    sub rax, r15
    xor ebx, ebx
    cmp rax, [gb_free]
    ja .out
    mov rax, [gb_live]
    cmp rax, [slots]
    jae .out
    ; there is a free one
    mov rbx, [cvs]
    xor eax, eax
.find:
    cmp dword [rbx+CV_STATE], CV_FREE
    je .got
    add rbx, CV_SIZE
    inc eax
    jmp .find
.got:
    mov [rbx+CV_SLOT], eax
    mov dword [rbx+CV_STATE], CV_READ
    mov dword [rbx+CV_CUT], 0
    mov [rbx+CV_N], r12
    mov [rbx+CV_START], r12
    mov qword [rbx+CV_LEN], 0
    mov [rbx+CV_LIMIT], r13
    mov [rbx+CV_KEEP], r11d
    mov [rbx+CV_NPG], r14
    mov qword [rbx+CV_TAG], 0
    mov rdx, r15
    shl rdx, 6
    mov [rbx+CV_POS], rdx
    mov [rbx+CV_SHARED], rdx
    xor ecx, ecx
    test rdx, rdx
    jz .wait
    ; one that's still waiting has its CV_POS past those pages, and nobody may have written
    ; them yet. then we wait for the one it waits for
    mov r8, r10
    cmp qword [r10+CV_WAIT], 0
    cmovne r8, [r10+CV_WAIT]
    cmp [r8+CV_POS], rdx
    cmovb rcx, r8
.wait:
    mov [rbx+CV_WAIT], rcx
    mov rcx, [r9]
    mov [rbx+CV_RNG], rcx
    mov rcx, [r9+8]
    mov [rbx+CV_RNG+8], rcx
    mov rcx, [r9+16]
    mov [rbx+CV_RNG+16], rcx
    mov rcx, [r9+24]
    mov [rbx+CV_RNG+24], rcx
    ; the tokens
    mov rcx, [eng+EN_T]
    lea rcx, [rcx*2+8]
    imul rcx, rax
    add rcx, [ctoks]
    mov [rbx+CV_TOKS], rcx
    mov rdi, rcx
    mov rcx, r12
    rep movsw
    ; and the pages
    mov r8, [tp]
    imul r8, rax
    shl r8, 2
    add r8, [gc_pages]          ; its list
    mov r9, [gb_refs]
    xor ecx, ecx
    test r15, r15
    jz .own
    mov edx, [r10+CV_SLOT]
    imul rdx, [tp]
    shl rdx, 2
    add rdx, [gc_pages]
.sh:
    mov eax, [rdx+rcx*4]
    mov [r8+rcx*4], eax
    inc dword [r9+rax*4]
    inc rcx
    cmp rcx, r15
    jb .sh
.own:
    mov rdx, [stack]
    mov r10, [gb_free]
.pop:
    cmp rcx, r14
    jae .paged
    dec r10
    mov eax, [rdx+r10*4]
    mov [r8+rcx*4], eax
    mov dword [r9+rax*4], 1
    inc rcx
    jmp .pop
.paged:
    mov [gb_free], r10
    mov rax, [order]
    mov rcx, [gb_live]
    mov [rax+rcx*8], rbx
    inc qword [gb_live]
.out:
    mov rax, rbx
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.long:
    lea rcx, [e_long]
    call fatal

; rcx = a kept conversation whose reply is over: it's not needed any more
global gb_drop
gb_drop:
    mov r8d, [rcx+CV_SLOT]
    imul r8, [tp]
    shl r8, 2
    add r8, [gc_pages]
    mov r9, [gb_refs]
    mov r10, [stack]
    mov r11, [gb_free]
    xor edx, edx
.p:
    cmp rdx, [rcx+CV_NPG]
    jae .pd
    mov eax, [r8+rdx*4]
    inc rdx
    dec dword [r9+rax*4]
    jnz .p                      ; somebody else still has it
    mov [r10+r11*4], eax
    inc r11
    jmp .p
.pd:
    mov [gb_free], r11
    mov dword [rcx+CV_STATE], CV_FREE
    ; out of the list, the others keep their order
    mov r8, [order]
    mov r9, [gb_live]
    xor eax, eax
.f:
    cmp [r8+rax*8], rcx
    je .m
    inc rax
    jmp .f
.m:
    inc rax
    cmp rax, r9
    jae .out
    mov rdx, [r8+rax*8]
    mov [r8+rax*8-8], rdx
    jmp .m
.out:
    dec r9
    mov [gb_live], r9
    ret

; the next message in a kept conversation: rcx = it, rdx = tokens from <|user|> to
; <|assistant|>, r8 = how many, r9 = most tokens in the reply. when the context is full the
; oldest exchanges go and the rest is read again, by the same rule as bin\chat.
; eax = 1, or GB_LONG for a message over bin\chat's cap, the conversation is as it was then.
; chat.asm cuts the middle out of such a message, here that's the caller's job (and for the
; first message too, gb_add only minds the context's end)
global gb_more
gb_more:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rbx, rcx
    mov rsi, rdx
    mov r12, r8
    ; the room a reply gets, and its <|end|>
    mov eax, RESERVE
    cmp r9, rax
    cmovb rax, r9
    mov rcx, [eng+EN_T]
    shr rcx, 2
    cmp rcx, rax
    cmovb rax, rcx
    lea r13, [r12+rax+1]
    ; the cap is T - T/8 - T/16 - room - 9, not counting <|end|> <|assistant|>
    mov rcx, [eng+EN_T]
    mov rax, rcx
    shr rax, 3
    sub rcx, rax
    shr rax, 1
    sub rcx, rax
    sub rcx, 5
    mov eax, GB_LONG
    cmp r13, rcx
    jg .out
    mov [rbx+CV_LIMIT], r9
    mov rax, [rbx+CV_N]
    cmp rax, 1
    jbe .fits
    add rax, r13
    cmp rax, [eng+EN_T]
    jbe .fits
    mov rcx, r13
    call trim
.fits:
    mov rax, [rbx+CV_N]
    mov rdi, [rbx+CV_TOKS]
    lea rdi, [rdi+rax*2]
    mov rcx, r12
    rep movsw
    add rax, r12
    mov [rbx+CV_N], rax
    mov [rbx+CV_START], rax
    mov qword [rbx+CV_LEN], 0
    mov dword [rbx+CV_CUT], 0
    mov dword [rbx+CV_STATE], CV_READ
    mov eax, 1
.out:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; chat.asm's trim, on conversation rbx: rcx = how many tokens still have to fit. whole
; exchanges go from the front, what stays is read again
trim:
    push rsi
    push rdi
    mov rsi, [rbx+CV_TOKS]
    mov rdi, [rbx+CV_N]
    mov eax, [gb_special]
    add eax, TOK_USER - SPECIAL0
    mov r8, [eng+EN_T]
    sub r8, rcx
    dec r8                      ; room next to <|bos|>
    mov r9, [eng+EN_T]
    shr r9, 1
    cmp r9, r8
    cmovg r9, r8                ; what we aim to keep at most
    mov ecx, 1
    xor r10d, r10d              ; the last exchange seen
.find:
    cmp rcx, rdi
    jae .over
    cmp [rsi+rcx*2], ax
    jne .next
    mov r10, rcx
    mov rdx, rdi
    sub rdx, rcx
    cmp rdx, r9
    jle .keep                   ; from here on is small enough
.next:
    inc rcx
    jmp .find
.over:
    mov rcx, rdi                ; keep nothing, unless the last one still fits
    mov rdx, rdi
    sub rdx, r10
    cmp rdx, r8
    cmovle rcx, r10
.keep:
    mov rdx, rcx
    mov rcx, rdi
    sub rcx, rdx                ; tokens kept
    lea rax, [rcx+1]
    mov [rbx+CV_N], rax
    mov qword [rbx+CV_POS], 0
    lea rdi, [rsi+2]
    lea rsi, [rsi+rdx*2]
    rep movsw
    pop rdi
    pop rsi
    ret

; one run: a token for everybody who writes, and prompts read alongside. eax = rows in it,
; 0 = there was nothing to do
global gb_run
gb_run:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
.again:
    mov rsi, [gc_tok]
    mov rdi, [gc_put]
    mov r15, [order]
    xor r12d, r12d              ; rows
    ; the writers first, they're the ones that need logits
    xor ebx, ebx
.w:
    cmp rbx, [gb_live]
    jae .wd
    mov rcx, [r15+rbx*8]
    inc rbx
    cmp dword [rcx+CV_STATE], CV_WRITE
    jne .w
    mov rax, [wr]
    mov [rax+r12*8], rcx
    call .row
    jmp .w
.wd:
    mov [nw], r12
    ; then tokens to read, all but a prompt's last one: that's its first row as a writer
    mov r13, [feed]
    xor r14d, r14d              ; somebody is done reading
    xor ebx, ebx
.r:
    cmp rbx, [gb_live]
    jae .rd
    mov rcx, [r15+rbx*8]
    inc rbx
    cmp dword [rcx+CV_STATE], CV_READ
    jne .r
    mov rax, [rcx+CV_WAIT]
    test rax, rax
    jz .go
    mov rdx, [rcx+CV_SHARED]    ; this very run is soon enough: k and v go in the cache
    cmp [rax+CV_POS], rdx       ; before anybody looks
    jb .r
    mov qword [rcx+CV_WAIT], 0
.go:
    mov r8, [rcx+CV_N]
    dec r8
    sub r8, [rcx+CV_POS]
    cmp r8, r13
    cmova r8, r13
    sub r13, r8
    add [gb_read], r8
.t:
    test r8, r8
    jz .td
    call .row
    dec r8
    jmp .t
.td:
    mov rax, [rcx+CV_N]
    dec rax
    cmp rax, [rcx+CV_POS]
    jne .r
    mov dword [rcx+CV_STATE], CV_WRITE
    mov r14d, 1
    jmp .r
.rd:
    test r12, r12
    jnz .run
    test r14d, r14d
    jnz .again                  ; nothing to read after all, they can write
    xor eax, eax
    jmp .out
.run:
    mov ecx, r12d
    call gc_run
    inc qword [gb_runs]
    mov rbx, [nw]
    test rbx, rbx
    jz .ran
    xor ecx, ecx
    mov edx, ebx
    call gc_head
    mov ecx, ebx
    call gc_fetch
    lea rcx, [draw]
    xor edx, edx
    mov r8, rbx
    mov r9d, 1
    call par_for
    xor ebx, ebx
.s:
    mov rax, [wr]
    mov rcx, [rax+rbx*8]
    call settle
    inc rbx
    cmp rbx, [nw]
    jb .s
.ran:
    mov eax, r12d
.out:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; the next token of conversation rcx that isn't in the cache yet, as row r12
.row:
    mov r9, [rcx+CV_POS]
    mov rax, [rcx+CV_TOKS]
    movzx eax, word [rax+r9*2]
    mov [rsi+r12*2], ax
    mov eax, [rcx+CV_SLOT]
    mov [rdi+r12*8], eax
    mov [rdi+r12*8+4], r9d
    inc r9
    mov [rcx+CV_POS], r9
    inc r12
    ret

; par_for callback: the next token of wr's [rdx, r8), on thread r9
draw:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rbx, rdx
    mov rsi, r8
    imul r9, [eng+EN_V]
    mov r12, [probs]
    lea r12, [r12+r9*4]
.n:
    cmp rbx, rsi
    jae .done
    mov rax, [wr]
    mov rdi, [rax+rbx*8]
    mov r13, [eng+EN_V]
    imul r13, rbx
    shl r13, 2
    add r13, [eng+EN_LOGITS]
    cmp qword [gb_see], 0
    je .pen
    mov rcx, rdi
    mov rdx, r13
    call [gb_see]
.pen:
    mov edx, PENWIN             ; the reply's latest ones
    cmp [rdi+CV_LEN], rdx
    cmovb rdx, [rdi+CV_LEN]
    mov rax, [rdi+CV_N]
    sub rax, rdx
    mov rcx, [rdi+CV_TOKS]
    lea rcx, [rcx+rax*2]
    mov r8, r13
    call pen_from
    lea rcx, [rdi+CV_RNG]
    mov rdx, r13
    mov r8, r12
    call samp_from
    mov [rdi+CV_NEXT], rax
    inc rbx
    jmp .n
.done:
    vzeroupper
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = a conversation that drew a token: it goes on, or the reply is over. the checks and
; their order are live.asm's (replies), a kept one has bin\chat's: there has to be room for
; the <|end|> then, that the next message comes after
settle:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    mov eax, [rbx+CV_NEXT]
    cmp eax, [gb_special]
    jae .end
    mov r8, [rbx+CV_LEN]
    cmp r8, [rbx+CV_LIMIT]
    jae .cut
    mov rcx, [rbx+CV_TOKS]
    mov rdx, [rbx+CV_N]
    mov [rcx+rdx*2], ax
    inc qword [rbx+CV_N]
    inc r8
    mov [rbx+CV_LEN], r8
    inc qword [gb_wrote]
    mov rdx, [rbx+CV_POS]
    cmp dword [rbx+CV_KEEP], 0
    jne .chat
    cmp rdx, [eng+EN_T]
    jae .cut
    jmp .out
.chat:
    cmp r8, [rbx+CV_LIMIT]
    jae .cut
    add rdx, 3
    cmp rdx, [eng+EN_T]
    jbe .out
.cut:
    mov dword [rbx+CV_CUT], 1
.end:
    cmp dword [rbx+CV_KEEP], 0
    je .tell
    mov dword [rbx+CV_STATE], CV_IDLE
    mov rdx, [rbx+CV_N]
    cmp rdx, [eng+EN_T]
    jae .tell
    mov rcx, [rbx+CV_TOKS]
    mov eax, [gb_special]
    add eax, TOK_END - SPECIAL0
    mov [rcx+rdx*2], ax
    inc qword [rbx+CV_N]
.tell:
    mov rcx, rbx
    cmp qword [gb_done], 0
    je .told
    call [gb_done]
.told:
    cmp dword [rbx+CV_KEEP], 0
    jne .out
    mov rcx, rbx
    call gb_drop
.out:
    add rsp, 32
    pop rbx
    ret
