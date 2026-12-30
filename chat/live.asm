; the inside of a live picking session: the model answers a message n times, one
; reply is kept or none is, and what's kept goes in out= right away.
; pick chat and pickgui are both a front end to this. in order:
;   live_args, live_open
;   a message in line/linelen, live_say, live_feed, live_reply for each of them, or live_all
;     for all of them at once (lockstep, the default)
;   live_keep, or live_none and live_reply again. live_put is for a reply from
;   somewhere else, live_drop gives up on the message
;   live_close
; pickgui also has it keep a log of who wrote what, next to out= as .src: a line for every
; reply in there, with the number of its conversation and which reply of that it is (both
; from 1, the way chatdocs reads the file), model, helper or me, the model's name, and how it
; starts. what isn't in the log came from somewhere else (pick chat doesn't write one).
; after a line with "started over" the numbers are for a new out=. when conversations got
; deleted from out= by hand the numbers don't fit any more and can come twice: the last one
; counts then, and how it starts tells if a line is still about that reply
; stop_flag gets live_feed and live_reply to give up, live_undo takes the message back
; lockstep runs the replies side by side, a token each at a time: the weights come out of
; ram once for all of them. every reply has random numbers of its own then, so a seed= gives
; other replies than with lockstep=0, except the first one. it's on unless that's given, and
; if there's no memory for it the replies just come one after another (lockstep=1 asked for
; by name is an error then)
; uses: chat\quant chat\kernels chat\engine tokenizer\tok tokenizer\pretok
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "chat/model.inc"
%include "chat/live.inc"

extern GetActiveProcessorCount, SetLastError

MAXTURN equ 4096
PENWIN  equ 64                  ; same window as chat
RESERVE equ 512                 ; and the same room kept for a reply
X_NEW   equ 0                   ; an exchange not in out= yet
X_SAVED equ 1
X_CUT   equ 2
LOGLINE equ 60                  ; bytes of a reply that go in the log

section .rdata
k_tok    db "tok", 0
k_n      db "n", 0
k_max    db "max", 0
k_temp   db "temp", 0
k_topp   db "top_p", 0
k_seed   db "seed", 0
k_thr    db "threads", 0
k_lock   db "lockstep", 0
k_gpu    db "gpu", 0
e_gpu    db "gpu=1 works in bin\chat and in bin\pick gen with model=, not here", 0
d_tok    db "datasets\tokenizer.bin", 0
e_n      db "n= is 1 to 9, max= at least 1", 0
e_tok    db "can't load the tokenizer", 0
e_hash   db "the model was made with a different tokenizer", 0
e_write  db "can't write the file", 0
e_mem    db "not enough memory for all the replies at once, leave lockstep= out", 0
s_src    db ".src", 0
w_model  db "model", 0
w_helper db "helper", 0
w_me     db "me", 0
w_nobody db "-", 0
align 8
whos     dq w_model, w_helper, w_helper, w_me
align 8
c_temp   dq 0.8
c_topp   dq 0.9
c_rep    dq 1.05                ; chat's default

section .data
align 8
prog     dq spare               ; where reply counts its bytes, and SLOTS on, tokens
helper   dq w_nobody            ; the helper's name, for the log

section .bss
alignb 8
global rng, tctx, toks, maxgen, ncand, outpath, line, linelen
global cbuf, clen, cntok, ccut, nx, hist, nhist, srclog, helper
global kept, written, rejected, dropped, cutby
rng      resb RNG_SIZE
tctx     resq 1
toks     resq 1
maxgen   resq 1
ncand    resq 1
recent   resw PENWIN
outpath  resq 1
line     resb MAXLINE
linelen  resq 1
hist     resq 1                 ; the conversation's tokens, by position
nhist    resq 1                 ; how many. the kv cache can be behind
turn     resq 1                 ; where this message starts
nones    resq 1                 ; times none was good
cbuf     resq 1                 ; the replies' text, REPMAX each
ctok     resq 1                 ; and tokens, a context's worth each
clen     resq SLOTS             ; both grow as a reply comes in, in this order
cntok    resq SLOTS
spare    resq SLOTS * 2
ccut     resd SLOTS
; lockstep=1: every reply on the way
global lockstep, rdone
lockstep resd 1
lockasked resd 1                ; lockstep= was on the command line
rdone    resd SLOTS             ; written to the end
lrng     resb MAXLANE * RNG_SIZE
lrec     resw MAXLANE * PENWIN  ; recent, each its own
lnum     resq MAXLANE           ; tokens so far
lend     resq MAXLANE           ; end of the text so far
llog     resq MAXLANE           ; the logits for its next token
ltok     resd MAXLANE           ; that token
lact     resd MAXLANE           ; the ones still going, and what goes in next for each
lnext    resd MAXLANE
nact     resq 1
; the exchanges the model has in context, the way they go in out=
xtext    resq 1
xends    resq MAXTURN           ; where each one's text ends
xstate   resb MAXTURN
xfrom    resb MAXTURN           ; who wrote it, an index in whos
nx       resq 1
outh     resq 1
outsize  resq 1                 ; after our last write to it
existed  resd 1
started  resd 1                 ; this conversation is in the file
toolong  resd 1
alignb 8
cutby    resq 1                 ; tokens the message lost
kept     resq 1
written  resq 1
rejected resq 1
dropped  resq 1
; the .src log
srclog   resd 1                 ; set it before live_open to have one
wasempty resd 1                 ; there was nothing in out= yet
alignb 8
conv     resq 1                 ; the number of this conversation in out=
smodel   resq 1                 ; the model's file name
srctext  resq 1
srcpath  resb 1024

section .text

; pick chat, pickgui and pick gen via= have nothing for the card, and going on without a
; word would look like they had
global no_gpu
no_gpu:
    sub rsp, 40
    lea rcx, [k_gpu]
    xor edx, edx
    call cfg_int
    test rax, rax
    jz .no
    xor ecx, ecx                ; fatal prints it, and here it'd be some old one
    call SetLastError
    lea rcx, [e_gpu]
    call fatal
.no:
    add rsp, 40
    ret

; n= and max=, before anything slow
global live_args
live_args:
    sub rsp, 40
    call no_gpu
    lea rcx, [k_n]
    mov edx, 3
    call cfg_int
    mov [ncand], rax
    dec rax
    cmp rax, 9
    jae .bad
    lea rcx, [k_max]
    mov edx, 300
    call cfg_int
    mov [maxgen], rax
    test rax, rax
    jle .bad
    lea rcx, [k_lock]
    xor edx, edx
    call cfg_str
    test rax, rax
    setnz al
    movzx eax, al
    mov [lockasked], eax
    lea rcx, [k_lock]
    mov edx, 1
    call cfg_int
    test rax, rax
    setnz al
    movzx eax, al
    mov [lockstep], eax
    add rsp, 40
    ret
.bad:
    lea rcx, [e_n]
    call fatal

; rcx = model, rdx = out=. loads it, opens that, starts a conversation
global live_open
live_open:
    push rbx
    sub rsp, 32
    mov [outpath], rdx
    mov rbx, rcx
    call log_open
    mov rcx, rbx
    call load_model
    lea rcx, [k_temp]
    movsd xmm1, [c_temp]
    call cfg_float
    movsd [samp_temp], xmm0
    lea rcx, [k_topp]
    movsd xmm1, [c_topp]
    call cfg_float
    movsd [samp_topp], xmm0
    movsd xmm0, [c_rep]
    movsd [samp_rep], xmm0
    call time_now
    mov rdx, rax
    lea rcx, [k_seed]
    call cfg_int
    lea rcx, [rng]
    mov rdx, rax
    call rng_seed

    mov rcx, [eng+EN_T]
    lea rcx, [rcx*2+16]
    call mem_alloc
    mov [hist], rax
    mov ecx, MAXTOK * 2
    call mem_alloc
    mov [toks], rax
    mov rbx, [ncand]
    lea rbx, [rbx+rbx*2+1]      ; slots
    imul rcx, rbx, REPMAX
    call mem_alloc
    mov [cbuf], rax
    mov rcx, [eng+EN_T]
    imul rcx, rbx
    add rcx, rcx
    call mem_alloc
    mov [ctok], rax
    mov rcx, [eng+EN_T]         ; a context's worth of text, plus one big turn
    shl rcx, 10
    add rcx, (MAXLINE + REPMAX) * 4
    call mem_alloc
    mov word [rax], 10 | 10 << 8 ; sync can put these in front
    add rax, 2
    mov [xtext], rax
    mov rcx, [ncand]            ; room to keep what the cache had for every reply
    mov rdx, [maxgen]
    call eng_lanes
    xor eax, 1
    test eax, [lockstep]        ; without lockstep it can do without
    jz .lanes
    cmp dword [lockasked], 0
    je .alone
    lea rcx, [e_mem]
    call fatal
.alone:
    mov dword [lockstep], 0
    say "  (not enough memory to write the replies side by side, one at a time then)", 13, 10
.lanes:

    ; what's in out= already stays, we only add to the end
    mov rcx, [outpath]
    call file_exists
    mov [existed], eax
    mov rcx, [outpath]
    call file_append            ; now, so a bad path shows before any picking
    cmp rax, -1
    jne .opened
    lea rcx, [e_write]
    call fatal
.opened:
    mov [outh], rax
    call live_new
    add rsp, 32
    pop rbx
    ret

; the message in line, linelen: into the conversation, and room made for it and a
; reply. eax = SAY_LONG, SAY_FULL
global live_say
live_say:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    xor r13d, r13d
    mov qword [nones], 0
    lea rdi, [lane_pos]         ; the last replies' are no use after another message
    xor eax, eax
    mov ecx, MAXLANE
    rep stosq
    ; <|user|> the line <|end|> <|assistant|>
    mov rdi, [toks]
    mov word [rdi], TOK_USER
    mov rcx, [tctx]
    lea rdx, [line]
    mov r8, [linelen]
    lea r9, [rdi+2]
    call tok_encode
    lea r12, [rax+1]
    ; the room a reply gets
    mov rax, [maxgen]
    mov ebx, RESERVE
    cmp rax, rbx
    cmovb rbx, rax
    mov rax, [eng+EN_T]
    shr rax, 2
    cmp rax, rbx
    cmovb rbx, rax
    inc rbx
    ; a long message loses its middle, like in chat
    mov rcx, rdi
    mov rdx, r12
    mov r8, rbx
    call msg_fit
    mov r12, rax
    mov [cutby], rdx
    test rdx, rdx
    jz .fits
    mov r13d, SAY_LONG
.fits:
    mov [toolong], r13d
    mov word [rdi+r12*2], TOK_END
    mov word [rdi+r12*2+2], TOK_ASSIST
    add r12, 2
    ; room for them and a reply? if not, the oldest exchanges go
    add rbx, r12
    mov rax, [nhist]
    cmp rax, 1
    jbe .add
    add rax, rbx
    cmp rax, [eng+EN_T]
    jbe .add
    or r13d, SAY_FULL
    mov rcx, rbx
    call trim
    call forget
.add:
    mov rcx, [nhist]
    mov [turn], rcx
    mov rax, [hist]
    lea rdi, [rax+rcx*2]
    mov rsi, [toks]
    mov rcx, r12
    rep movsw
    add [nhist], r12
    mov eax, r13d
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; runs what the model hasn't seen yet, all but the last token, live_reply does that
; one. eax = 0 if it got stopped
global live_feed
live_feed:
    mov rax, [eng+EN_POS]
    mov rdx, [nhist]
    dec rdx
    xor r8d, r8d
    sub rdx, rax
    cmovb rdx, r8
    mov rcx, [hist]
    lea rcx, [rcx+rax*2]
    jmp eng_feed

; ecx = which reply, from 0. samples it into cbuf, clen, cntok and ccut.
; eax = 0 if it got stopped
global live_reply
live_reply:
    push rbx
    sub rsp, 32
    mov ebx, ecx
    lea rax, [lane_pos]
    mov qword [rax+rbx*8], 0
    mov rax, [nhist]
    dec rax
    mov [eng+EN_POS], rax       ; each one starts again from the prompt
    mov rcx, [hist]
    movzx r8d, word [rcx+rax*2]
    lea rcx, [clen]
    lea rcx, [rcx+rbx*8]
    mov [prog], rcx
    imul rdx, rbx, 2
    imul rdx, [eng+EN_T]
    add rdx, [ctok]
    imul rcx, rbx, REPMAX
    add rcx, [cbuf]
    call reply
    test rax, rax
    jz .out
    lea rcx, [ccut]
    mov [rcx+rbx*4], edx
    lea rcx, [cntok]
    mov [rcx+rbx*8], r8
    imul rcx, rbx, REPMAX
    add rcx, [cbuf]
    sub rax, rcx
    lea rcx, [clen]
    mov [rcx+rbx*8], rax
    mov ecx, ebx                ; the next one writes over what the cache has for it
    mov rdx, [nhist]
    call lane_save
    mov eax, 1
.out:
    add rsp, 32
    pop rbx
    ret

; a reply from somewhere else than the model: r8 bytes (at most REPMAX) at rdx, into slot
; ecx. eax = 0 if the context has no room for it, then it counts as cut off
global live_put
live_put:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ebx, ecx
    lea rax, [clen]
    mov [rax+rbx*8], r8
    imul rdi, rbx, REPMAX
    add rdi, [cbuf]
    mov rsi, rdx
    mov rdx, rdi
    mov rcx, r8
    rep movsb
    mov rcx, [tctx]
    mov r9, [toks]
    call tok_encode
    lea rcx, [cntok]
    mov [rcx+rbx*8], rax
    mov rcx, [eng+EN_T]         ; its <|end|> has to fit too
    sub rcx, [nhist]
    xor edx, edx
    cmp rax, rcx
    setge dl
    lea rcx, [ccut]
    mov [rcx+rbx*4], edx
    mov rcx, [eng+EN_T]
    cmp rax, rcx
    cmovb rcx, rax
    imul rdi, rbx, 2
    imul rdi, [eng+EN_T]
    add rdi, [ctok]
    mov rsi, [toks]
    rep movsw
    mov eax, edx
    xor eax, 1
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = the slot of a reply. eax = 1 if there's nothing to see in it, only spaces and line
; breaks at most. one like that is no use to anybody, don't live_keep it
global live_empty
live_empty:
    lea rax, [clen]
    mov rdx, [rax+rcx*8]
    imul rcx, rcx, REPMAX
    add rcx, [cbuf]
; rcx = text, rdx = bytes. the same for any utf-8
global blank
blank:
    add rdx, rcx
.next:
    cmp rcx, rdx
    jae .yes
    movzx eax, byte [rcx]
    inc rcx
    cmp eax, ' '
    jbe .next
    cmp eax, 0x7f
    je .next
    movzx r8d, word [rcx]       ; the rest of a longer one
    cmp eax, 0xc2
    je .c2
    cmp eax, 0xe2
    je .e2
    cmp eax, 0xe3
    je .e3
    cmp eax, 0xef
    jne .no
    cmp r8d, 0xbfbb             ; a byte order mark
    je .three
.no:
    xor eax, eax
    ret
.c2:
    inc rcx
    cmp r8b, 0xa0               ; the ones below are control characters
    jbe .next
    cmp r8b, 0xad               ; a soft hyphen
    je .next
    jmp .no
.e3:
    cmp r8d, 0x8080             ; the wide space
    jne .no
.three:
    add rcx, 2
    jmp .next
.e2:
    add rcx, 2
    mov eax, r8d
    shr eax, 8
    cmp r8b, 0x81
    je .e281
    cmp r8b, 0x80
    jne .no
    cmp eax, 0x90               ; all kinds of spaces, some with no width
    jb .next
    sub eax, 0xa8
    cmp eax, 8
    jb .next
    jmp .no
.e281:
    sub eax, 0x9f
    cmp eax, 0x11
    jb .next
    jmp .no
.yes:
    mov eax, 1
    ret

; none of the replies is good. eax = 1 if that was the second time, then the message
; is gone too
global live_none
live_none:
    mov rax, [ncand]
    add [rejected], rax
    inc qword [nones]
    xor eax, eax
    cmp qword [nones], 2
    jae live_drop
    ret

; no good reply to this message, so it goes too. eax = 1
global live_drop
live_drop:
    inc qword [dropped]
    call live_undo
    mov eax, 1
    ret

; takes the message back
global live_undo
live_undo:
    mov rax, [turn]
    mov [nhist], rax
    cmp [eng+EN_POS], rax
    jbe .ok
    mov [eng+EN_POS], rax       ; the cache just gets written over
.ok:
    ret

; ecx = the slot of the reply to keep, from 0. eax = K_*
global live_keep
live_keep:
    push rbx
    push rsi
    push rdi
    push r14
    push r15
    sub rsp, 32
    mov ebx, ecx
    inc qword [kept]
    ; the cache has the last reply after the prompt, not this one. one of the model's own
    ; gets its rows back. for anything else rewind to the prompt and the next turn runs it
    mov rdx, [nhist]
    lea rax, [rdx-1]
    mov [eng+EN_POS], rax
    cmp rbx, [ncand]
    jae .rows
    call lane_back
.rows:
    lea rcx, [cntok]
    mov rcx, [rcx+rbx*8]
    mov rax, [eng+EN_T]         ; its <|end|> has to fit too
    sub rax, [nhist]
    dec rax
    cmp rcx, rax
    cmovg rcx, rax
    imul rsi, rbx, 2
    imul rsi, [eng+EN_T]
    add rsi, [ctok]
    mov rax, [nhist]
    mov rdx, [hist]
    lea rdi, [rdx+rax*2]
    add rax, rcx
    rep movsw
    cmp [eng+EN_POS], rax       ; not more than what stays of it
    jbe .fits
    mov [eng+EN_POS], rax
.fits:
    cmp rax, [eng+EN_T]
    jae .full
    mov word [rdi], TOK_END
    inc rax
.full:
    mov [nhist], rax

    ; note it down. a cut off one has no text, it never goes in the file
    mov r14, [nx]
    xor eax, eax
    test r14, r14
    jz .from
    lea rcx, [xends]
    mov rax, [rcx+r14*8-8]
.from:
    mov rdi, [xtext]
    add rdi, rax
    lea rcx, [ccut]
    mov eax, [rcx+rbx*4]
    or eax, [toolong]
    mov r15d, eax               ; cut?
    mov eax, ebx
    xor edx, edx
    div dword [ncand]           ; 0 to 3, see SLOTS
    lea rcx, [xfrom]
    mov [rcx+r14], al
    lea rcx, [xstate]
    mov byte [rcx+r14], X_CUT
    test r15d, r15d
    jnz .noted
    mov byte [rcx+r14], X_NEW
    put "user: "
    lea rsi, [line]
    mov rcx, [linelen]
    call message
    put "assistant: "
    imul rsi, rbx, REPMAX
    add rsi, [cbuf]
    lea rcx, [clen]
    mov rcx, [rcx+rbx*8]
    call message
.noted:
    sub rdi, [xtext]
    lea rcx, [xends]
    mov [rcx+r14*8], rdi
    inc qword [nx]
    call sync
    mov eax, K_CUT
    test r15d, r15d
    jnz .out
    ; anything cut off still in context holds back all that came after
    lea rcx, [xstate]
    mov rdx, [nx]
.cut:
    mov eax, K_SHUT
    cmp byte [rcx], X_CUT
    je .out
    inc rcx
    dec rdx
    jnz .cut
    xor eax, eax                ; K_SAVED
.out:
    add rsp, 32
    pop r15
    pop r14
    pop rdi
    pop rsi
    pop rbx
    ret

global live_close
live_close:
    push rbx
    sub rsp, 32
    mov rcx, [outh]
    call file_size
    mov rbx, rax
    mov rcx, [outh]
    call file_close
    ; don't leave an empty file behind if there wasn't one. something else can have put
    ; its own picks in it by now
    mov eax, [existed]
    or rax, [written]
    or rax, rbx
    jnz .out
    mov rcx, [outpath]
    call file_delete
.out:
    add rsp, 32
    pop rbx
    ret

; rcx = model path. threads, tokenizer, model
global load_model
load_model:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    ; default threads like chat: 3/4 of the cpus, at most 12
    mov ecx, 0xffff
    call GetActiveProcessorCount
    lea edx, [eax+eax*2]
    shr edx, 2
    mov eax, 12
    cmp edx, eax
    cmova edx, eax
    mov eax, 1
    cmp edx, eax
    cmovb edx, eax
    lea rcx, [k_thr]
    call cfg_int
    mov ecx, eax
    call pool_init
    lea rcx, [k_tok]
    lea rdx, [d_tok]
    call cfg_str
    mov rcx, rax
    call tok_load
    test eax, eax
    jnz .tok
    lea rcx, [e_tok]
    call fatal
.tok:
    call tok_cache_new
    mov [tctx], rax
    mov rcx, rbx
    call eng_load
    mov rax, [eng+EN_TOKHASH]
    test rax, rax
    jz .hashok
    cmp rax, [tok_hash]
    je .hashok
    lea rcx, [e_hash]
    call fatal
.hashok:
    call kern_pick
    add rsp, 32
    pop rbx
    ret

; samples one reply. the kv cache has the prompt up to its last token, which is r8d.
; rcx = where the text goes, rdx = where the tokens go (or 0).
; rax = end of the text (0 if ctrl+c), edx = 1 if it got cut off, r8 = tokens
global reply
reply:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rdi, rcx
    mov r12, rcx                ; start
    mov r14, rdx
    xor r15d, r15d              ; cut
    xor r13d, r13d              ; tokens
    mov ecx, r8d
    mov edx, 1
    call eng_step
.g:
    cmp dword [stop_flag], 0
    jne .stop
    lea rcx, [recent]
    mov edx, PENWIN
    cmp r13, rdx
    cmovb rdx, r13
    call samp_penalize
    lea rcx, [rng]
    call samp_pick
    mov ebx, eax
    cmp ebx, SPECIAL0
    jae .end
    cmp r13, [maxgen]
    jae .cut
    lea rax, [rdi+4096]         ; far more than one token
    sub rax, r12
    cmp rax, REPMAX
    ja .cut
    mov rax, r13
    and eax, PENWIN - 1
    lea rdx, [recent]
    mov [rdx+rax*2], bx
    test r14, r14
    jz .nt
    mov [r14+r13*2], bx
.nt:
    inc r13
    mov ecx, ebx
    call tok_bytes
    mov rsi, rax
    mov rcx, rdx
    rep movsb
    mov rdx, [prog]             ; for a window that shows it word by word
    mov rax, rdi
    sub rax, r12
    mov [rdx], rax
    mov [rdx+SLOTS*8], r13
    mov rax, [eng+EN_POS]
    cmp rax, [eng+EN_T]
    jae .cut
    mov ecx, ebx
    mov edx, 1
    call eng_step
    jmp .g
.cut:
    mov r15d, 1
    mov rcx, r12
    mov rdx, rdi
    call whole
    mov rdi, rax
.end:
    mov rax, rdi
    mov edx, r15d
    mov r8, r13
    jmp .out
.stop:
    xor eax, eax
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

; all n replies side by side, into the slots 0 to n - 1 the way live_reply does it, and rdone
; as each one is through. eax = 0 if it got stopped
global live_all
live_all:
    mov rax, [nhist]
    dec rax
    mov [eng+EN_POS], rax
    mov rcx, [hist]
    movzx ecx, word [rcx+rax*2]
; the same after a prompt that's in the kv cache up to its last token, ecx. ctok can be 0
global replies
replies:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov edx, 1
    call eng_step
    mov r15, [eng+EN_POS]       ; tokens in the prompt
    xor ebx, ebx
.lane:
    mov ecx, ebx
    mov rdx, r15
    call lane_save
    xor eax, eax
    lea rcx, [clen]
    mov [rcx+rbx*8], rax
    lea rcx, [cntok]
    mov [rcx+rbx*8], rax
    lea rcx, [lnum]
    mov [rcx+rbx*8], rax
    lea rcx, [ccut]
    mov [rcx+rbx*4], eax
    lea rcx, [rdone]
    mov [rcx+rbx*4], eax
    imul rax, rbx, REPMAX
    add rax, [cbuf]
    lea rcx, [lend]
    mov [rcx+rbx*8], rax
    lea rcx, [llog]
    mov rax, [eng+EN_LOGITS]    ; the same first ones for all
    mov [rcx+rbx*8], rax
    lea rcx, [lact]
    mov [rcx+rbx*4], ebx
    mov rdx, [rng]              ; similar seeds are fine, see rng_seed
    add rdx, rbx
    imul rcx, rbx, RNG_SIZE
    lea rax, [lrng]
    add rcx, rax
    call rng_seed
    inc ebx
    cmp rbx, [ncand]
    jb .lane
    mov [nact], rbx
    lea rsi, [rng]              ; the first one goes on with ours
    lea rdi, [lrng]
    mov ecx, RNG_SIZE
    rep movsb

.round:
    cmp dword [stop_flag], 0
    jne .stop
    lea rcx, [draw]
    xor edx, edx
    mov r8, [nact]
    mov r9d, 1
    call par_for
    xor ebx, ebx                ; which of the ones that still go
    xor r14d, r14d              ; how many go on
.next:
    cmp rbx, [nact]
    jae .step
    lea rax, [lact]
    mov r12d, [rax+rbx*4]
    inc ebx
    lea rax, [ltok]
    mov r13d, [rax+r12*4]
    cmp r13d, SPECIAL0
    jae .end
    lea rax, [lnum]
    mov r8, [rax+r12*8]
    cmp r8, [maxgen]
    jae .cut
    imul rdx, r12, REPMAX
    add rdx, [cbuf]
    lea rax, [lend]
    mov rdi, [rax+r12*8]
    lea rax, [rdi+4096]
    sub rax, rdx
    cmp rax, REPMAX
    ja .cut
    mov rax, r8
    and eax, PENWIN - 1
    imul rcx, r12, PENWIN
    add rax, rcx
    lea rcx, [lrec]
    mov [rcx+rax*2], r13w
    mov rcx, [ctok]
    test rcx, rcx
    jz .nt
    mov rax, [eng+EN_T]
    imul rax, r12
    add rax, r8
    mov [rcx+rax*2], r13w
.nt:
    lea rax, [lnum]
    inc qword [rax+r12*8]
    mov ecx, r13d
    call tok_bytes
    mov rsi, rax
    mov rcx, rdx
    rep movsb
    lea rax, [lend]
    mov [rax+r12*8], rdi
    call .len
    lea rax, [lnum]
    mov rdx, [rax+r12*8]
    lea rax, [cntok]
    mov [rax+r12*8], rdx
    lea rax, [lane_pos]
    mov rax, [rax+r12*8]
    cmp rax, [eng+EN_T]
    jae .cut
    lea rax, [lact]
    mov [rax+r14*4], r12d
    lea rax, [lnext]
    mov [rax+r14*4], r13d
    inc r14d
    jmp .next
.cut:
    lea rax, [ccut]
    mov dword [rax+r12*4], 1
    imul rcx, r12, REPMAX
    add rcx, [cbuf]
    lea rax, [lend]
    mov rdx, [rax+r12*8]
    call whole
    mov rdi, rax
    call .len
.end:
    lea rax, [rdone]
    mov dword [rax+r12*4], 1
    jmp .next
.step:
    mov [nact], r14
    test r14, r14
    jz .done
    lea rcx, [lact]
    lea rdx, [lnext]
    mov r8, r14
    mov r9, r15
    call lane_step
    mov rax, [eng_blog]
    mov rdx, [eng+EN_V]
    lea r8, [lact]
    lea r9, [llog]
    xor ecx, ecx
.row:
    mov r10d, [r8+rcx*4]
    mov [r9+r10*8], rax
    lea rax, [rax+rdx*4]
    inc ecx
    cmp rcx, r14
    jb .row
    jmp .round
.done:
    lea rsi, [lrng]
    lea rdi, [rng]
    mov ecx, RNG_SIZE
    rep movsb
    mov eax, 1
    jmp .out
.stop:
    xor eax, eax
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
; lane r12's text goes to rdi now
.len:
    imul rdx, r12, REPMAX
    add rdx, [cbuf]
    mov rax, rdi
    sub rax, rdx
    lea rdx, [clen]
    mov [rdx+r12*8], rax
    ret

; par_for callback: the next token of lact's [rdx, r8)
draw:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rdx
    mov rsi, r8
.n:
    cmp rbx, rsi
    jae .done
    lea rax, [lact]
    mov edi, [rax+rbx*4]
    imul rcx, rdi, PENWIN * 2
    lea rax, [lrec]
    add rcx, rax
    lea rax, [lnum]
    mov rax, [rax+rdi*8]
    mov edx, PENWIN
    cmp rax, rdx
    cmovb rdx, rax
    lea rax, [llog]
    mov r8, [rax+rdi*8]
    call pen_from
    mov rcx, rdi
    shl rcx, 5
    lea rax, [lrng]
    add rcx, rax
    lea rax, [llog]
    mov rdx, [rax+rdi*8]
    mov r8, [eng+EN_V]
    imul r8, rdi
    shl r8, 2
    add r8, [lane_probs]
    call samp_from
    lea rcx, [ltok]
    mov [rcx+rdi*4], eax
    inc rbx
    jmp .n
.done:
    vzeroupper
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = start, rdx = end of some utf-8. rax = end without a half character
global whole
whole:
    mov rax, rdx
.back:
    cmp rax, rcx
    jbe .all
    dec rax
    mov r8b, [rax]
    and r8b, 0xc0
    cmp r8b, 0x80
    je .back
    movzx r8d, byte [rax]       ; the last lead byte
    mov r9d, 1
    cmp r8d, 0xc0
    jb .len
    inc r9d
    cmp r8d, 0xe0
    jb .len
    inc r9d
    cmp r8d, 0xf0
    jb .len
    inc r9d
.len:
    lea r9, [rax+r9]
    cmp r9, rdx
    ja .done                    ; incomplete, cut before it
.all:
    mov rax, rdx
.done:
    ret

; a new conversation: just <|bos|>, the next turn runs it
global live_new
live_new:
    sub rsp, 40
    call eng_reset
    mov rax, [hist]
    mov word [rax], TOK_BOS
    mov qword [nhist], 1
    mov dword [started], 0
    mov qword [nx], 0
    add rsp, 40
    ret

; rcx = how many tokens still have to fit. same as chat.asm's: whole exchanges go
; from the front and what's left gets run again
trim:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, [hist]
    mov rdi, [nhist]
    mov r8, [eng+EN_T]
    sub r8, rcx
    dec r8                      ; room next to <|bos|>, can be below 0
    mov r9, [eng+EN_T]
    shr r9, 1
    cmp r9, r8
    cmovg r9, r8                ; what we aim to keep at most
    mov ebx, 1
    xor r10d, r10d              ; the last exchange seen
.find:
    cmp rbx, rdi
    jae .over
    cmp word [rsi+rbx*2], TOK_USER
    jne .next
    mov r10, rbx
    mov rax, rdi
    sub rax, rbx
    cmp rax, r9
    jle .run
.next:
    inc rbx
    jmp .find
.over:
    mov rbx, rdi                ; keep nothing, unless the last one still fits
    mov rax, rdi
    sub rax, r10
    cmp rax, r8
    cmovle rbx, r10
.run:
    mov rcx, rdi
    sub rcx, rbx
    lea rax, [rcx+1]
    mov [nhist], rax
    lea rdi, [rsi+2]
    lea rsi, [rsi+rbx*2]
    rep movsw
    call eng_reset
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; after a trim: drops the exchanges the model no longer has, and whatever gets
; saved next starts a new conversation in out=
forget:
    push rsi
    push rdi
    mov rax, [hist]
    xor edx, edx                ; exchanges left
    mov ecx, 1
.n:
    cmp rcx, [nhist]
    jae .counted
    cmp word [rax+rcx*2], TOK_USER
    jne .next
    inc rdx
.next:
    inc rcx
    jmp .n
.counted:
    mov dword [started], 0
    mov r8, [nx]
    sub r8, rdx                 ; how many go
    jbe .out
    mov [nx], rdx
    lea r9, [xends]
    mov r10, [r9+r8*8-8]        ; their bytes
    xor ecx, ecx
    lea r11, [xstate]
    lea rdi, [xfrom]
.m:
    cmp rcx, rdx
    jae .text
    lea rax, [rcx+r8]
    mov rsi, [r9+rax*8]
    sub rsi, r10
    mov [r9+rcx*8], rsi
    mov sil, [r11+rax]
    mov [r11+rcx], sil
    mov sil, [rdi+rax]
    mov [rdi+rcx], sil
    inc rcx
    jmp .m
.text:
    test rdx, rdx
    jz .out
    mov rcx, [r9+rdx*8-8]
    mov rdi, [xtext]
    lea rsi, [rdi+r10]
    rep movsb
.out:
    pop rdi
    pop rsi
    ret

; writes what's new in front of the first cut off exchange. a conversation that
; isn't in the file yet gets all of it, the older ones again too
sync:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rax, [xstate]
    xor ebx, ebx                ; how many can go
    xor esi, esi                ; the first new one
    xor edi, edi                ; how many new
.s:
    cmp rbx, [nx]
    jae .end
    cmp byte [rax+rbx], X_CUT
    je .end
    cmp byte [rax+rbx], X_NEW
    jne .old
    test rdi, rdi
    jnz .more
    mov rsi, rbx
.more:
    inc rdi
    mov byte [rax+rbx], X_SAVED
.old:
    inc rbx
    jmp .s
.end:
    test rdi, rdi
    jz .out
    add [written], rdi
    ; if something else (another pick, say) wrote to the file since, going on would
    ; land in the middle of its conversation. put this one in again as a new one
    mov rcx, [outh]
    call file_size
    mov rdi, rax
    test rax, rax
    setz al
    movzx eax, al
    mov [wasempty], eax
    cmp rdi, [outsize]
    je .same
    mov dword [started], 0
.same:
    xor edx, edx                ; where the first one to write starts
    cmp dword [started], 0
    je .new
    test rsi, rsi
    jz .go
    lea rax, [xends]
    mov rdx, [rax+rsi*8-8]
    jmp .go
.new:
    xor esi, esi                ; the old ones go in again too
    mov qword [conv], 1
    test rdi, rdi
    jz .go
    call convs
    inc rax
    mov [conv], rax
    call gap
    mov rdx, rax
    neg rdx                     ; the newlines in front of xtext
.go:
    lea rax, [xends]
    mov r8, [rax+rbx*8-8]
    sub r8, rdx
    add rdi, r8
    mov [outsize], rdi
    add rdx, [xtext]
    mov rcx, [outh]
    call file_write
    test eax, eax
    jz .nowrite
    mov rcx, [outh]
    call file_flush
    mov dword [started], 1
    mov rcx, rsi
    mov rdx, rbx
    call log_add
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.nowrite:
    lea rcx, [e_write]
    call fatal

; eax = how many newlines out= needs to end in a blank line, 0 to 2
gap:
    push rbx
    sub rsp, 32
    mov ebx, 2
    mov rcx, [outpath]
    call file_map
    test rax, rax
    jz .out                     ; can't look, too many does no harm
    mov rcx, rax
    cmp byte [rax+rdx-1], 10
    jne .got
    dec ebx
    cmp rdx, 2
    jb .got
    cmp byte [rax+rdx-2], 10
    jne .got
    dec ebx
.got:
    call file_unmap
.out:
    mov eax, ebx
    add rsp, 32
    pop rbx
    ret

; rax = how many conversations out= has, counted like chatdocs does
convs:
    push rbx
    sub rsp, 32
    xor ebx, ebx
    mov rcx, [outpath]
    call file_map
    test rax, rax
    jz .out
    mov rcx, rax
    add rdx, rax                ; end
    xor r8d, r8d                ; 1 = in one
.line:
    cmp rax, rdx
    jae .end
    mov r9b, [rax]
    cmp r9b, '#'
    je .skip
    cmp r9b, 13                 ; a line of these is blank too
    je .cr
    cmp r9b, 10
    je .blank
    mov r8d, 1
.skip:
    cmp byte [rax], 10
    je .next
    inc rax
    cmp rax, rdx
    jb .skip
    jmp .end
.cr:
    inc rax
    jmp .line
.blank:
    add rbx, r8
    xor r8d, r8d
.next:
    inc rax
    jmp .line
.end:
    add rbx, r8
    call file_unmap
.out:
    mov rax, rbx
    add rsp, 32
    pop rbx
    ret

; rcx = model path. works out the log's name: out= with .src for an extension, if it has
; that already then after it
log_open:
    push rdi
    sub rsp, 32
    cmp dword [srclog], 0
    je .out
    mov [smodel], rcx
.name:
    mov al, [rcx]
    inc rcx
    cmp al, '\'
    je .at
    cmp al, '/'
    jne .n
.at:
    mov [smodel], rcx
.n:
    test al, al
    jnz .name
    mov ecx, 1 << 20            ; plenty, a context holds a few hundred exchanges
    call mem_alloc
    mov [srctext], rax
    mov rdx, [outpath]
    lea rcx, [srcpath]
    call fmt_str
    mov byte [rax], 0
    mov rdi, rax
    lea rdx, [srcpath]
.dot:
    dec rax
    cmp rax, rdx
    jb .ext
    cmp byte [rax], '\'
    je .ext
    cmp byte [rax], '/'
    je .ext
    cmp byte [rax], '.'
    jne .dot
    cmp dword [rax], '.src'
    jne .swap
    cmp byte [rax+4], 0
    je .ext
.swap:
    mov rdi, rax
.ext:
    lea rdx, [s_src]
    mov rcx, rdi
    call fmt_str
    mov byte [rax], 0
.out:
    add rsp, 32
    pop rdi
    ret

; the log's lines for exchanges rcx up to rdx, they're in out= now
log_add:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    cmp dword [srclog], 0
    je .out
    mov rbx, rcx
    mov r12, rdx
    mov rdi, [srctext]
    lea rcx, [srcpath]
    call file_append
    cmp rax, -1
    je .bad
    mov r13, rax
    mov rcx, rax
    call file_size
    test rax, rax
    jz .head
    cmp dword [wasempty], 0
    je .ex
    put "# started over with an empty "
    mov rdx, [outpath]
    call .str
    put 10
    jmp .ex
.head:
    put "# who wrote the replies in "
    mov rdx, [outpath]
    call .str
    put ": conversation, reply, who, which model, how it starts", 10
.ex:
    mov rdx, [conv]
    call .num
    lea rdx, [rbx+1]
    call .num
    lea rax, [xfrom]
    movzx r14d, byte [rax+rbx]
    lea rax, [whos]
    mov rdx, [rax+r14*8]
    call .str
    mov al, 9
    stosb
    lea rdx, [w_nobody]
    cmp r14d, 3
    cmovb rdx, [helper]
    test r14d, r14d
    cmovz rdx, [smodel]
    call .str
    mov al, 9
    stosb
    ; the reply's first line. nothing else in there can start with that, see message
    mov rsi, [xtext]
    test rbx, rbx
    jz .find
    lea rax, [xends]
    add rsi, [rax+rbx*8-8]
.find:
    inc rsi
    cmp byte [rsi-1], 10
    jne .find
    mov rax, 'assistan'
    cmp [rsi], rax
    jne .find
    cmp word [rsi+8], 't:'
    jne .find
    lea rcx, [rsi+11]
    mov rdx, rcx
.end:
    cmp byte [rdx], 10
    je .cut
    inc rdx
    lea rax, [rcx+LOGLINE]
    cmp rdx, rax
    jb .end
.cut:
    mov rsi, rcx
    call whole
    mov rcx, rax
    sub rcx, rsi
    rep movsb
    put 10
    inc rbx
    cmp rbx, r12
    jb .ex
    mov rcx, r13
    mov rdx, [srctext]
    mov r8, rdi
    sub r8, rdx
    call file_write
    test eax, eax
    jz .bad
    mov rcx, r13
    call file_flush
    mov rcx, r13
    call file_close
.out:
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call fatal
; rdx = zero terminated text, or a number and a tab after it
.str:
    sub rsp, 40
    mov rcx, rdi
    call fmt_str
    mov rdi, rax
    add rsp, 40
    ret
.num:
    sub rsp, 40
    mov rcx, rdi
    call fmt_dec
    mov byte [rax], 9
    lea rdi, [rax+1]
    add rsp, 40
    ret

; writes rcx bytes at rsi as a message body in chatdocs' format, after the
; "user: ", and moves rsi past them. lines it would read as something else get \:
; in front. \r and 0 bytes are dropped, chatdocs can't carry them
global message
message:
    push rbx
    push r12
    push r13
    sub rsp, 16                 ; the start of a line, without the dropped bytes
    lea r12, [rsi+rcx]          ; end
    xor ebx, ebx                ; not on the first line
.line:
    mov r13, rsi                ; line start
    mov r8, rsi                 ; and end
.e:
    cmp r8, r12
    jae .got
    cmp byte [r8], 10
    je .got
    inc r8
    jmp .e
.got:
    test ebx, ebx
    jz .copy                    ; the first one follows the role, nothing to mistake
    xor eax, eax
    mov [rsp], rax
    mov [rsp+8], rax
    xor edx, edx                ; bytes peeked
.p:
    cmp rsi, r8
    jae .peeked
    lodsb
    cmp al, 13
    je .p
    test al, al
    jz .p
    mov [rsp+rdx], al
    inc edx
    cmp edx, 16
    jb .p
.peeked:
    test edx, edx
    jnz .some
    mov al, '.'                 ; an empty line
    stosb
    jmp .copy
.some:
    cmp byte [rsp], '#'
    je .esc
    cmp word [rsp], '.'         ; a . and nothing else
    je .esc
    cmp word [rsp], '\:'
    je .esc
    mov rax, [rsp]
    mov rcx, 0xffffffffff
    and rax, rcx
    mov rcx, 'user:'
    cmp rax, rcx
    je .esc
    mov rax, [rsp]
    mov rcx, 0xffffffffffffff
    and rax, rcx
    mov rcx, 'system:'
    cmp rax, rcx
    je .esc
    mov rax, 'assistan'
    cmp [rsp], rax
    jne .copy
    cmp word [rsp+8], 't:'
    jne .copy
.esc:
    put "\:"
.copy:
    mov rsi, r13
.c:
    cmp rsi, r8
    jae .eol
    lodsb
    cmp al, 13
    je .c
    test al, al
    jz .c
    stosb
    jmp .c
.eol:
    mov al, 10
    stosb
    cmp r8, r12
    jae .done
    lea rsi, [r8+1]
    mov ebx, 1
    jmp .line
.done:
    mov rsi, r12
    add rsp, 16
    pop r13
    pop r12
    pop rbx
    ret
