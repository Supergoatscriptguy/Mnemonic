; the parts of pick that need a model server, ollama or vllm: "pick judge", where a better
; model picks the best reply to every question, and "pick gen via=", where the server writes
; the replies. every thread of the pool keeps one request going, parallel= of them.
; judge has two kinds of deciders: one that chats and writes which reply is the best, and with
; api=d1 a decision model, that gives every reply a few probabilities and no text at all
; when the server is gone, says no or takes too long the run ends there, with everything
; up to then saved
; needs: ; uses: chat\live data\ollama data\json   and   ; libs: winhttp.lib
default rel
bits 64
%include "lib.inc"
%include "chat/live.inc"
%include "chat/model.inc"
%include "chat/pick.inc"
%include "data/docs.inc"
%include "data/ollama.inc"

extern AcquireSRWLockExclusive, ReleaseSRWLockExclusive, Sleep, ExitProcess
extern SetFilePointerEx
extern json_key, json_exact
; pick.asm's
extern docs, items, nitems, perm, nconv, ntoks, nmsg, count, pos, done, skipped, tmax
extern cand, answers, nans, pkpath
extern same, open_set, load_picks, take_picks, prepare, record, entry, add_record

MAXPAR   equ 64
MAXCHAT  equ 20000              ; bytes the decider gets, older messages go when it's more
LONGMSG  equ 1200               ; and an older answer over this is cut to its two ends
HEADLEN  equ 800
TAILLEN  equ 300
MAXQ     equ 16                 ; questions for d1
NAMELEN  equ 32                 ; and what one can be called, with a 0
PROBCAP  equ 16384              ; what it says about 9 replies as text, with room
TOPCTX   equ 8192               ; gen doesn't ask for a longer context by itself, it takes memory
MAXASK   equ OL_BODYCAP / 2 - 32768     ; what surely fits in a request with its escapes
RING     equ 256                ; questions gen has under way at most, a power of 2

; per thread
T_OL     equ 0
T_MSGS   equ T_OL + OL_SIZE     ; the rules and the question, for judge
T_TEXT   equ T_MSGS + OM_SIZE * 2       ; that question's text. for gen all the messages
T_RNG    equ T_TEXT + 8
T_START  equ T_RNG + RNG_SIZE
T_Q      equ T_START + 8        ; question, from 0
T_SEED   equ T_START + 16
T_NSHOWN equ T_START + 24
T_ORDER  equ T_START + 32       ; a byte for each reply shown: which one it is, from 0
T_POS    equ T_START + 48       ; the best one the way it was shown, from 1. 0 = none
T_BEST   equ T_START + 56       ; and its number in the .cand
T_OKS    equ T_START + 64       ; a bit for every acceptable one in there
T_LONG   equ T_START + 72       ; the question was too long to ask
T_WHY    equ T_START + 80       ; what's wrong with its answer, see verdict
T_SLOT   equ T_START + 88       ; gen: which question, and which reply to it
T_CAND   equ T_START + 96
; d1
T_PROBS  equ T_START + 104      ; its probabilities for every reply so far, the way they're logged
T_PEND   equ T_START + 112      ; where the next one goes
T_BODY   equ T_START + 120      ; length of the request
T_TOKS   equ T_START + 128
T_NUMS   equ T_START + 136      ; what goes in the log of that, 0 = nothing
T_SAME   equ T_START + 144      ; 1 = this decision is in the log and in set.picks like that
T_SIZE   equ T_START + 152

NPARTS   equ 10                 ; fields in a line of the log, when it's d1's

; a question gen is working on
V_POS    equ 0
V_CONV   equ 8
V_NMSG   equ 16
V_NTOK   equ 24
V_OUT    equ 32                 ; replies asked for
V_LEFT   equ 40                 ; and still to come
V_SEED   equ 48
V_TEXT   equ V_SEED + 9*8
V_LEN    equ V_TEXT + 9*8
V_CUT    equ V_LEN + 9*8
V_SIZE   equ V_CUT + 9*8

section .rdata
k_judge  db "judge", 0
k_rules  db "rules", 0
k_seed   db "seed", 0
k_again  db "again", 0
k_count  db "count", 0
k_max    db "max", 0
k_par    db "parallel", 0
k_api    db "api", 0
k_host   db "host", 0
k_port   db "port", 0
k_wait   db "wait", 0
k_ctx    db "ctx", 0
k_think  db "think", 0
k_cpu    db "cpu", 0
k_thr    db "threads", 0
k_which  db "which", 0
k_accept db "accept", 0
k_redo   db "redo", 0
d_rules  db "data\pick\judge.txt", 0
d_d1     db "data\pick\d1.txt", 0
d_accept db "0.8", 0            ; what the calibration came out at
s_d1     db "d1", 0
s_ok     db "ok", 0
s_low    db "low", 0
s_low4   db "low4", 0
align 2
p_d1     dw __?utf16?__("/v1/systemone"), 0
j_ans    db "answers", 0
j_noul   db "noul", 0
j_use    db "usage", 0
j_itok   db "input_tokens", 0
d_host   db "127.0.0.1", 0
s_ollama db "ollama", 0
s_openai db "openai", 0
s_false  db "false", 0
s_none   db "none", 0
s_zero   db "0", 0
s_rep    db "1.05", 0           ; what our own engine does
n_user   db "user: ", 0
n_asst   db "assistant: ", 0
n_sys    db "system: ", 0
e_name   db "judge needs judge=, the name of the model that decides", 0
e_api    db "api= is ollama or openai, or d1 for judge", 0
e_rules  db "can't read rules=, or there's nothing in it", 0
e_quest  db "rules= has no questions for d1. that's a line with state: and then name: question lines", 0
e_accept db "accept= is a probability, from 0 to 1", 0
e_par    db "parallel= is a number, up to 64", 0
e_port   db "port= is a number, up to 65535", 0
e_count  db "count= is a number, 0 or more", 0
e_seed   db "seed= is a whole number", 0
e_which  db "which= is the name of a question in rules=, or low or low4", 0
e_nolog  db "nothing from d1 in the log, redo=1 only works after a judge api=d1", 0
e_http   db "can't open winhttp", 0
e_mem    db "out of memory", 0
e_write  db "can't write next to the .cand file", 0
e_busy   db "the .picks file is in use, by another judge or the chooser. try again when that's done", 0
e_ctx    db "the server doesn't say how long the model's context is, ctx= has to", 0
cutline  times NPARTS db 9
         db 10
cutlen   equ $ - cutline
; a word like that on the ok line means there are none. "t" is the end of aren't
align 8
nowords  dq "none", "no", "not", "nothing", "neither", "nobody", "nil", "null", "zero", "empty", "any", "n", "t", "wrong", 0
align 8
c_tick   dq 0.25
c_minute dq 60.0
c_thou   dq 1000.0
c_one    dq 1.0

section .bss
alignb 8
tstate   resb T_SIZE * MAXPAR
conn     resb OC_SIZE
base     resb OL_SIZE           ; the part of a request that's always the same
par      resq 1
t_temp   resb 32
t_topp   resb 32
rules    resq 1
ruleslen resq 1
seed     resq 1
again    resd 1
judging  resd 1
limit    resq 1
f_log    resq 1
f_picks  resq 1
jpath    resb 1040
secs     resq 1                 ; f64, how long the run took
t0       resq 1
halt     resd 1                 ; 1 = the server let us down
failcode resd 1
failed   resq 1                 ; the thread that noticed, its request has the details
lock1    resq 1
; everything below is only touched with lock1 held
todo     resq 1                 ; this session
ready    resq 1
last     resq 1
row      resb 4096
; judge
nextq    resq 1
flying   resq 1                 ; questions that are being asked
nnone    resq 1
nodd     resq 1                 ; no answer we can use
nboth    resq 1                 ; because it said two different things
nhalf    resq 1                 ; best 0 and a list of good ones, that's one way to do it
nblank   resq 1                 ; nothing to show for it
; d1
d1       resd 1                 ; 1 = that's who decides
low      resd 1                 ; which= is 1: low, 2: low4
which    resq 1
accept   resq 1                 ; f64
rule     resb NAMELEN * 3       ; "ok>=0.8"
front    resq 1                 ; the text before every chat
frontlen resq 1
asks     resq 1                 ; the questions, that's how every request ends
askslen  resq 1
nq       resq 1
qnames   resb MAXQ * NAMELEN
jline    resb 4096 + PROBCAP
; redo=1
parts      resq NPARTS
lastl    resq MAXITEM           ; every question's last line in the log
numl     resq MAXITEM           ; and the last one with probabilities
hand     resb MAXITEM           ; 1 = somebody has picked it since then
setid    resb 24
jname    resb 256
nchanged resq 1
nyours   resq 1
nlacks   resq 1
nwithout resq 1
nother   resq 1
oksum    resq 1
wins     resq 10                ; by position, from 1
; gen
ring     resb V_SIZE * RING
vnext    resq 1                 ; questions started
vdone    resq 1                 ; and written to out=

section .text

; append a zero terminated string, or a number, at rdi
%macro putz 1
    mov rdx, %1
    mov rcx, rdi
    call fmt_str
    mov rdi, rax
%endmacro
%macro putn 1
    mov rdx, %1
    mov rcx, rdi
    call fmt_dec
    mov rdi, rax
%endmacro

; ---- the server

; rcx = the model, rdx and r8 = the defaults for parallel= and ctx=, r9 = tokens in an answer.
; reads the options for the server, nothing gets sent yet. rax = ctx=
serve_args:
    push rbx
    sub rsp, 48
    mov [base+OL_MODEL], rcx
    mov [rsp+32], rdx
    mov [rsp+40], r8
    mov [base+OL_MAX], r9
    cmp dword [d1], 0
    jne .v1                     ; llama.cpp is the same kind of server
    lea rcx, [k_api]
    lea rdx, [s_ollama]
    call cfg_str
    mov rbx, rax
    mov rcx, rax
    lea rdx, [s_ollama]
    call same
    je .think
    mov rcx, rbx
    lea rdx, [s_openai]
    call same
    jne .api
.v1:
    mov qword [conn+OC_API], API_OPENAI
.think:
    lea rcx, [k_think]
    lea rdx, [s_false]
    call cfg_str
    mov rbx, rax
    cmp byte [rax], 0
    je .par
    mov rcx, rax
    lea rdx, [s_none]
    call same
    je .par
    mov [base+OL_THINK], rbx
.par:
    lea rcx, [k_par]
    mov rdx, [rsp+32]
    lea r8, [e_par]
    call numarg
    mov ecx, 1
    cmp rax, rcx
    cmovl rax, rcx
    mov ecx, MAXPAR
    cmp rax, rcx
    cmovg rax, rcx
    mov [par], rax
    ; two minutes, and what all of the answers in flight take at 25 tokens/s
    imul rax, [base+OL_MAX]
    xor edx, edx
    mov ecx, 25
    div rcx
    lea rdx, [rax+120]
    lea rcx, [k_wait]
    xor r8d, r8d
    call numarg
    imul rax, rax, 1000
    mov [base+OL_WAIT], rax
    lea rcx, [k_cpu]
    xor edx, edx
    xor r8d, r8d
    call numarg
    mov [base+OL_CPU], rax
    lea rcx, [k_thr]
    xor edx, edx
    xor r8d, r8d
    call numarg
    mov [base+OL_THREADS], rax
    lea rcx, [k_ctx]
    mov rdx, [rsp+40]
    xor r8d, r8d
    call numarg
    mov [rsp+40], rax
    cmp qword [conn+OC_API], API_OPENAI
    je .open                    ; there it's set when the server starts
    mov [base+OL_CTX], rax
.open:
    lea rcx, [k_host]
    lea rdx, [d_host]
    call cfg_str
    mov rbx, rax
    lea rcx, [k_port]
    mov edx, 11434
    mov eax, 11691              ; d1 isn't in ollama, it has a server of its own
    cmp dword [d1], 0
    cmovne edx, eax
    lea r8, [e_port]
    call numarg
    lea rcx, [rax-1]
    cmp rcx, 65535
    jae .port
    lea rcx, [conn]
    mov rdx, rbx
    mov r8d, eax
    mov r9, [conn+OC_API]
    call ollama_open
    test eax, eax
    jz .http
    mov rax, [rsp+40]
    add rsp, 48
    pop rbx
    ret
.api:
    lea rcx, [e_api]
    call fatal
.port:
    lea rcx, [e_port]
    call fatal
.http:
    lea rcx, [e_http]
    call fatal

; rcx = text. rax = how long it is if all of it is a number, xmm0 = that. rax = 0 if not, or
; if there's a minus. parse_float takes what it can get, "." and "e5" are 0 to it
isnum:
    push rsi
    push rdi
    sub rsp, 40
    mov rsi, rcx
    mov rdi, rcx
    cmp byte [rsi], '+'
    jne .dot
    inc rsi
.dot:
    cmp byte [rsi], '.'
    jne .digit
    inc rsi
.digit:
    mov al, [rsi]
    sub al, '0'
    cmp al, 9
    ja .no
    call parse_float
    cmp byte [rax], 0
    jne .no
    mov cl, [rax-1]             ; "1e" and "1e-" stop too early
    cmp cl, '.'
    je .yes
    sub cl, '0'
    cmp cl, 9
    ja .no
.yes:
    sub rax, rdi
    jmp .out
.no:
    xor eax, eax
.out:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; rcx = key, rdx = default, r8 = what to say when it's no whole number. rax = its value. for
; the ones where cfg_int's 0 for anything it can't read would do something else than asked.
; r8 = 0 says it with the key
global numarg
numarg:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rdx
    mov rsi, r8
    mov rdi, rcx
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .default
    mov rcx, rax
    call iswhole
    je .out
    test rsi, rsi
    jnz .bad
    mov rsi, rdi
    lea rdi, [row]
    putz rsi
    emit "= is a whole number, 0 or more", 0
    lea rsi, [row]
.bad:
    mov rcx, rsi
    call fatal
.default:
    mov rax, rbx
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = text. zf set if it's a whole number without a minus, rax = that
iswhole:
    sub rsp, 40
    call isnum
    test rax, rax
    jz .no
    cvtsd2si rax, xmm0
    cvtsi2sd xmm1, rax
    comisd xmm0, xmm1
    jmp .out
.no:
    test esp, esp
.out:
    lea rsp, [rsp+40]           ; keeps the flags
    ret

; rdx = default. rax = seed=, that one can have a minus and more digits than a double
global seedarg
seedarg:
    push rbx
    sub rsp, 32
    mov rbx, rdx
    lea rcx, [k_seed]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .take
    mov rcx, rax
    cmp byte [rcx], '-'
    jne .digits
    inc rcx
.digits:
    call iswhole
    jne .bad
.take:
    lea rcx, [k_seed]
    mov rdx, rbx
    call cfg_int
    add rsp, 32
    pop rbx
    ret
.bad:
    lea rcx, [e_seed]
    call fatal

; rcx = bytes every thread needs for its messages. makes the threads' memory and gets the
; server to load the model, so that doesn't count as somebody's waiting time. quits if the
; server or the model isn't there
serve_up:
    push rbx
    push rsi
    push r12
    sub rsp, 32
    mov r12, rcx
    xor esi, esi
    lea rbx, [tstate]
.new:
    lea rcx, [rbx+T_OL]
    call ollama_new
    test eax, eax
    jz .nomem
    lea rdx, [base]
    xor ecx, ecx
.copy:
    mov rax, [rdx+rcx*8]        ; the options, not the buffers
    mov [rbx+T_OL+rcx*8], rax
    inc ecx
    cmp ecx, OL_TEXT / 8
    jb .copy
    lea rax, [rbx+T_MSGS]
    mov [rbx+T_OL+OL_MSGS], rax
    mov qword [rbx+T_OL+OL_WHOLE], 1
    mov rcx, r12
    call mem_alloc
    mov [rbx+T_TEXT], rax
    add rbx, T_SIZE
    inc esi
    cmp rsi, [par]
    jb .new
    say "  loading "
    mov rcx, [base+OL_MODEL]
    call print_z
    call time_now
    mov r12, rax
    lea rbx, [tstate]
    lea rcx, [conn]
    call ollama_alive
    mov esi, OE_DOWN
    test eax, eax
    jz .dead
    cmp qword [conn+OC_API], API_OPENAI
    je .up
    ; a chat without messages is how you ask ollama for that
    mov eax, 300000             ; it can be a big file on a slow disk
    cmp rax, [base+OL_WAIT]
    cmovb rax, [base+OL_WAIT]
    mov [rbx+T_OL+OL_WAIT], rax
    lea rcx, [conn]
    lea rdx, [rbx+T_OL]
    call ollama_chat
    mov esi, eax
    test eax, eax
    jnz .dead
    mov rax, [base+OL_WAIT]
    mov [rbx+T_OL+OL_WAIT], rax
.up:
    say ", took "
    mov rcx, r12
    call time_since
    mov edx, 1
    call print_fixed
    say " s", 13, 10
    add rsp, 32
    pop r12
    pop rsi
    pop rbx
    ret
.nomem:
    lea rcx, [e_mem]
    call fatal
.dead:
    mov ecx, esi
    mov rdx, rbx
    call give_up

; ecx = OE_ code, rdx = the request that got it. says why and quits
give_up:
    sub rsp, 40
    mov [failcode], ecx
    mov [failed], rdx
    call complain
    call con_restore
    mov ecx, 1
    call ExitProcess

; rcx = par_for callback, one that takes work until there's no more
serve_run:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    mov rcx, [par]
    call pool_init
    call time_now
    mov [t0], rax
    mov [last], rax
    mov rcx, rbx
    xor edx, edx
    mov r8, [par]
    mov r9d, 1
    call par_for
    mov rcx, [t0]
    call time_since
    movsd [secs], xmm0
    cmp dword [con_tty], 0
    je .clean
    say 13, 27, "[K"
.clean:
    cmp dword [halt], 0
    je .done
    call complain
.done:
    add rsp, 32
    pop rbx
    ret

; zf clear if there's no point in starting anything new. leaves the registers alone
stopping:
    cmp dword [stop_flag], 0
    jne .yes
    cmp dword [halt], 0
.yes:
    ret

; rbx = thread with a request. sends it to d1. eax = OE_ code
d1_post:
    sub rsp, 40
    mov rax, [rbx+T_BODY]
    mov [rbx+T_OL+OL_RLEN], rax
    lea rcx, [conn]
    lea rdx, [rbx+T_OL]
    lea r8, [p_d1]
    call ollama_post
    test eax, eax
    jnz .done
    mov rcx, [rbx+T_OL+OL_RAW]
    lea rdx, [j_ans]
    call json_key
    test rax, rax
    jz .bad
    cmp byte [rax], '{'
    jne .bad
    xor eax, eax
.done:
    add rsp, 40
    ret
.bad:
    mov eax, OE_BAD
    jmp .done

; rbx = thread with a request. waits for the answer. a server that's busy or restarting gets
; 15 seconds to come back. eax = 1 with the answer in the request, 0 = we're stopping,
; 2 = too long for the decider
ask:
    push rsi
    push rdi
    sub rsp, 40
    mov edi, 1                  ; seconds to wait next time
.try:
    cmp dword [d1], 0
    je .chat
    call d1_post
    jmp .said
.chat:
    lea rcx, [conn]
    lea rdx, [rbx+T_OL]
    call ollama_chat
.said:
    test eax, eax
    jz .ok
    mov esi, eax
    call stopping
    jne .stop
    cmp esi, OE_DOWN
    je .wait
    cmp esi, OE_HTTP
    jne .fail
    mov rax, [rbx+T_OL+OL_STATUS]
    cmp eax, 429
    je .wait
    cmp eax, 500                ; ollama's runner crashed, it starts a new one
    jb .refused
.wait:
    cmp edi, 8
    ja .fail
    mov [rsp+32], edi
    add edi, edi
.nap:
    mov ecx, 1000
    call Sleep
    call stopping
    jne .stop
    dec dword [rsp+32]
    jnz .nap
    jmp .try
.refused:
    ; one question that doesn't fit is no reason to stop. for gen it is, then ctx= is wrong
    cmp dword [judging], 0
    je .fail
    mov rcx, [rbx+T_OL+OL_TEXT]
    mov rdx, 'context'
    mov r8, 'too larg'          ; llama.cpp, when it's more than -ub
.word:
    cmp byte [rcx], 0
    je .fail
    mov rax, [rcx]
    cmp rax, r8
    je .toolong
    shl rax, 8
    shr rax, 8
    inc rcx
    cmp rax, rdx
    jne .word
.toolong:
    mov eax, 2
    jmp .done
.fail:
    lea rcx, [lock1]
    call AcquireSRWLockExclusive
    cmp dword [halt], 0
    jne .known
    mov [failcode], esi
    mov [failed], rbx
    mov dword [halt], 1
.known:
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
.stop:
    xor eax, eax
    jmp .done
.ok:
    mov eax, 1
.done:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; why the server is no use
complain:
    push rbx
    sub rsp, 32
    mov rbx, [failed]
    say 13, 10, "the server "
    cmp dword [failcode], OE_DOWN
    jne .time
    say "doesn't answer, is it running? (host= port=)", 13, 10
    jmp .done
.time:
    cmp dword [failcode], OE_TIME
    jne .bad
    say "took a request but nothing came back for "
    mov rax, [rbx+T_OL+OL_WAIT]
    xor edx, edx
    mov ecx, 1000
    div rcx
    mov rcx, rax
    call print_dec
    say " s, it looks stuck. (wait= gives it longer)", 13, 10
    jmp .done
.bad:
    cmp dword [failcode], OE_BAD
    jne .http
    say "sent something that isn't an answer, is api= right?", 13, 10
    jmp .done
.http:
    say "said "
    mov rcx, [rbx+T_OL+OL_STATUS]
    call print_dec
    say ": "
    mov rcx, [rbx+T_OL+OL_TEXT]
    call print_z
    say 13, 10
.done:
    add rsp, 32
    pop rbx
    ret

; the line that's redrawn in place. in a file it's a new line once a minute. with lock1 held
status:
    push rsi
    push rdi
    sub rsp, 56
    mov rcx, [last]
    call time_since
    movsd xmm1, [c_tick]
    cmp dword [con_tty], 0
    jne .due
    movsd xmm1, [c_minute]
.due:
    comisd xmm0, xmm1
    jb .done
    call time_now
    mov [last], rax
    lea rdi, [row]
    cmp dword [con_tty], 0
    je .line
    mov byte [rdi], 13
    inc rdi
.line:
    emit "  "
    putn [ready]
    mov byte [rdi], '/'
    inc rdi
    putn [todo]
    cmp dword [stop_flag], 0
    je .counts
    emit "   finishing the ones in flight, ctrl+c again quits now"
    jmp .print
.counts:
    cmp dword [judging], 0
    je .speed
    emit "   "
    putn [nnone]
    emit " with none good, "
    putn [nodd]
    emit " undecided"
.speed:
    cmp qword [ready], 0
    je .print
    emit "   "
    mov rcx, [t0]
    call time_since
    movsd [rsp+40], xmm0
    cvtsi2sd xmm1, qword [ready]
    divsd xmm1, xmm0
    mov rcx, rdi
    mov r8d, 1
    comisd xmm1, [c_one]
    jae .rate
    inc r8d                     ; on the cpu it's 0.05
.rate:
    call fmt_fixed
    mov rdi, rax
    emit " a second   "
    mov rax, [todo]
    sub rax, [ready]
    cvtsi2sd xmm0, rax
    mulsd xmm0, [rsp+40]
    cvtsi2sd xmm1, qword [ready]
    divsd xmm0, xmm1
    cvtsd2si rdx, xmm0
    mov rcx, rdi
    call fmt_hms
    mov rdi, rax
    emit " left"
.print:
    cmp dword [con_tty], 0
    je .nl
    emit 27, "[K"
    jmp .out
.nl:
    emit 13, 10
.out:
    lea rcx, [row]
    mov rdx, rdi
    sub rdx, rcx
    call print
.done:
    add rsp, 56
    pop rdi
    pop rsi
    ret

; "8.1 questions a second", for the end
speed:
    sub rsp, 40
    cvtsi2sd xmm0, qword [ready]
    divsd xmm0, [secs]
    mov edx, 1
    comisd xmm0, [c_one]
    jae .print
    inc edx
.print:
    call print_fixed
    say " questions a second", 13, 10
    add rsp, 40
    ret

; ---- judge

; "pick judge set.cand judge=...", or api=d1, or redo=1, with the arguments read. eax = exit
; code: 1 = the server let us down, 2 = stopped
global judge
judge:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rcx, [k_redo]
    xor edx, edx
    xor r8d, r8d
    call numarg
    test eax, eax
    jz .ask
    call redo
    jmp .out
.ask:
    lea rcx, [k_api]
    lea rdx, [s_ollama]
    call cfg_str
    mov rcx, rax
    lea rdx, [s_d1]
    call same
    jne .who
    mov dword [d1], 1
    call d1_args
.who:
    lea rcx, [k_judge]
    lea rax, [s_d1]
    xor edx, edx
    cmp dword [d1], 0
    cmovne rdx, rax             ; there it's only a name for the log
    call cfg_str
    test rax, rax
    jz .noname
    cmp byte [rax], 0
    je .noname
    mov rbx, rax
    xor eax, eax                ; d1 doesn't write any
    cmp dword [d1], 0
    jne .max
    lea rcx, [k_max]
    mov edx, 40
    xor r8d, r8d
    call numarg
.max:
    mov r9, rax
    mov rcx, rbx
    mov edx, 4
    mov r8d, 8192
    call serve_args
    lea rax, [s_zero]
    mov [base+OL_TEMP], rax
    mov edx, 1
    call seedarg
    mov [seed], rax
    lea rcx, [k_again]
    xor edx, edx
    xor r8d, r8d
    call numarg
    mov [again], eax
    lea rcx, [k_count]
    mov rdx, -1
    lea r8, [e_count]
    call numarg
    mov [limit], rax
    call load_rules
    cmp dword [d1], 0
    je .set
    call load_questions
.set:
    mov rcx, [argv+16]
    call open_set
    call left_over
    jz .nothing
    call ctrlc_init
    lea rcx, [rbx*2+rbx+4096]   ; a shortened answer can be longer than it was, in bytes
    add rcx, [ruleslen]
    call serve_up
    call open_files
    call left_over              ; that can have taken minutes, and somebody picked a few by hand
    jz .nothing
    say "  "
    mov rcx, [todo]
    call print_dec
    say " questions to decide, "
    mov rcx, [par]
    call print_dec
    say " at a time", 13, 10
    mov dword [judging], 1
    lea rcx, [judge_work]
    lea rax, [d1_work]
    cmp dword [d1], 0
    cmovne rcx, rax
    call serve_run
    call report
    mov eax, 1
    cmp dword [halt], 0
    jne .out
    xor eax, eax
    cmp dword [stop_flag], 0
    setne al
    add eax, eax
    jmp .out
.nothing:
    say "  nothing left to decide (again=1 does all of them over)", 13, 10
    xor eax, eax
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.noname:
    lea rcx, [e_name]
    call fatal

; todo = how many questions there are to do, zf set if none. rbx = bytes of the longest one
left_over:
    xor eax, eax
    xor ebx, ebx
    xor ecx, ecx
.look:
    lea rdx, [items]
    mov rdx, [rdx+rcx*8]
    mov edx, [rdx+CR_SIZE]
    cmp rdx, rbx
    cmova rbx, rdx
    cmp dword [again], 0
    jne .open
    lea rdx, [answers]
    cmp byte [rdx+rcx], '-'
    jne .next
.open:
    inc rax
.next:
    inc rcx
    cmp rcx, [nitems]
    jb .look
    cmp rax, [limit]
    cmova rax, [limit]
    mov [todo], rax
    test rax, rax
    ret

; what the decider gets told, without the lines that start with # and the blanks around it
load_rules:
    push rsi
    push rdi
    sub rsp, 40
    lea rcx, [k_rules]
    lea rdx, [d_rules]
    lea rax, [d_d1]
    cmp dword [d1], 0
    cmovne rdx, rax
    call cfg_str
    mov rcx, rax
    call file_read_all
    test rax, rax
    jz .bad
    mov rsi, rax
    mov rdi, rax
    mov r8, rax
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
    cmp r8, rdi
    jae .bad
    cmp byte [r8], ' '
    ja .tail
    inc r8
    jmp .end
.tail:
    cmp byte [rdi-1], ' '
    ja .got
    dec rdi
    jmp .tail
.got:
    mov [rules], r8
    sub rdi, r8
    mov [ruleslen], rdi
    add rsp, 40
    pop rdi
    pop rsi
    ret
.bad:
    lea rcx, [e_rules]
    call fatal

; set.picks with room for every question, and the log. from here on a decision is one byte
; written over the '-', there's nothing in between that could be half done
open_files:
    sub rsp, 56
    call take_picks             ; and it stays ours until we're done
    mov [f_picks], rax
    cmp rax, -1
    je .busy
    ; what's in there now, not what was in there before the model got loaded
    call load_picks
    mov r8, [nitems]
    sub r8, [nans]
    jbe .log
    mov [rsp+48], r8
    mov rcx, [f_picks]
    mov rdx, [nans]
    add rdx, PK_HDR
    xor r8d, r8d
    xor r9d, r9d
    call SetFilePointerEx
    mov rcx, [f_picks]
    lea rdx, [answers]
    add rdx, [nans]             ; dashes from there on
    mov r8, [rsp+48]
    call file_write
    test eax, eax
    jz .bad
    mov rax, [nitems]
    mov [nans], rax
.log:
    call log_path
    call open_log
    mov [f_log], rax
    cmp rax, -1
    je .bad
    add rsp, 56
    ret
.busy:
    lea rcx, [e_busy]
    call fatal
.bad:
    lea rcx, [e_write]
    call fatal

; jpath = set.judge, next to set.picks
log_path:
    sub rsp, 40
    lea rcx, [jpath]
    lea rdx, [pkpath]
    call fmt_str
    mov byte [rax], 0
    mov dword [rax-5], 'judg'   ; instead of picks
    mov byte [rax-1], 'e'
    add rsp, 40
    ret

; rax = jpath's handle for adding to it, or -1. if a kill cut the last line short that gets ended
; first, with so many tabs that redo=1 doesn't take what's there of it for a whole one
open_log:
    push rbx
    push rsi
    sub rsp, 40
    lea rcx, [jpath]
    call file_append
    mov rbx, rax
    cmp rax, -1
    je .done
    lea rcx, [jpath]
    call file_open
    mov rsi, rax
    mov rcx, rax
    mov rdx, -1
    xor r8d, r8d
    mov r9d, 2                  ; FILE_END
    call SetFilePointerEx
    mov byte [rsp+32], 10       ; stays that way if it's empty
    mov rcx, rsi
    lea rdx, [rsp+32]
    mov r8d, 1
    call file_read
    mov rcx, rsi
    call file_close
    cmp byte [rsp+32], 10
    je .done
    mov rcx, rbx
    lea rdx, [cutline]
    mov r8d, cutlen
    call file_write
.done:
    mov rax, rbx
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = question, dl = what the chooser got for it. a line for the log if there is one, or redo=1
; takes it for the decider's when it's the same. with set.picks taken, so nobody's writing in there
global by_hand
by_hand:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov ebx, edx
    call log_path
    lea rcx, [jpath]
    call file_exists
    test eax, eax
    jz .done
    lea rdi, [jline]
    inc rsi
    putn rsi
    mov byte [rdi], 9
    mov [rdi+1], bl
    mov byte [rdi+2], 9
    add rdi, 3
    call put_setid
    emit 9, "you", 10
    call open_log
    cmp rax, -1
    je .bad
    mov rbx, rax
    mov rcx, rax
    lea rdx, [jline]
    mov r8, rdi
    sub r8, rdx
    call file_write
    test eax, eax
    jz .bad
    mov rcx, rbx
    call file_close
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call fatal

; par_for callback on thread r9. a question after the other until there are none
judge_work:
    push rbx
    sub rsp, 32
    imul rbx, r9, T_SIZE
    lea rax, [tstate]
    add rbx, rax
    ; the rules are the first message, every time
    mov qword [rbx+T_MSGS+OM_ROLE], ROLE_SYSTEM
    mov rax, [rules]
    mov [rbx+T_MSGS+OM_TEXT], rax
    mov rax, [ruleslen]
    mov [rbx+T_MSGS+OM_LEN], rax
    mov qword [rbx+T_MSGS+OM_SIZE+OM_ROLE], ROLE_USER
    mov qword [rbx+T_OL+OL_NMSG], 2
.next:
    call next_question
    test eax, eax
    jz .done
    call time_now
    mov [rbx+T_START], rax
    mov qword [rbx+T_LONG], 0
    mov rax, [seed]
.try:
    mov [rbx+T_SEED], rax
    mov [rbx+T_OL+OL_SEED], rax
    call compose
    test eax, eax
    jz .blank
    cmp qword [rbx+T_MSGS+OM_SIZE+OM_LEN], MAXASK
    ja .long
    call ask
    test eax, eax
    jz .done                    ; everybody stops, so nobody counts any more
    cmp eax, 2
    je .long
    call verdict
    mov [rbx+T_WHY], rax
    cmp eax, V_FINE
    je .decided
    ; once more. at temperature 0 another seed changes nothing, seeing them in
    ; another order does
    mov rax, [seed]
    cmp rax, [rbx+T_SEED]
    jne .odd
    call stopping
    jne .done
    inc rax
    jmp .try
.blank:
    ; no reply we could use, so that's none good without asking
    mov [rbx+T_POS], rax
    mov [rbx+T_BEST], rax
    mov [rbx+T_OKS], rax
    mov [rbx+T_OL+OL_NPROMPT], rax
.decided:
    mov eax, 1
    call settle
    jmp .next
.long:
    mov qword [rbx+T_LONG], 1
    mov qword [rbx+T_WHY], V_ODD
.odd:
    xor eax, eax
    call settle
    jmp .next
.done:
    add rsp, 32
    pop rbx
    ret

; rbx = thread that's done with its question. eax = 1 if there's a decision, 0 = it stays open
settle:
    push rsi
    sub rsp, 32
    mov esi, eax
    lea rcx, [lock1]
    call AcquireSRWLockExclusive
    test esi, esi
    jz .open
    call decide
    jmp .count
.open:
    call undecided
.count:
    dec qword [flying]
    call status
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
    add rsp, 32
    pop rsi
    ret

; rbx = thread. its next question goes in T_Q, eax = 0 if there's nothing left to do
next_question:
    push rsi
    sub rsp, 32
.again:
    lea rcx, [lock1]
    call AcquireSRWLockExclusive
    xor esi, esi
    call stopping
    jne .unlock
    mov rax, [ready]
    cmp rax, [limit]
    jae .unlock
    add rax, [flying]
    cmp rax, [limit]
    jae .wait
    mov rax, [nextq]
    lea rdx, [answers]
.find:
    cmp rax, [nitems]
    jae .take
    cmp dword [again], 0
    jne .found
    cmp byte [rdx+rax], '-'
    je .found
    inc rax
    jmp .find
.found:
    mov [rbx+T_Q], rax
    inc rax
    inc qword [flying]
    mov esi, 1
.take:
    mov [nextq], rax
.unlock:
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
    mov eax, esi
    add rsp, 32
    pop rsi
    ret
.wait:
    ; count= is reached if all of those work out. if one doesn't somebody has to do another
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
    mov ecx, 20
    call Sleep
    jmp .again

; rbx = thread with a question and a seed. puts the replies in some order and writes the
; decider's message. eax = how many replies are in it, cut off and empty ones don't count
compose:
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 120                ; [rsp+32]: where the replies are
    mov rax, [rbx+T_Q]
    lea rcx, [items]
    mov r12, [rcx+rax*8]        ; the record
    xor r15d, r15d              ; bytes
    lea rsi, [r12+CR_HDR]
    xor r13d, r13d
.sum:
    call size
    add r15, rax
    inc r13d
    cmp r13d, [r12+CR_NMSG]
    jb .sum
    xor r13d, r13d
    xor r14d, r14d              ; shown
.reply:
    cmp r13d, [r12+CR_NCAND]
    jae .listed
    mov [rsp+32+r13*8], rsi
    mov eax, [rsi]
    lea rcx, [rsi+8]
    mov edx, [rsi+4]
    lea rsi, [rcx+rdx]
    test eax, eax
    jnz .left                   ; cut off
    lea rdi, [r15+rdx+6]
    call blank
    test eax, eax
    jnz .left
    mov r15, rdi
    mov [rbx+T_ORDER+r14], r13b
    inc r14d
.left:
    inc r13d
    jmp .reply
.listed:
    mov [rbx+T_NSHOWN], r14
    test r14d, r14d
    jz .done

    mov rdx, [seed]
    mov rax, 0x2545f4914f6cdd1d
    imul rdx, rax
    add rdx, [rbx+T_Q]
    lea rcx, [rbx+T_RNG]
    call rng_seed
    lea edi, [r14-1]
.shuffle:
    test edi, edi
    jz .shuffled
    lea rcx, [rbx+T_RNG]
    call rng_next
    xor edx, edx
    lea ecx, [rdi+1]
    div rcx
    lea r8, [rbx+T_ORDER]
    mov al, [r8+rdi]
    mov cl, [r8+rdx]
    mov [r8+rdi], cl
    mov [r8+rdx], al
    dec edi
    jmp .shuffle
.shuffled:
    mov rax, [seed]
    cmp rax, [rbx+T_SEED]
    je .write
    ; the second try: the first one goes to the end
    mov al, [rbx+T_ORDER]
    mov ecx, 1
.shift:
    cmp ecx, r14d
    jae .last
    mov dl, [rbx+T_ORDER+rcx]
    mov [rbx+T_ORDER+rcx-1], dl
    inc ecx
    jmp .shift
.last:
    mov [rbx+T_ORDER+rcx-1], al

.write:
    mov rdi, [rbx+T_TEXT]
    emit "The chat:", 10
    call history
    emit 10, "Candidate replies:", 10
    xor r13d, r13d
.c:
    test r13d, r13d
    jz .number
    mov word [rdi], 10 | 10 << 8
    add rdi, 2
.number:
    mov byte [rdi], '['
    lea eax, [r13+'1']
    mov [rdi+1], al
    mov word [rdi+2], ']' | 10 << 8
    add rdi, 4
    movzx eax, byte [rbx+T_ORDER+r13]
    mov rsi, [rsp+32+rax*8]
    mov ecx, [rsi+4]
    add rsi, 8
    rep movsb
    inc r13d
    cmp r13d, r14d
    jb .c
    mov rax, [rbx+T_TEXT]
    mov [rbx+T_MSGS+OM_SIZE+OM_TEXT], rax
    sub rdi, rax
    mov [rbx+T_MSGS+OM_SIZE+OM_LEN], rdi
.done:
    mov eax, r14d
    add rsp, 120
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    ret

; r12 = a question's record, r15 = the bytes that its chat takes and what's coming after it.
; writes the chat at rdi, without the oldest part if that's too much
history:
    push rsi
    push r13
    push r14
    push r15
    sub rsp, 40
    lea rsi, [r12+CR_HDR]
    xor r13d, r13d
    cmp dword [rsi], ROLE_SYSTEM
    jne .drop
    call size                   ; that one always stays
    inc r13d
.drop:
    ; too long: an exchange less, as often as it takes. never the last message
    cmp r15, MAXCHAT
    jbe .kept
    lea eax, [r13+1]
    cmp eax, [r12+CR_NMSG]
    jae .kept
    call size
    sub r15, rax
    inc r13d
.answer:
    cmp dword [rsi], ROLE_ASSIST
    jne .drop
    lea eax, [r13+1]
    cmp eax, [r12+CR_NMSG]
    jae .kept
    call size
    sub r15, rax
    inc r13d
    jmp .answer
.kept:
    ; r13 = the first one that's in, at rsi
    lea r8, [r12+CR_HDR]
    xor r14d, r14d
    cmp dword [r8], ROLE_SYSTEM
    sete r14b
    cmp r13d, r14d
    je .all
    put "(earlier messages left out)", 10
.all:
    test r14d, r14d
    jz .chat
    mov r15, rsi
    mov r14d, r13d
    lea rsi, [r12+CR_HDR]
    xor r13d, r13d
    call turn
    mov rsi, r15
    mov r13d, r14d
.chat:
    cmp r13d, [r12+CR_NMSG]
    jae .done
    call turn
    inc r13d
    jmp .chat
.done:
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop rsi
    ret

; rsi = message r13 of record r12. zf clear if it goes in shortened: a long answer, unless
; it's the one the last message is about
shorten:
    cmp dword [rsi], ROLE_ASSIST
    jne .no
    cmp dword [rsi+4], LONGMSG
    jbe .no
    lea eax, [r13+2]
    cmp eax, [r12+CR_NMSG]
    ret
.no:
    cmp eax, eax
    ret

; the same message. rax = about how many bytes it takes, for d1 it's exactly that. rsi moves
; past it
size:
    sub rsp, 40
    call shorten
    mov ecx, [rsi+4]
    mov eax, HEADLEN + TAILLEN + 7
    cmovz eax, ecx
    mov edx, 12                 ; "assistant: " and the newline
    jz .role
    cmp dword [d1], 0
    je .add
    call ends
    lea rax, [r8+r9+7]
    mov ecx, [rsi+4]
    mov edx, 12
.role:
    cmp dword [d1], 0
    je .add
    cmp dword [rsi], ROLE_ASSIST
    je .add
    mov edx, 7
    cmp dword [rsi], ROLE_SYSTEM
    jne .add
    mov edx, 9
.add:
    add rax, rdx
    lea rsi, [rsi+rcx+8]
    add rsp, 40
    ret

; rsi = an answer that gets shortened. how many bytes of its start stay is in r8, and of its
; end in r9. never half a character
ends:
    sub rsp, 40
    cmp dword [d1], 0
    jne .units
    lea rcx, [rsi+8]
    lea rdx, [rsi+8+HEADLEN]
    call whole
    lea r8, [rsi+8]
    sub rax, r8
    mov r8, rax
    mov ecx, [rsi+4]
    lea r10, [rsi+rcx+8]
    lea rax, [r10-TAILLEN]
    mov edx, 3
.half:
    mov cl, [rax]
    and cl, 0xc0
    cmp cl, 0x80
    jne .tail
    inc rax
    dec edx
    jnz .half
    jmp .tail
.units:
    ; d1 got calibrated by a script in javascript, that counts in utf-16
    mov ecx, [rsi+4]
    lea r10, [rsi+rcx+8]
    lea rax, [rsi+8]
    mov edx, HEADLEN
.ahead:
    cmp rax, r10
    jae .head
    movzx ecx, byte [rax]
    mov r11d, 1
    cmp ecx, 0xc0
    jb .step
    inc r11d
    cmp ecx, 0xe0
    jb .step
    inc r11d
    cmp ecx, 0xf0
    jb .step
    inc r11d
    cmp edx, 1                  ; an emoji is two, and there's only one left
    je .head
    dec edx
.step:
    add rax, r11
    dec edx
    jnz .ahead
.head:
    cmp rax, r10
    cmova rax, r10
    lea r11, [rsi+8]
    mov r8, rax
    sub r8, r11
    mov rax, r10
    mov edx, TAILLEN
.back:
    cmp rax, r11
    jbe .tail
    mov r9, rax
.lead:
    dec rax
    cmp rax, r11
    jbe .char
    mov cl, [rax]
    and cl, 0xc0
    cmp cl, 0x80
    je .lead
.char:
    lea rcx, [rax+4]
    cmp rcx, r9
    ja .one
    cmp edx, 1
    je .stay
    dec edx
.one:
    dec edx
    jnz .back
    jmp .tail
.stay:
    mov rax, r9
.tail:
    mov r9, r10
    sub r9, rax
    add rsp, 40
    ret

; the same message as "user: text" and a newline at rdi, rsi moves past it
turn:
    sub rsp, 40
    mov eax, [rsi]
    lea rdx, [n_user]
    lea rcx, [n_asst]
    cmp eax, ROLE_ASSIST
    cmove rdx, rcx
    lea rcx, [n_sys]
    cmp eax, ROLE_SYSTEM
    cmove rdx, rcx
    putz rdx
    call shorten
    jnz .short
    mov ecx, [rsi+4]
    add rsi, 8
    rep movsb
    jmp .end
.short:
    call ends
    mov ecx, [rsi+4]
    add rsi, 8
    lea rax, [rsi+rcx]
    mov [rsp+32], rax
    mov rcx, r8
    rep movsb
    emit " [...] "
    mov rsi, [rsp+32]
    sub rsi, r9
    mov rcx, r9
    rep movsb
.end:
    mov byte [rdi], 10
    inc rdi
    add rsp, 40
    ret

; skips what a model likes to put around a number or a word. only touches rsi and al
deco:
    mov al, [rsi]
    cmp al, ' '
    je .skip
    cmp al, 9
    je .skip
    cmp al, '"'
    je .skip
    cmp al, '_'
    je .skip
    cmp al, '`'
    je .skip
    cmp al, '['
    je .skip
    cmp al, ']'
    je .skip
    cmp al, "'"                 ; ' ( ) * and then , and .
    jb .done
    cmp al, '*'
    jbe .skip
    cmp al, ','
    je .skip
    cmp al, '.'
    jne .done
.skip:
    inc rsi
    jmp deco
.done:
    ret

; ecx = the number at rsi, 100 if it's bigger
number:
    xor ecx, ecx
.digit:
    movzx eax, byte [rsi]
    sub eax, '0'
    cmp eax, 9
    ja .done
    imul ecx, ecx, 10
    add ecx, eax
    mov eax, 100
    cmp ecx, eax
    cmova ecx, eax
    inc rsi
    jmp .digit
.done:
    ret

; rsi = after "ok:". what the rest of that line says: eax = 1 with a bit in edx for every number,
; none at all when it says so in whatever words. eax = 0 = nothing to go by, 2 = a number that
; isn't one of the replies. rsi moves up to the end of the line
listed:
    push rdi
    xor edx, edx                ; numbers, before any other words
    xor r8d, r8d                ; and after
    xor r9d, r9d                ; 1 = there were words, 2 = one that means none, 4 = a dash or
                                ; brackets, 8 = a 0, 16 = a dash after a number
    xor r10d, r10d              ; the number just before
.next:
    movzx eax, byte [rsi]
    test eax, eax
    jz .end
    cmp eax, 10
    je .end
    lea ecx, [rax-'0']
    cmp ecx, 9
    jbe .number
    or eax, 0x20
    sub eax, 'a'
    cmp eax, 'z'-'a'
    jbe .word
    movzx eax, byte [rsi]
    inc rsi
    cmp eax, '-'
    je .dash
    cmp eax, '['
    je .mark
    cmp eax, 0x80
    jb .next                    ; blanks, commas, stars
.mark:
    or r9d, 4
    jmp .next
.dash:
    or r9d, 4
    test r10d, r10d
    jz .next
    or r9d, 16
    jmp .next
.number:
    call number
    test ecx, ecx
    jz .zero
    cmp rcx, [rbx+T_NSHOWN]
    ja .strange
    mov edi, ecx
    test r9d, 16
    jz .add
    cmp r10d, edi
    cmovb edi, r10d             ; 1-3 is the 2 as well
.add:
    test r9d, 1
    jnz .later
    bts edx, edi
    jmp .more
.later:
    bts r8d, edi
.more:
    inc edi
    cmp edi, ecx
    jbe .add
    mov r10d, ecx
    and r9d, ~16
    jmp .next
.zero:
    or r9d, 8
    jmp .next
.strange:
    test r9d, 1
    jnz .next                   ; it's explaining something
    mov eax, 2                  ; it's seeing things
    jmp .out
.word:
    xor r10d, r10d
    and r9d, ~16
    xor edi, edi                ; its letters
    xor ecx, ecx
.letter:
    movzx eax, byte [rsi]
    or eax, 0x20
    lea r11d, [rax-'a']
    cmp r11d, 'z'-'a'
    ja .whole
    inc rsi
    cmp ecx, 64
    jae .letter                 ; a long one, none of ours is
    shl rax, cl
    or rdi, rax
    add ecx, 8
    jmp .letter
.whole:
    mov rax, 'and'
    cmp rdi, rax
    je .next
    or r9d, 1
    lea rcx, [nowords]
.look:
    mov rax, [rcx]
    test rax, rax
    jz .next
    add rcx, 8
    cmp rax, rdi
    jne .look
    or r9d, 2
    jmp .next
.end:
    mov eax, 1
    test r9d, 2
    jnz .none
    test edx, edx
    jnz .numbers
    test r9d, 8
    jnz .none
    mov edx, r8d                ; "reply 1 and reply 3"
    test edx, edx
    jnz .out
    and r9d, 5
    cmp r9d, 4
    je .none                    ; nothing but a dash
    xor eax, eax
    jmp .out
.numbers:
    test r9d, 8
    jz .out
    mov eax, 2
    jmp .out
.none:
    xor edx, edx
.out:
    pop rdi
    ret

; what verdict makes of an answer
V_ODD    equ 0                  ; it isn't one
V_FINE   equ 1
V_BOTH   equ 2                  ; it contradicts itself
V_HALF   equ 3                  ; it does that by having good ones and none that's best

; rbx = thread with the decider's answer: "ok: 1 3" or "ok: none", and "best: 3" or "best: 0".
; eax = V_ number. V_FINE: T_POS, T_BEST and T_OKS have it. a pick has to be right, so anything
; that can be read in two ways isn't one
verdict:
    push rsi
    push r12
    push r13
    push r14
    push r15
    mov rsi, [rbx+T_OL+OL_TEXT]
    mov r12, -1                 ; best
    xor r13d, r13d              ; bit n = reply n is ok
    xor r14d, r14d              ; 1 = we could read that line
    xor r15d, r15d              ; 1 = there are two of a line, and they differ
.line:
    call deco
    mov al, [rsi]
    cmp al, '-'
    je .bullet
    cmp al, '>'
    je .bullet
    cmp al, '#'
    je .bullet
    mov eax, [rsi]
    or eax, 0x20202020
    cmp eax, 'best'
    je .best
    cmp ax, 'ok'
    je .ok
.skip:
    mov al, [rsi]
    test al, al
    jz .end
    inc rsi
    cmp al, 10
    jne .skip
    jmp .line
.bullet:
    inc rsi
    jmp .line

.best:
    add rsi, 4
    call deco
    cmp byte [rsi], ':'
    jne .skip
    inc rsi
    call deco
    mov eax, [rsi]
    or eax, 0x20202020
    cmp eax, 'none'
    jne .digits
    add rsi, 4
    xor ecx, ecx
    jmp .after
.digits:
    movzx eax, byte [rsi]
    sub eax, '0'
    cmp eax, 9
    ja .twice
    call number
.after:
    ; and nothing else on that line
    call deco
    mov al, [rsi]
    cmp al, 10
    je .got
    test al, al
    jnz .twice
    cmp qword [rbx+T_OL+OL_ENDED], 0
    je .twice                   ; it ran out of tokens there, who knows what came next
.got:
    test r12, r12
    js .set
    cmp r12d, ecx
    je .skip
.twice:
    mov r15d, 1                 ; only matters if there's one we can read
    jmp .skip
.set:
    mov r12d, ecx
    jmp .skip

.ok:
    add rsi, 2
    call deco
    cmp byte [rsi], ':'
    jne .skip
    inc rsi
    call listed
    cmp eax, 1
    ja .no
    jb .skip
    test r14d, r14d
    jz .list
    cmp r13d, edx
    je .skip
    mov r15d, 1
.list:
    mov r13d, edx
    mov r14d, 1
    jmp .skip

.end:
    test r12, r12
    js .no
    cmp r12, [rbx+T_NSHOWN]
    ja .no
    test r15d, r15d
    jnz .both
    test r14d, r14d
    jnz .check
    test r12d, r12d
    jz .map
    bts r13d, r12d              ; no list, but the best one is ok for sure
.check:
    test r12d, r12d
    jnz .member
    mov eax, V_HALF
    test r13d, r13d
    jnz .out
.member:
    bt r13d, r12d
    jc .map
    test r12d, r12d
    jnz .both
.map:
    ; back to the numbers in the .cand
    mov [rbx+T_POS], r12
    xor edx, edx
    mov ecx, 1
.bit:
    bt r13d, ecx
    jnc .clear
    movzx eax, byte [rbx+T_ORDER+rcx-1]
    bts edx, eax
.clear:
    inc ecx
    cmp rcx, [rbx+T_NSHOWN]
    jbe .bit
    mov [rbx+T_OKS], rdx
    xor eax, eax
    test r12d, r12d
    jz .set_best
    movzx eax, byte [rbx+T_ORDER+r12-1]
    inc eax
.set_best:
    mov [rbx+T_BEST], rax
    mov eax, V_FINE
    jmp .out
.both:
    mov eax, V_BOTH
    jmp .out
.no:
    xor eax, eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    ret

; rbx = thread with a decision, with lock1 held. into the log first: what's in set.picks and
; not in there is a person's
decide:
    push rsi
    push rdi
    sub rsp, 56
    cmp qword [rbx+T_SAME], 0
    jne .count
    lea rdi, [jline]
    mov rdx, [rbx+T_Q]
    inc rdx
    putn rdx
    mov byte [rdi], 9
    inc rdi
    putn [rbx+T_BEST]
    mov byte [rdi], 9
    inc rdi
    mov r8, rdi
    mov edx, [rbx+T_OKS]
    mov al, '1'
.ok:
    shr edx, 1
    jnc .no
    mov [rdi], al
    mov byte [rdi+1], ' '
    add rdi, 2
.no:
    inc al
    test edx, edx
    jnz .ok
    call .close
    mov r8, rdi
    xor ecx, ecx
.order:
    cmp rcx, [rbx+T_NSHOWN]
    jae .ordered
    mov al, [rbx+T_ORDER+rcx]
    add al, '1'
    mov [rdi], al
    mov byte [rdi+1], ' '
    add rdi, 2
    inc ecx
    jmp .order
.ordered:
    call .close
    putn [rbx+T_OL+OL_NPROMPT]
    mov byte [rdi], 9
    inc rdi
    mov rcx, [rbx+T_START]
    call time_since
    mulsd xmm0, [c_thou]
    cvtsd2si rdx, xmm0
    putn rdx
    mov byte [rdi], 9
    inc rdi
    putz [base+OL_MODEL]
    cmp dword [d1], 0
    je .ended
    mov byte [rdi], 9
    inc rdi
    lea rdx, [rule]
    putz rdx
    mov byte [rdi], 9
    inc rdi
    call put_setid
    mov byte [rdi], 9
    inc rdi
    mov byte [rdi], '-'
    mov rdx, [rbx+T_NUMS]
    lea rax, [rdi+1]
    test rdx, rdx
    jz .nums
    mov rcx, rdi
    call fmt_str
.nums:
    mov rdi, rax
.ended:
    mov byte [rdi], 10
    inc rdi
    mov rcx, [f_log]
    lea rdx, [jline]
    mov r8, rdi
    sub r8, rdx
    call file_write
    test eax, eax
    jz .bad
    mov rsi, [rbx+T_Q]
    lea rdi, [answers]
    add rdi, rsi
    mov al, [rbx+T_BEST]
    add al, '0'
    mov [rdi], al
    mov rcx, [f_picks]
    lea rdx, [rsi+PK_HDR]
    xor r8d, r8d
    xor r9d, r9d
    call SetFilePointerEx
    mov rcx, [f_picks]
    mov rdx, rdi
    mov r8d, 1
    call file_write
    test eax, eax
    jz .bad
.count:
    inc qword [ready]
    popcnt rax, [rbx+T_OKS]
    add [oksum], rax
    lea rax, [wins]
    mov rcx, [rbx+T_POS]
    inc qword [rax+rcx*8]
    cmp qword [rbx+T_NSHOWN], 1
    adc qword [nblank], 0
    cmp qword [rbx+T_BEST], 1
    adc qword [nnone], 0
    add rsp, 56
    pop rdi
    pop rsi
    ret
.bad:
    lea rcx, [e_write]
    call fatal
; ends a list that started at r8 with a tab, or it's a dash
.close:
    cmp rdi, r8
    jne .tab
    mov byte [rdi], '-'
    add rdi, 2
.tab:
    mov byte [rdi-1], 9
    ret

; the set's id at rdi. a log can be left from another set with the same name
put_setid:
    sub rsp, 40
    mov rcx, rdi
    mov rdx, [cand]
    mov rdx, [rdx+CH_ID]
    mov r8d, 16
    call fmt_hex
    mov rdi, rax
    add rsp, 40
    ret

; rbx = thread with a question that stays open, with lock1 held. the first few get shown, a
; decider that doesn't get what we want should be noticed
undecided:
    push rsi
    push rdi
    sub rsp, 40
    inc qword [nodd]
    mov rax, [rbx+T_WHY]
    cmp eax, V_BOTH
    jb .show
    inc qword [nboth]
    cmp eax, V_HALF
    jne .show
    inc qword [nhalf]
.show:
    cmp qword [nodd], 3
    ja .done
    lea rdi, [row]
    cmp dword [con_tty], 0
    je .line
    emit 13, 27, "[K"
.line:
    emit "  question "
    mov rdx, [rbx+T_Q]
    inc rdx
    putn rdx
    cmp qword [rbx+T_LONG], 0
    je .said
    cmp dword [d1], 0
    jne .d1
    emit ": too long for the decider's context (ctx=)", 13, 10
    jmp .print
.d1:
    emit ": too long for d1, -c -b and -ub of its server decide that", 13, 10
    jmp .print
.said:
    emit ": can't use the answer ", '"'
    mov rsi, [rbx+T_OL+OL_TEXT]
    cmp dword [d1], 0
    cmovne rsi, [rbx+T_OL+OL_RAW]
    mov ecx, 100
.ch:
    lodsb
    test al, al
    jz .end
    cmp al, 10
    jne .plain
    mov al, '/'
.plain:
    cmp al, ' '
    jb .odd
    cmp al, 127
    jb .put
.odd:
    mov al, '?'
.put:
    stosb
    dec ecx
    jnz .ch
.end:
    emit '"', 13, 10
.print:
    lea rcx, [row]
    mov rdx, rdi
    sub rdx, rcx
    call print
.done:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; "  0.61", how many of a question's replies are acceptable
mean:
    sub rsp, 40
    say "  "
    cvtsi2sd xmm0, qword [oksum]
    cvtsi2sd xmm1, qword [ready]
    divsd xmm0, xmm1
    mov edx, 2
    call print_fixed
    add rsp, 40
    ret

report:
    push rbx
    sub rsp, 32
    say "  decided "
    mov rcx, [ready]
    call print_dec
    say ", none good in "
    mov rcx, [nnone]
    call print_dec
    say " of them. left undecided: "
    mov rcx, [nodd]
    call print_dec
    say 13, 10
    cmp qword [nboth], 0
    je .blank
    say "  "
    mov rcx, [nboth]
    call print_dec
    say " of those contradicted themselves, "
    mov rcx, [nhalf]
    call print_dec
    say " with replies on the ok list and best: 0", 13, 10
.blank:
    cmp qword [nblank], 0
    je .shown
    say "  "
    mov rcx, [nblank]
    call print_dec
    say " had nothing to show, every reply was cut off or empty", 13, 10
.shown:
    cmp qword [ready], 0
    je .left
    cmp dword [d1], 0
    jne .rule
    say "  wins by shown position:"
    mov ebx, 1
.pos:
    say "  "
    mov ecx, ebx
    call print_dec
    say ": "
    lea rax, [wins]
    mov rcx, [rax+rbx*8]
    call print_dec
    inc ebx
    mov rax, [cand]
    cmp rbx, [rax+CH_N]
    jbe .pos
    say 13, 10
    jmp .mean
.rule:
    say "  acceptable is "
    lea rcx, [rule]
    call print_z
    say 13, 10
.mean:
    call mean
    say " acceptable replies per question, "
    call speed
.left:
    say "  -> "
    lea rcx, [pkpath]
    call print_z
    say ", the log is "
    lea rcx, [jpath]
    call print_z
    say 13, 10
    mov eax, [halt]
    or eax, [stop_flag]
    jz .done
    say "  stopped, "
    cmp dword [again], 0
    jne .over
    say "run it again to carry on", 13, 10
    jmp .done
.over:
    say "with again=1 it starts over next time", 13, 10
.done:
    add rsp, 32
    pop rbx
    ret

; ---- judge with a decision model

; which= and accept=, and what they look like in the log
d1_args:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rcx, [k_which]
    lea rdx, [s_ok]
    call cfg_str
    mov [which], rax
    mov rbx, rax
    xor esi, esi
.ch:
    mov al, [rbx+rsi]
    test al, al
    jz .named
    call plain
    jne .badname
    inc esi
    cmp esi, NAMELEN
    jb .ch
.badname:
    lea rcx, [e_which]
    call fatal
.named:
    test esi, esi
    jz .badname
    mov rcx, rbx
    lea rdx, [s_low]
    call same
    jne .four
    mov dword [low], 1
.four:
    mov rcx, rbx
    lea rdx, [s_low4]
    call same
    jne .accept
    mov dword [low], 2
.accept:
    lea rcx, [k_accept]
    lea rdx, [d_accept]
    call cfg_str
    mov rsi, rax
    mov rcx, rax
    call isnum
    test rax, rax
    jz .badnum
    cmp rax, NAMELEN
    jae .badnum
    comisd xmm0, [c_one]
    ja .badnum
    movsd [accept], xmm0
    lea rdi, [rule]
    putz rbx
    mov word [rdi], '>='
    add rdi, 2
    putz rsi
    mov byte [rdi], 0
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.badnum:
    lea rcx, [e_accept]
    call fatal

; zf set if al can be in the name of a question. in the log they're between other characters.
; only touches cl
plain:
    mov cl, al
    or cl, 0x20
    sub cl, 'a'
    cmp cl, 'z'-'a'
    jbe .yes
    mov cl, al
    sub cl, '0'
    cmp cl, 9
    jbe .yes
    cmp al, '_'
    je .done
    cmp al, '-'
.done:
    ret
.yes:
    cmp al, al
    ret

; rcx, rdx = a question's name and how long that is. zf set if its probability counts for
; which=. only touches al, r8, r9
counts:
    cmp dword [low], 1
    je .done                    ; all of them do
    mov r8, [which]
    lea r9, [s_ok]
    cmp dword [low], 2
    cmove r8, r9                ; all of them but ok
    xor r9d, r9d
.ch:
    mov al, [r8+r9]
    cmp r9, rdx
    je .end
    cmp al, [rcx+r9]
    jne .differs
    inc r9
    jmp .ch
.end:
    test al, al
    jnz .differs
    cmp dword [low], 0
    ret
.differs:
    cmp dword [low], 2
.done:
    ret

; the lines of rules=, that load_rules has cleaned up. "state: ..." comes before every chat,
; the others are the questions, they go in every request the same way
load_questions:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rcx, [ruleslen]
    lea rcx, [rcx*8+MAXQ*64+64]
    call mem_alloc
    mov [asks], rax
    mov rdi, rax
    emit '","questions":{'
    mov rsi, [rules]
    mov r13, rsi
    add r13, [ruleslen]
.line:
    cmp rsi, r13
    jae .end
    cmp byte [rsi], ' '
    ja .name
    inc rsi
    jmp .line
.name:
    mov r12, rsi
.ch:
    cmp rsi, r13
    jae .bad
    mov al, [rsi]
    inc rsi
    cmp al, ':'
    je .colon
    call plain
    je .ch
    jmp .bad
.colon:
    lea rbx, [rsi-1]
    sub rbx, r12                ; its length
    jz .bad
    cmp rbx, NAMELEN
    jae .bad
    mov r14, rsi                ; the text
.find:
    cmp rsi, r13
    jae .found
    cmp byte [rsi], 10
    je .found
    inc rsi
    jmp .find
.found:
    mov r15, rsi                ; its end
.front:
    cmp r14, r15
    jae .bad
    cmp byte [r14], ' '
    ja .back
    inc r14
    jmp .front
.back:
    cmp byte [r15-1], ' '
    ja .got
    dec r15
    jmp .back
.got:
    cmp ebx, 5
    jne .question
    cmp dword [r12], 'stat'
    jne .question
    cmp byte [r12+4], 'e'
    jne .question
    mov [front], r14
    sub r15, r14
    mov [frontlen], r15
    jmp .line
.question:
    mov rdx, [nq]
    cmp rdx, MAXQ
    jae .bad
    inc qword [nq]
    test rdx, rdx
    jz .first
    mov byte [rdi], ','
    inc rdi
.first:
    shl rdx, 5                  ; NAMELEN
    lea rax, [qnames]
    add rdx, rax
    xor ecx, ecx
    mov byte [rdi], '"'
    inc rdi
.copy:
    mov al, [r12+rcx]
    mov [rdx+rcx], al
    stosb
    inc ecx
    cmp ecx, ebx
    jb .copy
    put '":{"type":"noul","instructions":"'
    mov rcx, rdi
    mov rdx, r14
    mov r8, r15
    sub r8, r14
    call json_exact
    mov word [rax], '"}'
    lea rdi, [rax+2]
    jmp .line
.end:
    mov word [rdi], '}}'
    add rdi, 2
    sub rdi, [asks]
    mov [askslen], rdi
    cmp rdi, OL_BODYCAP / 4
    ja .bad
    cmp qword [frontlen], 0
    je .bad
    cmp qword [nq], 0
    je .bad
    ; and is the one that decides among them
    xor esi, esi
.look:
    mov rcx, rsi
    shl rcx, 5
    lea rax, [qnames]
    add rcx, rax
    xor edx, edx
.len:
    cmp byte [rcx+rdx], 0
    je .this
    inc edx
    jmp .len
.this:
    call counts
    je .fine
    inc esi
    cmp rsi, [nq]
    jb .look
    lea rcx, [e_which]
    call fatal
.fine:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_quest]
    call fatal

; par_for callback on thread r9. a question after the other, and its replies one by one. with
; the other threads on other questions the server has enough to do
d1_work:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    imul rbx, r9, T_SIZE
    lea rax, [tstate]
    add rbx, rax
    mov ecx, PROBCAP
    call mem_alloc
    mov [rbx+T_PROBS], rax
.next:
    call next_question
    test eax, eax
    jz .done
    call time_now
    mov [rbx+T_START], rax
    xor eax, eax
    mov [rbx+T_LONG], rax
    mov [rbx+T_WHY], rax
    mov [rbx+T_NSHOWN], rax
    mov [rbx+T_TOKS], rax
    mov [rbx+T_NUMS], rax
    mov [rbx+T_POS], rax        ; no order, so no positions
    mov rax, [rbx+T_PROBS]
    mov [rbx+T_PEND], rax
    mov rax, [rbx+T_Q]
    lea rcx, [items]
    mov r12, [rcx+rax*8]
    lea rsi, [r12+CR_HDR]
    mov r13d, [r12+CR_NMSG]
.msg:
    mov ecx, [rsi+4]
    lea rsi, [rsi+rcx+8]
    dec r13d
    jnz .msg
.reply:
    ; r13 = which one, at rsi
    cmp r13d, [r12+CR_NCAND]
    jae .weigh
    mov rdi, rsi
    mov edx, [rdi+4]
    lea rsi, [rdi+rdx+8]
    cmp dword [rdi], 0
    jne .left                   ; cut off
    lea rcx, [rdi+8]
    call blank
    test eax, eax
    jnz .left
    call stopping
    jne .done
    mov rcx, rdi
    call d1_request
    test eax, eax
    jz .long
    call ask
    test eax, eax
    jz .done
    cmp eax, 2
    je .long
    mov ecx, r13d
    call note
    test eax, eax
    jz .odd                     ; the same request gets the same answer, no use in asking again
    mov rax, [rbx+T_NSHOWN]
    mov [rbx+T_ORDER+rax], r13b
    inc qword [rbx+T_NSHOWN]
.left:
    inc r13d
    jmp .reply
.weigh:
    mov rax, [rbx+T_TOKS]
    mov [rbx+T_OL+OL_NPROMPT], rax
    xor eax, eax
    xor edx, edx
    cmp qword [rbx+T_NSHOWN], 0
    je .decided
    mov rcx, [rbx+T_PROBS]
    mov [rbx+T_NUMS], rcx
    call weigh
.decided:
    mov [rbx+T_BEST], rax
    mov [rbx+T_OKS], rdx
    mov eax, 1
    call settle
    jmp .next
.long:
    mov qword [rbx+T_LONG], 1
.odd:
    xor eax, eax
    call settle
    jmp .next
.done:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rbx = thread, r12 = its question, rcx = one of the replies' entry. writes the request about
; it, the state is the chat with that reply as the last message. eax = 0 if it's way too long
d1_request:
    push rsi
    push rdi
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r14, rcx
    mov r15d, [r14+4]
    add r15, 10                 ; "assistant: ", and there's no newline at the end
    lea rsi, [r12+CR_HDR]
    xor r13d, r13d
.sum:
    call size
    add r15, rax
    inc r13d
    cmp r13d, [r12+CR_NMSG]
    jb .sum
    mov rdi, [rbx+T_TEXT]
    mov rsi, [front]
    mov rcx, [frontlen]
    rep movsb
    mov word [rdi], 10 | 10 << 8
    add rdi, 2
    call history
    emit "assistant: "
    lea rsi, [r14+8]
    mov ecx, [r14+4]
    rep movsb
    mov rdx, [rbx+T_TEXT]
    mov r8, rdi
    sub r8, rdx
    imul rax, r8, 6
    add rax, [askslen]
    cmp rax, OL_BODYCAP - 64
    ja .big
    mov rdi, [rbx+T_OL+OL_BODY]
    emit '{"state":"'
    mov rcx, rdi
    call json_exact
    mov rdi, rax
    mov rsi, [asks]
    mov rcx, [askslen]
    rep movsb
    sub rdi, [rbx+T_OL+OL_BODY]
    mov [rbx+T_BODY], rdi
    mov eax, 1
    jmp .out
.big:
    xor eax, eax
.out:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop rdi
    pop rsi
    ret

; rbx = thread with d1's answer about reply ecx, from 0. adds "1:ok=0.97,facts=0.91" to what
; it said about this question, with the numbers just like they came: redo=1 goes by them, and
; it has to see what we see now. eax = 0 if one is missing or not a probability
note:
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 32
    mov rdi, [rbx+T_PEND]
    cmp rdi, [rbx+T_PROBS]
    je .reply
    mov byte [rdi], ' '
    inc rdi
.reply:
    lea eax, [rcx+'1']
    mov [rdi], al
    mov byte [rdi+1], ':'
    add rdi, 2
    mov rcx, [rbx+T_OL+OL_RAW]
    lea rdx, [j_use]
    call json_key
    test rax, rax
    jz .answers
    mov rcx, rax
    lea rdx, [j_itok]
    call json_key
    test rax, rax
    jz .answers
    mov rcx, rax
    call parse_int
    add [rbx+T_TOKS], rax
.answers:
    mov rcx, [rbx+T_OL+OL_RAW]
    lea rdx, [j_ans]
    call json_key
    mov r12, rax
    lea r14, [qnames]
    xor r13d, r13d
.q:
    test r13d, r13d
    jz .name
    mov byte [rdi], ','
    inc rdi
.name:
    putz r14
    mov byte [rdi], '='
    inc rdi
    mov rcx, r12
    mov rdx, r14
    call json_key
    test rax, rax
    jz .out
    mov rcx, rax
    lea rdx, [j_noul]
    call json_key
    test rax, rax
    jz .out
    mov rsi, rax
    movzx eax, byte [rsi]
    sub eax, '0'
    cmp eax, 9
    ja .no                      ; null, a string, below 0
    mov rcx, rsi
    call parse_float
    mov rcx, rax
    mov al, [rcx]
    sub rcx, rsi
    cmp rcx, 31
    ja .no
    cmp al, ','
    je .ends
    cmp al, '}'
    je .ends
    cmp al, ' '
    ja .no
.ends:
    comisd xmm0, [c_one]
    ja .no
    rep movsb
    add r14, NAMELEN
    inc r13d
    cmp r13, [nq]
    jb .q
    mov byte [rdi], 0
    mov [rbx+T_PEND], rdi
    mov eax, 1
    jmp .out
.no:
    xor eax, eax
.out:
    add rsp, 32
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    ret

; rcx = what d1 said about a question's replies, as it is in the log: "1:ok=0.97,facts=0.91 3:ok=".
; eax = the best one by which= and accept=, 0 if none is good enough, edx = a bit for every one
; that is. eax = -1 if the probability that counts isn't there
weigh:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rsi, rcx
    xor edi, edi
    xor r12d, r12d              ; the best, it has xmm2
.reply:
    movzx ebx, byte [rsi]
    sub ebx, '1'
    cmp ebx, 8
    ja .bad
    cmp byte [rsi+1], ':'
    jne .bad
    add rsi, 2
    xor r13d, r13d              ; 1 = xmm3 is what this reply has
.pair:
    mov rcx, rsi
.name:
    mov al, [rsi]
    cmp al, '='
    je .named
    cmp al, ' '
    jbe .bad
    inc rsi
    jmp .name
.named:
    mov rdx, rsi
    sub rdx, rcx
    inc rsi
    call counts
    jne .past
    movzx eax, byte [rsi]
    sub eax, '0'
    cmp eax, 9
    ja .bad
    mov rcx, rsi
    call parse_float            ; leaves the other xmms alone
    mov rsi, rax
    test r13d, r13d
    jz .take
    comisd xmm0, xmm3
    jae .past
.take:
    movapd xmm3, xmm0
    mov r13d, 1
.past:
    mov al, [rsi]
    inc rsi
    cmp al, ','
    je .pair
    cmp al, ' '
    ja .past
    test r13d, r13d
    jz .bad
    comisd xmm3, [accept]
    jb .after
    bts edi, ebx
    test r12d, r12d
    jz .better
    comisd xmm3, xmm2
    jbe .after                  ; a tie goes to the first one
.better:
    movapd xmm2, xmm3
    lea r12d, [rbx+1]
.after:
    cmp al, ' '
    je .reply
    mov eax, r12d
    mov edx, edi
    jmp .out
.bad:
    mov eax, -1
.out:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- judge redo=1

; rsi = a line of the log. eax = how many fields it has, parts says where they start. rsi moves on
; to the next line. eax = 0 for one that isn't finished
fields:
    lea rdx, [parts]
    xor eax, eax
.field:
    cmp eax, NPARTS
    jae .more
    mov [rdx+rax*8], rsi
.more:
    inc eax
.ch:
    mov cl, [rsi]
    test cl, cl
    jz .torn
    inc rsi
    cmp cl, 9
    je .field
    cmp cl, 10
    jne .ch
    ret
.torn:
    xor eax, eax
    ret

; zf set if the field at rcx is the text at rdx. trashes both and al
is_field:
    mov al, [rdx]
    test al, al
    jz .end
    cmp al, [rcx]
    jne .done
    inc rcx
    inc rdx
    jmp is_field
.end:
    cmp byte [rcx], 9
.done:
    ret

; decides again from what d1 said before, with another which= or accept=. asks nobody. a pick
; that isn't the last one in the log is a person's, and so is one where that line is from the
; chooser. those stay unless it's again=1. eax = 0
redo:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov dword [d1], 1
    call d1_args
    lea rcx, [k_again]
    xor edx, edx
    xor r8d, r8d
    call numarg
    mov [again], eax
    mov rcx, [argv+16]
    call open_set
    call log_path
.log:
    lea rcx, [jpath]
    call file_read_all
    test rax, rax
    jz .nolog
    mov rsi, rax
    mov qword [nother], 0
    lea rdi, [setid]
    call put_setid
    xor r12d, r12d              ; is there anything to go by
.line:
    cmp byte [rsi], 0
    je .read
    mov rdi, rsi
    call fields
    mov ebx, eax
    mov rcx, rdi
    call parse_int
    lea r13, [rax-1]
    cmp r13, [nitems]
    jae .line
    cmp ebx, 7
    jne .d1
    ; a decider that chats had the last word, so d1's doesn't count any more
    xor edi, edi
    call .keep
    jmp .numbers
.d1:
    cmp ebx, 4
    jne .full
    mov rcx, [parts+2*8]
    lea rdx, [setid]
    call is_field
    jne .other
    lea rax, [hand]
    mov byte [rax+r13], 1
    jmp .line
.full:
    cmp ebx, NPARTS
    jne .line
    mov rcx, [parts+8*8]
    lea rdx, [setid]
    call is_field
    jne .other
    call .keep
    mov rax, [parts+9*8]
    cmp byte [rax], '-'
    je .line
    mov r12d, 1
.numbers:
    lea rax, [numl]
    mov [rax+r13*8], rdi
    jmp .line
.keep:
    lea rax, [lastl]
    mov [rax+r13*8], rdi
    lea rax, [hand]
    mov byte [rax+r13], 0
    ret
.other:
    inc qword [nother]
    jmp .line
.nolog:
    lea rcx, [e_nolog]
    call fatal
.read:
    test r12d, r12d
    jz .nolog
    cmp qword [f_picks], 0
    jne .taken
    call open_files             ; the chooser can have been in there until now, so once more
    jmp .log
.taken:
    lea rax, [jname]
    mov [base+OL_MODEL], rax
    lea rbx, [tstate]
    xor r13d, r13d
.q:
    mov [rbx+T_Q], r13
    lea rax, [numl]
    mov rsi, [rax+r13*8]
    test rsi, rsi
    jnz .have
    lea rax, [lastl]
    cmp qword [rax+r13*8], 1
    adc qword [nwithout], 0     ; with only a last line there was nothing to show d1, that's 0
    jmp .next
.have:
    call fields
    mov rcx, [parts+9*8]
    call weigh
    cmp eax, -1
    je .lacks
    mov [rbx+T_BEST], rax
    mov [rbx+T_OKS], rdx
    mov rsi, [parts+6*8]
    lea rdi, [jname]
    mov ecx, 255
.name:
    lodsb
    cmp al, 9
    je .named
    stosb
    dec ecx
    jnz .name
.named:
    mov byte [rdi], 0
    mov rsi, [parts+3*8]          ; the ones it was asked about, "1 3"
    xor ecx, ecx
.order:
    lodsb
    cmp al, 9
    je .ordered
    sub al, '1'
    cmp al, 8
    ja .order
    mov [rbx+T_ORDER+rcx], al
    inc ecx
    cmp ecx, 9
    jb .order
.ordered:
    mov [rbx+T_NSHOWN], rcx
    call time_now
    mov [rbx+T_START], rax      ; took no time
    ; whose pick is there now
    lea rax, [lastl]
    mov rsi, [rax+r13*8]
    call fields
    lea rax, [answers]
    movzx edi, byte [rax+r13]
    mov eax, edi
    cmp al, '-'
    je .decide
    lea rdx, [hand]
    cmp byte [rdx+r13], 0
    jne .yours
    mov rcx, [parts+1*8]
    cmp al, [rcx]
    je .decide
.yours:
    cmp dword [again], 0
    jne .decide
    inc qword [nyours]
    jmp .next
.decide:
    xor r12d, r12d
    mov eax, [rbx+T_BEST]
    add eax, '0'
    cmp eax, edi
    je .stays
    inc qword [nchanged]
    jmp .write
.stays:
    ; and by the same rule? then it's all there
    lea rdx, [hand]
    cmp byte [rdx+r13], 0
    jne .write
    mov rcx, [parts+7*8]
    lea rdx, [rule]
    call is_field
    sete r12b
.write:
    mov [rbx+T_SAME], r12
    call decide
    jmp .next
.lacks:
    inc qword [nlacks]
.next:
    inc r13
    cmp r13, [nitems]
    jb .q

    say "  decided "
    mov rcx, [ready]
    call print_dec
    say " again by "
    lea rcx, [rule]
    call print_z
    say ", none good in "
    mov rcx, [nnone]
    call print_dec
    say " of them. different from before: "
    mov rcx, [nchanged]
    call print_dec
    say 13, 10
    cmp qword [nyours], 0
    je .mine
    say "  "
    mov rcx, [nyours]
    call print_dec
    say " have a pick that's yours, so it stays (again=1 does those too)", 13, 10
.mine:
    cmp qword [nwithout], 0
    je .all
    say "  "
    mov rcx, [nwithout]
    call print_dec
    say " have nothing from d1 in the log and stay the way they are", 13, 10
.all:
    cmp qword [nlacks], 0
    je .known
    say "  "
    mov rcx, [nlacks]
    call print_dec
    say " have no probability called "
    mov rcx, [which]
    call print_z
    say " in the log and stay the way they are", 13, 10
.known:
    cmp qword [nother], 0
    je .ours
    say "  "
    mov rcx, [nother]
    call print_dec
    say " lines of the log are about another set", 13, 10
.ours:
    cmp qword [ready], 0
    je .left
    call mean
    say " acceptable replies per question", 13, 10
.left:
    say "  -> "
    lea rcx, [pkpath]
    call print_z
    say 13, 10
    xor eax, eax
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- gen via=

; rcx = the model's name, rdx = the ctx= this set was started with, 0 for a new one. needs
; maxgen, samp_temp and samp_topp. rax = ctx=, without one it's what the server says about
; the model
global via_args
via_args:
    sub rsp, 40
    mov r8, rdx
    mov edx, 8
    mov r9, [maxgen]
    call serve_args
    mov [rsp+32], rax
    test rax, rax
    jg .known
    call ask_ctx
    mov [rsp+32], rax
    cmp qword [conn+OC_API], API_OPENAI
    je .known
    mov [base+OL_CTX], rax
.known:
    say "  ctx="
    mov rcx, [rsp+32]
    call print_dec
    say 13, 10
    lea rcx, [t_temp]
    mov [base+OL_TEMP], rcx
    movsd xmm1, [samp_temp]
    mov r8d, 6
    call fmt_fixed
    lea rcx, [t_topp]
    mov [base+OL_TOPP], rcx
    movsd xmm1, [samp_topp]
    mov r8d, 6
    call fmt_fixed
    lea rcx, [s_rep]
    mov [base+OL_REPEAT], rcx
    mov rax, [rsp+32]
    add rsp, 40
    ret

; the server's idea of how long the model's context is, quits if there's none to be had
ask_ctx:
    push rbx
    push rsi
    sub rsp, OL_SIZE + 40
    lea rbx, [rsp+32]
    mov rcx, rbx
    call ollama_new
    test eax, eax
    jz .nomem
    mov rax, [base+OL_MODEL]
    mov [rbx+OL_MODEL], rax
    mov qword [rbx+OL_WAIT], 30000
    lea rcx, [conn]
    mov rdx, rbx
    call ollama_ctx
    test eax, eax
    jnz .dead
    test rdx, rdx
    jle .quiet
    mov rsi, rdx
    cmp rsi, TOPCTX
    jbe .out
    say "  the model could do "
    mov rcx, rsi
    call print_dec
    say " tokens, that's a lot of memory. ctx= if it has to be more than this", 13, 10
    mov esi, TOPCTX
.out:
    mov rcx, rbx
    call ollama_free
    mov rax, rsi
    add rsp, OL_SIZE + 40
    pop rsi
    pop rbx
    ret
.nomem:
    lea rcx, [e_mem]
    call fatal
.quiet:
    lea rcx, [e_ctx]
    call fatal
.dead:
    mov ecx, eax
    mov rdx, rbx
    call give_up

global via_up
via_up:
    imul rcx, [tmax], OM_SIZE   ; every message is a token at least
    jmp serve_up

; writes the questions from pos on until there are count of them. eax = 0 when they're all
; there, 1 = stopped, 2 = no more conversations, 3 = the server let us down
global via_run
via_run:
    sub rsp, 40
    mov rax, [count]
    mov ecx, MAXITEM
    cmp rax, rcx
    cmova rax, rcx
    mov [count], rax
    sub rax, [done]
    jbe .all
    mov [todo], rax
    lea rcx, [via_work]
    call serve_run
    cmp qword [ready], 0
    je .none
    say "  "
    call speed
.none:
    mov eax, 3
    cmp dword [halt], 0
    jne .out
    mov rcx, [done]
    cmp rcx, [count]
    jae .all
    mov eax, 2
    cmp dword [stop_flag], 0
    je .out
    mov eax, 1
    jmp .out
.all:
    xor eax, eax
.out:
    add rsp, 40
    ret

; rax = a question's number in this session. rsi = its place in the ring. only touches those
slot:
    and eax, RING - 1
    imul rsi, rax, V_SIZE
    lea rax, [ring]
    add rsi, rax
    ret

; rbx = thread. the next reply to ask for, in T_SLOT and T_CAND. eax = 0 if there are no more.
; questions get picked here, in the same order every time. they have to be written in that
; order too, carrying on goes by the last one
next_reply:
    push rsi
    push rdi
    push r12
    sub rsp, 32
.again:
    lea rcx, [lock1]
    call AcquireSRWLockExclusive
.look:
    xor edi, edi
    call stopping
    jne .unlock
    mov rax, [vnext]
    dec rax
    js .fresh
    call slot
    mov rax, [rsi+V_OUT]
    cmp rax, [ncand]
    jb .take
.fresh:
    mov rax, [vnext]
    sub rax, [vdone]
    cmp rax, RING
    jae .full
    add rax, [done]
    cmp rax, [count]
    jae .unlock
    mov rax, [pos]
    cmp rax, [nconv]
    jae .unlock
    inc qword [pos]
    mov rdx, [perm]
    mov r12d, [rdx+rax*4]
    mov ecx, r12d
    call prepare
    test eax, eax
    jz .skip
    ; it can be few tokens and still too much for a request
    mov rdx, [docs]
    mov rax, [rdx+DH_CONVS]
    add rax, rdx
    mov rcx, [rax+r12*8]
    mov r8, [nmsg]
    mov rax, [rdx+DH_OFFS]
    add rax, rdx
    lea rax, [rax+rcx*8]
    mov r9, [rax+r8*8]
    sub r9, [rax]
    shl r8, 5
    add r9, r8
    cmp r9, MAXASK
    ja .skip
    mov rax, [vnext]
    call slot
    mov rax, [pos]
    dec rax
    mov [rsi+V_POS], rax
    mov [rsi+V_CONV], r12
    mov rax, [nmsg]
    mov [rsi+V_NMSG], rax
    mov rax, [ntoks]
    mov [rsi+V_NTOK], rax
    mov qword [rsi+V_OUT], 0
    mov rax, [ncand]
    mov [rsi+V_LEFT], rax
.seed:
    ; prepare left the generator at this conversation's own numbers
    lea rcx, [rng]
    call rng_next
    shr rax, 33
    mov [rsi+V_SEED+rdi*8], rax
    inc edi
    cmp rdi, [ncand]
    jb .seed
    inc qword [vnext]
.take:
    mov rax, [rsi+V_OUT]
    inc qword [rsi+V_OUT]
    mov [rbx+T_CAND], rax
    mov [rbx+T_SLOT], rsi
    mov edi, 1
    jmp .unlock
.unlock:
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
    mov eax, edi
    add rsp, 32
    pop r12
    pop rdi
    pop rsi
    ret
.skip:
    inc qword [skipped]
    jmp .look
.full:
    ; one is a lot slower than the others, and they all wait for it to be written
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
    mov ecx, 20
    call Sleep
    jmp .again

; par_for callback on thread r9. a reply after the other until there are no more
via_work:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    imul rbx, r9, T_SIZE
    lea rax, [tstate]
    add rbx, rax
    mov rax, [rbx+T_TEXT]
    mov [rbx+T_OL+OL_MSGS], rax
.next:
    call next_reply
    test eax, eax
    jz .done
    mov r12, [rbx+T_SLOT]
    mov rdx, [docs]
    mov rax, [rdx+DH_CONVS]
    add rax, rdx
    mov rcx, [r12+V_CONV]
    mov rsi, [rax+rcx*8]        ; first message
    mov r8, [r12+V_NMSG]
    mov [rbx+T_OL+OL_NMSG], r8
    mov rdi, [rbx+T_TEXT]
.msg:
    mov rax, [rdx+DH_ROLES]
    add rax, rdx
    movzx eax, byte [rax+rsi]
    mov ecx, ROLE_USER          ; whoever isn't the assistant
    cmp eax, ROLE_ASSIST
    cmovne eax, ecx
    mov [rdi+OM_ROLE], rax
    mov rax, [rdx+DH_OFFS]
    add rax, rdx
    mov rcx, [rax+rsi*8]
    mov r9, [rax+rsi*8+8]
    sub r9, rcx
    mov [rdi+OM_LEN], r9
    add rcx, [rdx+DH_TEXT]
    add rcx, rdx
    mov [rdi+OM_TEXT], rcx
    add rdi, OM_SIZE
    inc rsi
    dec r8
    jnz .msg
    mov rcx, [rbx+T_CAND]
    mov rax, [r12+V_SEED+rcx*8]
    mov [rbx+T_OL+OL_SEED], rax
    ; past its context ollama throws out half of the chat and goes on, our engine stops there
    mov rax, [tmax]
    sub rax, [r12+V_NTOK]
    cmp rax, [maxgen]
    cmova rax, [maxgen]
    mov [rbx+T_OL+OL_MAX], rax
    call ask
    test eax, eax
    jz .done
    mov rcx, [rbx+T_OL+OL_TLEN]
    inc rcx
    call mem_alloc
    mov rdx, [rbx+T_CAND]
    mov [r12+V_TEXT+rdx*8], rax
    mov rdi, rax
    mov rsi, [rbx+T_OL+OL_TEXT]
    mov rcx, [rbx+T_OL+OL_TLEN]
    mov [r12+V_LEN+rdx*8], rcx
    rep movsb
    mov rax, [rbx+T_OL+OL_ENDED]
    xor eax, 1
    mov [r12+V_CUT+rdx*8], rax
    lea rcx, [lock1]
    call AcquireSRWLockExclusive
    dec qword [r12+V_LEFT]
    call write_ready
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
    jmp .next
.done:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; puts the questions that are complete in out=, up to the first one that isn't. with lock1 held
write_ready:
    push rsi
    push rdi
    sub rsp, 40
.next:
    mov rax, [vdone]
    cmp rax, [vnext]
    je .done
    call slot
    cmp qword [rsi+V_LEFT], 0
    jne .done
    mov rcx, [rsi+V_CONV]
    mov rdx, [rsi+V_POS]
    mov r8, [rsi+V_NMSG]
    call record
    xor edi, edi
.reply:
    mov ecx, [rsi+V_CUT+rdi*8]
    mov rdx, [rsi+V_TEXT+rdi*8]
    mov r8, [rsi+V_LEN+rdi*8]
    call entry
    mov rcx, [rsi+V_TEXT+rdi*8]
    call mem_free
    inc edi
    cmp rdi, [ncand]
    jb .reply
    call add_record
    inc qword [done]
    inc qword [vdone]
    inc qword [ready]
    call status
    jmp .next
.done:
    add rsp, 40
    pop rdi
    pop rsi
    ret
