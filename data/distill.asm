; distill [file.cfg] model=... out=... [key=value ...]
; asks a local teacher model to write chats, many at a time, and keeps the good ones in
; the format chatdocs reads. one request is one whole chat.
;   out=scratch\x      x.txt (the chats), x.jsonl (every answer as it came, thinking and
;                      background text included), x-dropped.txt (the ones that failed a
;                      check, with the reason and the words that did it)
;   count=100          requests, kept or not. parallel=4 of them at a time
;   api=ollama         or openai, for a vllm server
;   host=127.0.0.1 port=11434 max=1500 (tokens per answer) temp=0.8 top_p= repeat=
;   think=false        or true, low, medium, high, or none to leave it to the model
;   wait=              seconds until an answer is given up on, it works that out if it's left alone
;   ctx=4096 draft= (tokens a draft model guesses ahead) cpu=1 threads=      ollama only
;   passage=35 recall=20 switch=15 small=15 mix=15     how often each kind comes up
;   maxturns=12        messages in the longest chats we ask for
;   maxreply=500 maxuser=180   bytes, longer messages drop the chat
;   same=2             chats a name or a planted detail may be in, one more for every 500 kept
;   prompts=data\distill       what the teacher gets told, see the files there
;   docs=datasets\fineweb\shard_*.docs    where the subjects come from
;   show=N             prints what the teacher gets told for chat N, and stops
;   table=file         adds the results to it as one row, with note= in it (for the bake-off)
; the .jsonl is what counts: the other two get made again from it at every start, so
; don't edit them. running it again carries on where it stopped, count=0 only sorts
; the answers again (after changing drop.txt or maxreply=).
; before the first chat the teacher makes lists of first names and of things (names.txt,
; things.txt), and every chat that needs one is told which. left to itself it calls
; everybody the same, and we'd have to guess what the user is supposed to have said.
; only one can work on an out= at a time, it holds x.lock and a second one stops right away.
; ollama needs OLLAMA_NUM_PARALLEL at least as high as parallel=, data\distill\serve.bat does that
; uses: data\json data\ollama data\convo data\freq
; libs: winhttp.lib
default rel
bits 64
%include "lib.inc"
%include "data/docs.inc"
%include "data/convo.inc"
%include "data/ollama.inc"

extern json_key, json_skip, json_text, json_quote
extern convo_parse, convo_write, convo_teach, convo_find
extern convo_drops, convo_ndrops, convo_maxasst, convo_maxuser
extern freq_build, freq_of, freq_docs, isword
extern AcquireSRWLockExclusive, ReleaseSRWLockExclusive, Sleep, ExitProcess
extern CreateFileA, GetLastError

MAXPAR   equ 64
MAXJOBS  equ 1 << 21
MAXDOCS  equ 4096               ; .docs files
MAXSTYLE equ 256
TEXTCAP  equ 256 << 10          ; an answer longer than half of this isn't a chat
NKIND    equ 5
HASHBITS equ 22
KEYBITS  equ 18
SAMPLE   equ 128 << 20          ; bytes of text to count words in
MAXLIST  equ 512                ; lists we ask for at most, names and things in turn
PERLIST  equ 16                 ; entries we take from one
NAMELEN  equ FACTLEN
LISTMAX  equ 150                ; tokens
MAXSKIP  equ 512

; per thread
T_CV     equ 0
T_RNG    equ CV_SIZE
T_JOB    equ T_RNG + RNG_SIZE
T_KIND   equ T_JOB + 8
T_TURNS  equ T_JOB + 16
T_START  equ T_JOB + 24         ; when it was sent
T_FILL   equ T_JOB + 32         ; buffers
T_OUT    equ T_JOB + 40
T_LETTER equ T_JOB + 48         ; what everything in a list starts with
T_GIVEN  equ T_JOB + 56         ; the name, thing or number the chat has to use, 0 terminated
T_MSGS   equ T_GIVEN + FACTLEN
T_OL     equ T_MSGS + OM_SIZE * 2
T_SIZE   equ T_OL + OL_SIZE

section .rdata
k_model  db "model", 0
k_out    db "out", 0
k_count  db "count", 0
k_par    db "parallel", 0
k_api    db "api", 0
k_host   db "host", 0
k_port   db "port", 0
k_wait   db "wait", 0
k_ctx    db "ctx", 0
k_max    db "max", 0
k_temp   db "temp", 0
k_topp   db "top_p", 0
k_rep    db "repeat", 0
k_think  db "think", 0
k_cpu    db "cpu", 0
k_thr    db "threads", 0
k_seed   db "seed", 0
k_turns  db "maxturns", 0
k_maxr   db "maxreply", 0
k_maxu   db "maxuser", 0
k_same   db "same", 0
k_prom   db "prompts", 0
k_docs   db "docs", 0
k_table  db "table", 0
k_show   db "show", 0
k_draft  db "draft", 0
k_note   db "note", 0
d_host   db "127.0.0.1", 0
d_temp   db "0.8", 0
d_think  db "false", 0
d_prom   db "data\distill", 0
d_docs   db "datasets\fineweb\shard_*.docs", 0
t_list   db "1.0", 0
s_none   db "none", 0
s_dash   db "-", 0
s_ollama db "ollama", 0
s_openai db "openai", 0
empty    db 0
s_txt    db ".txt", 0
s_raw    db ".jsonl", 0
s_drop   db "-dropped.txt", 0
s_lock   db ".lock", 0
f_rules  db "rules", 0
f_names  db "names", 0
f_things db "things", 0
f_styles db "styles", 0
f_drop   db "drop", 0
f_skip   db "skip", 0

j_job    db "job", 0
j_kind   db "kind", 0
j_reply  db "reply", 0
j_list   db "list", 0
j_turns  db "turns", 0
j_given  db "given", 0
j_source db "source", 0

n_pass   db "passage", 0
n_recall db "recall", 0
n_switch db "switch", 0
n_small  db "small", 0
n_mix    db "mix", 0
align 8
; name, default weight, fewest user messages, has a planted detail
kinds    dq n_pass, 35, 1, 0
         dq n_recall, 20, 3, 1
         dq n_switch, 15, 3, 0
         dq n_small, 15, 1, 0
         dq n_mix, 15, 4, 1
w_ok     db "kept", 0
w_cut    db "cut off", 0
w_shape  db "out of shape", 0
w_empty  db "empty", 0
w_long   db "too long", 0
w_chars  db "odd characters", 0
w_leak   db "leaked", 0
w_copy   db "our own words", 0
w_source db "knows the source", 0
w_claim  db "made up", 0
w_det    db "no recall", 0
w_rep    db "repeated", 0
w_same   db "same name again", 0
align 8
why      dq w_ok, w_cut, w_shape, w_empty, w_long, w_chars, w_leak, w_copy, w_source, w_claim, w_det, w_rep, w_same
; the words of somebody talking about themselves or somebody else, with the length in front
persons  db 1, "i", 2, "my", 2, "me", 2, "we", 3, "our", 2, "us"
         db 2, "he", 3, "she", 3, "him", 3, "her", 3, "his", 0
articles db 2, "a ", 3, "an ", 4, "the ", 3, "my ", 5, "some ", 0
e_cfg    db "can't read the config file", 0
e_need   db "it needs at least model= and out=", 0
e_api    db "api= is ollama or openai", 0
e_prom   db "a file is missing in prompts=", 0
e_hole   db "unknown {placeholder} in a prompt file", 0
e_docs   db "no .docs files match docs=", 0
e_bad    db "that's not a .docs file", 0
e_mine   db "that .txt wasn't made by distill (there's no .jsonl next to it), pick another out=", 0
e_other  db "that .jsonl was made with other settings or prompts, pick another out= (count=0 still works)", 0
e_write  db "can't write to out=", 0
e_raw    db "the .jsonl of that out= is there but can't be opened, so nothing was touched. does something else have it open?", 0
e_http   db "can't open winhttp", 0
e_mem    db "out of memory", 0
e_many   db "count is limited to 2 million", 0
e_ctx    db "ctx has to leave room for the prompt, make it max + 1500 or more", 0
e_weight db "all the kinds have weight 0", 0
e_names  db "the teacher's lists of names and things have nothing usable in them", 0
align 8
c_30m    dq 30e6
c_hour   dq 3600.0
c_hund   dq 100.0
c_tick   dq 0.25
c_minute dq 60.0
c_two    dq 2.0
c_ten    dq 600.0
c_half   dq 30.0

section .bss
alignb 8
tstate   resb T_SIZE * MAXPAR
conn     resb OC_SIZE
base     resb OL_SIZE           ; the part of a request that's always the same
outpre   resq 1
count    resq 1
par      resq 1
wait_    resq 1                 ; ms
same_    resq 1
seed     resq 1
maxex    resq 1                 ; exchanges in the longest chats
prompts  resq 1
rules    resq 1
plists   resq 2                 ; names.txt and things.txt
kprompt  resq NKIND
weight   resq NKIND
wsum     resq 1
styles   resq MAXSTYLE
nstyles  resq 1
skips    resq MAXSKIP           ; phrases that make a passage useless
nskips   resq 1
phash    resq 1                 ; of all the files the teacher's jobs depend on
nshards  resq 1
shards   resq 1                 ; their names
maps     resq MAXDOCS
found    resb MAXDOCS * 128
settings resb 2048
setlen   resq 1
same     resd 1                 ; the .jsonl starts with the same settings
path     resb 1024
f_txt    resq 1
f_rawh   resq 1
f_dropt  resq 1
nlists   resq 1                 ; lists this run needs
gotlist  resb MAXLIST
lists    resb MAXLIST * PERLIST * NAMELEN
names    resb MAXLIST * PERLIST * NAMELEN / 2   ; all of them, each one once
things   resb MAXLIST * PERLIST * NAMELEN / 2
nnames   resq 1
nthings  resq 1
lastans  resq 1                 ; when the server last answered anybody
lock1    resq 1
; everything below is only touched with lock1 held
res      resq C_N               ; chats by what became of them
kseen    resq NKIND
kkept    resq NKIND
msgs     resq 1                 ; in the kept ones
words    resq 1
todo     resq 1                 ; this session
started  resq 1
finished resq 1
toks     resq 1
t0       resq 1
tdry     resq 1                 ; when the first slot ran out of work
rtoks    resq 1                 ; f64, tokens written until then
rkept    resq 1                 ; f64, the part of them that's in kept chats
last     resq 1
row      resb 512
bits_    resb MAXJOBS / 8       ; jobs that are done
hashes   resq 1 << HASHBITS
keyhash  resq 1 << KEYBITS      ; names and details, and how many kept chats have them
keycount resd 1 << KEYBITS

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
; spaces up to column %1 of the row
%macro col 1
    lea rcx, [row+%1]
    call pad
%endmacro

global start
start:
    sub rsp, 40
    call lib_init
    call ctrlc_init
    cmp qword [argc], 2
    jb .usage
    mov rcx, [argv+8]
    mov rdx, rcx
.eq:
    mov al, [rdx]
    test al, al
    jz .cfg
    inc rdx
    cmp al, '='
    jne .eq
    jmp .args
.cfg:
    call cfg_load
    test eax, eax
    jnz .args
    lea rcx, [e_cfg]
    call fatal
.usage:
    say "usage: distill [file.cfg] model=lfm3:1.7b-q8_0 out=scratch\distill\test count=100 parallel=4", 13, 10
    say "the other options are at the top of data\distill.asm", 13, 10
    mov ecx, 1
    call ExitProcess
.args:
    call cfg_args
    call options
    call load_prompts
    call find_docs
    lea rcx, [k_show]
    mov rdx, -1
    call cfg_int
    test rax, rax
    jns show
    call buffers
    call settings_line
    call open_out
    call pending
    mov rax, [todo]
    test rax, rax
    jz .sum
    cmp dword [same], 0
    jne .go
    lea rcx, [e_other]
    call fatal
.go:
    call connect
    call warm
    call get_lists
    cmp dword [stop_flag], 0
    jne .sum
    call time_now
    mov [t0], rax
    lea rcx, [task]
    xor edx, edx
    mov r8, [count]
    mov r9d, 1
    call par_for
    cmp dword [con_tty], 0
    je .sum
    say 13, 27, "[K"
.sum:
    call summary
    mov rcx, [f_rawh]
    call file_flush
    call con_restore
    xor ecx, ecx
    mov rax, [finished]
    cmp rax, [todo]
    setne cl
    add ecx, ecx                ; 2 = there's more to do
    call ExitProcess

; rax = a job. what it would send, without sending it. names and things come from the
; teacher, so they're still {name} and {thing} here
show:
    lea rbx, [tstate]
    mov [rbx+T_JOB], rax
    mov qword [par], 1
    call buffers
    mov rcx, rbx
    call build
    mov rcx, [rules]
    call print_z
    say 13, 10, 13, 10
    mov rcx, [rbx+T_FILL]
    call print_z
    say 13, 10
    call con_restore
    xor ecx, ecx
    call ExitProcess

options:
    push rsi
    push rdi
    sub rsp, 40
    lea rcx, [k_model]
    xor edx, edx
    call cfg_str
    mov [base+OL_MODEL], rax
    test rax, rax
    jz .need
    lea rcx, [k_out]
    xor edx, edx
    call cfg_str
    mov [outpre], rax
    test rax, rax
    jz .need
    lea rcx, [k_api]
    lea rdx, [s_ollama]
    call cfg_str
    mov rsi, rax
    mov rcx, rax
    lea rdx, [s_ollama]
    call streq
    je .think
    mov rcx, rsi
    lea rdx, [s_openai]
    call streq
    jne .api
    mov qword [conn+OC_API], API_OPENAI
.think:
    lea rcx, [k_think]
    lea rdx, [d_think]
    call cfg_str
    mov [base+OL_THINK], rax
    cmp byte [rax], 0
    je .unset
    mov rcx, rax
    lea rdx, [s_none]
    call streq
    jne .count
.unset:
    mov qword [base+OL_THINK], 0
.count:
    lea rcx, [k_count]
    mov edx, 100
    call cfg_int
    mov [count], rax
    cmp rax, MAXJOBS
    jbe .par
    lea rcx, [e_many]
    call fatal
.par:
    lea rcx, [k_par]
    mov edx, 4
    call cfg_int
    mov ecx, 1
    cmp rax, 1
    cmovl rax, rcx
    mov ecx, MAXPAR
    cmp rax, rcx
    cmovg rax, rcx
    mov [par], rax
    lea rcx, [k_max]
    mov edx, 1500
    call cfg_int
    mov [base+OL_MAX], rax
    cmp qword [conn+OC_API], API_OPENAI
    je .temp                    ; its context is set when the server starts
    lea rcx, [k_ctx]
    mov edx, 4096
    call cfg_int
    mov [base+OL_CTX], rax
    mov rcx, [base+OL_MAX]
    add rcx, 1500
    cmp rcx, rax
    jbe .cpu
    lea rcx, [e_ctx]
    call fatal
.cpu:
    lea rcx, [k_cpu]
    xor edx, edx
    call cfg_int
    mov [base+OL_CPU], rax
    lea rcx, [k_thr]
    xor edx, edx
    call cfg_int
    mov [base+OL_THREADS], rax
    lea rcx, [k_draft]
    xor edx, edx
    call cfg_str
    mov [base+OL_DRAFT], rax
.temp:
    lea rcx, [k_temp]
    lea rdx, [d_temp]
    call cfg_str
    mov [base+OL_TEMP], rax
    lea rcx, [k_topp]
    xor edx, edx
    call cfg_str
    mov [base+OL_TOPP], rax
    lea rcx, [k_rep]
    xor edx, edx
    call cfg_str
    mov [base+OL_REPEAT], rax
    lea rcx, [k_wait]
    xor edx, edx
    call cfg_int
    imul rax, rax, 1000
    mov [wait_], rax
    lea rcx, [k_same]
    mov edx, 2
    call cfg_int
    mov [same_], rax
    lea rcx, [k_seed]
    mov edx, 1
    call cfg_int
    mov [seed], rax
    lea rcx, [k_turns]
    mov edx, 12
    call cfg_int
    shr rax, 1
    mov [maxex], rax
    lea rcx, [k_maxr]
    mov edx, 500
    call cfg_int
    mov [convo_maxasst], rax
    lea rcx, [k_maxu]
    mov edx, 180
    call cfg_int
    mov [convo_maxuser], rax
    lea rcx, [k_prom]
    lea rdx, [d_prom]
    call cfg_str
    mov [prompts], rax
    ; the weights
    xor esi, esi
    lea rdi, [kinds]
.kind:
    mov rcx, [rdi]
    mov rdx, [rdi+8]
    call cfg_int
    lea rcx, [weight]
    mov [rcx+rsi*8], rax
    add [wsum], rax
    add rdi, 32
    inc esi
    cmp esi, NKIND
    jb .kind
    cmp qword [wsum], 0
    jg .done
    lea rcx, [e_weight]
    call fatal
.done:
    add rsp, 40
    pop rdi
    pop rsi
    ret
.need:
    lea rcx, [e_need]
    call fatal
.api:
    lea rcx, [e_api]
    call fatal

; rcx = file name in the prompts folder, without .txt. rax = its text without the
; comments and \r, and without the newline at the end. dies if it isn't there
load_text:
    push rsi
    push rdi
    sub rsp, 40
    mov rsi, rcx
    lea rdi, [path]
    putz [prompts]
    mov byte [rdi], '\'
    inc rdi
    putz rsi
    lea rdx, [s_txt]
    putz rdx
    mov byte [rdi], 0
    lea rcx, [path]
    call file_read_all
    test rax, rax
    jnz .have
    lea rcx, [path]
    call print_z
    lea rcx, [e_prom]
    call fatal
.have:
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
    mov al, [rsi]
    test al, al
    jz .end
    inc rsi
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
    cmp rdi, r8
    jbe .zero
    cmp byte [rdi-1], ' '
    ja .zero
    dec rdi
    jmp .end
.zero:
    mov byte [rdi], 0
    mov rax, r8
    add rsp, 40
    pop rdi
    pop rsi
    ret

; rcx = text. mixes it into phash
hash_text:
    mov rax, [phash]
    mov r8, 0x100000001b3
.next:
    movzx edx, byte [rcx]
    xor rax, rdx
    imul rax, r8
    inc rcx
    test edx, edx
    jnz .next
    mov [phash], rax
    ret

; rcx = text, rdx = pointer array, r8 = room in it. cuts it into lines, rax = how many
split:
    xor eax, eax
.line:
    cmp rax, r8
    jae .done
.blank:
    mov r9b, [rcx]
    test r9b, r9b
    jz .done
    cmp r9b, 10
    jne .take
    inc rcx
    jmp .blank
.take:
    mov [rdx+rax*8], rcx
    inc rax
.find:
    mov r9b, [rcx]
    test r9b, r9b
    jz .done
    inc rcx
    cmp r9b, 10
    jne .find
    mov byte [rcx-1], 0
    jmp .line
.done:
    ret

; the same for one the teacher gets to read: it counts for phash, and no chat may
; repeat its wording
load_told:
    push rbx
    sub rsp, 32
    call load_text
    mov rbx, rax
    mov rcx, rax
    call hash_text
    mov rcx, rbx
    call convo_teach
    mov rax, rbx
    add rsp, 32
    pop rbx
    ret

; the same for a list of phrases to search for, rdx = pointer array, r8 = room in it.
; rax = how many. # stands for any number
load_list:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rdx
    mov rsi, r8
    call load_text
    mov rcx, rax
.ch:
    mov dl, [rcx]
    inc rcx
    cmp dl, '#'
    jne .end
    mov byte [rcx-1], 1
.end:
    test dl, dl
    jnz .ch
    mov rcx, rax
    mov rdx, rbx
    mov r8, rsi
    call split
    add rsp, 40
    pop rsi
    pop rbx
    ret

load_prompts:
    push rbx
    push rsi
    sub rsp, 40
    mov rax, 0xcbf29ce484222325
    mov [phash], rax
    lea rcx, [f_rules]
    call load_told
    mov [rules], rax
    lea rcx, [f_names]
    call load_told
    mov [plists], rax
    lea rcx, [f_things]
    call load_told
    mov [plists+8], rax
    xor esi, esi
    lea rbx, [kinds]
.kind:
    mov rcx, [rbx]
    call load_told
    lea rcx, [kprompt]
    mov [rcx+rsi*8], rax
    add rbx, 32
    inc esi
    cmp esi, NKIND
    jb .kind
    lea rcx, [f_styles]
    call load_told
    mov rcx, rax
    lea rdx, [styles]
    mov r8d, MAXSTYLE
    call split
    mov [nstyles], rax
    lea rcx, [f_drop]
    lea rdx, [convo_drops]
    mov r8d, 512
    call load_list
    mov [convo_ndrops], rax
    lea rcx, [f_skip]
    lea rdx, [skips]
    mov r8d, MAXSKIP
    call load_list
    mov [nskips], rax
    xor esi, esi                ; another passage is another job
.skip:
    cmp rsi, [nskips]
    jae .done
    lea rax, [skips]
    mov rcx, [rax+rsi*8]
    call hash_text
    inc esi
    jmp .skip
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret

find_docs:
    sub rsp, 40
    lea rcx, [k_docs]
    lea rdx, [d_docs]
    call cfg_str
    mov rcx, rax
    lea rdx, [found]
    mov r8d, MAXDOCS * 128
    call file_find
    mov [nshards], rax
    mov [shards], rdx
    test rax, rax
    jz .none
    cmp rax, MAXDOCS
    ja .none
    xor ecx, ecx
    call shard
    mov rcx, rax
    mov edx, SAMPLE
    call freq_build
    add rsp, 40
    ret
.none:
    lea rcx, [e_docs]
    call fatal

; the first line of the .jsonl, with everything the answers depend on
settings_line:
    push rsi
    push rdi
    sub rsp, 40
    lea rdi, [settings]
    emit '{"distill":2,"seed":'
    putn [seed]
    emit ',"maxturns":'
    mov rax, [maxex]
    add rax, rax
    putn rax
    emit ',"weights":['
    xor esi, esi
.w:
    lea rax, [weight]
    putn [rax+rsi*8]
    mov byte [rdi], ','
    inc rdi
    inc esi
    cmp esi, NKIND
    jb .w
    mov byte [rdi-1], ']'
    emit ',"shards":'
    putn [nshards]
    emit ',"prompts":"'
    mov rcx, rdi
    mov rdx, [phash]
    mov r8d, 16
    call fmt_hex
    mov rdi, rax
    emit '","request":'
    lea rcx, [conn]             ; a request without messages
    lea rdx, [tstate+T_OL]
    call ollama_body
    putz [tstate+T_OL+OL_BODY]
    mov word [rdi], 0x0a7d      ; } and a newline
    add rdi, 2
    lea rax, [settings]
    sub rdi, rax
    mov [setlen], rdi
    add rsp, 40
    pop rdi
    pop rsi
    ret

; zf set if the strings at rcx and rdx are the same
streq:
    mov al, [rcx]
    cmp al, [rdx]
    jne .done
    inc rcx
    inc rdx
    test al, al
    jnz streq
.done:
    ret

; rcx = file name ending. rax = the whole name
out_name:
    push rsi
    push rdi
    sub rsp, 40
    mov rsi, rcx
    lea rdi, [path]
    putz [outpre]
    putz rsi
    mov byte [rdi], 0
    lea rax, [path]
    add rsp, 40
    pop rdi
    pop rsi
    ret

; every thread's memory
buffers:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    xor ebx, ebx
    lea rsi, [tstate]
.buf:
    lea rcx, [rsi+T_OL]
    call ollama_new
    test eax, eax
    jnz .new
    lea rcx, [e_mem]
    call fatal
.new:
    push rsi
    lea rdi, [rsi+T_OL]
    lea rsi, [base]
    mov ecx, OL_TEXT / 8        ; the options, not the buffers
    rep movsq
    pop rsi
    lea rax, [rsi+T_MSGS]
    mov [rsi+T_OL+OL_MSGS], rax
    mov ecx, TEXTCAP * 2
    call mem_alloc
    mov [rsi+T_OUT], rax
    mov ecx, TEXTCAP
    call mem_alloc
    mov [rsi+T_FILL], rax
    mov ecx, TEXTCAP
    call mem_alloc
    mov [rsi+T_CV+CV_SRC], rax
    mov ecx, TEXTCAP
    call mem_alloc
    mov [rsi+T_CV+CV_SLOW], rax
    mov ecx, TEXTCAP
    call mem_alloc
    mov [rsi+T_CV+CV_CLEAN], rax
    mov ecx, TEXTCAP
    call mem_alloc
    mov [rsi+T_CV+CV_LOW], rax
    lea rax, [rsi+T_GIVEN]
    mov [rsi+T_CV+CV_GIVEN], rax
    add rsi, T_SIZE
    inc ebx
    cmp rbx, [par]
    jb .buf
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; two of them on one out= would write over each other's files. this handle stays open until
; we're gone, and windows deletes the file then, also after a crash
lock_out:
    sub rsp, 56
    lea rcx, [s_lock]
    call out_name
    mov rcx, rax
    mov edx, 0x40000000         ; GENERIC_WRITE
    xor r8d, r8d                ; nobody else gets to open it
    xor r9d, r9d
    mov qword [rsp+32], 4       ; OPEN_ALWAYS, a power cut can leave one lying around
    mov qword [rsp+40], 0x04000000 ; FILE_FLAG_DELETE_ON_CLOSE
    mov qword [rsp+48], 0
    call CreateFileA
    cmp rax, -1
    je .bad
    add rsp, 56
    ret
.bad:
    call GetLastError
    cmp eax, 32                 ; ERROR_SHARING_VIOLATION
    je .taken
    lea rcx, [e_write]
    call fatal
.taken:
    say 13, 10, "another distill is working on "
    mov rcx, [outpre]
    call print_z
    say 13, 10
    call con_restore
    mov ecx, 1
    call ExitProcess

; makes the folders, goes through what an earlier run left, opens everything for appending
open_out:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    mov rsi, [outpre]
    lea rdi, [path]
.dir:
    lodsb
    test al, al
    jz .files
    cmp al, '/'
    je .slash
    cmp al, '\'
    jne .ch
.slash:
    mov byte [rdi], 0
    lea rcx, [path]
    call make_dir
    mov al, '\'
.ch:
    stosb
    jmp .dir
.files:
    call lock_out
    lea rcx, [s_raw]
    call out_name
    mov rcx, rax
    call file_exists
    mov ebx, eax
    lea rcx, [s_txt]
    call out_name
    test ebx, ebx
    jnz .ours
    mov rcx, rax
    call file_exists
    test eax, eax
    jz .ours
    lea rcx, [e_mine]
    call fatal
.ours:
    ; the .jsonl is the one that can't be made again. it's never opened in a way that empties
    ; it, and nothing else gets written before we know what's in it
    lea rcx, [s_raw]
    call out_name
    mov rcx, rax
    call file_append
    mov rsi, rax
    cmp rax, -1
    je .unread
    mov rcx, rax
    call file_size
    xor edi, edi
    test rax, rax
    jz .read                    ; new, or made but nothing got into it
    lea rcx, [s_raw]
    call out_name
    mov rcx, rax
    call file_map
    mov rdi, rax
    mov [rsp+32], rdx
    test rax, rax
    jz .unread
.read:
    lea rcx, [s_txt]
    call out_name
    mov rcx, rax
    call file_create
    mov [f_txt], rax
    cmp rax, -1
    je .bad
    lea rcx, [s_drop]
    call out_name
    mov rcx, rax
    call file_create
    mov [f_dropt], rax
    cmp rax, -1
    je .bad
    test rdi, rdi
    jz .new
    mov rcx, rdi
    mov rdx, [rsp+32]
    mov r8, rsi
    call replay
    jmp .done
.new:
    mov rcx, rsi
    lea rdx, [settings]
    mov r8, [setlen]
    call file_write
    mov dword [same], 1
.done:
    mov [f_rawh], rsi
    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret
.unread:
    lea rcx, [e_raw]
    test ebx, ebx
    jnz .die
.bad:
    lea rcx, [e_write]
.die:
    call fatal

; every answer in the .jsonl again, as if it just came in. rcx = all of it, rdx = its size,
; r8 = the handle for adding to it
replay:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    mov rsi, rcx
    lea r12, [rcx+rdx]          ; end
    mov r13, rcx
    mov r14, r8
    lea rbx, [tstate]
    cmp rdx, [setlen]
    jb .line
    lea rdi, [settings]
    mov rcx, [setlen]
    repe cmpsb
    mov rsi, r13
    jne .line
    mov dword [same], 1
.line:
    ; [rsi, rdi) is a line. one without a newline got cut short, forget it
    mov rdi, rsi
.end:
    cmp rdi, r12
    jae .torn
    inc rdi
    cmp byte [rdi-1], 10
    jne .end
    mov r8, rdi
    sub r8, rsi
    cmp r8, OL_BODYCAP
    jae .next
    cmp r8, 3
    jb .next
    cmp word [rdi-3], '}}'      ; one that got torn earlier has its newline by now, but not
    jne .next                   ; its end. the job was done again further down
    push rdi
    mov rdi, [rbx+T_OL+OL_BODY]
    mov rcx, r8
    rep movsb
    mov byte [rdi-1], 0
    pop rdi
    call old_line
.next:
    mov rsi, rdi
    jmp .line
.torn:
    mov rbx, rdi
    sub rbx, rsi                ; left over bytes
    mov rcx, r13
    call file_unmap
    test rbx, rbx
    jz .done
    mov rcx, r14                ; end the torn line, or the next one gets glued to it
    lea rdx, [newline]
    mov r8d, 1
    call file_write
.done:
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret


; rbx = thread 0 with a line of the .jsonl in OL_BODY
old_line:
    push rsi
    push rdi
    sub rsp, 40
    mov rsi, [rbx+T_OL+OL_BODY]
    mov rcx, rsi
    lea rdx, [j_reply]
    call json_key
    test rax, rax
    jz .done                    ; the settings, or a broken line
    push rsi
    mov rsi, rax
    mov rcx, rax
    call json_skip
    mov rcx, rax
    sub rcx, rsi
    mov [rbx+T_OL+OL_RLEN], rcx
    mov rdi, [rbx+T_OL+OL_RAW]
    rep movsb
    mov byte [rdi], 0
    pop rsi
    lea rcx, [rbx+T_OL]
    call ollama_read
    mov rcx, rsi
    lea rdx, [j_list]
    call json_key
    test rax, rax
    jz .chat
    mov rcx, rax
    call parse_int
    cmp rax, MAXLIST
    jae .done
    mov [rbx+T_JOB], rax
    mov rcx, rbx
    call take_list
    jmp .done
.chat:
    mov rcx, rsi
    lea rdx, [j_job]
    call json_key
    test rax, rax
    jz .done
    mov rcx, rax
    call parse_int
    cmp rax, MAXJOBS
    jae .done
    lea rcx, [bits_]
    bts [rcx], rax
    jc .done                    ; had it already
    mov [rbx+T_JOB], rax
    mov rcx, rsi
    lea rdx, [j_given]
    lea r8, [rbx+T_GIVEN]
    mov r9d, FACTLEN + 1        ; the quotes count
    call text_of
    mov rcx, rsi
    lea rdx, [j_turns]
    call json_key
    test rax, rax
    jz .done
    mov rcx, rax
    call parse_int
    mov [rbx+T_TURNS], rax
    mov rcx, rsi
    lea rdx, [j_source]
    mov r8, [rbx+T_CV+CV_SRC]
    mov r9d, TEXTCAP
    call text_of
    mov rcx, rsi
    lea rdx, [j_kind]
    mov r8, [rbx+T_FILL]
    mov r9d, TEXTCAP
    call text_of
    xor esi, esi
    lea rdi, [kinds]
.kind:
    mov rcx, [rbx+T_FILL]
    mov rdx, [rdi]
    call streq
    je .take
    add rdi, 32
    inc esi
    cmp esi, NKIND
    jb .kind
    jmp .done
.take:
    mov [rbx+T_KIND], rsi
    mov rcx, rbx
    call sort_out
.done:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; rcx = object, rdx = key, r8 = dst, r9 = room there. the text under that key, or nothing
text_of:
    push rsi
    push rdi
    push r12
    sub rsp, 32
    mov rdi, r8
    mov r12, r9
    mov byte [rdi], 0
    call json_key
    test rax, rax
    jz .done
    mov rsi, rax
    mov rcx, rax
    call json_skip
    sub rax, rsi
    cmp rax, r12
    ja .done
    mov rcx, rdi
    mov rdx, rsi
    call json_text
.done:
    add rsp, 32
    pop r12
    pop rdi
    pop rsi
    ret

; how many of the jobs 0..count-1 are left
pending:
    xor eax, eax
    xor ecx, ecx
    lea rdx, [bits_]
.next:
    cmp rcx, [count]
    jae .done
    bt [rdx], rcx
    cmc
    adc rax, 0
    inc rcx
    jmp .next
.done:
    mov [todo], rax
    ret

connect:
    sub rsp, 40
    mov rcx, [par]
    call pool_init
    lea rcx, [k_host]
    lea rdx, [d_host]
    call cfg_str
    mov [rsp+32], rax
    lea rcx, [k_port]
    mov edx, 11434
    call cfg_int
    lea rcx, [conn]
    mov rdx, [rsp+32]
    mov r8d, eax
    mov r9, [conn+OC_API]
    call ollama_open
    test eax, eax
    jz .bad
    add rsp, 40
    ret
.bad:
    lea rcx, [e_http]
    call fatal

; loads the model, so that doesn't count as writing time. a chat without messages does
; that in ollama, a vllm server has it loaded or isn't there
warm:
    push rbx
    push rsi
    push r12
    sub rsp, 32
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
    mov qword [rbx+T_OL+OL_NMSG], 0
    mov eax, 300000             ; it can be a big file on a slow disk
    cmp rax, [wait_]
    cmovb rax, [wait_]
    mov [rbx+T_OL+OL_WAIT], rax
    lea rcx, [conn]
    lea rdx, [rbx+T_OL]
    call ollama_chat
    mov esi, eax
    test eax, eax
    jnz .dead
.up:
    say ", took "
    mov rcx, r12
    call time_since
    mov edx, 1
    call print_fixed
    say " s", 13, 10, "  "
    mov rcx, [todo]
    call print_dec
    say " chats to go, "
    mov rcx, [par]
    call print_dec
    say " at a time", 13, 10
    add rsp, 32
    pop r12
    pop rsi
    pop rbx
    ret
.dead:
    mov ecx, esi
    call refused

; the lists of names and things, as many as the run needs and doesn't have yet. how many
; that is only depends on count=, so a run that's stopped carries on with the same ones
get_lists:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rax, [count]
    shr rax, 2
    mov ecx, 8
    cmp rax, rcx
    cmovb rax, rcx
    mov ecx, MAXLIST
    cmp rax, rcx
    cmova rax, rcx
    mov [nlists], rax
    lea rcx, [list_task]
    xor edx, edx
    mov r8, rax
    mov r9d, 1
    call par_for
    cmp dword [stop_flag], 0
    jne .done
    xor ecx, ecx
    lea rdx, [names]
    call pool
    mov [nnames], rax
    mov ecx, 1
    lea rdx, [things]
    call pool
    mov [nthings], rax
    test rax, rax
    jz .bad
    cmp qword [nnames], 0
    je .bad
    say "  "
    mov rcx, [nnames]
    call print_dec
    say " names and "
    mov rcx, [nthings]
    call print_dec
    say " things from the teacher", 13, 10
.done:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_names]
    call fatal

; ecx = 0 for the lists of names, 1 for the things, rdx = dst. everything in them in
; order, each one once. rax = how many
pool:
    push rdi
    mov r8, rdx
    mov rdi, rdx
    lea r9, [lists]
.list:
    cmp rcx, [nlists]
    jae .done
    imul r10, rcx, PERLIST * NAMELEN
    add r10, r9
    lea r11, [r10+PERLIST*NAMELEN]
.entry:
    movups xmm0, [r10]
    movups xmm1, [r10+16]
    ptest xmm0, xmm0
    jz .next
    mov rax, r8
.dup:
    cmp rax, rdi
    jae .new
    movups xmm2, [rax]
    movups xmm3, [rax+16]
    add rax, NAMELEN
    pxor xmm2, xmm0
    pxor xmm3, xmm1
    por xmm2, xmm3
    ptest xmm2, xmm2
    jnz .dup
    jmp .skip
.new:
    movups [rdi], xmm0
    movups [rdi+16], xmm1
    add rdi, NAMELEN
.skip:
    add r10, NAMELEN
    cmp r10, r11
    jb .entry
.next:
    add ecx, 2
    jmp .list
.done:
    mov rax, rdi
    sub rax, r8
    shr rax, 5
    pop rdi
    ret

; par_for callback: list rdx, on thread r9
list_task:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    cmp dword [stop_flag], 0
    jne .done
    lea rax, [gotlist]
    cmp byte [rax+rdx], 0
    jne .done
    imul rbx, r9, T_SIZE
    lea rax, [tstate]
    add rbx, rax
    mov [rbx+T_JOB], rdx
    mov rcx, [seed]
    mov rax, 0x2545f4914f6cdd1d
    imul rcx, rax
    not rcx                     ; not the numbers the chats get
    add rdx, rcx
    lea rcx, [rbx+T_RNG]
    call rng_seed
    mov rcx, rbx
    call list_letter
    mov eax, [rbx+T_JOB]
    and eax, 1
    lea rdx, [plists]
    mov rdx, [rdx+rax*8]
    mov rcx, rbx
    call fill
    mov [rbx+T_MSGS+OM_LEN], rax
    mov rax, [rbx+T_FILL]
    mov [rbx+T_MSGS+OM_TEXT], rax
    mov qword [rbx+T_MSGS+OM_ROLE], ROLE_USER
    mov qword [rbx+T_OL+OL_NMSG], 1
    lea rcx, [rbx+T_RNG]
    call rng_next
    shr rax, 33
    mov [rbx+T_OL+OL_SEED], rax
    ; a list is short, and at a low temperature it's one name over and over
    lea rax, [t_list]
    mov [rbx+T_OL+OL_TEMP], rax
    mov rcx, [base+OL_THINK]
    test rcx, rcx
    jz .send
    lea rdx, [d_think]
    call streq
    jne .send                   ; it needs the room to think
    mov qword [rbx+T_OL+OL_MAX], LISTMAX
.send:
    mov rcx, rbx
    call ask
    mov rcx, [base+OL_TEMP]
    mov [rbx+T_OL+OL_TEMP], rcx
    mov rcx, [base+OL_MAX]
    mov [rbx+T_OL+OL_MAX], rcx
    test eax, eax
    jz .done
    mov rcx, rbx
    call take_list
    lea rcx, [lock1]
    call AcquireSRWLockExclusive
    lea rdi, [row]
    emit '{"list":'
    putn [rbx+T_JOB]
    emit ',"reply":'
    lea rcx, [row]
    call raw_line
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = thread with a list to ask for. every letter comes up before one does again
list_letter:
    mov rax, [rcx+T_JOB]
    shr rax, 1
    imul rax, rax, 7
    xor edx, edx
    mov r8d, 26
    div r8
    add edx, 'A'
    mov [rcx+T_LETTER], rdx
    ret

; rcx = thread with an answer to names.txt or things.txt. keeps the entries that have the
; right letter and words our documents know. a name is one capitalized word that isn't a
; common one (Will, Mark), a thing is up to three words, at least one of them not common
take_list:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov rbx, rcx
    call list_letter
    mov rax, [rbx+T_JOB]
    mov r15d, eax
    and r15d, 1                 ; 1 = things
    lea rcx, [gotlist]
    mov byte [rcx+rax], 1
    imul rax, rax, PERLIST * NAMELEN
    lea r13, [lists]
    add r13, rax
    xor r12d, r12d              ; how many
    mov rsi, [rbx+T_OL+OL_TEXT]
.line:
    ; numbers, dashes and stars in front of it are fine
    movzx eax, byte [rsi]
    test eax, eax
    jz .done
    or eax, 0x20
    sub eax, 'a'
    cmp eax, 26
    jb .article
    inc rsi
    jmp .line
.article:
    test r15d, r15d
    jz .entry
    lea r8, [articles]
.try:
    movzx r9d, byte [r8]
    inc r8
    test r9d, r9d
    jz .entry
    xor ecx, ecx
.cmp:
    mov al, [rsi+rcx]
    or al, 0x20
    cmp al, [r8+rcx]
    jne .other
    inc ecx
    cmp ecx, r9d
    jb .cmp
    add rsi, r9
    jmp .entry
.other:
    add r8, r9
    jmp .try
.entry:
    ; into the slot, things in lower case
    xor edi, edi                ; its length
    mov r14d, 1                 ; words
    mov al, [rsi]
    test r15d, r15d
    jz .first
    and al, ~0x20
.first:
    cmp al, [rbx+T_LETTER]
    jne .bad
.ch:
    movzx eax, byte [rsi]
    cmp al, ' '
    je .space
    mov ecx, eax
    or ecx, 0x20
    sub ecx, 'a'
    cmp ecx, 26
    jae .end
    test r15d, r15d
    jz .put
    or al, 0x20
.put:
    cmp edi, NAMELEN - 2
    jae .bad
    mov [r13+rdi], al
    inc edi
    inc rsi
    jmp .ch
.space:
    movzx ecx, byte [rsi+1]
    or ecx, 0x20
    sub ecx, 'a'
    cmp ecx, 26
    jae .end
    inc r14d
    jmp .put
.end:
    ; nothing but the end of the line or a comma after it
    movzx eax, byte [rsi]
    cmp al, 10
    je .check
    cmp al, ','
    je .check
    test eax, eax
    jz .last
    inc rsi
    cmp al, ' '
    je .end
    cmp al, '*'
    je .end
    cmp al, '.'
    je .end
.bad:
    movzx eax, byte [rsi]
    test eax, eax
    jz .done
    cmp al, 10
    je .again
    cmp al, ','
    je .again
    inc rsi
    jmp .bad
.last:
    cmp qword [rbx+T_OL+OL_ENDED], 0
    je .done                    ; could be half a word
.check:
    cmp edi, 3
    jb .again
    mov ecx, 20                 ; the rarest word is in one of 20 documents at most
    cmp r14d, 3
    ja .again
    test r15d, r15d
    jnz .known
    mov ecx, 50
    cmp r14d, 1
    jne .again
.known:
    mov [rsp+32], ecx
    mov dword [rsp+36], -1
    lea r14, [r13+rdi]
    mov rdi, r13
.word:
    mov rcx, rdi
.wend:
    cmp rdi, r14
    jae .look
    cmp byte [rdi], ' '
    je .look
    inc rdi
    jmp .wend
.look:
    mov rdx, rdi
    sub rdx, rcx
    inc rdi
    call freq_of
    cmp eax, [rsp+36]
    cmova eax, [rsp+36]
    mov [rsp+36], eax
    cmp rdi, r14
    jb .word
    cmp eax, 2
    jb .again
    imul eax, [rsp+32]
    cmp rax, [freq_docs]
    ja .again
    add r13, NAMELEN
    inc r12d
    cmp r12d, PERLIST
    jb .line
    jmp .full
.again:
    pxor xmm0, xmm0             ; pool compares whole slots
    movups [r13], xmm0
    movups [r13+16], xmm0
    jmp .line
.done:
    pxor xmm0, xmm0
    movups [r13], xmm0
    movups [r13+16], xmm0
.full:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; par_for callback: job rdx, on thread r9
task:
    push rbx
    push rsi
    sub rsp, 40
    cmp dword [stop_flag], 0
    jne .done
    mov rsi, rdx
    lea rax, [bits_]
    bt [rax], rdx
    jc .done
    imul rbx, r9, T_SIZE
    lea rax, [tstate]
    add rbx, rax
    mov [rbx+T_JOB], rsi
    lock inc qword [started]
    mov rcx, rbx
    call build
    call time_now
    mov [rbx+T_START], rax
    mov rcx, rbx
    call ask
    test eax, eax
    jz .done                    ; stopped while waiting for the server
    mov rcx, rbx
    call sort_out
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = rng state, rdx = n. rax = random in [0, n)
rnd:
    push rbx
    sub rsp, 32
    mov rbx, rdx
    call rng_next
    mul rbx
    mov rax, rdx
    add rsp, 32
    pop rbx
    ret

; rcx = thread. picks what the job is going to be, all of it from the seed and the
; job's number, and gets the request ready
build:
    push rbx
    push rsi
    push r12
    sub rsp, 32
    mov rbx, rcx
    mov rdx, [seed]
    mov rax, 0x2545f4914f6cdd1d
    imul rdx, rax
    add rdx, [rbx+T_JOB]
    lea rcx, [rbx+T_RNG]
    call rng_seed
    lea rcx, [rbx+T_RNG]
    mov rdx, [wsum]
    call rnd
    xor r12d, r12d
    lea rcx, [weight]
.kind:
    sub rax, [rcx+r12*8]
    jb .picked
    inc r12d
    jmp .kind
.picked:
    mov [rbx+T_KIND], r12
    ; the user's messages: from what the kind needs up to the longest
    mov rcx, r12
    shl rcx, 5
    lea rax, [kinds]
    mov rsi, [rax+rcx+16]
    mov rdx, [maxex]
    sub rdx, rsi
    mov eax, 0
    cmovl rdx, rax
    inc rdx
    lea rcx, [rbx+T_RNG]
    call rnd
    add rax, rsi
    mov [rbx+T_TURNS], rax
    lea rax, [kprompt]
    mov rdx, [rax+r12*8]
    mov rcx, rbx
    call fill
    mov [rbx+T_MSGS+OM_SIZE+OM_LEN], rax
    mov rax, [rbx+T_FILL]
    mov [rbx+T_MSGS+OM_SIZE+OM_TEXT], rax
    mov qword [rbx+T_MSGS+OM_SIZE+OM_ROLE], ROLE_USER
    mov rdx, [rules]
    mov rax, rdx
.len:
    inc rax
    cmp byte [rax-1], 0
    jne .len
    dec rax
    sub rax, rdx
    mov [rbx+T_MSGS+OM_TEXT], rdx
    mov [rbx+T_MSGS+OM_LEN], rax
    mov qword [rbx+T_MSGS+OM_ROLE], ROLE_SYSTEM
    mov qword [rbx+T_OL+OL_NMSG], 2
    lea rcx, [rbx+T_RNG]
    call rng_next
    shr rax, 33
    mov [rbx+T_OL+OL_SEED], rax
    add rsp, 32
    pop r12
    pop rsi
    pop rbx
    ret

; rcx = thread, rdx = a prompt. copies it to T_FILL with the placeholders filled in:
;   {text N}   about N characters from a random document, a new one every time
;   {turns}    messages the user writes, {before} is one less, {half} is half of them
;   {pick a|b|c}   one of those, with its own placeholders if it has any
;   {name} {thing}     one of the teacher's
;   {number}   from 11 to 199
;   {fact}     whichever of these three this chat has. there's only one, so a second {name}
;              is the same name
;   {item}     another thing from the teacher, a new one every time
;   {letter} {year}    for names.txt and things.txt
;   {style}    a line from styles.txt
; rax = length. what {text} gave is in CV_SRC too
fill:
    push rbx
    push rdi
    sub rsp, 40
    mov rbx, rcx
    mov rdi, [rbx+T_FILL]
    mov byte [rbx+T_GIVEN], 0
    mov rax, [rbx+T_CV+CV_SRC]
    mov byte [rax], 0
    mov rcx, rdx
.len:
    inc rdx
    cmp byte [rdx-1], 0
    jne .len
    dec rdx
    call expand
    mov byte [rdi], 0
    mov rax, rdi
    sub rax, [rbx+T_FILL]
    add rsp, 40
    pop rdi
    pop rbx
    ret

; rcx..rdx = a piece of a prompt, rbx = thread. goes to rdi, which moves past it
expand:
    push rsi
    push r12
    push r13
    sub rsp, 32
    mov rsi, rcx
    mov r12, rdx
.next:
    cmp rsi, r12
    jae .done
    lodsb
    cmp al, '{'
    je .hole
    stosb
    jmp .next
.hole:
    ; r13 = after the brace that closes it
    mov r13, rsi
    mov ecx, 1
.brace:
    cmp r13, r12
    jae .bad
    mov al, [r13]
    inc r13
    cmp al, '{'
    jne .shut
    inc ecx
.shut:
    cmp al, '}'
    jne .brace
    dec ecx
    jnz .brace
    mov eax, [rsi]
    cmp eax, 'text'
    je .text
    cmp eax, 'item'
    je .item
    cmp eax, 'turn'
    je .turns
    cmp eax, 'befo'
    je .before
    cmp eax, 'half'
    je .half
    cmp eax, 'pick'
    je .pick
    cmp eax, 'name'
    je .name
    cmp eax, 'thin'
    je .thing
    cmp eax, 'fact'
    je .given
    cmp eax, 'numb'
    je .number
    cmp eax, 'lett'
    je .letter
    cmp eax, 'year'
    je .year
    cmp eax, 'styl'
    je .style
.bad:
    lea rcx, [e_hole]
    call fatal
.text:
    lea rcx, [rsi+5]
    call parse_int
    mov rdx, rax
    mov rcx, rbx
    call cut
    jmp .close
.item:
    mov rdx, [nthings]
    test rdx, rdx
    jz .asis                    ; show= doesn't have any
    lea rcx, [rbx+T_RNG]
    call rnd
    shl rax, 5
    lea rcx, [things]
    add rcx, rax
    putz rcx
    jmp .close
.asis:
    dec rsi
    mov rcx, r13
    sub rcx, rsi
    rep movsb
    jmp .close
.turns:
    putn [rbx+T_TURNS]
    jmp .close
.before:
    mov rax, [rbx+T_TURNS]
    dec rax
    putn rax
    jmp .close
.half:
    mov rax, [rbx+T_TURNS]
    shr rax, 1
    putn rax
    jmp .close
.name:
    mov rdx, [nnames]
    lea r8, [names]
    jmp .draw
.thing:
    mov rdx, [nthings]
    lea r8, [things]
.draw:
    cmp byte [rbx+T_GIVEN], 0
    jne .given
    test rdx, rdx
    jnz .drawn
    mov rax, [rsi-1]
    mov [rbx+T_GIVEN], rax
    mov ecx, r13d
    sub ecx, esi
    mov byte [rbx+T_GIVEN+rcx+1], 0
    jmp .given
.drawn:
    mov [rsp+24], r8
    lea rcx, [rbx+T_RNG]
    call rnd
    shl rax, 5
    add rax, [rsp+24]
    movups xmm0, [rax]
    movups xmm1, [rax+16]
    movups [rbx+T_GIVEN], xmm0
    movups [rbx+T_GIVEN+16], xmm1
.given:
    lea rdx, [rbx+T_GIVEN]
    putz rdx
    jmp .close
.number:
    lea rcx, [rbx+T_RNG]
    mov edx, 189
    call rnd
    lea rdx, [rax+11]
    lea rcx, [rbx+T_GIVEN]
    call fmt_dec
    mov byte [rax], 0
    jmp .given
.letter:
    mov al, [rbx+T_LETTER]
    stosb
    jmp .close
.year:
    lea rcx, [rbx+T_RNG]
    mov edx, 71
    call rnd
    lea rax, [rax+1940]
    putn rax
    jmp .close
.style:
    lea rcx, [rbx+T_RNG]
    mov rdx, [nstyles]
    call rnd
    lea rcx, [styles]
    putz [rcx+rax*8]
.close:
    mov rsi, r13
    jmp .next
.pick:
    add rsi, 5
    mov rax, rsi
    mov edx, 1
    xor ecx, ecx                ; braces open
.count:
    call .bar
    jne .counted
    inc edx
    jmp .count
.counted:
    lea rcx, [rbx+T_RNG]
    call rnd
    mov edx, eax                ; skip that many
    mov rax, rsi
    xor ecx, ecx
.over:
    mov rsi, rax
    call .bar
    dec edx
    jns .over
    mov rcx, rsi
    lea rdx, [rax-1]            ; without the bar, or the brace at the end
    call expand
    jmp .close
; rax = somewhere in the choices, moves past the next | or the end of them. zf set if it was a |
.bar:
    lea r8, [r13-1]
.b:
    cmp rax, r8
    jae .last
    mov r9b, [rax]
    inc rax
    cmp r9b, '{'
    je .deep
    cmp r9b, '}'
    je .up
    cmp r9b, '|'
    jne .b
    test ecx, ecx
    jnz .b
    ret
.deep:
    inc ecx
    jmp .b
.up:
    dec ecx
    jmp .b
.last:
    lea rax, [r8+1]
    test rax, rax
    ret
.done:
    add rsp, 32
    pop r13
    pop r12
    pop rsi
    ret

; rcx = which .docs file. rax = where it's mapped
shard:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    lea rax, [maps]
    mov rax, [rax+rbx*8]
    test rax, rax
    jnz .done
    lea rcx, [lock1]
    call AcquireSRWLockExclusive
    lea rax, [maps]
    mov rsi, [rax+rbx*8]
    test rsi, rsi
    jnz .free
    mov rax, [shards]
    mov rcx, [rax+rbx*8]
    call file_map
    mov rsi, rax
    test rax, rax
    jz .bad
    mov rcx, DOCS_MAGIC
    cmp [rax+DH_MAGIC], rcx
    jne .bad
    cmp qword [rax+DH_NDOCS], 0
    je .bad
    lea rax, [maps]
    mov [rax+rbx*8], rsi
.free:
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
    mov rax, rsi
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_bad]
    call fatal

; rsi = a place in a text that has at least a byte on both sides. zf set if a sentence ends there
%macro at_end 0
    movzx eax, byte [rsi]
    cmp al, ' '
    ja %%no
    mov al, [rsi-1]
    cmp al, '.'
    je %%done
    cmp al, '?'
    je %%done
    cmp al, '!'
    jmp %%done
%%no:
    cmp rsi, 0
%%done:
%endmacro

; rcx = thread. rax, rdx = where a random document starts and ends
random_doc:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    lea rcx, [rbx+T_RNG]
    mov rdx, [nshards]
    call rnd
    mov rcx, rax
    call shard
    mov rsi, rax
    lea rcx, [rbx+T_RNG]
    mov rdx, [rsi+DH_NDOCS]
    call rnd
    mov rcx, [rsi+DH_OFFS]
    add rcx, rsi
    mov rdx, [rcx+rax*8+8]
    mov rax, [rcx+rax*8]
    add rsi, [rsi+DH_TEXT]
    add rax, rsi
    add rdx, rsi
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = thread, rdx = how much, rdi = dst. whole sentences from a random document,
; from its start or from somewhere in the middle. moves rdi past them, and adds them
; to CV_SRC
cut:
    push rbx
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    mov rbx, rcx
    mov r12, rdx
.again:
    mov rcx, rbx
    call random_doc
    mov r13, rax                ; the document is [r13, r14)
    mov r14, rdx
    mov r15, r14
    sub r15, r13
    sub r15, r12
    jbe .again                  ; short ones are mostly junk
    lea rcx, [rbx+T_RNG]
    mov edx, 2
    call rnd
    test eax, eax
    jz .start
    lea rcx, [rbx+T_RNG]
    mov rdx, r15
    call rnd
    lea rsi, [r13+rax+1]
.find:
    cmp rsi, r14
    jae .again
    at_end
    je .from
    inc rsi
    jmp .find
.from:
    lea r13, [rsi+1]
.start:
    lea rsi, [r13+r12]
    cmp rsi, r14
    jae .again
    mov r15, r12
    shr r15, 1
    add r15, r13                ; has to get at least this far
.back:
    cmp rsi, r15
    jb .again
    at_end
    je .check
    dec rsi
    jmp .back
.check:
    ; prose is nearly all letters and spaces. tables, code and menus aren't
    xor ecx, ecx
    xor r8d, r8d                ; lines
    mov rdx, r13
.count:
    movzx eax, byte [rdx]
    cmp al, 10
    jne .letter
    inc r8d
.letter:
    cmp al, ' '
    sete r9b
    or al, 0x20
    sub al, 'a'
    cmp al, 26
    setb al
    or al, r9b
    movzx eax, al
    add ecx, eax
    inc rdx
    cmp rdx, rsi
    jb .count
    sub rdx, r13
    imul rcx, rcx, 100
    imul rax, rdx, 93
    cmp rcx, rax
    jb .again
    imul r8, r8, 100
    cmp r8, rdx
    ja .again                   ; a line break every 100 characters is a list
    mov rcx, rbx
    mov rdx, r13
    mov r8, rsi
    call usable
    test eax, eax
    jz .again
.trim:
    inc r13
    cmp byte [r13-1], ' '
    jbe .trim
    dec r13
    mov rdx, [rbx+T_CV+CV_SRC]
.end:
    inc rdx
    cmp byte [rdx-1], 0
    jne .end
    dec rdx
    cmp rdx, [rbx+T_CV+CV_SRC]
    je .copy
    mov byte [rdx], 10
    inc rdx
.copy:
    mov al, [r13]
    inc r13
    cmp al, 13
    je .skip
    cmp al, 10
    jne .put
    cmp byte [rdx-1], 10
    je .skip
.put:
    stosb
    mov [rdx], al
    inc rdx
.skip:
    cmp r13, rsi
    jb .copy
    mov byte [rdx], 0
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rbx
    ret

; rcx = thread, rdx..r8 = a passage. eax = 1 if a chat about its subject could make sense.
; ads, navigation, interviews, stories about somebody, lists of names and papers for
; specialists don't, all they lead to is questions about that one text
usable:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov rsi, rdx
    mov r15, r8
    mov rdi, [rcx+T_OUT]        ; nothing in there yet. in lower case, for the phrases
    mov rbx, rdi
    xor r12d, r12d              ; words
    xor r13d, r13d              ; capitalized ones inside a sentence
    xor r14d, r14d              ; I, my, she, ...
    mov dword [rsp+32], 0       ; quotes and question marks
    mov dword [rsp+40], 0       ; rare words
    mov dword [rsp+36], 1       ; at the start of a sentence
.next:
    cmp rsi, r15
    jae .judge
    movzx eax, byte [rsi]
    lea rcx, [isword]
    cmp word [rsi], 0x80e2      ; dashes and curly quotes
    je .curly
    cmp byte [rcx+rax], 0
    jne .word
    inc rsi
.plain:
    mov [rdi], al
    inc rdi
    cmp al, ' '
    je .next
    cmp al, "'"
    je .next
    cmp al, ','
    je .next
    cmp al, '.'
    je .fresh
    cmp al, '"'
    je .odd
    cmp al, '?'
    jne .fresh
.odd:
    inc dword [rsp+32]
.fresh:
    mov dword [rsp+36], 1
    jmp .next
.curly:
    mov cl, [rsi+2]
    add rsi, 3
    mov al, "'"
    cmp cl, 0x99
    je .plain
    mov al, '"'
    cmp cl, 0x9c
    je .plain
    mov al, ' '
    jmp .plain
.word:
    inc r12d
    lea edx, [rax-'A']
    mov r8, rdi                 ; where it starts, in lower case
.ch:
    lea r9d, [rax-'A']
    cmp r9d, 26
    jae .low
    or al, 0x20
.low:
    mov [rdi], al
    inc rdi
    inc rsi
    cmp rsi, r15
    jae .end
    cmp word [rsi], 0x80e2
    je .end
    movzx eax, byte [rsi]
    cmp byte [rcx+rax], 0
    jne .ch
.end:
    mov eax, [rsp+36]
    mov dword [rsp+36], 0
    mov r9, rdi
    sub r9, r8
    ; a story about somebody?
    lea r10, [persons]
.first:
    movzx r11d, byte [r10]
    test r11d, r11d
    jz .cap
    inc r10
    cmp r11, r9
    jne .other
    mov ecx, 64                 ; 3 letters at most, shift the rest out
    shl r11d, 3
    sub ecx, r11d
    mov r11, [r8]
    xor r11, [r10]
    shl r11, cl
    jz .me
    mov r11, r9
.other:
    add r10, r11
    jmp .first
.me:
    inc r14d
    jmp .next
.cap:
    test eax, eax
    jnz .rare
    cmp edx, 26
    adc r13d, 0
.rare:
    mov rcx, r8
    mov rdx, r9
    call freq_of
    imul eax, eax, 1000
    cmp rax, [freq_docs]
    adc dword [rsp+40], 0
    jmp .next
.judge:
    mov byte [rdi], 0
    cmp dword [rsp+32], 2
    ja .no
    imul eax, r13d, 100
    imul ecx, r12d, 5
    cmp eax, ecx
    ja .no
    imul eax, r14d, 100
    cmp eax, r12d
    ja .no
    imul eax, dword [rsp+40], 100       ; for specialists
    imul ecx, r12d, 3
    cmp eax, ecx
    ja .no
    xor esi, esi
.phrase:
    cmp rsi, [nskips]
    jae .yes
    lea rax, [skips]
    mov r8, [rax+rsi*8]
    mov r9, r8
.len:
    inc r9
    cmp byte [r9], 0
    jne .len
    sub r9, r8
    mov rcx, rbx
    mov rdx, rdi
    call convo_find
    inc esi
    test rax, rax
    jz .phrase
.no:
    xor eax, eax
    jmp .done
.yes:
    mov eax, 1
.done:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rax = ms to wait for an answer. the server has to write all the answers in flight before
; ours is done for sure, however many it does at once, so that's parallel * max tokens at
; the speed it's had so far. twice that and half a minute, but no more than ten
patience:
    sub rsp, 56
    mov rax, [wait_]
    test rax, rax
    jnz .done
    mov rcx, [par]
    imul rcx, [base+OL_MAX]
    cvtsi2sd xmm1, rcx
    mov rcx, [finished]
    cmp rcx, [par]
    jb .guess
    movsd [rsp+40], xmm1
    mov rcx, [t0]
    call time_since
    mulsd xmm0, [rsp+40]
    mulsd xmm0, [c_two]
    cvtsi2sd xmm1, qword [toks]
    divsd xmm0, xmm1
    jmp .limit
.guess:
    movsd xmm0, xmm1
    mov ecx, 25                 ; tokens/s, a slow cpu
    cvtsi2sd xmm1, ecx
    divsd xmm0, xmm1
.limit:
    addsd xmm0, [c_half]
    maxsd xmm0, [c_minute]
    minsd xmm0, [c_ten]
    cvttsd2si rax, xmm0
    imul rax, rax, 1000
.done:
    add rsp, 56
    ret

; rcx = thread with a request. waits for the answer, tries again when the server is busy or
; gone for a bit. eax = 1 with the answer in the request, 0 = we're stopping
ask:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rbx, rcx
    mov edi, 1                  ; seconds to wait next time
    xor r12d, r12d              ; times it was too slow
.try:
    call patience
    mov ecx, r12d
    shl rax, cl
    mov [rbx+T_OL+OL_WAIT], rax
    lea rcx, [conn]
    lea rdx, [rbx+T_OL]
    call ollama_chat
    test eax, eax
    jz .ok
    mov esi, eax
    cmp dword [stop_flag], 0
    jne .stop
    cmp esi, OE_DOWN
    je .wait
    cmp esi, OE_TIME
    je .slow
    cmp esi, OE_HTTP
    jne .refused
    mov rax, [rbx+T_OL+OL_STATUS]
    cmp eax, 429
    je .wait
    cmp eax, 500                ; its runner crashed, it starts a new one
    jb .refused
.wait:
    cmp edi, 32
    ja .refused
    mov [rsp+32], edi
    add edi, edi
.nap:
    mov ecx, 1000
    call Sleep
    cmp dword [stop_flag], 0
    jne .stop
    dec dword [rsp+32]
    jnz .nap
    jmp .try
.slow:
    ; if others still get answers it's only this one, so once more with more time.
    ; if nobody does it hangs, and it won't get better
    inc r12d
    cmp r12d, 3
    jae .refused
    mov rcx, [lastans]
    call time_since
    comisd xmm0, [c_minute]
    jb .try
.refused:
    mov ecx, esi
    call refused
.ok:
    call time_now
    mov [lastans], rax
    mov eax, 1
    jmp .done
.stop:
    xor eax, eax
.done:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = OE_ code for the request of thread rbx. says what happened and quits, there's no
; point in going on. whatever is done is in the .jsonl
refused:
    sub rsp, 40
    mov esi, ecx
    lea rcx, [lock1]
    call AcquireSRWLockExclusive ; for good, we're leaving
    say 13, 10, "the server "
    cmp esi, OE_DOWN
    jne .time
    say "doesn't answer, is it running? (host= port=)", 13, 10
    jmp .quit
.time:
    cmp esi, OE_TIME
    jne .bad
    say "takes requests but nothing has come back for "
    mov rax, [rbx+T_OL+OL_WAIT]
    xor edx, edx
    mov ecx, 1000
    div rcx
    mov rcx, rax
    call print_dec
    say " s, it looks stuck. (wait= gives it longer)", 13, 10
    jmp .quit
.bad:
    cmp esi, OE_BAD
    jne .http
    say "sent something that isn't an answer, is api= right?", 13, 10
    jmp .quit
.http:
    say "said "
    mov rcx, [rbx+T_OL+OL_STATUS]
    call print_dec
    say ": "
    mov rcx, [rbx+T_OL+OL_TEXT]
    call print_z
    say 13, 10
.quit:
    call con_restore
    mov ecx, 1
    call ExitProcess

; rcx = the start of a line for the .jsonl, rdi = its end, rbx = the thread whose answer
; goes into it. with lock1 held
raw_line:
    push rsi
    sub rsp, 32
    mov rdx, rcx
    mov r8, rdi
    sub r8, rdx
    mov rcx, [f_rawh]
    call file_write
    mov rcx, [f_rawh]
    mov rdx, [rbx+T_OL+OL_RAW]
    mov r8, [rbx+T_OL+OL_RLEN]
    call file_write
    test eax, eax
    jz .full
    mov rcx, [f_rawh]
    lea rdx, [tail]
    mov r8d, 2
    call file_write
    add rsp, 32
    pop rsi
    ret
.full:
    lea rcx, [e_write]
    call fatal

; rcx = thread with an answer. checks the chat in it and files it. with the .jsonl open
; it's a new one that goes in there too, before that it came out of it
sort_out:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rbx, rcx
    xor r12d, r12d              ; what's wrong with it
    mov qword [rbx+T_CV+CV_WHY], 0
    mov rax, [rbx+T_OL+OL_TEXT]
    mov [rbx+T_CV+CV_TEXT], rax
    cmp qword [rbx+T_OL+OL_TLEN], TEXTCAP / 2
    jb .head
    mov byte [rax], 0
.head:
    ; the header line goes first, chatdocs takes it for a comment
    mov rdi, [rbx+T_OUT]
    emit "# "
    putn [rbx+T_JOB]
    mov byte [rdi], ' '
    inc rdi
    mov rax, [rbx+T_KIND]
    shl rax, 5
    lea rcx, [kinds]
    lea r14, [rcx+rax]
    putz [r14]
    mov r12d, C_CUT
    cmp qword [rbx+T_OL+OL_ENDED], 0
    je .drop
    mov rax, [rbx+T_TURNS]
    mov [rbx+T_CV+CV_TURNS], rax
    lea rcx, [rbx+T_CV]
    mov rdx, [r14+24]
    call convo_parse
    mov r12d, eax
    test eax, eax
    jnz .drop
    mov byte [rdi], 10
    lea rdx, [rdi+1]
    lea rcx, [rbx+T_CV]
    call convo_write
    mov r13, rax
    jmp .lock
.drop:
    ; as the teacher wrote it, with the reason and the words that did it
    emit ": "
    lea rax, [why]
    putz [rax+r12*8]
    mov rsi, [rbx+T_CV+CV_WHY]
    test rsi, rsi
    jz .noted
    mov rcx, [rbx+T_CV+CV_WLEN]
    test rcx, rcx
    jz .noted
    mov eax, 200
    cmp rcx, rax
    cmova rcx, rax
    mov word [rdi], ' ('
    add rdi, 2
    rep movsb
    mov byte [rdi], ')'
    inc rdi
.noted:
    mov byte [rdi], 10
    inc rdi
    putz [rbx+T_CV+CV_TEXT]
    mov word [rdi], 0x0a0a
    lea r13, [rdi+2]
.lock:
    lea rcx, [lock1]
    call AcquireSRWLockExclusive
    xor r15d, r15d              ; dropped after the header was written
    test r12d, r12d
    jnz .file
    call seen
    mov eax, C_REPEAT           ; we have that very chat
    jnz .late
    call too_often
    mov eax, C_SAME
    jnz .late
    jmp .file
.late:
    mov r12d, eax
    inc r15d
.file:
    cmp qword [f_rawh], 0
    je .sorted
    ; a line for the .jsonl
    mov rdi, [rbx+T_OL+OL_BODY]
    emit '{"job":'
    putn [rbx+T_JOB]
    emit ',"kind":"'
    putz [r14]
    emit '","turns":'
    putn [rbx+T_TURNS]
    emit ',"given":"'
    lea rdx, [rbx+T_GIVEN]
    putz rdx
    emit '","source":"'
    mov rdx, [rbx+T_CV+CV_SRC]
    mov r8, rdx
.len:
    inc r8
    cmp byte [r8-1], 0
    jne .len
    dec r8
    sub r8, rdx
    mov rcx, rdi
    call json_quote
    mov rdi, rax
    emit '","reply":'
    mov rcx, [rbx+T_OL+OL_BODY]
    call raw_line
.sorted:
    mov rsi, [f_txt]
    test r12d, r12d
    jz .put
    mov rsi, [f_dropt]
    test r15d, r15d
    jz .put
    lea rdi, [row]
    emit "# "
    mov rsi, [f_dropt]
    lea rax, [why]
    putz [rax+r12*8]
    mov byte [rdi], 10
    lea rdx, [row]
    lea r8, [rdi+1]
    sub r8, rdx
    mov rcx, rsi
    call file_write
.put:
    mov rcx, rsi
    mov rdx, [rbx+T_OUT]
    mov r8, r13
    sub r8, rdx
    call file_write
    test eax, eax
    jz .full
    ; count it
    lea rax, [res]
    inc qword [rax+r12*8]
    mov rcx, [rbx+T_KIND]
    lea rax, [kseen]
    inc qword [rax+rcx*8]
    test r12d, r12d
    jnz .rate
    lea rax, [kkept]
    inc qword [rax+rcx*8]
    mov rax, [rbx+T_CV+CV_N]
    add [msgs], rax
    mov rax, [rbx+T_CV+CV_WORDS]
    add [words], rax
.rate:
    cmp qword [f_rawh], 0
    je .unlock
    call count_new
    call status
.unlock:
    lea rcx, [lock1]
    call ReleaseSRWLockExclusive
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.full:
    lea rcx, [e_write]
    call fatal

; the speed. rbx = thread, r12d = what became of its chat. once the last job is out slots
; go idle, and with a few hundred chats that would drag the average down. so it stops at
; the first idle slot, and what's still being written then counts for the part that's done
count_new:
    sub rsp, 40
    inc qword [finished]
    mov rax, [rbx+T_OL+OL_NTOK]
    add [toks], rax
    call time_now
    cvtsi2sd xmm0, qword [rbx+T_OL+OL_NTOK]
    mov rcx, [tdry]
    test rcx, rcx
    jnz .part
    cmp dword [stop_flag], 0
    jne .dry
    mov rdx, [started]
    cmp rdx, [todo]
    jb .add
.dry:
    mov [tdry], rax
    jmp .add
.part:
    sub rcx, [rbx+T_START]
    jle .done
    sub rax, [rbx+T_START]
    cvtsi2sd xmm1, rcx
    cvtsi2sd xmm2, rax
    mulsd xmm0, xmm1
    divsd xmm0, xmm2
.add:
    movapd xmm1, xmm0
    addsd xmm1, [rtoks]
    movsd [rtoks], xmm1
    test r12d, r12d
    jnz .done
    ; the chat's share: without thinking and markers
    mov rax, [rbx+T_OL+OL_HLEN]
    add rax, [rbx+T_OL+OL_TLEN]
    jz .done
    cvtsi2sd xmm1, qword [rbx+T_CV+CV_BYTES]
    cvtsi2sd xmm2, rax
    mulsd xmm0, xmm1
    divsd xmm0, xmm2
    addsd xmm0, [rkept]
    movsd [rkept], xmm0
.done:
    add rsp, 40
    ret

; zf clear if this chat (rbx) is in already, word for word, else it's in now
seen:
    mov rax, [rbx+T_CV+CV_HASH]
    or rax, 1                   ; 0 = free
    mov rcx, rax
    shr rcx, 64 - HASHBITS
    lea rdx, [hashes]
.probe:
    mov r8, [rdx+rcx*8]
    test r8, r8
    jz .free
    cmp r8, rax
    je .have
    inc ecx
    and ecx, (1 << HASHBITS) - 1
    jmp .probe
.free:
    mov [rdx+rcx*8], rax
    cmp eax, eax
    ret
.have:
    test eax, eax               ; never 0
    ret

; zf clear if this chat (rbx) has a name or a detail that enough of the kept ones have
; already. if not they're counted now
too_often:
    push rsi
    push rdi
    push r12
    ; one more for every 500
    mov rax, [res]
    xor edx, edx
    mov ecx, 500
    div rcx
    add rax, [same_]
    mov rdi, rax
    xor r12d, r12d              ; 0 = look, 1 = count
.pass:
    xor esi, esi
.key:
    cmp rsi, [rbx+T_CV+CV_NKEY]
    jae .end
    mov rax, [rbx+T_CV+CV_KEYS+rsi*8]
    inc esi
    mov rcx, rax
    shr rcx, 64 - KEYBITS
    lea rdx, [keyhash]
.probe:
    mov r8, [rdx+rcx*8]
    test r8, r8
    jz .slot
    cmp r8, rax
    je .slot
    inc ecx
    and ecx, (1 << KEYBITS) - 1
    jmp .probe
.slot:
    mov [rdx+rcx*8], rax
    lea rdx, [keycount]
    add [rdx+rcx*4], r12d
    test r12d, r12d
    jnz .key
    mov eax, [rdx+rcx*4]
    cmp rax, rdi
    jb .key
    test esp, esp
    jmp .done
.end:
    inc r12d
    cmp r12d, 2
    jb .pass                    ; ends with zf set
.done:
    pop r12
    pop rdi
    pop rsi
    ret

; the line that's redrawn in place. in a file it's a new line once a minute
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
    putn [finished]
    mov byte [rdi], '/'
    inc rdi
    putn [todo]
    emit "   "
    putn [res]
    emit " kept, "
    xor eax, eax
    lea rcx, [res]
    mov edx, 1
.sum:
    add rax, [rcx+rdx*8]
    inc edx
    cmp edx, C_N
    jb .sum
    putn rax
    emit " dropped   "
    mov rcx, [t0]
    call time_since
    movsd [rsp+40], xmm0
    cvtsi2sd xmm1, qword [toks]
    divsd xmm1, xmm0
    cvtsd2si rdx, xmm1
    putn rdx
    emit " tok/s   "
    cmp dword [stop_flag], 0
    je .left
    emit "finishing the ones in flight, ctrl+c again quits now"
    jmp .print
.left:
    mov rax, [todo]
    sub rax, [finished]
    cvtsi2sd xmm0, rax
    mulsd xmm0, [rsp+40]
    cvtsi2sd xmm1, qword [finished]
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

; rcx = up to where, rdi = where we are. always at least one space
pad:
    mov byte [rdi], ' '
    inc rdi
    cmp rdi, rcx
    jb pad
    ret

; xmm0 = tokens/s until the slots ran dry, xmm1 = the part of that we kept
rates:
    sub rsp, 40
    mov rcx, [tdry]
    sub rcx, [t0]
    xorps xmm0, xmm0
    xorps xmm1, xmm1
    cmp qword [tdry], 0
    je .done
    cvtsi2sd xmm2, rcx
    cvtsi2sd xmm3, qword [qpc_freq]
    divsd xmm2, xmm3
    movsd xmm0, [rtoks]
    movsd xmm1, [rkept]
    divsd xmm0, xmm2
    divsd xmm1, xmm2
.done:
    add rsp, 40
    ret

; xmm0 = a / b for the two counters at rcx and rdx, 0 if there's nothing
ratio:
    xorps xmm0, xmm0
    cmp qword [rdx], 0
    je .done
    cvtsi2sd xmm0, qword [rcx]
    cvtsi2sd xmm1, qword [rdx]
    divsd xmm0, xmm1
.done:
    ret

summary:
    push rbx
    push rsi
    push rdi
    sub rsp, 64
    xor eax, eax
    lea rcx, [res]
    xor edx, edx
.sum:
    add rax, [rcx+rdx*8]
    inc edx
    cmp edx, C_N
    jb .sum
    mov [rsp+32], rax
    say "  kept "
    mov rcx, [res]
    call print_dec
    say " of "
    mov rcx, [rsp+32]
    call print_dec
    say " ("
    lea rcx, [res]
    lea rdx, [rsp+32]
    call ratio
    mulsd xmm0, [c_hund]
    xor edx, edx
    call print_fixed
    say "%), "
    lea rcx, [msgs]
    lea rdx, [res]
    call ratio
    mov edx, 1
    call print_fixed
    say " messages per chat, "
    mov rax, [msgs]
    shr rax, 1
    mov [rsp+40], rax           ; half of them are replies
    lea rcx, [words]
    lea rdx, [rsp+40]
    call ratio
    mov edx, 1
    call print_fixed
    say " words per reply", 13, 10, "  dropped:"
    mov ebx, 1
.why:
    lea rax, [res]
    mov rcx, [rax+rbx*8]
    test rcx, rcx
    jz .skip
    mov [rsp+48], rcx
    say " "
    mov rcx, [rsp+48]
    call print_dec
    say " "
    lea rax, [why]
    mov rcx, [rax+rbx*8]
    call print_z
    say ","
.skip:
    inc ebx
    cmp ebx, C_N
    jb .why
    say 13, 10, "  kept by kind:"
    xor ebx, ebx
    lea rsi, [kinds]
.kind:
    say " "
    mov rcx, [rsi]
    call print_z
    say " "
    lea rax, [kkept]
    mov rcx, [rax+rbx*8]
    call print_dec
    say "/"
    lea rax, [kseen]
    mov rcx, [rax+rbx*8]
    call print_dec
    add rsi, 32
    inc ebx
    cmp ebx, NKIND
    jb .kind
    say 13, 10
    cmp qword [finished], 0
    je .left
    call rates
    movsd [rsp+40], xmm0
    movsd [rsp+48], xmm1
    say "  "
    movsd xmm0, [rsp+40]
    xor edx, edx
    call print_fixed
    say " tok/s written, "
    movsd xmm0, [rsp+48]
    xor edx, edx
    call print_fixed
    say " tok/s of it kept, so 30M tokens take "
    movsd xmm0, [c_30m]
    divsd xmm0, [rsp+48]
    divsd xmm0, [c_hour]
    mov edx, 1
    call print_fixed
    say " hours", 13, 10
    call table
.left:
    mov rax, [todo]
    sub rax, [finished]
    jz .done
    mov [rsp+40], rax
    say "  stopped with "
    mov rcx, [rsp+40]
    call print_dec
    say " to go, run the same again to carry on", 13, 10
.done:
    add rsp, 64
    pop rdi
    pop rsi
    pop rbx
    ret

; the same numbers as one row of table=
table:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    lea rcx, [k_table]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .done
    mov rsi, rax
    mov rcx, rax
    call file_exists
    mov ebx, eax
    mov rcx, rsi
    call file_append
    cmp rax, -1
    je .done
    mov rsi, rax
    test ebx, ebx
    jnz .row
    mov rcx, rax
    lea rdx, [heading]
    mov r8d, HEADLEN
    call file_write
.row:
    lea rdi, [row]
    putz [base+OL_MODEL]
    col 22
    mov rdx, [base+OL_THINK]
    lea rax, [s_dash]
    test rdx, rdx
    cmovz rdx, rax
    putz rdx
    col 29
    putn [par]
    col 34
    lea rcx, [k_note]
    lea rdx, [s_dash]
    call cfg_str
    putz rax
    col 42
    call rates
    movsd [rsp+40], xmm1
    cvtsd2si rdx, xmm0
    putn rdx
    col 50
    cvtsd2si rdx, [rsp+40]
    putn rdx
    col 58
    xorps xmm0, xmm0
    comisd xmm0, [rsp+40]
    jb .hours
    mov byte [rdi], '-'         ; nothing kept
    inc rdi
    jmp .msgs
.hours:
    movsd xmm1, [c_30m]
    divsd xmm1, [rsp+40]
    divsd xmm1, [c_hour]
    mov rcx, rdi
    mov r8d, 1
    call fmt_fixed
    mov rdi, rax
.msgs:
    col 69
    lea rcx, [msgs]
    lea rdx, [res]
    call ratio
    movapd xmm1, xmm0
    mov rcx, rdi
    mov r8d, 1
    call fmt_fixed
    mov rdi, rax
    col 76
    mov rax, [msgs]
    shr rax, 1
    mov [rsp+40], rax
    lea rcx, [words]
    lea rdx, [rsp+40]
    call ratio
    movapd xmm1, xmm0
    mov rcx, rdi
    mov r8d, 1
    call fmt_fixed
    mov rdi, rax
    col 83
    xor ebx, ebx
.res:
    lea rax, [res]
    putn [rax+rbx*8]
    imul ecx, ebx, 7
    lea rax, [row+90]
    add rcx, rax
    call pad
    inc ebx
    cmp ebx, C_N
    jb .res
    mov word [rdi], 0x0a0d
    add rdi, 2
    lea rdx, [row]
    mov r8, rdi
    sub r8, rdx
    mov rcx, rsi
    call file_write
    mov rcx, rsi
    call file_close
.done:
    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret

section .rdata
newline  db 10
tail     db "}", 10
heading  db "model                 think  par  note    tok/s   kept/s  30M hours  msgs   words  kept   cut    shape  empty  long   chars  leaked copied source madeup recall repeat same", 13, 10
HEADLEN  equ $ - heading
