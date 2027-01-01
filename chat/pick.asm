; pick: the model answers a question a few times, you keep the answer you like.
; the picks become fine-tuning data.
;   bin\pick gen model=x.mnm prompts=x.docs out=set.cand     sample the replies
;       [n=3] [count=500] [max=300] [temp=0.8] [top_p=0.9] [seed=] [threads=]
;       [lockstep=0] (the replies to a question one after another. without it they're written
;       side by side, a lot faster, one after another only if there's no memory for that.
;       the same seed gives other replies each way, only the first one stays. a set that's
;       carried on keeps the way it was made)
;       [gpu=1] (on the graphics card, batch= replies at a time, a lot faster again. the same
;       replies as side by side on the cpu, but for where bf16 rounds another way. it can't
;       do lockstep=0, or carry on a set made that way)
;       [batch=64] [gpu_mem=] (the most MB it takes on the card. the default is for an empty
;       one) [gprec=f32] [gfast=0] [feed=256] (prompt tokens it reads alongside, per token written)
;   bin\pick gen via=mnemonic:755m prompts=x.docs out=set.cand     the same, but a model
;       server writes the replies, many at a time
;       [ctx=] (the model's context, it asks the server if you don't say, up to 8192)
;       [parallel=8] [host=127.0.0.1] [port=11434] [api=ollama|openai]
;       [wait=] (seconds until an answer is given up on) [cpu=1] [threads=]
;   bin\pick set.cand                  choose: 1..n, 0 = none good, b back, q quit
;   bin\pick judge set.cand judge=gemma4:12b        a better model does the choosing
;       [parallel=4] [ctx=8192] [host=] [port=] [api=] [wait=] [cpu=1] [threads=]
;       [count=] (stop after that many decisions) [again=1] (yours and all the old ones too)
;       [seed=1] (the order it sees the replies in) [rules=data\pick\judge.txt]
;       [think=false] [max=40] (tokens in its answer, thinking needs a lot more)
;   bin\pick judge set.cand api=d1     or a decision model does, that gives every reply a few
;       probabilities. the best one that has accept= or more wins, if none has it's 0
;       [accept=0.8] [which=ok] (the question that counts, from rules=. low = the lowest of
;       them all, low4 = of all but ok) [rules=data\pick\d1.txt] [parallel=4] [port=11691]
;       [host=] [wait=] [count=] [again=1] [judge=d1] (its name in the log)
;   bin\pick judge set.cand redo=1 accept=0.9      decides again from what d1 said, no server
;       [which=] [again=1] (also where the pick is yours now)
;   bin\pick export set.cand out.txt   the picked ones, for chatdocs
;   bin\pick chat model=x.mnm out=file.txt           talk to it, choosing every reply
;       [n=3] [max=300] [temp=0.8] [top_p=0.9] [seed=] [threads=] [lockstep=0]
; gen can be stopped (ctrl+c) and run again, it carries on. a count= bigger than
; before adds more. the picks go in set.picks, next to set.cand.
; judge only does the questions without a pick and can be stopped the same way, every
; decision is in set.picks right away. nobody else can write that file while it runs, a
; chooser that's open says so and doesn't save. an answer that contradicts itself is no
; decision, the question stays open.
; what it said goes in set.judge, a line per decision, tabs in between: the question, the
; best reply (0 = none), all the acceptable ones, the order it saw them in, prompt tokens,
; ms, its name. replies are always numbered like in the .cand. a question that was asked
; again (again=1, or a crash right in between) is in there twice, the last line counts.
; with d1 there's more on the line: what was acceptable (ok>=0.8), the set's id, and
; "1:ok=0.97,answers=0.99,... 2:ok=..." for all the replies it was asked about, - after a redo
; a pick from the chooser gets a short line too, if there's a log by then: the question, the
; pick, the set's id and "you". redo=1 goes by that, the pick can be the same as the decider's
; a line that a kill cut short ends in a row of tabs, nobody reads those
; ollama needs OLLAMA_NUM_PARALLEL at least as high as parallel=, data\distill\serve.bat does that
; d1 runs in ollama's llama-server.exe, in %LOCALAPPDATA%\Programs\Ollama\lib\ollama:
;   llama-server --model tools\d1\d1-2B-Q8_0.gguf -b 8192 -ub 8192 -c 32768 -np 4 -ngl 99
;       --port 11691 --no-mmproj --no-webui --offline
; -np is parallel=, a chat has to fit in -b and in its part of -c. on the gpu it needs that
; folder and its cuda_v13 in PATH, and GGML_BACKEND_PATH=...\cuda_v13\ggml-cuda.dll. without
; those it quietly takes the cpu
; chat adds to out= as it goes, in chatdocs' format. /reset, /quit as in bin\chat.
; when the context fills, out= starts a new conversation with what's still in it
; a reply that got cut off is never exported, it'd teach the model to stop halfway
; uses: chat\live chat\judge chat\ggen chat\gbatch chat\geng gpu\cuda gpu\kernels chat\quant chat\kernels chat\engine chat\tokpick tokenizer\tok tokenizer\pretok data\json data\ollama
; libs: winhttp.lib
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "chat/model.inc"
%include "chat/live.inc"
%include "chat/pick.inc"
%include "chat/geng.inc"
%include "data/docs.inc"

extern ExitProcess, GetConsoleScreenBufferInfo
extern GetSystemTimeAsFileTime, MoveFileExA, CreateFileA, SetFilePointerEx, GetLastError, Sleep
extern SetLastError
extern judge, via_args, via_up, via_run, by_hand, numarg, seedarg, gen_card, gen_salt, no_gpu

MAXTURN equ 4096
BIGMSG  equ 1 << 19             ; a longer message can't fit any context
RECMAX  equ 1 << 25
PATHMAX equ 1024

section .rdata
cand_magic db "MNCAND02"
pick_magic db "MNPICKS1"
k_model  db "model", 0
k_prompt db "prompts", 0
k_out    db "out", 0
k_n      db "n", 0
k_count  db "count", 0
k_max    db "max", 0
k_temp   db "temp", 0
k_topp   db "top_p", 0
k_width  db "width", 0
k_thr    db "threads", 0
k_via    db "via", 0
k_lock   db "lockstep", 0
k_tok    db "tok", 0
d_tok    db "datasets\tokenizer.bin", 0
s_gen    db "gen", 0
s_judge  db "judge", 0
s_export db "export", 0
s_chat   db "chat", 0
x_picks  db ".picks", 0
x_tmp    db ".tmp", 0
x_new    db ".new", 0
e_args   db "gen needs model= or via=, prompts= and out=", 0
e_both   db "model= or via=, not both", 0
e_tok    db "can't load the tokenizer", 0
e_n      db "n= is 1 to 9, max= and count= at least 1", 0
e_cand   db "not a candidates file", 0
e_read   db "can't read the candidates file", 0
e_diff   db "out= was made with other settings (n, max, temp, top_p, seed, lockstep, gfast or ctx), use another name", 0
e_mem    db "not enough memory for all the replies at once, leave lockstep= out", 0
e_other  db "out= was made with another model or prompts file (or on the cpu and this is gpu=1, or the other way round, or in another gprec), use another name", 0
e_lock0  db "lockstep=0 doesn't go with gpu=1, the card writes a question's replies side by side", 0
e_oldlock db "out= has its replies written one after another, gpu=1 can't carry that on (leave gpu=1 out, or use another name)", 0
e_docs   db "prompts= has to be a chat .docs file", 0
e_write  db "can't write the file", 0
e_picks  db "the .picks file next to it is from another set, move it out of the way", 0
e_chat   db "chat needs model= and out=", 0
e_nocut  db "every picked reply was cut off or empty, nothing to export", 0
e_none   db "there are no questions in it yet", 0
e_nopick db "nothing has been picked yet, nothing to export", 0
e_exists db "the output file is already there, give a new name", 0
e_long   db "path too long", 0
roletok  dw TOK_SYSTEM, TOK_USER, TOK_ASSIST, TOK_USER
align 8
c_temp   dq 0.8
c_topp   dq 0.9
c_rep    dq 1.05                ; chat's default

section .bss
alignb 8
hdr      resb CH_SIZE
lockask  resd 1                 ; lockstep= was on the command line
lockwant resd 1                 ; and the way the set wants it, memory or not
docs     resq 1
cand     resq 1                 ; the whole .cand file
candlen  resq 1
good     resq 1                 ; bytes of it that are whole records
items    resq MAXITEM
nitems   resq 1
perm     resq 1                 ; u32 per conversation, shuffled
nconv    resq 1
ntoks    resq 1
nmsg     resq 1
turnend  resd MAXTURN           ; user turns that fit: tokens up to their <|end|>
turnmsg  resq MAXTURN           ; and which message
recbuf   resq 1
wp       resq 1
count    resq 1
pos      resq 1                 ; in the shuffled order
done     resq 1
skipped  resq 1
answers  resb MAXITEM
nans     resq 1                 ; how much of answers goes in the file
cursor   resq 1
width    resq 1
obuf     resq 1                 ; screen / export buffer
candpath resq 1
pkpath   resb PATHMAX
tmppath  resb PATHMAX
newpath  resb PATHMAX
pkbuf    resb PK_HDR
csbi     resb 24
mhash    resq 1
msize    resq 1
via      resq 1                 ; the server's model
tmax     resq 1                 ; the model's context
outcand  resq 1
exitcode resd 1

; for judge.asm
global docs, items, nitems, perm, nconv, ntoks, nmsg, count, pos, done, skipped, tmax
global cand, answers, nans, pkpath
global same, open_set, load_picks, take_picks, prepare, record, entry, add_record

section .text

global start
start:
    sub rsp, 40
    call lib_init
    cmp qword [argc], 2
    jb .usage
    mov rcx, [argv+8]
    lea rdx, [s_gen]
    call same
    je .gen
    mov rcx, [argv+8]
    lea rdx, [s_export]
    call same
    je .export
    mov rcx, [argv+8]
    lea rdx, [s_chat]
    call same
    je .chat
    mov rcx, [argv+8]
    lea rdx, [s_judge]
    call same
    je .judge
    cmp qword [argc], 2
    jne .three
    call ui
    jmp .bye
.three:
    ; "pick set.cand width=60"
    call cfg_args
    call ui
    jmp .bye
.gen:
    call cfg_args
    call generate
    jmp .bye
.judge:
    cmp qword [argc], 3
    jb .usage
    call cfg_args
    call judge
    mov [exitcode], eax
    jmp .bye
.chat:
    call cfg_args
    call live
    jmp .bye
.export:
    cmp qword [argc], 4
    jne .usage
    call dump
.bye:
    call con_restore
    mov ecx, [exitcode]
    call ExitProcess
.usage:
    say "usage: pick gen model=x.mnm prompts=x.docs out=set.cand [n=3] [count=500] [max=300]", 13, 10
    say "       pick gen model=x.mnm prompts=x.docs out=set.cand gpu=1 [batch=64]", 13, 10
    say "       pick gen via=mnemonic:755m prompts=x.docs out=set.cand     through ollama", 13, 10
    say "       pick set.cand", 13, 10
    say "       pick judge set.cand judge=gemma4:12b [parallel=4]", 13, 10
    say "       pick judge set.cand api=d1 [accept=0.8] [port=11691]", 13, 10
    say "       pick judge set.cand redo=1 accept=0.9     again from the log", 13, 10
    say "       pick export set.cand out.txt", 13, 10
    say "       pick chat model=x.mnm out=file.txt [n=3] [max=300]", 13, 10
    mov ecx, 1
    call ExitProcess

; rcx, rdx = strings. zf set if equal
same:
    mov al, [rcx]
    cmp al, [rdx]
    jne .done
    inc rcx
    inc rdx
    test al, al
    jnz same
.done:
    ret

die:
    sub rsp, 40
    call fatal

; ---- the candidates file

; rcx = path. reads it all and finds the whole records. eax = 0 if there's no file
load_cand:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov [candpath], rcx
    call file_exists
    test eax, eax
    jz .done
    mov rcx, [candpath]
    call file_read_all
    test rax, rax
    jnz .read
    lea rcx, [e_read]
    call die
.read:
    mov [cand], rax
    mov [candlen], rdx
    cmp rdx, CH_SIZE
    jb .bad
    mov rcx, [cand_magic]
    cmp [rax], rcx
    jne .bad
    lea rsi, [rax+CH_SIZE]
    lea rdi, [rax+rdx]          ; end
    xor ebx, ebx
.r:
    mov rax, rdi
    sub rax, rsi
    cmp rax, CR_HDR
    jb .end
    cmp dword [rsi+CR_MAGIC], ITEM_MAGIC
    jne .end
    mov ecx, [rsi+CR_SIZE]
    cmp rcx, CR_HDR
    jb .end
    cmp rcx, rax
    ja .end                     ; gen stopped halfway through writing it
    cmp rbx, MAXITEM
    jae .end
    lea rdx, [items]
    mov [rdx+rbx*8], rsi
    inc rbx
    add rsi, rcx
    jmp .r
.end:
    mov [nitems], rbx
    sub rsi, [cand]
    mov [good], rsi
    mov eax, 1
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_cand]
    call die

; rcx = path, rdx = buf, r8 = size. through a temp file, so there's always a good one
save:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov r12, rcx
    mov rsi, rdx
    mov rdi, r8
    mov rdx, rcx
    lea r8, [x_tmp]
    lea rcx, [tmppath]
    call join
    lea rcx, [tmppath]
    call file_create
    cmp rax, -1
    je .bad
    mov rbx, rax
    mov rcx, rax
    mov rdx, rsi
    mov r8, rdi
    call file_write
    test eax, eax
    jz .bad
    mov rcx, rbx
    call file_flush
    mov rcx, rbx
    call file_close
    lea rcx, [tmppath]
    mov rdx, r12
    call file_replace
    test eax, eax
    jz .bad
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call die

; rcx = dst (PATHMAX), rdx = first part, r8 = second
join:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    mov rsi, r8
    xor eax, eax
.a:
    inc rax
    cmp byte [rdx+rax-1], 0
    jne .a
    cmp rax, PATHMAX - 16
    jb .ok
    lea rcx, [e_long]
    call die
.ok:
    call fmt_str
    mov rcx, rax
    mov rdx, rsi
    call fmt_str
    mov byte [rax], 0
    add rsp, 40
    pop rsi
    pop rbx
    ret

; ---- gen

generate:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64
    lea rcx, [k_model]
    xor edx, edx
    call cfg_str
    mov rsi, rax
    lea rcx, [k_prompt]
    xor edx, edx
    call cfg_str
    mov rdi, rax
    lea rcx, [k_out]
    xor edx, edx
    call cfg_str
    mov r12, rax
    mov [outcand], rax
    lea rcx, [k_via]
    xor edx, edx
    call cfg_str
    mov [via], rax
    test rax, rax
    jz .local
    test rsi, rsi
    jz .which
    lea rcx, [e_both]
    call die
.local:
    test rsi, rsi
    jz .noargs
.which:
    test rdi, rdi
    jz .noargs
    test r12, r12
    jnz .args
.noargs:
    lea rcx, [e_args]
    call die
.args:
    mov rcx, rdi
    call file_map
    test rax, rax
    jz .nodocs
    cmp rdx, DH_SIZE
    jb .nodocs
    mov rcx, DOCS_MAGIC
    cmp [rax], rcx
    jne .nodocs
    cmp qword [rax+DH_NCONV], 0
    je .nodocs
    cmp qword [rax+DH_ROLES], 0
    jne .docs
.nodocs:
    lea rcx, [e_docs]
    call die
.docs:
    mov [docs], rax
    cmp qword [via], 0
    jne .remote
    lea rcx, [k_thr]            ; load_model takes anything
    xor edx, edx
    xor r8d, r8d
    call numarg
    mov rcx, rsi
    call load_model
    mov rax, [eng+EN_T]
    mov [tmax], rax
    mov rcx, [eng+EN_BASE]
    mov rdx, [eng+EN_BYTES]
    mov [msize], rdx
    call hash
    mov [mhash], rax
    call gc_opts
    test eax, eax
    jz .settings
    mov rax, [mhash]
    call gen_salt
    mov [mhash], rax
    jmp .settings
.remote:
    call no_gpu
    call load_tok
    mov rcx, [via]
    mov rdx, rcx
.name:
    inc rdx
    cmp byte [rdx-1], 0
    jne .name
    sub rdx, rcx
    call hash
    mov [mhash], rax

.settings:
    ; settings: an existing file's are the defaults, and they have to match
    mov rcx, r12
    call load_cand
    mov r13d, eax               ; carrying on?
    test eax, eax
    jnz .old
    mov qword [hdr+CH_N], 3
    mov qword [hdr+CH_MAX], 300
    mov rax, [c_temp]
    mov [hdr+CH_TEMP], rax
    mov rax, [c_topp]
    mov [hdr+CH_TOPP], rax
    call time_now
    mov [hdr+CH_SEED], rax
    mov rax, [cand_magic]
    mov [hdr+CH_MAGIC], rax
    mov qword [hdr+CH_LOCK], 1
    jmp .set
.old:
    mov rsi, [cand]
    lea rdi, [hdr]
    mov ecx, CH_SIZE
    rep movsb
.set:
    lea rcx, [k_n]
    mov rdx, [hdr+CH_N]
    call cfg_int
    mov [ncand], rax
    lea rcx, [k_max]
    mov rdx, [hdr+CH_MAX]
    xor r8d, r8d
    call numarg
    mov [maxgen], rax
    mov rdx, [hdr+CH_SEED]
    call seedarg
    mov rbx, rax
    lea rcx, [k_temp]
    movsd xmm1, [hdr+CH_TEMP]
    call cfg_float
    movsd [samp_temp], xmm0
    lea rcx, [k_topp]
    movsd xmm1, [hdr+CH_TOPP]
    call cfg_float
    movsd [samp_topp], xmm0
    movsd xmm0, [c_rep]
    movsd [samp_rep], xmm0
    lea rcx, [k_count]
    mov edx, 500
    call cfg_int
    mov [count], rax
    test rax, rax
    jle .badn
    cmp qword [maxgen], 0
    jle .badn
    mov rax, [ncand]
    dec rax
    cmp rax, 9
    jae .badn
    cmp dword [gc_on], 0
    je .oncpu
    ; the card only writes a question's replies side by side. a set with 0 in CH_LOCK is
    ; from the cpu, one after another
    lea rcx, [k_lock]
    mov edx, 1
    call cfg_int
    test rax, rax
    jz .nolock0
    test r13d, r13d
    jz .cardlock
    cmp qword [hdr+CH_LOCK], 0
    je .oldlock
.cardlock:
    mov dword [lockstep], 1
    ; in bf16 the naive kernels round another way, so a set remembers that it had them
    mov eax, [gc_f32]
    or eax, [gc_fast]
    jnz .cardkeep
    mov dword [lockstep], 2
.cardkeep:
    mov eax, [lockstep]
    mov [lockwant], eax
    jmp .single
.oncpu:
    lea rcx, [k_lock]
    xor edx, edx
    call cfg_str
    test rax, rax
    setnz al
    movzx eax, al
    mov [lockask], eax
    lea rcx, [k_lock]
    mov rdx, [hdr+CH_LOCK]
    call cfg_int
    xor ecx, ecx
    cmp qword [via], 0
    cmovne rax, rcx             ; a server does that by itself
    test rax, rax
    setnz cl
    mov [lockstep], ecx
    mov [lockwant], ecx
    test ecx, ecx
    jz .single
    mov rcx, [ncand]
    mov rdx, [maxgen]
    call eng_lanes
    test eax, eax
    jz .nomem
    imul rcx, [ncand], REPMAX
    call mem_try
    mov [cbuf], rax
    test rax, rax
    jnz .single
.nomem:
    cmp dword [lockask], 0
    je .alone
    lea rcx, [e_mem]
    call die
.alone:
    mov dword [lockstep], 0
    say "  (not enough memory to write the replies side by side, one at a time then)", 13, 10
.single:
    cmp qword [via], 0
    je .known
    mov rcx, [via]
    mov rdx, [hdr+CH_MODEL]
    call via_args
    mov [msize], rax
    mov [tmax], rax
.known:
    test r13d, r13d
    jz .new
    mov rax, [ncand]
    cmp rax, [hdr+CH_N]
    jne .diff
    mov rax, [maxgen]
    cmp rax, [hdr+CH_MAX]
    jne .diff
    cmp rbx, [hdr+CH_SEED]
    jne .diff
    mov rax, [samp_temp]
    cmp rax, [hdr+CH_TEMP]
    jne .diff
    mov rax, [samp_topp]
    cmp rax, [hdr+CH_TOPP]
    jne .diff
    mov eax, [lockwant]
    cmp rax, [hdr+CH_LOCK]
    jne .diff
    mov rdx, [docs]
    mov rax, [rdx+DH_NDOCS]
    cmp rax, [hdr+CH_NDOCS]
    jne .other
    mov rax, [rdx+DH_BYTES]
    cmp rax, [hdr+CH_BYTES]
    jne .other
    mov rax, [mhash]
    cmp rax, [hdr+CH_HASH]
    jne .other
    mov rax, [msize]
    cmp rax, [hdr+CH_MODEL]
    je .match
    cmp qword [via], 0
    je .other
    jmp .diff
.match:
    cmp qword [via], 0
    je .half
    call via_up
.half:
    ; drop a half written record at the end
    mov rax, [good]
    cmp rax, [candlen]
    je .ready
    mov rcx, r12
    mov rdx, [cand]
    mov r8, rax
    call save
    jmp .ready
.badn:
    lea rcx, [e_n]
    call die
.nolock0:
    xor ecx, ecx                ; die prints it, and here it'd be some old one
    call SetLastError
    lea rcx, [e_lock0]
    call die
.oldlock:
    lea rcx, [e_oldlock]
    call die
.diff:
    lea rcx, [e_diff]
    call die
.other:
    lea rcx, [e_other]
    call die
.new:
    cmp qword [via], 0
    je .header
    call via_up                 ; before there's a file, in case it doesn't
.header:
    mov rax, [ncand]
    mov [hdr+CH_N], rax
    mov rax, [maxgen]
    mov [hdr+CH_MAX], rax
    mov [hdr+CH_SEED], rbx
    mov rax, [samp_temp]
    mov [hdr+CH_TEMP], rax
    mov rax, [samp_topp]
    mov [hdr+CH_TOPP], rax
    mov eax, [lockstep]
    mov [hdr+CH_LOCK], rax
    mov rdx, [docs]
    mov rax, [rdx+DH_NDOCS]
    mov [hdr+CH_NDOCS], rax
    mov rax, [rdx+DH_BYTES]
    mov [hdr+CH_BYTES], rax
    mov rax, [msize]
    mov [hdr+CH_MODEL], rax
    mov rax, [mhash]
    mov [hdr+CH_HASH], rax
    lea rcx, [rsp+32]
    call GetSystemTimeAsFileTime
    rdtsc
    shl rdx, 32
    or rax, rdx
    xor rax, [rsp+32]
    mov [hdr+CH_ID], rax
    mov rcx, r12
    lea rdx, [hdr]
    mov r8d, CH_SIZE
    call save
    mov qword [nitems], 0
.ready:
    ; the shuffled order, the same every time for a seed
    mov rdx, [docs]
    mov rax, [rdx+DH_NCONV]
    mov [nconv], rax
    lea rcx, [rax*4]
    call mem_alloc
    mov [perm], rax
    mov rsi, rax
    xor ecx, ecx
.id:
    mov [rsi+rcx*4], ecx
    inc rcx
    cmp rcx, [nconv]
    jb .id
    lea rcx, [rng]
    mov rdx, [hdr+CH_SEED]
    call rng_seed
    mov rbx, [nconv]
.sh:
    dec rbx
    jz .shuffled
    lea rcx, [rng]
    call rng_next
    xor edx, edx
    lea rcx, [rbx+1]
    div rcx
    mov eax, [rsi+rbx*4]
    mov ecx, [rsi+rdx*4]
    mov [rsi+rbx*4], ecx
    mov [rsi+rdx*4], eax
    jmp .sh
.shuffled:
    mov ecx, MAXTOK * 2
    call mem_alloc
    mov [toks], rax
    mov ecx, RECMAX
    call mem_alloc
    mov [recbuf], rax
    mov rax, [nitems]
    mov [done], rax
    mov qword [pos], 0
    test rax, rax
    jz .from
    lea rdx, [items]
    mov rdx, [rdx+rax*8-8]
    mov rax, [rdx+CR_POS]
    inc rax
    mov [pos], rax
    say "  carrying on after "
    mov rcx, [done]
    call print_dec
    say " questions", 13, 10
.from:
    call ctrlc_init
    cmp dword [gc_on], 0
    je .cpu
    call gen_card
    jmp .ended
.cpu:
    cmp qword [via], 0
    je .q
    call via_run
.ended:
    cmp eax, 1
    jb .finished
    je .stopped
    cmp eax, 2
    je .ranout
    mov dword [exitcode], 1     ; it said why already
    jmp .stopped
.q:
    cmp dword [stop_flag], 0
    jne .stopped
    mov rax, [done]
    cmp rax, [count]
    jae .finished
    cmp rax, MAXITEM
    jae .finished
    mov rax, [pos]
    cmp rax, [nconv]
    jae .ranout
    mov rdx, [perm]
    mov ebx, [rdx+rax*4]        ; the conversation
    mov ecx, ebx
    call prepare
    test eax, eax
    jnz .use
    inc qword [skipped]
    inc qword [pos]
    jmp .q
.use:
    call time_now
    mov r14, rax
    mov ecx, ebx
    call answer
    test eax, eax
    jz .stopped
    call add_record
    inc qword [done]
    inc qword [pos]
    mov rcx, r14
    call time_since
    movsd [rsp+32], xmm0
    say "  "
    mov rcx, [done]
    call print_dec
    say " / "
    mov rcx, [count]
    call print_dec
    say "   conversation "
    mov rcx, rbx
    call print_dec
    say ", "
    mov rcx, [ntoks]
    call print_dec
    say " tokens in, "
    movsd xmm0, [rsp+32]
    mov edx, 1
    call print_fixed
    say " s", 13, 10
    jmp .q
.stopped:
    say "  stopped, run it again to carry on", 13, 10
    jmp .report
.ranout:
    say "  no more conversations in the prompts file", 13, 10
.finished:
.report:
    say "  "
    mov rcx, [done]
    call print_dec
    say " questions in "
    mov rcx, r12
    call print_z
    say ", "
    mov rcx, [skipped]
    call print_dec
    say " conversations skipped (system message, or too long)", 13, 10
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; only the tokenizer, for via=
load_tok:
    sub rsp, 40
    lea rcx, [k_tok]
    lea rdx, [d_tok]
    call cfg_str
    mov rcx, rax
    call tok_load
    test eax, eax
    jnz .ok
    lea rcx, [e_tok]
    call die
.ok:
    call tok_cache_new
    mov [tctx], rax
    add rsp, 40
    ret

; rcx = bytes, rdx = len. rax = fnv-ish, 8 at a time. the rotate is so high bits
; get mixed down too
hash:
    mov rax, 0xcbf29ce484222325
    mov r8, 0x100000001b3
    lea r9, [rcx+rdx]
.q:
    lea r10, [rcx+8]
    cmp r10, r9
    ja .tail
    xor rax, [rcx]
    imul rax, r8
    rol rax, 29
    mov rcx, r10
    jmp .q
.tail:
    cmp rcx, r9
    jae .done
    movzx r10d, byte [rcx]
    xor rax, r10
    imul rax, r8
    inc rcx
    jmp .tail
.done:
    ret

; ecx = conversation. picks one of its user turns and leaves the tokens up to the
; reply in toks/ntoks, the number of messages in nmsg. eax = 0 if it won't do
prepare:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r15d, ecx
    mov rbx, [docs]
    mov rax, [rbx+DH_CONVS]
    add rax, rbx
    mov r12, [rax+r15*8]        ; first message
    mov r13, [rax+r15*8+8]      ; one past the last
    mov rsi, [rbx+DH_ROLES]
    add rsi, rbx
    mov rax, r12
.sys:
    cmp rax, r13
    jae .clean
    cmp byte [rsi+rax], ROLE_SYSTEM
    je .no
    inc rax
    jmp .sys
.clean:
    mov rdi, [toks]
    mov word [rdi], TOK_BOS
    mov qword [ntoks], 1
    xor r14d, r14d              ; user turns that fit
    mov rsi, r12                ; message
.msg:
    cmp rsi, r13
    jae .choose
    cmp r14d, MAXTURN
    jae .choose
    mov rax, [ntoks]
    cmp rax, [tmax]
    ja .choose                  ; nothing after this can fit
    mov rax, [rbx+DH_OFFS]
    add rax, rbx
    mov rdx, [rax+rsi*8]
    mov r8, [rax+rsi*8+8]
    sub r8, rdx
    cmp r8, BIGMSG
    ja .choose
    add rdx, [rbx+DH_TEXT]
    add rdx, rbx
    mov rax, [rbx+DH_ROLES]
    add rax, rbx
    movzx eax, byte [rax+rsi]
    and eax, 3
    lea rcx, [roletok]
    mov cx, [rcx+rax*2]
    mov rax, [ntoks]
    mov [rdi+rax*2], cx
    lea r9, [rdi+rax*2+2]
    mov rcx, [tctx]
    call tok_encode
    add rax, [ntoks]
    inc rax
    mov word [rdi+rax*2], TOK_END
    inc rax
    mov [ntoks], rax
    mov rcx, [rbx+DH_ROLES]
    add rcx, rbx
    cmp byte [rcx+rsi], ROLE_ASSIST
    je .next
    ; <|assistant|> and a reply have to fit after it. a small context keeps less room
    mov rcx, [tmax]
    shr rcx, 2
    cmp rcx, [maxgen]
    cmova rcx, [maxgen]
    lea rcx, [rax+rcx+1]
    cmp rcx, [tmax]
    ja .next
    lea rcx, [turnend]
    mov [rcx+r14*4], eax
    lea rcx, [turnmsg]
    mov [rcx+r14*8], rsi
    inc r14
.next:
    inc rsi
    jmp .msg
.choose:
    test r14, r14
    jz .no
    ; its own stream per conversation, so stopping and resuming changes nothing
    mov rdx, 0xd1b54a32d192ed03
    lea rax, [r15+1]
    imul rdx, rax
    add rdx, [hdr+CH_SEED]
    lea rcx, [rng]
    call rng_seed
    lea rcx, [rng]
    call rng_next
    xor edx, edx
    div r14
    lea rax, [turnmsg]
    mov rax, [rax+rdx*8]
    sub rax, r12
    inc rax
    mov [nmsg], rax
    lea rax, [turnend]
    mov eax, [rax+rdx*4]
    mov word [rdi+rax*2], TOK_ASSIST
    inc rax
    mov [ntoks], rax
    mov eax, 1
    jmp .out
.no:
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

; ecx = kind, rdx = bytes, r8 = len. adds an entry to the record
entry:
    push rsi
    push rdi
    mov rdi, [wp]
    mov [rdi], ecx
    mov [rdi+4], r8d
    add rdi, 8
    mov rsi, rdx
    mov rcx, r8
    rep movsb
    mov [wp], rdi
    pop rdi
    pop rsi
    ret

; rcx = conversation, rdx = its place in the shuffled order, r8 = messages up to the
; reply. starts a record in recbuf with them, the replies are for the caller
record:
    push rbx
    push rsi
    push r12
    sub rsp, 32
    mov rax, [recbuf]
    mov dword [rax+CR_MAGIC], ITEM_MAGIC
    mov [rax+CR_POS], rdx
    mov [rax+CR_CONV], rcx
    mov [rax+CR_NMSG], r8d
    mov rdx, [ncand]
    mov [rax+CR_NCAND], edx
    add rax, CR_HDR
    mov [wp], rax
    mov rbx, [docs]
    mov rax, [rbx+DH_CONVS]
    add rax, rbx
    mov rsi, [rax+rcx*8]
    lea r12, [rsi+r8]
.m:
    mov rax, [rbx+DH_OFFS]
    add rax, rbx
    mov rdx, [rax+rsi*8]
    mov r8, [rax+rsi*8+8]
    sub r8, rdx
    add rdx, [rbx+DH_TEXT]
    add rdx, rbx
    mov rax, [rbx+DH_ROLES]
    add rax, rbx
    movzx ecx, byte [rax+rsi]
    call entry
    inc rsi
    cmp rsi, r12
    jb .m
    add rsp, 32
    pop r12
    pop rsi
    pop rbx
    ret

; adds the record in recbuf to out=
add_record:
    push rbx
    sub rsp, 32
    mov rax, [wp]
    mov rdx, [recbuf]
    sub rax, rdx
    mov [rdx+CR_SIZE], eax
    mov rcx, [outcand]
    call file_append
    cmp rax, -1
    je .bad
    mov rbx, rax
    mov rcx, rax
    mov rdx, [recbuf]
    mov r8, [wp]
    sub r8, rdx
    call file_write
    test eax, eax
    jz .bad
    mov rcx, rbx
    call file_flush
    mov rcx, rbx
    call file_close
    add rsp, 32
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call die

; ecx = conversation, after prepare. builds its record in recbuf, sampling the
; replies. eax = 0 if ctrl+c got in the way
answer:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov ecx, ecx
    mov rdx, [pos]
    mov r8, [nmsg]
    call record
    ; the prompt, all but its last token
    call eng_reset
    mov rcx, [toks]
    mov rdx, [ntoks]
    dec rdx
    xor r8d, r8d
    call eng_feed
    test eax, eax
    jz .stop
    mov r14, [eng+EN_POS]
    xor r15d, r15d              ; which reply
    cmp dword [lockstep], 0
    jne .all
.r:
    ; each one starts again from the prompt
    mov [eng+EN_POS], r14
    mov r12, [wp]               ; this reply's entry
    lea rcx, [r12+8]
    xor edx, edx
    mov rax, [toks]
    mov r8, [ntoks]
    movzx r8d, word [rax+r8*2-2]
    call reply
    test rax, rax
    jz .stop
    mov [r12], edx
    mov [wp], rax
    sub rax, r12
    sub rax, 8
    mov [r12+4], eax
    inc r15
    cmp r15, [ncand]
    jb .r
    mov eax, 1
    jmp .out
.all:
    mov rax, [toks]
    mov r8, [ntoks]
    movzx ecx, word [rax+r8*2-2]
    call replies
    test eax, eax
    jz .out
.add:
    lea rax, [ccut]
    mov ecx, [rax+r15*4]
    imul rdx, r15, REPMAX
    add rdx, [cbuf]
    lea rax, [clen]
    mov r8, [rax+r15*8]
    call entry
    inc r15
    cmp r15, [ncand]
    jb .add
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

; ---- picks

; works out set.picks from candpath and reads it, if it's there. eax = 1 if it was
load_picks:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rdi, [answers]
    mov al, '-'
    mov ecx, MAXITEM
    rep stosb
    mov qword [nans], 0
    mov rsi, [candpath]
    xor eax, eax
.len:
    cmp byte [rsi+rax], 0
    je .got
    inc rax
    jmp .len
.got:
    cmp rax, PATHMAX - 16
    jb .fits
    lea rcx, [e_long]
    call die
.fits:
    mov rbx, rax
    lea rdi, [pkpath]
    mov rcx, rax
    rep movsb
    cmp rbx, 5
    jb .ext
    cmp dword [rdi-5], '.can'
    jne .ext
    cmp byte [rdi-1], 'd'
    jne .ext
    sub rdi, 5
.ext:
    mov rcx, rdi
    lea rdx, [x_picks]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [pkpath]
    call file_exists
    test eax, eax
    jz .done
    lea rcx, [pkpath]
    call file_read_all
    test rax, rax
    jz .bad
    cmp rdx, PK_HDR
    jb .bad
    cmp rdx, PK_HDR + MAXITEM
    ja .bad
    mov rcx, [pick_magic]
    cmp [rax], rcx
    jne .bad
    mov rbx, rax
    call set_id
    cmp [rbx+8], rax
    jne .bad
    lea rsi, [rbx+PK_HDR]
    lea rdi, [answers]
    lea rcx, [rdx-PK_HDR]
    mov [nans], rcx
    rep movsb
    mov rcx, rbx
    call mem_free
    mov eax, 1
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_picks]
    call die

; rax = the loaded set's id
set_id:
    mov rax, [cand]
    mov rax, [rax+CH_ID]
    ret

; opens set.picks to write in it, makes one if there's none. others can still read it, but
; not write it or put another file in its place. rax = -1 if somebody has it like that
; already. a chooser only does for a moment, so it tries for a while. edx = 1 if it's new
take_picks:
    push rbx
    push rsi
    sub rsp, 56
    mov ebx, 10
    xor esi, esi
.try:
    lea rcx, [pkpath]
    mov edx, 0x40000000         ; GENERIC_WRITE
    mov r8d, 1                  ; FILE_SHARE_READ
    xor r9d, r9d
    mov qword [rsp+32], 3       ; OPEN_EXISTING
    mov qword [rsp+40], 0x80
    mov qword [rsp+48], 0
    call CreateFileA
    cmp rax, -1
    jne .done
    call GetLastError
    cmp eax, 32                 ; ERROR_SHARING_VIOLATION
    je .busy
    cmp eax, 2                  ; ERROR_FILE_NOT_FOUND
    jne .bad
    call new_picks
    mov esi, eax
    jmp .try
.busy:
    xor esi, esi                ; not new any more when we get it
    mov rax, -1
    dec ebx
    jz .done
    mov ecx, 30
    call Sleep
    jmp .try
.done:
    mov edx, esi
    add rsp, 56
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call die

; rcx = question, dl = the pick for it. into answers and set.picks. a decider or another
; chooser can have been at that file since we read it, so what's in there now comes first, and
; only this one pick is ours. eax = 0 if a decider has the file, then nothing has changed
put_pick:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov esi, edx
    call take_picks
    cmp rax, -1
    je .busy
    mov rdi, rax
    test edx, edx
    jnz .ours                   ; it was gone, then what we have is all there is
    call load_picks
.ours:
    mov rcx, rbx
    mov edx, esi
    call by_hand
    lea rdx, [answers]
    mov [rdx+rbx], sil
    inc rbx
    cmp rbx, [nans]
    jbe .write
    mov [nans], rbx
.write:
    ; only that one byte is different from what's there, so it can't end up half written
    mov rcx, rdi
    mov edx, PK_HDR
    xor r8d, r8d
    xor r9d, r9d
    call SetFilePointerEx
    mov rcx, rdi
    lea rdx, [answers]
    mov r8, [nans]
    call file_write
    test eax, eax
    jz .bad
    mov rcx, rdi
    call file_flush
    mov rcx, rdi
    call file_close
    mov eax, 1
    jmp .out
.busy:
    xor eax, eax
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call die

; makes a set.picks with nothing in it. eax = 0 if somebody else just did
new_picks:
    sub rsp, 40
    mov rax, [pick_magic]
    mov [pkbuf], rax
    call set_id
    mov [pkbuf+8], rax
    lea rcx, [newpath]
    lea rdx, [pkpath]
    lea r8, [x_new]
    call join
    lea rcx, [newpath]
    lea rdx, [pkbuf]
    mov r8d, PK_HDR
    call save
    lea rcx, [newpath]
    lea rdx, [pkpath]
    mov r8d, 8                  ; WRITE_THROUGH, and it doesn't replace anything
    call MoveFileExA
    test eax, eax
    jnz .done
    lea rcx, [newpath]
    call file_delete
    lea rcx, [pkpath]
    call file_exists
    test eax, eax
    jz .bad
    xor eax, eax
.done:
    add rsp, 40
    ret
.bad:
    lea rcx, [e_write]
    call die

; rcx = path, loads it and its picks. eax = 1 if there were picks
open_set:
    sub rsp, 40
    call load_cand
    test eax, eax
    jnz .have
    lea rcx, [e_read]
    call die
.have:
    cmp qword [nitems], 0
    jne .some
    lea rcx, [e_none]
    call die
.some:
    call load_picks
    add rsp, 40
    ret

; ---- the screen

ui:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rcx, [argv+8]
    call open_set
    ; room for the biggest record with every byte on a line of its own
    xor ebx, ebx
    xor ecx, ecx
    lea rdx, [items]
.big:
    mov rax, [rdx+rcx*8]
    mov eax, [rax+CR_SIZE]
    cmp rax, rbx
    cmova rbx, rax
    inc rcx
    cmp rcx, [nitems]
    jb .big
    imul rcx, rbx, 16
    add rcx, 65536
    call mem_alloc
    mov [obuf], rax
    ; resume at the first one without an answer
    lea rdx, [answers]
    xor eax, eax
.first:
    cmp rax, [nitems]
    jae .at
    cmp byte [rdx+rax], '-'
    je .at
    inc rax
    jmp .first
.at:
    mov [cursor], rax
.show:
    lea rcx, [pkpath]           ; a decider can have been here meanwhile. if it's gone we
    call file_exists            ; still know what was in it
    test eax, eax
    jz .draw
    call load_picks
.draw:
    call screen
.key:
    call con_key
    cmp rax, -1
    je .quit
    cmp eax, 27
    je .quit
    mov ecx, eax
    or ecx, 0x20
    cmp ecx, 'q'
    je .quit
    cmp ecx, 'b'
    jne .digit
    cmp qword [cursor], 0
    je .key
    dec qword [cursor]
    jmp .show
.digit:
    mov rbx, [cursor]
    cmp rbx, [nitems]
    jae .key
    sub eax, '0'
    jb .key
    lea rdx, [items]
    mov rdx, [rdx+rbx*8]
    cmp eax, [rdx+CR_NCAND]
    ja .key
    mov edi, eax
    test eax, eax
    jz .take
    mov rcx, rdx
    lea edx, [rax-1]
    call nth
    lea rcx, [rax+8]
    mov edx, [rax+4]
    call blank                  ; nothing in there to pick
    test eax, eax
    jnz .key
.take:
    mov rcx, rbx
    lea edx, [rdi+'0']
    call put_pick
    test eax, eax
    jz .busy
    inc qword [cursor]
    jmp .show
.busy:
    say 13, 10, "  a decider is working on this set, that pick was not saved. try again when it's done > "
    jmp .key
.quit:
    call load_picks             ; not all of them have to be ours
    say 13, 10, "  saved. "
    call tally
    mov rcx, rax
    add rcx, rdx
    call print_dec
    say " of "
    mov rcx, [nitems]
    call print_dec
    say " answered", 13, 10
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = record, edx = which reply, from 0. rax = its entry
nth:
    lea rax, [rcx+CR_HDR]
    add edx, [rcx+CR_NMSG]
.next:
    test edx, edx
    jz .done
    mov ecx, [rax+4]
    lea rax, [rax+rcx+8]
    dec edx
    jmp .next
.done:
    ret

; rax = picked, rdx = rejected, r8 = unanswered
tally:
    xor eax, eax
    xor edx, edx
    xor r8d, r8d
    xor ecx, ecx
    lea r9, [answers]
.t:
    cmp rcx, [nitems]
    jae .done
    cmp byte [r9+rcx], '0'
    jb .un
    je .rej
    inc rax
    jmp .next
.rej:
    inc rdx
    jmp .next
.un:
    inc r8
.next:
    inc rcx
    jmp .t
.done:
    ret

set_width:
    sub rsp, 40
    cmp dword [con_tty], 0
    je .arg
    mov rcx, [con_out]
    lea rdx, [csbi]
    call GetConsoleScreenBufferInfo
    test eax, eax
    jz .arg
    movsx rax, word [csbi+14]   ; window right - left
    movsx rcx, word [csbi+10]
    sub rax, rcx
    jmp .set
.arg:
    lea rcx, [k_width]
    mov edx, 100
    call cfg_int
.set:
    mov ecx, 30
    cmp rax, rcx
    cmovl rax, rcx
    mov ecx, 1000
    cmp rax, rcx
    cmovg rax, rcx
    mov [width], rax
    add rsp, 40
    ret

; an ansi color, only on a real console
%macro color 1
    cmp dword [con_tty], 0
    je %%no
    put 27, "[", %1, "m"
%%no:
%endmacro

; draws the question at cursor
screen:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    call set_width              ; every time, the window can be resized
    mov rdi, [obuf]
    cmp dword [con_tty], 0
    je .cleared
    put 27, "[2J", 27, "[3J", 27, "[H"
.cleared:
    mov rbx, [cursor]
    cmp rbx, [nitems]
    jb .item
    put 13, 10, "  all done. b goes back, q quits", 13, 10
    jmp .flush
.item:
    lea rax, [items]
    mov r12, [rax+rbx*8]        ; the record
    call counter
    put 13, 10
    lea rsi, [r12+CR_HDR]
    mov r13d, [r12+CR_NMSG]
.m:
    put 13, 10
    cmp r13d, 1
    ja .older
    color "1;36"
    jmp .who
.older:
    color "90"
.who:
    cmp dword [rsi], ROLE_ASSIST
    je .model
    put "you:", 13, 10
    jmp .text
.model:
    put "model:", 13, 10
.text:
    cmp r13d, 1
    ja .body
    color "0"                   ; the question itself in plain
.body:
    mov ecx, [rsi+4]
    add rsi, 8
    mov edx, 2
    call wrap
    color "0"
    put 13, 10
    dec r13d
    jnz .m
    xor r13d, r13d              ; reply
.c:
    cmp r13d, [r12+CR_NCAND]
    jae .prompt
    mov ecx, r13d
    mov edx, [rsi]
    call rule
    mov r14d, [rsi]             ; cut off?
    lea rcx, [rsi+8]
    mov edx, [rsi+4]
    call blank
    mov ecx, [rsi+4]
    add rsi, 8
    test eax, eax
    jz .reply
    add rsi, rcx
    color "90"
    put "  (empty)"
    color "0"
    jmp .shown
.reply:
    mov edx, 2
    call wrap
.shown:
    put 13, 10
    test r14d, r14d
    jz .nc
    color "1;31"
    put "  [cut off here: left out of the export if you pick it]", 13, 10
    color "0"
.nc:
    inc r13d
    jmp .c
.prompt:
    put 13, 10
    color "1"
    call counter
    put "   1-"
    mov ecx, [r12+CR_NCAND]
    lea eax, [ecx+'0']
    stosb
    put " pick, 0 none good, b back, q quit"
    lea rax, [answers]
    mov rbx, [cursor]
    mov r14b, [rax+rbx]
    cmp r14b, '-'
    je .ask
    put "  (now: "
    mov al, r14b
    stosb
    put ")"
.ask:
    put " > "
    color "0"
.flush:
    mov rcx, [obuf]
    mov rdx, rdi
    sub rdx, rcx
    call print
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; a blank line and "---- 1 ------" out to the edge, at rdi. ecx = reply from 0,
; edx = 1 to say it was cut off
rule:
    push rbx
    push rsi
    sub rsp, 40
    mov ebx, edx
    mov esi, ecx
    put 13, 10
    color "1;33"
    put "---- "
    lea eax, [esi+'1']
    stosb
    put " "
    mov rsi, [width]
    sub rsi, 7
    test ebx, ebx
    jz .line
    color "1;31"
    put "CUT OFF "
    color "1;33"
    sub rsi, 8
.line:
    mov rcx, rsi
    mov al, '-'
    rep stosb
    color "0"
    put 13, 10
    add rsp, 40
    pop rsi
    pop rbx
    ret

; "  37 / 500" at rdi
counter:
    sub rsp, 40
    put "  "
    mov rcx, rdi
    mov rdx, [cursor]
    inc rdx
    call fmt_dec
    mov rdi, rax
    put " / "
    mov rcx, rdi
    mov rdx, [nitems]
    call fmt_dec
    mov rdi, rax
    add rsp, 40
    ret

; word wraps rcx bytes at rsi into rdi with an indent of rdx, moves rsi past them.
; control characters are left out, a reply shouldn't get to drive the terminal
wrap:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    lea r12, [rsi+rcx]          ; end
    mov r13, rdx                ; indent
    call indent                 ; rbx = column
.n:
    cmp rsi, r12
    jae .done
    cmp byte [rsi], 10
    jne .gap
    inc rsi
    put 13, 10
    call indent
    jmp .n
.gap:
    xor r14d, r14d              ; spaces before the word
.sp:
    cmp rsi, r12
    jae .done                   ; trailing ones don't matter
    mov al, [rsi]
    cmp al, ' '
    je .one
    cmp al, 9
    jne .word
    add r14, 3
.one:
    inc r14
    inc rsi
    jmp .sp
.word:
    cmp al, 10
    je .n
    ; how wide is it? r15 = characters, rcx = where it ends
    mov rcx, rsi
    xor r15d, r15d
.w:
    cmp rcx, r12
    jae .measured
    mov al, [rcx]
    cmp al, ' '
    je .measured
    cmp al, 10
    je .measured
    cmp al, 9
    je .measured
    cmp al, 32
    jb .skip
    and al, 0xc0
    cmp al, 0x80
    je .skip
    inc r15
.skip:
    inc rcx
    jmp .w
.measured:
    mov r8, rcx                 ; end of the word
    lea rax, [rbx+r14]
    add rax, r15
    cmp rax, [width]
    jbe .spaces
    mov rax, [width]
    sub rax, r13
    cmp r15, rax
    ja .huge
    put 13, 10
    call indent
    jmp .chars
.huge:
    lea rax, [rbx+r14]
    cmp rax, [width]
    jb .spaces
    put 13, 10
    call indent
    jmp .chars
.spaces:
    add rbx, r14
    mov rcx, r14
    mov al, ' '
    rep stosb
.chars:
    cmp rsi, r8
    jae .n
    ; one character, however many bytes
    movzx eax, byte [rsi]
    cmp al, 32
    jb .drop
    cmp al, 127
    je .drop
    cmp al, 0xc2                ; u+0080..u+009f are controls too
    jne .keep
    lea rdx, [rsi+1]
    cmp rdx, r8
    jae .drop
    cmp byte [rsi+1], 0xa0
    jae .keep
    add rsi, 2
    jmp .chars
.drop:
    inc rsi
    jmp .chars
.keep:
    cmp rbx, [width]
    jb .fit
    put 13, 10                  ; a word longer than the line
    call indent
    movzx eax, byte [rsi]
.fit:
    inc rbx
.byte:
    stosb
    inc rsi
    cmp rsi, r8
    jae .n
    mov al, [rsi]
    mov dl, al
    and dl, 0xc0
    cmp dl, 0x80
    je .byte
    jmp .chars
.done:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; r13 spaces at rdi, rbx = the column after them. trashes rax, rcx
indent:
    mov rcx, r13
    mov al, ' '
    rep stosb
    mov rbx, r13
    ret

; ---- export

dump:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov rcx, [argv+16]
    call open_set
    test eax, eax
    jnz .picked
    lea rcx, [e_nopick]
    call die
.picked:
    mov rcx, [argv+24]
    call file_exists
    test eax, eax
    jz .free
    lea rcx, [e_exists]
    call die
.free:
    ; escapes and prefixes at worst a bit more than double it
    imul rcx, [candlen], 4
    add rcx, 65536
    call mem_alloc
    mov [obuf], rax
    mov rdi, rax
    xor ebx, ebx                ; item
    xor r15d, r15d              ; cut off ones among the picked
    mov qword [rsp+32], 0       ; exported
    mov qword [rsp+40], 0       ; empty ones
.i:
    cmp rbx, [nitems]
    jae .written
    lea rax, [answers]
    movzx r14d, byte [rax+rbx]
    sub r14d, '1'               ; which reply
    jb .next
    lea rax, [items]
    mov r12, [rax+rbx*8]
    cmp r14d, [r12+CR_NCAND]
    jae .next
    ; find it first, a cut off one takes the whole conversation with it
    mov rcx, r12
    mov edx, r14d
    call nth
    cmp dword [rax], 0
    je .uncut
    inc r15
    jmp .next
.uncut:
    lea rcx, [rax+8]
    mov edx, [rax+4]
    call blank
    test eax, eax
    jz .whole
    inc qword [rsp+40]
    jmp .next
.whole:
    inc qword [rsp+32]
    lea rsi, [r12+CR_HDR]
    mov r13d, [r12+CR_NMSG]
.m:
    cmp dword [rsi], ROLE_ASSIST
    je .a
    put "user: "
    jmp .t
.a:
    put "assistant: "
.t:
    mov ecx, [rsi+4]
    add rsi, 8
    call message
    dec r13d
    jnz .m
.skip:
    test r14d, r14d
    jz .reply
    mov eax, [rsi+4]
    lea rsi, [rsi+rax+8]
    dec r14d
    jmp .skip
.reply:
    put "assistant: "
    mov ecx, [rsi+4]
    add rsi, 8
    call message
    put 10
.next:
    inc rbx
    jmp .i
.written:
    cmp qword [rsp+32], 0
    jne .some
    lea rcx, [e_nopick]
    lea rax, [e_nocut]
    mov rdx, r15
    or rdx, [rsp+40]
    cmovnz rcx, rax
    call die
.some:
    mov rcx, [argv+24]
    mov rdx, [obuf]
    mov r8, rdi
    sub r8, rdx
    call save
    say "  "
    mov rcx, [rsp+32]
    call print_dec
    say " exported, "
    call tally
    mov rbx, rdx
    mov rsi, r8
    mov rcx, rbx
    call print_dec
    say " rejected, "
    mov rcx, rsi
    call print_dec
    say " unanswered -> "
    mov rcx, [argv+24]
    call print_z
    say 13, 10
    test r15, r15
    jz .blanks
    say "  "
    mov rcx, r15
    call print_dec
    say " picked replies were cut off (max= or the context) and left out", 13, 10
.blanks:
    cmp qword [rsp+40], 0
    je .done
    say "  "
    mov rcx, [rsp+40]
    call print_dec
    say " picked replies were empty and left out", 13, 10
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

; ---- chat: like bin\chat, but every reply is picked out of n

live:
    push rbx
    push rsi
    push rdi
    push r15
    sub rsp, 40
    lea rcx, [k_model]
    xor edx, edx
    call cfg_str
    mov rsi, rax
    lea rcx, [k_out]
    xor edx, edx
    call cfg_str
    mov rdi, rax
    test rsi, rsi
    jz .noargs
    test rdi, rdi
    jnz .args
.noargs:
    lea rcx, [e_chat]
    call die
.args:
    call live_args
    mov rcx, rsi
    mov rdx, rdi
    call live_open
    mov ecx, REPMAX * 8
    call mem_alloc
    mov [obuf], rax
    call ctrlc_init
    say "  1-9 keeps a reply, 0 = none good. /reset starts over, /quit leaves", 13, 10

.turn:
    cmp dword [con_tty], 0
    je .plain
    say 13, 10, 27, "[1;36m> ", 27, "[0m"
    jmp .read
.plain:
    say 13, 10, "> "
.read:
    lea rcx, [line]
    mov edx, MAXLINE - 1
    call con_readline
    cmp rax, -1
    je .done
    mov rbx, rax
    mov [linelen], rax
    cmp dword [con_intty], 0
    jne .typed
    lea rcx, [line]             ; piped in, show what was said
    mov rdx, rbx
    call print
    say 13, 10
.typed:
    test rbx, rbx
    jz .turn
    cmp rbx, 4
    jb .say
    cmp dword [line], '/qui'
    je .done
    cmp dword [line], '/res'
    jne .say
    call live_new
    say "  (new conversation)", 13, 10
    jmp .turn
.say:
    mov dword [stop_flag], 0
    call live_say
    mov ebx, eax
    test ebx, SAY_LONG
    jz .fits
    say "  (that message is too long, "
    mov rcx, [cutby]
    call print_dec
    say " tokens were dropped from its middle)", 13, 10
.fits:
    test ebx, SAY_FULL
    jz .feed
    say "  (context full, dropping the oldest messages)", 13, 10
.feed:
    call live_feed
    test eax, eax
    jz .undo
.round:
    cmp dword [lockstep], 0
    je .each
    call live_all
    test eax, eax
    jz .undo
.each:
    xor r15d, r15d              ; which reply
.r:
    call set_width
    mov rdi, [obuf]
    mov ecx, r15d
    xor edx, edx
    call rule
    call flush
    cmp dword [lockstep], 0
    jne .there
    mov ecx, r15d
    call live_reply
    test eax, eax
    jz .undo
.there:
    imul rsi, r15, REPMAX
    add rsi, [cbuf]
    mov rdi, [obuf]
    lea rcx, [clen]
    mov rcx, [rcx+r15*8]
    test rcx, rcx
    jnz .text
    color "90"
    put "  (empty)"
    color "0"
    jmp .shown
.text:
    mov edx, 2
    call wrap
.shown:
    put 13, 10
    lea rcx, [ccut]
    cmp dword [rcx+r15*4], 0
    je .nc
    color "1;31"
    put "  [cut off here: not saved to the file if you keep it]", 13, 10
    color "0"
.nc:
    call flush
    inc r15
    cmp r15, [ncand]
    jb .r

    mov rdi, [obuf]
    put 13, 10
    color "1"
    cmp qword [ncand], 1
    je .one
    put "  1-"
    mov eax, [ncand]
    add al, '0'
    stosb
    put " keep, 0 none good > "
    jmp .asked
.one:
    put "  1 keep, 0 no good > "
.asked:
    color "0"
    call flush
.key:
    call con_key
    cmp rax, -1
    je .done
    cmp eax, 27
    je .done
    mov ecx, eax
    or ecx, 0x20
    cmp ecx, 'q'
    je .done
    sub eax, '0'
    jb .key
    cmp rax, [ncand]
    ja .key
    mov ebx, eax
    test eax, eax
    jz .good
    lea ecx, [rax-1]
    call live_empty             ; nothing in there to keep
    test eax, eax
    jnz .key
.good:
    mov eax, ebx
    mov rdi, [obuf]
    add al, '0'
    stosb
    put 13, 10
    call flush
    test ebx, ebx
    jnz .keep
    call live_none
    test eax, eax
    jnz .drop
    say "  (trying again)", 13, 10
    jmp .round
.drop:
    say "  (that message is dropped, say something else)", 13, 10
    jmp .turn
.undo:
    call live_undo
    mov dword [stop_flag], 0
    say 13, 10, "  (stopped, that message is left out)", 13, 10
    jmp .turn

.keep:
    lea ecx, [rbx-1]
    call live_keep
    cmp eax, K_SAVED
    je .turn
    cmp eax, K_SHUT
    je .shut
    say "  (kept in the chat, but it's cut off: the file's copy of this conversation", 13, 10
    say "   stops before it. /reset starts a new one)", 13, 10
    jmp .turn
.shut:
    say "  (not saved, this conversation stopped in the file at a cut. /reset for a new one)", 13, 10
    jmp .turn

.done:
    call live_close
    say 13, 10, "  replies kept: "
    mov rcx, [kept]
    call print_dec
    say " (saved: "
    mov rcx, [written]
    call print_dec
    say "), rejected: "
    mov rcx, [rejected]
    call print_dec
    say ", messages dropped: "
    mov rcx, [dropped]
    call print_dec
    say 13, 10
    cmp qword [written], 0
    je .out
    say "  -> "
    mov rcx, [outpath]
    call print_z
    say 13, 10
.out:
    add rsp, 40
    pop r15
    pop rdi
    pop rsi
    pop rbx
    ret

; prints obuf up to rdi
flush:
    mov rcx, [obuf]
    mov rdx, rdi
    sub rdx, rcx
    jmp print
