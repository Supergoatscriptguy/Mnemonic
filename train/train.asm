; train: the training loop.
;   bin\train dev               settings from train\dev.cfg
;   bin\train dev lr=1e-3       key=value args override the file
; exit codes: 0 done, 1 refused to start (or a fatal error), 2 stopped and saved,
; 3 crash, 4 a cuda call failed, 5 run again (long_ctx), 6 the loss, gradient or
; weights stopped being numbers (nothing saved)
; carries on from the newest checkpoint in checkpoints\<run>\ if there is one.
; ctrl+c finishes the step, saves and exits (code 2), a second one exits right away.
;
; the gpu never waits on us: step k+1's tokens get sorted into a pinned buffer
; while step k runs, and step k's loss is only read back after step k+1 is queued
; uses: gpu\cuda gpu\kernels model\model train\data train\ckpt train\sched tokenizer\tok tokenizer\pretok
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "tokenizer/tok.inc"
%include "train/train.inc"

extern ck_reserve
extern lrat, lrmul, sched_cfg, sched_down, lr, minlr, warmup, total, linear
extern ld_sample

extern ExitProcess, SetThreadExecutionState, GetLocalTime

MAXACC equ 1024
SAMPT  equ 256                  ; samples run on one row this long
MAXK   equ 64

section .rdata
k_fast    db "fast", 0
k_batch   db "batch", 0
k_tokens  db "tokens", 0
k_lr      db "lr", 0
k_minlr   db "min_lr", 0
k_warmup  db "warmup", 0
k_wd      db "wd", 0
k_b1      db "beta1", 0
k_b2      db "beta2", 0
k_mbeta   db "muon_beta", 0
k_eps     db "eps", 0
k_clip    db "clip", 0
k_seed    db "seed", 0
k_valev   db "val_every", 0
k_valb    db "val_batches", 0
k_logev   db "log_every", 0
k_saveev  db "save_every", 0
k_savemin db "save_minutes", 0
k_keep    db "keep", 0
k_stopat  db "stop_at", 0
k_savebg  db "save_bg", 0
k_headt   db "head_targets", 0
k_data    db "data", 0
k_val     db "val", 0
k_run     db "run", 0
k_tok     db "tok", 0
k_prompt  db "prompt", 0
k_slen    db "sample_len", 0
k_temp    db "temp", 0
k_topk    db "top_k", 0
k_gen     db "gen", 0
k_gcount  db "gen_count", 0
k_init    db "init", 0
k_eval    db "eval", 0
k_vctx    db "val_ctx", 0
k_newctx  db "newctx", 0
k_resched db "reschedule", 0
k_hours   db "hours", 0
k_until   db "until", 0
k_vramchk db "vram_check", 0
k_vrows   db "val_rows", 0
k_elr     db "embed_lr", 0
k_ulr     db "unembed_lr", 0
k_eb1     db "emb_b1", 0
k_eb2     db "emb_b2", 0
k_eeps    db "emb_eps", 0
e_needu   db "embed_lr, unembed_lr, emb_b1, emb_b2 and emb_eps are the settings of two separate tables, they need untied=1", 0
e_embb    db "adam16=1 needs emb_b1 and emb_b2 <= 0.99609375 (1 - 2^-8), like beta1 and beta2", 0
e_vrows   db "val_rows has to fill whole micro-batches", 0
k_lctx    db "long_ctx", 0
k_ltok    db "long_tokens", 0
k_force   db "forcetok", 0
e_lbatch  db "with long_ctx, batch has to be a multiple of micro x ctx and of micro x long_ctx, or the two phases count different steps", 0
e_ltok    db "long_tokens is more than tokens: the switch to long_ctx would never happen", 0
e_b2      db "adam16=1 needs beta2 <= 0.99609375 (1 - 2^-8): bf16 rounds a smaller step of v away and v can't come down", 0
e_b1      db "adam16=1 needs beta1 <= 0.99609375 (1 - 2^-8): bf16 rounds a smaller step of m away and old gradients never fade", 0
e_mbeta   db "adam16=1 with muon=1 needs muon_beta <= 0.99609375 (1 - 2^-8): the momentum is bf16 too and a smaller decay is rounded away", 0
e_toktok  db "that checkpoint was trained with a different tokenizer, pass its own with tok=", 0
e_tokfile db "tok= (datasets\tokenizer.bin if not given) isn't the tokenizer that made the data, pass the data's own", 0
e_emack   db "this run's checkpoints keep muon's momentum in the other form. carry on with the same muon_ema, or start a new run with init=", 0
e_nomuon  db "muon_ema, muon_beta0, muon_beta_steps, muon_wd, muon_cautious, muon_wd_end and matrix_lr need muon=1", 0
e_noema   db "muon_beta0 and muon_beta_steps are muon_ema=1's warmup", 0
e_mrange  db "muon_ema=1 wants muon_beta and muon_beta0 in [0, 1) and muon_beta_steps >= 0, and muon_wd and matrix_lr can't be negative", 0
e_matlr   db "matrix_lr replaces muon_lr and muon_scale, drop those", 0
k_mbeta0  db "muon_beta0", 0
k_mbsteps db "muon_beta_steps", 0
k_mlr     db "muon_lr", 0
k_mscale  db "muon_scale", 0
s_ema     db ", ema momentum", 0
s_mwd     db ", muon_wd ", 0
s_caut    db ", cautious", 0
s_wdend   db ", muon decay falling to 0", 0
s_matlr   db ", matrix_lr ", 0
e_adamck  db "this run's checkpoints were written without muon=1, adam's m is no momentum buffer. leave muon off, or start a new run with init=", 0
e_tokdiff db "that checkpoint was trained with a different tokenizer than this data", 0
e_tokold  db "that checkpoint doesn't say which tokenizer it had (the old ones all had datasets\tokenizer.bin) and this data is from another one. forcetok=1 takes it anyway", 0
s_notgt   db "  stopped: not one target token (chat data with nothing marked?) in step ", 0
; the settings that are text. every other one in k_known has to be a number, so a
; new text setting goes here too
k_text    db "data", 0, "val", 0, "run", 0, "tok", 0, "prompt", 0, "gen", 0, "init", 0
          db "sched", 0, "muon_wd_end", 0, "init_style", 0, 0
e_notnum  db "error: not a number (in the .cfg or on the command line): ", 0
s_eq      db "=", 0
; every setting bin\train reads (here, train\sched.asm and model_config). anything
; else is refused
k_known   db "fast", 0, "batch", 0, "tokens", 0, "lr", 0, "min_lr", 0, "warmup", 0, "wd", 0
          db "beta1", 0, "beta2", 0, "eps", 0, "clip", 0, "seed", 0, "val_every", 0
          db "val_batches", 0, "log_every", 0, "save_every", 0, "save_minutes", 0, "keep", 0
          db "stop_at", 0, "data", 0, "val", 0, "run", 0, "tok", 0, "prompt", 0, "sample_len", 0
          db "temp", 0, "top_k", 0, "gen", 0, "gen_count", 0, "init", 0, "eval", 0, "val_ctx", 0
          db "newctx", 0, "reschedule", 0, "hours", 0, "until", 0, "vram_check", 0, "val_rows", 0
          db "long_ctx", 0, "long_tokens", 0, "sched", 0, "warmdown", 0
          db "n_layer", 0, "d_model", 0, "n_head", 0, "n_kv_head", 0, "ffn", 0, "vocab", 0, "ctx", 0
          db "micro", 0, "rope_base", 0, "streams", 0, "fp8", 0, "adam16", 0, "recompute", 0
          db "muon", 0, "muon_beta", 0, "muon_scale", 0, "muon_lr", 0, "muon_nesterov", 0
          db "muon_steps", 0, "save_bg", 0, "head_targets", 0, "fp8_logits", 0, "forcetok", 0
          db "muon_ema", 0, "muon_beta0", 0, "muon_beta_steps", 0, "muon_wd", 0
          db "muon_cautious", 0, "muon_wd_end", 0, "matrix_lr", 0
          db "untied", 0, "embed_norm", 0, "init_style", 0, "embed_lr", 0, "unembed_lr", 0
          db "emb_b1", 0, "emb_b2", 0, "emb_eps", 0, 0
e_unknown db "error: unknown setting (in the .cfg or on the command line): ", 0
e_bare    db "error: one preset name, everything else is key=value. not: ", 0
s_good    db ". the last good checkpoint is step ", 0
s_nogood  db ". this run has no checkpoint yet", 0
s_nan     db "  stopped: the loss or the gradient norm isn't a number at step ", 0
s_badw    db "  stopped: the weights or adam's state aren't numbers at step ", 0
e_vram    db "the model doesn't fit in free gpu memory (it would spill into system memory and crawl). close other programs (the free figure only counts this program's share, theirs doesn't show)", 0
e_vctx    db "val_ctx has to be a multiple of 64, no more than ctx, and divide micro x ctx", 0
e_sched   db "this run was planned for a different number of steps (did tokens or batch change?). reschedule=1 goes on anyway", 0
e_muonck  db "this run's checkpoints were written with muon=1, carry on with muon=1", 0
d_data    db "datasets\fineweb\shard_*.tok", 0
d_val     db "datasets\fineweb\shard_01822.tok", 0
d_tok     db "datasets\tokenizer.bin", 0
d_prompt  db "The", 0
s_dev     db "dev", 0
s_train   db "train\", 0
s_cfg     db ".cfg", 0
s_ckroot  db "checkpoints", 0
s_ckdir   db "checkpoints\", 0
s_step    db "\step_", 0
s_ckext   db ".ckpt", 0
s_stepall db "\step_*.ckpt", 0
s_tmp     db "\tmp.ckpt", 0
s_before  db "\before_long.ckpt", 0
s_logs    db "logs", 0
s_logdir  db "logs\", 0
s_logext  db ".log", 0
e_preset  db "no such preset (looked for train\<name>.cfg)", 0
e_tok     db "can't load the tokenizer", 0
e_accum   db "batch needs more micro-batches than this build allows", 0
align 8
c_lr      dq 1e-3
c_minlr   dq 0.1
c_wd      dq 0.1
c_b1      dq 0.9
c_b2      dq 0.95
c_eps     dq 1e-8
c_clip    dq 1.0
c_temp    dq 0.8
c_half    dq 0.5
c_bmax    dq 0.99609375
c_one     dq 1.0
c_pi      dq 3.141592653589793
c_nan     dq 0x7ff8000000000000
c_1e12    dq 1e12
c_60      dq 60.0
c_3600    dq 3600.0
c_300     dq 300.0
c_zerof   dq 0.0
; eval=1's position buckets
edges     dq 0, 32, 128, 512, 1024, 2048, 4096, 8192, 1 << 30

section .bss
alignb 8
stats     resb PS_SIZE
opt       resb OP_SIZE
mb        resb MB_SIZE
rng       resb RNG_SIZE
hdr       resb CK_SIZE
; the tables' own rates, 0 in has_ = the run's rate and wd
elr       resq 1
ulr       resq 1
has_elr   resq 1
has_ulr   resq 1
; settings
batch     resq 1
ntokens   resq 1
seed      resq 1
valev     resq 1
valb      resq 1
logev     resq 1
saveev    resq 1
savemin   resq 1
keep      resq 1
stopat    resq 1
savebg    resq 1                ; 1 = checkpoints get written while training goes on
bgstep    resq 1                ; the step the writer is busy with
headt     resq 1                ; 1 = chat: the output head only on rows that are targets
rowsoff   resq 1                ; model_rows' part of a micro-batch
rowsctok  resq 1                ; and CTOK's offset in that
mbnc      resq 2 * MAXACC       ; per micro-batch, like nus: MB_NC
mbnk      resq 2 * MAXACC       ; MB_NK
datapat   resq 1
valpath   resq 1
run       resq 1
tokpath   resq 1
prompt    resq 1
slen      resq 1
temp      resq 1
topk      resq 1
evalm     resq 1                ; eval=1: validate the loaded weights and exit
vctx      resq 1                ; val row length, ctx unless val_ctx is set
vrows     resq 1                ; val rows per micro-batch
valrows   resq 1
newctx    resq 1
resched   resq 1
hours     resq 1                ; f64, stop (and save) after this long, 0 = run to the end
start_t   resq 1
limit     resq 1                ; f64 seconds this session may run, 0 = no limit
until     resq 1                ; hhmm, 9999 = off
lctx      resq 1                ; the last long_tokens train at this ctx, 0 = off
ltok      resq 1
lstep     resq 1                ; first step of that phase
inlong    resd 1
switch    resd 1                ; stopping to change ctx
atswitch  resd 1                ; this is the last step of the short ctx
free0     resq 1                ; gpu memory free before we allocated
local     resb 16               ; SYSTEMTIME
; derived
accum     resq 1
tps       resq 1                ; tokens per step
tokb      resq 1                ; bytes of one micro-batch's tokens
mbsz      resq 1                ; ...plus its sorted rows
; loop state
step      resq 1                ; steps launched
nrep      resq 1                ; next step to report
lastsave  resq 1
good      resq 1                ; step of the newest checkpoint on disk, 0 = none
logh      resq 1
tctx      resq 1
valchat   resq 1                ; the val file is chat data
valtgt    resq 1                ; targets in the val rows
; buffers
hstep     resq 2                ; pinned, a step's tokens + sorts, double buffered
dstep     resq 1
hstats    resq 2                ; pinned: per row losses, then the squared grad norm
ev        resq 2
nus       resq 2 * MAXACC       ; distinct tokens per micro-batch
tgt       resq 2                ; targets per step (the loss divides by this)
dval      resq 1
dsamp     resq 1
sampt     resq 1                ; a sample's row: SAMPT, or the context if that's shorter
hlog      resq 1
seq       resw SAMPT + 8
; names
cfgpath   resb 512
ckpat     resb 512
ckpath    resb 512
cktmp     resb 512
keeppath  resb 512
logpath   resb 512
msg       resb 16384            ; plain's copy goes in the top half
topv      resq MAXK
topi      resq MAXK

section .text

%macro cfgi 3                   ; dest, key, default
    lea rcx, [%2]
    mov rdx, %3
    call cfg_int
    mov [%1], rax
%endmacro
%macro cfgf 3
    lea rcx, [%2]
    movsd xmm1, [%3]
    call cfg_float
    movsd [%1], xmm0
%endmacro
%macro cfgs 3
    lea rcx, [%2]
    lea rdx, [%3]
    call cfg_str
    mov [%1], rax
%endmacro

global start
start:
    sub rsp, 40
    call lib_init
    call ctrlc_init
    xor ecx, ecx
    call pool_init
    call preset
    call phase_check
    call gpu_init
    lea rcx, [k_fast]
    mov edx, 1
    call cfg_int
    mov [mdl_fast], eax
    ; before model_setup: it needs buffers of its own
    lea rcx, [k_headt]
    xor edx, edx
    call cfg_int
    mov [headt], rax
    test rax, rax
    setnz al
    movzx eax, al
    mov [mdl_pick], eax
    call model_config
    cmp qword [lctx], 0         ; while MD_T is still the short one
    je .nolong
    call long_batch
.nolong:
    cmp dword [inlong], 0
    je .short
    mov rax, [lctx]             ; the long phase: longer rows, h and g redone
    mov [mdl+MD_T], rax
    mov dword [mdl_recomp], 1
.short:
    call gpu_meminfo
    mov [free0], rax
    mov ecx, 2
    call model_setup
    ; vram_check=1: windows would quietly page what doesn't fit
    lea rcx, [k_vramchk]
    xor edx, edx
    call cfg_int
    test rax, rax
    jz .fits
    mov rax, [vram]
    add rax, 256 << 20          ; the context, loader buffers and a margin
    cmp rax, [free0]
    ja .novram
    say "  vram_check: fits, going by this program's own share. other programs' gpu memory doesn't show on windows", 13, 10
    jmp .fits
.novram:
    lea rcx, [e_vram]
    call fatal
.fits:
    call settings
    cmp dword [inlong], 0
    je .short2
    mov qword [newctx], 1
.short2:
    mov rcx, [tokpath]
    call tok_load
    test eax, eax
    jnz .tok
    lea rcx, [e_tok]
    call fatal
.tok:
    call tok_cache_new
    mov [tctx], rax
    mov rax, [mdl+MD_T]
    mov [ld_ctx], rax
    cmp qword [evalm], 0        ; eval=1 wins over gen=
    jne .read
    lea rcx, [k_gen]
    xor edx, edx
    call cfg_str
    mov [ld_sample], rax
.read:
    mov rcx, [datapat]
    mov rdx, [valpath]
    call ld_init
    call buffers
    call dirs
    call resume
    cmp qword [evalm], 0
    je .gen
    call evaluate               ; eval=1 just measures the val loss
.gen:
    lea rcx, [k_gen]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .train
    mov [prompt], rax
    call generate               ; gen="..." just samples from the checkpoint
.train:
    cmp qword [savebg], 0
    je .go
    call ck_reserve
.go:
    call plan
    call trainloop
    ; loop only comes back when it's done
    mov rcx, [logh]
    call file_close
    call con_restore
    xor ecx, ecx
    call ExitProcess

; train\<first arg without an '='>.cfg, then the key=value args on top
preset:
    push rbx
    push rsi
    sub rsp, 40
    lea rsi, [s_dev]
    mov ebx, 1
    xor r8d, r8d                ; seen a name
.a:
    cmp rbx, [argc]
    jae .have
    lea rax, [argv]
    mov rcx, [rax+rbx*8]
    mov rdx, rcx
.eq:
    mov al, [rdx]
    test al, al
    jz .name
    cmp al, '='
    je .next
    inc rdx
    jmp .eq
.name:
    mov rsi, rcx
    test r8d, r8d
    jnz .two
    mov r8d, 1
.next:
    inc ebx
    jmp .a
.two:
    lea rcx, [e_bare]
    mov rdx, rsi
    call cfg_refuse
.have:
    mov [run], rsi              ; run name defaults to the preset
    lea rcx, [cfgpath]
    lea rdx, [s_train]
    call fmt_str
    mov rcx, rax
    mov rdx, rsi
    call fmt_str
    mov rcx, rax
    lea rdx, [s_cfg]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [cfgpath]
    call cfg_load
    test eax, eax
    jnz .loaded
    lea rcx, [e_preset]
    call fatal
.loaded:
    call cfg_args
    lea rcx, [k_known]          ; before anything goes near the gpu
    call cfg_unknown
    test rax, rax
    jz .known
    lea rcx, [e_unknown]
    mov rdx, rax
    call cfg_refuse
.known:
    lea rcx, [k_text]
    call cfg_notnum
    test rax, rax
    jz .nums
    mov rbx, rax
    mov rsi, rdx
    lea rcx, [e_notnum]
    call print_z
    mov rcx, rbx
    call print_z
    lea rcx, [s_eq]
    mov rdx, rsi
    call cfg_refuse
.nums:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; long_ctx=N long_tokens=M: the run's last M tokens train at ctx N. the newest
; checkpoint says which phase we're in, and that has to be known before the
; buffers get sized
phase_check:
    push rbx
    sub rsp, 32
    lea rcx, [k_lctx]
    xor edx, edx
    call cfg_int
    mov [lctx], rax
    test rax, rax
    jz .out
    lea rcx, [k_ltok]
    xor edx, edx
    call cfg_int
    mov [ltok], rax
    lea rcx, [k_batch]
    mov edx, 131072
    call cfg_int
    mov rbx, rax
    test rbx, rbx
    jz .nobatch
    lea rcx, [k_tokens]
    mov edx, 100000000
    call cfg_int
    sub rax, [ltok]
    jb .toofew
    add rax, rbx
    dec rax
    xor edx, edx
    div rbx
    mov [lstep], rax
    lea rcx, [k_run]
    mov rdx, [run]
    call cfg_str
    mov rbx, rax
    lea rcx, [ckpat]
    lea rdx, [s_ckdir]
    call fmt_str
    mov rcx, rax
    mov rdx, rbx
    call fmt_str
    mov rcx, rax
    lea rdx, [s_stepall]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [ckpat]
    lea rdx, [msg]
    call ck_latest
    test eax, eax
    jz .out
    lea rcx, [msg]
    call file_open
    cmp rax, -1
    je .out
    mov rbx, rax
    mov rcx, rax
    lea rdx, [hdr]
    mov r8d, CK_SIZE
    call file_read
    mov rcx, rbx
    call file_close
    mov rax, [hdr+CK_STEP]
    cmp rax, [lstep]
    jb .out
    mov dword [inlong], 1
.out:
    add rsp, 32
    pop rbx
    ret
.nobatch:
    lea rcx, [e_lbatch]
    call fatal
.toofew:
    lea rcx, [e_ltok]
    call fatal

; nanochat's muon settings: none of them may be quietly ignored
muon_check:
    push rbx
    sub rsp, 32
    ; ebx: 1 = a warmup key is there, 2 = any of the others
    xor ebx, ebx
    lea rcx, [k_mbeta0]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .k1
    or ebx, 1
.k1:
    lea rcx, [k_mbsteps]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .k2
    or ebx, 1
.k2:
    mov eax, [mn_ema]
    or eax, [mn_caut]
    or eax, [mn_wdend]
    mov rcx, [mn_wd]
    or rcx, [mn_matlr]
    add rcx, rcx                ; -0.0 is off too
    or rax, rcx
    jz .k3
    or ebx, 2
.k3:
    cmp dword [mdl_muon], 0
    jne .muon
    test ebx, ebx
    jz .out
    lea rcx, [e_nomuon]
    call fatal
.muon:
    test ebx, 1
    jz .w
    cmp dword [mn_ema], 0
    jne .w
    lea rcx, [e_noema]
    call fatal
.w:
    xorpd xmm0, xmm0
    movsd xmm1, [mn_wd]
    comisd xmm1, xmm0
    jb .range
    movsd xmm1, [mn_matlr]
    comisd xmm1, xmm0
    jb .range
    je .ema
    lea rcx, [k_mlr]
    xor edx, edx
    call cfg_str
    test rax, rax
    jnz .both
    lea rcx, [k_mscale]
    xor edx, edx
    call cfg_str
    test rax, rax
    jnz .both
.ema:
    cmp dword [mn_ema], 0
    je .out
    xorpd xmm0, xmm0
    movsd xmm1, [mn_bsteps]
    comisd xmm1, xmm0
    jb .range
    movsd xmm1, [mn_beta]
    comisd xmm1, xmm0
    jb .range
    comisd xmm1, [c_one]
    jae .range
    movsd xmm1, [mn_beta0]
    comisd xmm1, xmm0
    jb .range
    comisd xmm1, [c_one]
    jae .range
    ; bf16 momentum: the same limit as muon_beta, the warmup starts here
    cmp dword [mdl_adam16], 0
    je .out
    comisd xmm1, [c_bmax]
    jbe .out
    lea rcx, [e_mbeta]
    call fatal
.out:
    add rsp, 32
    pop rbx
    ret
.range:
    lea rcx, [e_mrange]
    call fatal
.both:
    lea rcx, [e_matlr]
    call fatal

; a step is batch rounded down to whole micro-batches, and those differ between
; the phases unless batch divides evenly at both lengths
long_batch:
    sub rsp, 40
    lea rcx, [k_batch]
    mov edx, 131072
    call cfg_int
    mov r8, rax
    mov rcx, [mdl+MD_B]
    imul rcx, [mdl+MD_T]
    xor edx, edx
    div rcx
    test rdx, rdx
    jnz .bad
    mov rax, r8
    mov rcx, [mdl+MD_B]
    imul rcx, [lctx]
    xor edx, edx
    div rcx
    test rdx, rdx
    jnz .bad
    add rsp, 40
    ret
.bad:
    lea rcx, [e_lbatch]
    call fatal

settings:
    sub rsp, 40
    cfgi batch, k_batch, 131072
    cfgi ntokens, k_tokens, 100000000
    cfgf lr, k_lr, c_lr
    cfgf minlr, k_minlr, c_minlr
    cfgi warmup, k_warmup, 100
    call sched_cfg
    cfgf opt+OP_WD, k_wd, c_wd
    cfgf opt+OP_B1, k_b1, c_b1
    cfgf opt+OP_B2, k_b2, c_b2
    ; adamw16 rounds v to the nearest bf16 every step, so a change under half an
    ; ulp is lost. an ulp is up to 2^-7 of the value: with 1 - beta2 under 2^-8
    ; some v don't move even at zero gradient, and at 0.999 none ever comes down
    cmp dword [mdl_adam16], 0
    je .b2ok
    movsd xmm0, [opt+OP_B2]
    comisd xmm0, [c_bmax]
    jbe .b1
    lea rcx, [e_b2]
    call fatal
    ; m decays the same way, and so does muon's momentum, which sits in it
.b1:
    movsd xmm0, [opt+OP_B1]
    comisd xmm0, [c_bmax]
    jbe .mb
    lea rcx, [e_b1]
    call fatal
.mb:
    cmp dword [mdl_muon], 0
    je .b2ok
    lea rcx, [k_mbeta]
    xorpd xmm1, xmm1            ; unset is model.asm's default, well under
    call cfg_float
    comisd xmm0, [c_bmax]
    jbe .b2ok
    lea rcx, [e_mbeta]
    call fatal
.b2ok:
    call muon_check
    cfgf opt+OP_EPS, k_eps, c_eps
    cfgf opt+OP_CLIP, k_clip, c_clip
    cfgi seed, k_seed, 1337
    cfgi valev, k_valev, 250
    cfgi valb, k_valb, 20
    cfgi logev, k_logev, 10
    cfgi saveev, k_saveev, 1000
    cfgi savemin, k_savemin, 20
    cfgi keep, k_keep, 3
    cfgi stopat, k_stopat, 0
    cfgi savebg, k_savebg, 0
    cfgs datapat, k_data, d_data
    cfgs valpath, k_val, d_val
    lea rcx, [k_run]
    mov rdx, [run]
    call cfg_str
    mov [run], rax
    cfgs tokpath, k_tok, d_tok
    cfgs prompt, k_prompt, d_prompt
    cfgi slen, k_slen, 48
    cfgf temp, k_temp, c_temp
    cfgi topk, k_topk, 40
    call table_settings
    mov rax, [topk]
    mov ecx, MAXK
    cmp rax, rcx
    cmova rax, rcx
    mov ecx, 1
    cmp rax, rcx
    cmovb rax, rcx
    mov [topk], rax

    ; a step is accum micro-batches of B x T
    mov rax, [batch]
    xor edx, edx
    div qword [mdl+MD_M]
    mov ecx, 1
    cmp rax, rcx
    cmovb rax, rcx
    cmp rax, MAXACC
    jbe .acc
    lea rcx, [e_accum]
    call fatal
.acc:
    mov [accum], rax
    imul rax, [mdl+MD_M]
    mov [tps], rax
    mov rcx, rax
    mov rax, [ntokens]
    add rax, rcx
    dec rax
    xor edx, edx
    div rcx
    mov [total], rax
    mov [mn_total], rax
    cfgi evalm, k_eval, 0
    cfgi newctx, k_newctx, 0
    cfgf hours, k_hours, c_zerof
    cfgi until, k_until, 9999
    cfgi resched, k_resched, 0
    ; val rows can be shorter than ctx, e.g. to score on a 2048 model's rows
    cfgi vctx, k_vctx, 0
    mov rax, [vctx]
    test rax, rax
    jnz .vc
    mov rax, [mdl+MD_T]
    mov [vctx], rax
.vc:
    cmp rax, [mdl+MD_T]
    ja .badv
    test rax, 63
    jnz .badv
    mov rcx, rax
    mov rax, [mdl+MD_M]
    xor edx, edx
    div rcx
    test rdx, rdx
    jnz .badv
    mov [vrows], rax
    ; val_rows=N: N rows of val_ctx, whatever the micro-batch holds (so a long ctx
    ; phase scores the same rows)
    cfgi valrows, k_vrows, 0
    mov rax, [valrows]
    test rax, rax
    jz .vr
    xor edx, edx
    div qword [vrows]
    test rdx, rdx
    jnz .badr
    mov [valb], rax
.vr:
    ; micro-batch layout: tokens, then pos/utok/ust from model_sort
    mov rax, [mdl+MD_T]
    inc rax
    imul rax, [mdl+MD_B]
    add rax, rax
    add rax, 255
    and rax, -256
    mov [tokb], rax
    mov rcx, [mdl+MD_M]
    lea rcx, [rcx*3+1]
    shl rcx, 2
    add rcx, 255
    and rcx, -256
    add rax, rcx
    mov [mbsz], rax
    cmp dword [mdl_pick], 0
    je .nopick
    mov [rowsoff], rax
    mov rcx, [mdl+MD_M]
    call model_rows_size
    mov [rowsctok], rdx
    add [mbsz], rax
.nopick:
    add rsp, 40
    ret
.badv:
    lea rcx, [e_vctx]
    call fatal
.badr:
    lea rcx, [e_vrows]
    call fatal

; embed_lr= unembed_lr= (absolute rates, times the schedule's multiplier) and
; emb_b1= emb_b2= emb_eps=. any of them gives E and U their own adam launches
%macro given 2                  ; key, where to go without it
    lea rcx, [%1]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz %2
    mov dword [mdl_tabs], 1
%endmacro
table_settings:
    sub rsp, 40
    mov dword [mdl_tabs], 0
    mov qword [has_elr], 0
    mov qword [has_ulr], 0
    movsd xmm0, [opt+OP_B1]
    movsd [tabs+TB_E+OP_B1], xmm0
    movsd xmm0, [opt+OP_B2]
    movsd [tabs+TB_E+OP_B2], xmm0
    movsd xmm0, [opt+OP_EPS]
    movsd [tabs+TB_E+OP_EPS], xmm0
    given k_elr, .ulr
    mov qword [has_elr], 1
    cfgf elr, k_elr, c_zerof
.ulr:
    given k_ulr, .b1
    mov qword [has_ulr], 1
    cfgf ulr, k_ulr, c_zerof
.b1:
    given k_eb1, .b2
    cfgf tabs+TB_E+OP_B1, k_eb1, c_b1
.b2:
    given k_eb2, .eps
    cfgf tabs+TB_E+OP_B2, k_eb2, c_b2
.eps:
    given k_eeps, .all
    cfgf tabs+TB_E+OP_EPS, k_eeps, c_eps
.all:
    cmp dword [mdl_tabs], 0
    je .out
    cmp qword [mdl+MD_UNTIED], 0
    je .tied
    cmp dword [mdl_adam16], 0
    je .same
    movsd xmm0, [tabs+TB_E+OP_B1]
    maxsd xmm0, [tabs+TB_E+OP_B2]
    comisd xmm0, [c_bmax]
    ja .high
.same:
    movsd xmm0, [tabs+TB_E+OP_B1]
    movsd [tabs+TB_U+OP_B1], xmm0
    movsd xmm0, [tabs+TB_E+OP_B2]
    movsd [tabs+TB_U+OP_B2], xmm0
    movsd xmm0, [tabs+TB_E+OP_EPS]
    movsd [tabs+TB_U+OP_EPS], xmm0
.out:
    add rsp, 40
    ret
.tied:
    lea rcx, [e_needu]
    call fatal
.high:
    lea rcx, [e_embb]
    call fatal

; the tables' rates and weight decay for this step. a table with a rate of its
; own isn't decayed. mn_mult is the step's multiplier, the one matrix_lr gets
table_rates:
%macro table 3                  ; its block, has_, its lr
    movsd xmm0, [opt+OP_LR]
    movsd xmm1, [opt+OP_WD]
    cmp qword [%2], 0
    je %%run
    movsd xmm0, [%3]
    mulsd xmm0, [mn_mult]
    xorpd xmm1, xmm1
%%run:
    movsd [tabs+%1+OP_LR], xmm0
    movsd [tabs+%1+OP_WD], xmm1
%endmacro
    table TB_E, has_elr, elr
    table TB_U, has_ulr, ulr
    ret

buffers:
    push rbx
    sub rsp, 32
    mov rbx, [mbsz]
    imul rbx, [accum]
    mov rcx, rbx
    call gpu_host
    mov [hstep], rax
    mov rcx, rbx
    call gpu_host
    mov [hstep+8], rax
    mov rcx, rbx
    call gpu_alloc
    mov [dstep], rax
    mov rcx, [mdl+MD_M]
    lea rcx, [rcx*4+64]
    call gpu_host
    mov [hstats], rax
    mov rcx, [mdl+MD_M]
    lea rcx, [rcx*4+64]
    call gpu_host
    mov [hstats+8], rax
    lea rcx, [ev]
    mov edx, 2                  ; CU_EVENT_DISABLE_TIMING
    CU cuEventCreate
    lea rcx, [ev+8]
    mov edx, 2
    CU cuEventCreate
    ; validation rows, once: the start of the val file
    mov rbx, [vctx]
    inc rbx
    imul rbx, [vrows]
    imul rbx, [valb]
    add rbx, rbx
    mov rcx, rbx
    call mem_alloc
    mov [msg], rax              ; borrowed for a moment
    mov rcx, [valpath]
    mov rdx, rax
    mov r8, [vrows]
    imul r8, [valb]
    mov r9, [vctx]
    call ld_val
    mov [valchat], rax
    ; what the val loss divides by: every token, or the MASKBIT ones for chat
    ; (a row's first token is never a target)
    mov rax, [mdl+MD_M]
    imul rax, [valb]
    mov [valtgt], rax
    cmp qword [valchat], 0
    je .up
    xor eax, eax
    mov rcx, [msg]
    mov rdx, [vrows]
    imul rdx, [valb]            ; rows
.vrow:
    mov r8, [vctx]
    lea r9, [rcx+2]
.vt:
    test word [r9], MASKBIT
    jz .vn
    inc rax
.vn:
    add r9, 2
    dec r8
    jnz .vt
    mov rcx, r9
    dec rdx
    jnz .vrow
    mov [valtgt], rax
.up:
    mov rcx, rbx
    call gpu_alloc
    mov [dval], rax
    mov rcx, rax
    mov rdx, [msg]
    mov r8, rbx
    call gpu_up
    mov rcx, [msg]
    call mem_free
    ; sampling
    mov ecx, 4096
    call gpu_alloc
    mov [dsamp], rax
    mov rcx, [mdl+MD_V]
    shl rcx, 2
    call mem_alloc
    mov [hlog], rax
    add rsp, 32
    pop rbx
    ret

; checkpoints\<run>\ and logs\<run>.log
dirs:
    sub rsp, 40
    lea rcx, [s_ckroot]
    call make_dir
    lea rcx, [ckpath]
    lea rdx, [s_ckdir]
    call fmt_str
    mov rcx, rax
    mov rdx, [run]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [ckpath]
    call make_dir
    lea rcx, [ckpat]
    lea rdx, [ckpath]
    call fmt_str
    mov rcx, rax
    lea rdx, [s_stepall]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [cktmp]
    lea rdx, [ckpath]
    call fmt_str
    mov rcx, rax
    lea rdx, [s_tmp]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [s_logs]
    call make_dir
    lea rcx, [logpath]
    lea rdx, [s_logdir]
    call fmt_str
    mov rcx, rax
    mov rdx, [run]
    call fmt_str
    mov rcx, rax
    lea rdx, [s_logext]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [logpath]
    call file_append
    mov [logh], rax
    add rsp, 40
    ret

; the loaded checkpoint (hdr) and the data have to come from one tokenizer. gen=
; never trains or scores on the data, so there it's tok='s file that has to match.
; the rule for the old ones that don't say is chat\tokpick.asm's
tok_match:
    sub rsp, 40
    mov rax, [hdr+CK_TOKHASH]
    test rax, rax
    jz .old
    cmp qword [ld_sample], 0
    je .data
    mov rax, [hdr+CK_TOKHASH]
    cmp rax, [tok_hash]
    je .ok
    lea rcx, [e_toktok]
    call fatal
.data:
    mov rax, [hdr+CK_TOKHASH]
    cmp rax, [ld_hash]
    je .ok
    lea rcx, [e_tokdiff]
    call fatal
.old:
    lea rcx, [d_tok]
    call file_map
    test rax, rax
    jz .force
    cmp rdx, TKH_SIZE
    jb .force
    mov rax, [rax+TKH_HASH]
    cmp rax, [ld_hash]
    je .ok
.force:
    lea rcx, [k_force]
    xor edx, edx
    call cfg_int
    test rax, rax
    jnz .ok
    lea rcx, [e_tokold]
    call fatal
.ok:
    add rsp, 40
    ret

; samples and the val text go through tok='s file, so it has to be the data's.
; forcetok=1 (ecx = 1, resumes only) lets an old run through as before. gen= goes
; by tok= alone, whatever the data is
tok_data:
    sub rsp, 40
    cmp qword [ld_sample], 0
    jne .ok
    cmp qword [ld_hash], 0      ; no telling
    je .ok
    mov rax, [tok_hash]
    cmp rax, [ld_hash]
    je .ok
    test ecx, ecx
    jz .bad
    lea rcx, [k_force]
    xor edx, edx
    call cfg_int
    test rax, rax
    jnz .ok
.bad:
    lea rcx, [e_tokfile]
    call fatal
.ok:
    add rsp, 40
    ret

; newest checkpoint, or fresh weights
resume:
    sub rsp, 40
    mov rax, [c_nan]
    mov [stats+PS_VLOSS], rax
    lea rcx, [ckpat]
    lea rdx, [msg]
    call ck_latest
    test eax, eax
    jz .fresh
    mov rax, [newctx]
    mov [ck_anyctx], eax
    lea rcx, [msg]
    lea rdx, [hdr]
    call ck_load
    call tok_match
    mov ecx, 1
    call tok_data
    ; adam would read v = 0 for every matrix muon had, and wreck the weights. the
    ; other way round muon would take adam's m for its momentum
    cmp qword [hdr+CK_MUON], 0
    je .wasadam
    cmp dword [mdl_muon], 0
    jne .mok
    lea rcx, [e_muonck]
    call fatal
.wasadam:
    cmp dword [mdl_muon], 0
    je .mok
    lea rcx, [e_adamck]
    call fatal
.mok:
    ; a sum read as an average (or back) is 1/(1-beta) off
    cmp dword [mdl_muon], 0
    je .form
    mov eax, [mn_ema]
    cmp [hdr+CK_MUONEMA], rax
    je .form
    lea rcx, [e_emack]
    call fatal
.form:
    mov rax, [hdr+CK_STEP]
    mov [step], rax
    mov [good], rax
    mov [stats+PS_STEP], rax
    mov rax, [hdr+CK_SEEN]
    mov [stats+PS_SEEN], rax
    mov rax, [hdr+CK_FILE]
    xor edx, edx
    div qword [ld_nfiles]       ; in case the file list changed
    mov [ld_file], rdx
    mov rax, [hdr+CK_OFF]
    mov [ld_off], rax
    mov rax, [hdr+CK_ELAPSED]
    mov [stats+PS_ELAPSED0], rax
    mov rax, [hdr+CK_VLOSS]
    mov [stats+PS_VLOSS], rax
    movdqu xmm0, [hdr+CK_RNG]
    movdqu [rng], xmm0
    movdqu xmm0, [hdr+CK_RNG+16]
    movdqu [rng+16], xmm0
    say "  resuming from "
    lea rcx, [msg]
    call print_z
    say 13, 10
    add rsp, 40
    ret
.fresh:
    ; init=path: a new run that starts from another run's weights (fine-tuning).
    ; the weights only: adam starts over, and so do the step and the data
    lea rcx, [k_init]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .random
    mov [rsp+32], rax
    mov dword [ck_anyctx], 1    ; weights only, any ctx will do
    mov dword [ck_init], 1
    mov rcx, rax
    lea rdx, [hdr]
    call ck_load
    call tok_match
    xor ecx, ecx
    call tok_data
    call model_adam0
    say "  starting from the weights in "
    mov rcx, [rsp+32]
    call print_z
    say 13, 10
    jmp .seeded
.random:
    xor ecx, ecx
    call tok_data
    mov rcx, [seed]
    call model_init
.seeded:
    lea rcx, [rng]
    mov rdx, [seed]
    call rng_seed
    xor eax, eax
    mov [step], rax
    add rsp, 40
    ret

; what the run was given, a key=value line each, the file's before the command
; line's. goes on at rdi in msg, which gets written out whenever it's long
log_cfg:
    push rbx
    push rsi
    sub rsp, 40
    xor ebx, ebx
.line:
    mov ecx, ebx
    call cfg_line
    test rax, rax
    jz .done
    mov [rsp+32], rdx
    mov rsi, rax
    call log_z
    mov al, '='
    stosb
    mov rsi, [rsp+32]
    call log_z
    mov ax, 0x0a0d
    stosw
    inc ebx
    jmp .line
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rsi = text, onto msg at rdi. a line break inside a value turns into a space,
; or a prompt could write what looks like a step line
log_z:
    sub rsp, 40
.c:
    lea rax, [msg+8000]         ; plain's half starts at 8192
    cmp rdi, rax
    jb .room
    mov rcx, [logh]
    lea rdx, [msg]
    mov r8, rdi
    sub r8, rdx
    call file_write
    lea rdi, [msg]
.room:
    lodsb
    test al, al
    jz .done
    cmp al, ' '
    jae .put
    mov al, ' '
.put:
    stosb
    jmp .c
.done:
    add rsp, 40
    ret

plan:
    push rsi
    push rdi
    sub rsp, 40
    ; a resume with other tokens or batch would silently reshape the lr schedule
    cmp qword [step], 0
    je .sched
    cmp qword [resched], 0
    jne .sched
    mov rax, [hdr+CK_TOTAL]
    test rax, rax
    jz .sched
    cmp rax, [total]
    je .sched
    lea rcx, [e_sched]
    call fatal
.sched:
    call model_summary
    say "  run "
    mov rcx, [run]
    call print_z
    say ": "
    mov rcx, [total]
    call print_dec
    say " steps of "
    mov rcx, [tps]
    call pcount
    say " tokens ("
    mov rcx, [accum]
    call print_dec
    say " x "
    mov rcx, [mdl+MD_B]
    call print_dec
    say " x "
    mov rcx, [mdl+MD_T]
    call print_dec
    say "), "
    mov rcx, [total]
    imul rcx, [tps]
    call pcount
    say " tokens in all", 13, 10, "  lr "
    movsd xmm0, [lr]
    mov edx, 2
    call print_sci
    say ", warmup "
    mov rcx, [warmup]
    call print_dec
    cmp qword [linear], 0
    jne .lin
    say ", cosine down to "
    jmp .low
.lin:
    say ", flat, then linear over the last "
    call sched_down
    mov rcx, rax
    call print_dec
    say " steps down to "
.low:
    movsd xmm0, [lr]
    mulsd xmm0, [minlr]
    mov edx, 2
    call print_sci
    say ", wd "
    movsd xmm0, [opt+OP_WD]
    mov edx, 2
    call print_fixed
    say ", clip "
    movsd xmm0, [opt+OP_CLIP]
    mov edx, 2
    call print_fixed
    cmp dword [mdl_muon], 0
    je .adam
    say ", muon on the layers"
    call muon_says
.adam:
    cmp dword [mdl_tabs], 0
    je .notabs
    say ", E lr "
    movsd xmm0, [elr]
    cmp qword [has_elr], 0
    jne .pe
    movsd xmm0, [lr]
.pe:
    mov edx, 2
    call print_sci
    say ", U lr "
    movsd xmm0, [ulr]
    cmp qword [has_ulr], 0
    jne .pu
    movsd xmm0, [lr]
.pu:
    mov edx, 2
    call print_sci
.notabs:
    cmp dword [mdl_fp8l], 0
    je .nofl
    say ", fp8 logits"
.nofl:
    cmp dword [mdl_fast], 0
    jne .fast
    say ", naive kernels"
.fast:
    say 13, 10, "  data: "
    mov rcx, [ld_nfiles]
    call print_dec
    say " files, val "
    mov rcx, [valpath]
    call print_z
    say 13, 10, 13, 10
    ; the log gets a marker so resumed runs are easy to spot
    lea rdi, [msg]
    emit "start step="
    mov rcx, rdi
    mov rdx, [step]
    call fmt_dec
    mov rdi, rax
    emit 13, 10
    call log_cfg
    mov rcx, [logh]
    lea rdx, [msg]
    mov r8, rdi
    sub r8, rdx
    call file_write
    add rsp, 40
    pop rdi
    pop rsi
    ret

; the plan line's part about muon's settings, nothing when they're all off
muon_says:
    sub rsp, 40
    cmp dword [mn_ema], 0
    je .wd
    lea rcx, [s_ema]
    call print_z
.wd:
    cmp qword [mn_wd], 0
    je .caut
    lea rcx, [s_mwd]
    call print_z
    movsd xmm0, [mn_wd]
    mov edx, 4
    call print_fixed
.caut:
    cmp dword [mn_caut], 0
    je .end
    lea rcx, [s_caut]
    call print_z
.end:
    cmp dword [mn_wdend], 0
    je .lr
    lea rcx, [s_wdend]
    call print_z
.lr:
    cmp qword [mn_matlr], 0
    je .out
    lea rcx, [s_matlr]
    call print_z
    movsd xmm0, [mn_matlr]
    mov edx, 2
    call print_sci
.out:
    add rsp, 40
    ret

; gen mode: a few samples of the prompt from wherever the run got to, then exit.
; bin\train dev gen="Once upon a time" gen_count=5 temp=0.7
generate:
    push rbx
    sub rsp, 32
    call model_summary
    say "  samples at step "
    mov rcx, [step]
    call print_dec
    say ", temperature "
    movsd xmm0, [temp]
    mov edx, 2
    call print_fixed
    say ", top "
    mov rcx, [topk]
    call print_dec
    say 13, 10, 13, 10
    lea rcx, [k_gcount]
    mov edx, 3
    call cfg_int
    mov rbx, rax
.g:
    test rbx, rbx
    jz .done
    call sample
    lea rcx, [msg]
    mov rdx, rax
    call show
    dec rbx
    jmp .g
.done:
    call con_restore
    xor ecx, ecx
    call ExitProcess

; rcx = count, like 131K
pcount:
    sub rsp, 72
    mov rdx, rcx
    lea rcx, [rsp+32]
    call fmt_count
    lea rcx, [rsp+32]
    mov rdx, rax
    sub rdx, rcx
    call print
    add rsp, 72
    ret

; ---- the loop
trainloop:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48
    ; no sleeping while we train (ES_CONTINUOUS | ES_SYSTEM_REQUIRED), until we exit
    mov ecx, 0x80000001
    call SetThreadExecutionState
    mov rax, [total]
    mov [stats+PS_TOTAL], rax
    call gpu_meminfo
    mov [stats+PS_VRAMTOT], rdx
    sub rdx, rax
    mov [stats+PS_VRAM], rdx
    lea rcx, [stats]
    call prog_begin
    call time_now
    mov [lastsave], rax
    mov [start_t], rax
    call session_limit
    mov rax, [step]
    mov [nrep], rax
    mov ecx, eax
    and ecx, 1
    call fill
.next:
    mov r12, [step]
    cmp r12, [total]
    jae .done
    mov ebx, r12d
    and ebx, 1
    ; step k: its tokens up, all its kernels queued, its numbers on their way back
    mov rcx, [dstep]
    lea rdx, [hstep]
    mov rdx, [rdx+rbx*8]
    mov r8, [mbsz]
    imul r8, [accum]
    xor r9d, r9d
    CU cuMemcpyHtoDAsync
    mov ecx, ebx
    mov rdx, r12
    call launch
    lea rax, [r12+1]
    mov [step], rax
    ; the step before is finished or close to it
    mov rcx, [nrep]
    cmp rcx, r12
    jae .check
    call report
    inc qword [nrep]
.check:
    xor ecx, ecx
    call saved
    ; does anything need this step to be finished? r13: 1 val, 2 save, 4 stop
    xor r13d, r13d
    mov rax, [step]
    cmp rax, [total]
    jne .nlast
    or r13d, 3
.nlast:
    mov rcx, [valev]            ; 0 = never (the last step still validates)
    test rcx, rcx
    jz .nval
    xor edx, edx
    div rcx
    test rdx, rdx
    jnz .nval
    or r13d, 1
.nval:
    mov rax, [step]
    mov rcx, [saveev]           ; 0 = only the timed saves
    test rcx, rcx
    jz .nsave
    xor edx, edx
    div rcx
    test rdx, rdx
    jnz .nsave
    or r13d, 2
.nsave:
    cmp qword [savemin], 0
    je .ntime
    mov rcx, [lastsave]
    call time_since
    cvtsi2sd xmm1, qword [savemin]
    mulsd xmm1, [c_60]
    comisd xmm0, xmm1
    jb .ntime
    or r13d, 2
.ntime:
    mov rax, [stopat]           ; 0 = off. at or past it, so a resume beyond it stops too
    test rax, rax
    jz .nstopat
    cmp [step], rax
    jb .nstopat
    or r13d, 6
.nstopat:
    cmp dword [stop_flag], 0
    je .nctrl
    or r13d, 6
.nctrl:
    movsd xmm0, [limit]
    xorpd xmm1, xmm1
    comisd xmm0, xmm1
    jbe .nhours
    mov rcx, [start_t]
    call time_since
    comisd xmm0, [limit]
    jb .nhours
    or r13d, 6
.nhours:
    cmp qword [lctx], 0
    je .nphase
    cmp dword [inlong], 0
    jne .nphase
    mov rax, [step]
    cmp rax, [lstep]
    jb .nphase
    cmp rax, [total]
    jae .nphase
    mov dword [atswitch], 1
    ; save and start again at the new ctx right away, unless this session is ending
    ; anyway. a restart just past until= would run another 24 hours
    test r13d, 4
    jnz .nphase
    or r13d, 6
    movsd xmm0, [limit]
    xorpd xmm1, xmm1
    comisd xmm0, xmm1
    jbe .swap
    mov rcx, [start_t]
    call time_since
    addsd xmm0, [c_300]         ; 5 minutes or less left: the next session can do it
    comisd xmm0, [limit]
    jae .nphase
.swap:
    mov dword [switch], 1
.nphase:
    test r13d, r13d
    jz .fill
    ; the val pass goes first, so this step's log line has its number
    test r13d, 1
    jz .rep
    call val_loss
.rep:
    mov rcx, r12
    call report
    lea rax, [r12+1]
    mov [nrep], rax
    test r13d, 1
    jz .nv
    call validate
.nv:
    test r13d, 2
    jz .ns
    call save
    cmp dword [atswitch], 0
    je .ns
    mov ecx, 1
    call saved                  ; the file has to be there to copy
    call keep_short             ; pruning would drop it within the hour
.ns:
    test r13d, 4
    jnz .stopped
.fill:
    mov rax, [step]
    cmp rax, [total]
    jae .next
    mov ecx, eax
    and ecx, 1
    call fill
    jmp .next
.done:
    mov ecx, 1
    call saved
    lea rcx, [stats]
    call prog_end
    say "  finished: "
    mov rcx, [total]
    call print_dec
    say " steps, final val loss "
    movsd xmm0, [stats+PS_VLOSS]
    mov edx, 4
    call print_fixed
    say 13, 10
    add rsp, 48
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.stopped:
    mov ecx, 1
    call saved
    lea rcx, [stats]
    call prog_end
    say "  stopped after step "
    mov rcx, [step]
    call print_dec
    say ", run it again to carry on", 13, 10
    cmp dword [switch], 0
    je .bye
    say "  the next steps are at ctx "
    mov rcx, [lctx]
    call print_dec
    say ", run it again", 13, 10
.bye:
    mov rcx, [logh]
    call file_close
    call con_restore
    mov ecx, 2
    cmp dword [switch], 0
    je .code
    cmp dword [stop_flag], 0    ; ctrl+c while it was saving
    jne .code
    mov ecx, 5                  ; start again to change ctx (3 is the crash handler's)
.code:
    call ExitProcess

; ecx = buffer. the next step's micro-batches from the loader, each sorted by
; token for the embedding backward, and how many targets they hold
fill:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov ebx, ecx
    lea rsi, [hstep]
    mov rsi, [rsi+rbx*8]
    xor edi, edi                ; micro-batch
    xor r12d, r12d              ; targets
.mb:
    cmp rdi, [accum]
    jae .done
    mov rcx, rsi
    mov rdx, [mdl+MD_B]
    mov r8, [mdl+MD_T]
    call ld_rows
    mov rcx, rsi
    mov rdx, [mdl+MD_B]
    mov r8, [mdl+MD_T]
    mov r9, rsi
    add r9, [tokb]
    call model_sort
    mov rcx, rbx
    shl rcx, 13                 ; * MAXACC * 8
    lea rdx, [nus]
    add rdx, rcx
    mov [rdx+rdi*8], rax
    cmp dword [mdl_pick], 0
    je .rows
    xor eax, eax                ; plain text: every row is a target
    xor edx, edx
    cmp qword [ld_chat], 0
    je .pick
    mov rcx, rsi
    mov rdx, [mdl+MD_B]
    mov r8, [mdl+MD_T]
    mov r9, rsi
    add r9, [rowsoff]
    call model_rows
.pick:
    mov rcx, rbx
    shl rcx, 13
    lea r8, [mbnc]
    add r8, rcx
    mov [r8+rdi*8], rax
    lea r8, [mbnk]
    add r8, rcx
    mov [r8+rdi*8], rdx
.rows:
    ; targets: every token, or with chat data just the MASKBIT ones (the first
    ; token of a row is never a target)
    cmp qword [ld_chat], 0
    jne .chat
    add r12, [mdl+MD_M]
    jmp .nmb
.chat:
    mov rcx, [mdl+MD_B]
    mov rdx, rsi
.row:
    mov r8, [mdl+MD_T]
    lea r9, [rdx+2]
.t:
    test word [r9], MASKBIT
    jz .nt
    inc r12
.nt:
    add r9, 2
    dec r8
    jnz .t
    mov rdx, r9
    dec rcx
    jnz .row
.nmb:
    add rsi, [mbsz]
    inc rdi
    jmp .mb
.done:
    lea rax, [tgt]
    mov [rax+rbx*8], r12
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = buffer, rdx = step index k. every kernel of the step, then the loss and
; grad norm copied back into pinned memory behind them, and an event to wait on
launch:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov ebx, ecx
    mov r12, rdx
    call model_zero
    ; 1/targets, so the loss is a mean over the whole step
    lea rax, [tgt]
    mov rax, [rax+rbx*8]
    cvtsi2sd xmm1, rax
    movsd xmm0, [c_one]
    divsd xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    movd [mb+MB_SCALE], xmm0
    mov eax, [ld_chat]
    mov [mb+MB_FLAGS], eax
    mov rax, [mdl+MD_B]
    mov [mb+MB_B], rax
    mov rax, [mdl+MD_T]
    mov [mb+MB_T], rax
    mov rsi, [dstep]
    xor edi, edi
.mb:
    cmp rdi, [accum]
    jae .opt
    mov [mb+MB_TOK], rsi
    mov rax, rsi
    add rax, [tokb]
    mov [mb+MB_POS], rax
    mov rcx, [mdl+MD_M]
    lea rax, [rax+rcx*4]
    mov [mb+MB_UTOK], rax
    lea rax, [rax+rcx*4]
    mov [mb+MB_UST], rax
    mov rcx, rbx
    shl rcx, 13
    lea rdx, [nus]
    add rdx, rcx
    mov rax, [rdx+rdi*8]
    mov [mb+MB_NU], rax
    cmp dword [mdl_pick], 0
    je .go
    lea rdx, [mbnc]
    add rdx, rcx
    mov rax, [rdx+rdi*8]
    mov [mb+MB_NC], rax
    lea rdx, [mbnk]
    add rdx, rcx
    mov rax, [rdx+rdi*8]
    mov [mb+MB_NK], rax
    mov rax, rsi
    add rax, [rowsoff]
    mov [mb+MB_MAP], rax
    add rax, [rowsctok]
    mov [mb+MB_CTOK], rax
.go:
    lea rcx, [mb]
    mov edx, FW_GRAD
    call model_fwd
    lea rcx, [mb]
    call model_bwd
    add rsi, [mbsz]
    inc rdi
    jmp .mb
.opt:
    mov rcx, r12
    call lrmul
    movsd [mn_mult], xmm0
    mov rcx, r12
    call lrat
    movsd [opt+OP_LR], xmm0
    cmp dword [mdl_tabs], 0
    je .step
    call table_rates
.step:
    lea rcx, [opt]
    lea rdx, [r12+1]
    call model_step
    lea rcx, [hstats]
    mov rcx, [rcx+rbx*8]
    mov rdx, [d_loss]
    mov r8, [mdl+MD_M]
    shl r8, 2
    xor r9d, r9d
    CU cuMemcpyDtoHAsync
    lea rcx, [hstats]
    mov rcx, [rcx+rbx*8]
    mov rax, [mdl+MD_M]
    lea rcx, [rcx+rax*4]
    mov rdx, [d_gn]
    mov r8d, 4
    xor r9d, r9d
    CU cuMemcpyDtoHAsync
    lea rcx, [ev]
    mov rcx, [rcx+rbx*8]
    xor edx, edx
    CU cuEventRecord
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; the seconds this session may run: hours=, or until the clock reads until=hhmm
session_limit:
    sub rsp, 40
    movsd xmm0, [hours]
    mulsd xmm0, [c_3600]
    movsd [limit], xmm0
    mov rax, [until]
    cmp rax, 2400
    jae .done
    lea rcx, [local]
    call GetLocalTime
    mov rax, [until]
    xor edx, edx
    mov ecx, 100
    div rcx
    imul rax, rax, 60
    add rax, rdx                ; the target, minutes after midnight
    movzx ecx, word [local+8]
    imul ecx, ecx, 60
    movzx edx, word [local+10]
    add ecx, edx
    sub eax, ecx
    jg .fwd
    add eax, 24 * 60
.fwd:
    imul eax, eax, 60
    movzx ecx, word [local+12]
    sub eax, ecx
    cvtsi2sd xmm0, eax
    movsd xmm1, [limit]
    xorpd xmm2, xmm2
    comisd xmm1, xmm2
    jbe .set
    minsd xmm0, xmm1
.set:
    movsd [limit], xmm0
.done:
    add rsp, 40
    ret

; rcx = step index k, whose numbers were queued by launch. waits for them, updates
; the bar, and every log_every steps writes a log line
report:
    push rbx
    push rsi
    push r12
    sub rsp, 32
    mov r12, rcx
    mov ebx, ecx
    and ebx, 1
    lea rcx, [ev]
    mov rcx, [rcx+rbx*8]
    CU cuEventSynchronize
    lea rax, [tgt]              ; 0 / 0 otherwise, say what it really was
    cmp qword [rax+rbx*8], 0
    je .none
    lea rsi, [hstats]
    mov rsi, [rsi+rbx*8]
    xorpd xmm0, xmm0
    xor ecx, ecx
.s:
    cmp rcx, [mdl+MD_M]
    jae .sd
    cvtss2sd xmm1, [rsi+rcx*4]
    addsd xmm0, xmm1
    inc rcx
    jmp .s
.sd:
    lea rax, [tgt]
    cvtsi2sd xmm1, qword [rax+rbx*8]
    divsd xmm0, xmm1
    movsd [stats+PS_LOSS], xmm0
    cvtss2sd xmm0, [rsi+rcx*4]
    sqrtsd xmm0, xmm0
    movsd [stats+PS_GNORM], xmm0
    ; nan or inf: the weights are going or gone. stop before a save can push the
    ; good checkpoints out
    mov rcx, 0x7ff0000000000000
    mov rax, [stats+PS_LOSS]
    and rax, rcx
    cmp rax, rcx
    je .bad
    mov rax, [stats+PS_GNORM]
    and rax, rcx
    cmp rax, rcx
    je .bad
    mov rcx, r12
    call lrat
    movsd [stats+PS_LR], xmm0
    lea rax, [r12+1]
    mov [stats+PS_STEP], rax
    imul rax, [tps]
    mov [stats+PS_SEEN], rax
    ; speed over this session
    mov rcx, [stats+PS_T0]
    call time_since
    lea rax, [r12+1]
    sub rax, [stats+PS_STEP0]
    imul rax, [tps]
    cvtsi2sd xmm1, rax
    divsd xmm1, xmm0
    movsd [stats+PS_TOKS], xmm1
    mulsd xmm1, [mdl+MD_FLOPS]
    divsd xmm1, [c_1e12]
    movsd [stats+PS_TFLOPS], xmm1
    call gpu_meminfo
    sub rdx, rax
    mov [stats+PS_VRAM], rdx
    lea rcx, [stats]
    xor edx, edx
    call prog_draw
    lea rax, [r12+1]
    mov rcx, [logev]            ; 0 = no lines in the log
    test rcx, rcx
    jz .done
    xor edx, edx
    div rcx
    test rdx, rdx
    jnz .done
    mov rcx, [stats+PS_T0]      ; the bar only keeps this fresh when it draws
    call time_since
    addsd xmm0, [stats+PS_ELAPSED0]
    movsd [stats+PS_ELAPSED], xmm0
    lea rcx, [stats]
    mov rdx, [logh]
    call prog_line
    cmp dword [con_tty], 0
    jne .done
    lea rcx, [stats]            ; no bar when redirected, so print the line
    mov rdx, [con_out]
    call prog_line
.done:
    add rsp, 32
    pop r12
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [s_nan]
    lea rdx, [r12+1]
    call diverged
.none:
    lea rcx, [s_notgt]
    lea rdx, [r12+1]
    call diverged

; rcx = what happened, rdx = the step. into the log and out with exit code 6
diverged:
    and rsp, -16
    sub rsp, 32
    mov rbx, rdx
    mov rsi, rcx
    mov ecx, 1
    call saved                  ; a background save still has to land (or be refused)
    lea rdi, [msg+2048]
.s:
    movsb
    cmp byte [rsi], 0
    jne .s
    mov rcx, rdi
    mov rdx, rbx
    call fmt_dec
    mov rdi, rax
    ; not "nothing saved": a background save may have landed just above
    cmp qword [good], 0
    je .nogood
    lea rsi, [s_good]
.g:
    movsb
    cmp byte [rsi], 0
    jne .g
    mov rcx, rdi
    mov rdx, [good]
    call fmt_dec
    mov rdi, rax
    jmp .nl
.nogood:
    lea rsi, [s_nogood]
.n:
    movsb
    cmp byte [rsi], 0
    jne .n
.nl:
    emit 13, 10
    lea rcx, [msg+2048]
    mov rdx, rdi
    call note
    lea rcx, [stats]
    call prog_end
    mov rcx, [logh]
    call file_close
    call con_restore
    mov ecx, 6
    call ExitProcess

; rcx = text, rdx = end. a copy without the color codes (ESC [ ... letter) goes to
; msg+8192, rax = its end
plain:
    lea rax, [msg+8192]
    lea r9, [msg+16384]
.c:
    cmp rcx, rdx
    jae .done
    mov r8b, [rcx]
    inc rcx
    cmp r8b, 27
    jne .keep
.esc:
    cmp rcx, rdx
    jae .done
    mov r8b, [rcx]
    inc rcx
    or r8b, 0x20
    cmp r8b, 'a'
    jb .esc
    cmp r8b, 'z'
    ja .esc
    jmp .c
.keep:
    cmp rax, r9
    jae .done
    mov [rax], r8b
    inc rax
    jmp .c
.done:
    ret

; rcx = text, rdx = end. to the console as is, or plain when redirected
show:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    mov rsi, rdx
    cmp dword [con_tty], 0
    jne .print
    call plain
    lea rbx, [msg+8192]
    mov rsi, rax
.print:
    mov rcx, rbx
    mov rdx, rsi
    sub rdx, rbx
    call print
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = text, rdx = end. above the bar and into the log. the colors only go to a
; real console, the log and redirected output get the plain text
note:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov rsi, rdx
    call plain
    mov rdi, rax
    cmp dword [con_tty], 0
    je .redir
    lea rcx, [stats]
    mov rdx, rbx
    mov r8, rsi
    sub r8, rbx
    call prog_msg
    jmp .log
.redir:
    lea rcx, [stats]
    lea rdx, [msg+8192]
    mov r8, rdi
    sub r8, rdx
    call prog_msg
.log:
    mov rcx, [logh]
    lea rdx, [msg+8192]
    mov r8, rdi
    sub r8, rdx
    call file_write
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; the mean loss over the fixed val rows, into stats. d_loss keeps the sums by
; position in the micro-batch
val_loss:
    push rbx
    push rsi
    sub rsp, 40
    mov rcx, [d_loss]
    xor edx, edx
    mov r8, [mdl+MD_M]
    CU cuMemsetD32
    mov rax, [vrows]
    mov [mb+MB_B], rax
    mov rax, [vctx]
    mov [mb+MB_T], rax
    mov eax, [valchat]
    mov [mb+MB_FLAGS], eax
    mov rsi, [dval]
    xor ebx, ebx
.b:
    cmp rbx, [valb]
    jae .sum
    mov [mb+MB_TOK], rsi
    lea rcx, [mb]
    mov edx, FW_LOSS
    call model_fwd
    mov rax, [vctx]
    inc rax
    imul rax, [vrows]
    lea rsi, [rsi+rax*2]
    inc rbx
    jmp .b
.sum:
    call model_loss
    cvtsi2sd xmm1, qword [valtgt]
    divsd xmm0, xmm1
    movsd [stats+PS_VLOSS], xmm0
    add rsp, 40
    pop rsi
    pop rbx
    ret

; eval=1: just the val loss of the loaded weights, for plain text also by position
; in the row
evaluate:
    sub rsp, 40
    call model_summary
    call val_loss
    say "  val "
    movsd xmm0, [stats+PS_VLOSS]
    mov edx, 4
    call print_fixed
    say " over "
    mov rcx, [valtgt]
    call print_dec
    say " targets, rows of "
    mov rcx, [vctx]
    call print_dec
    say 13, 10
    cmp qword [valchat], 0
    jne .out
    call by_position
.out:
    call con_restore
    xor ecx, ecx
    call ExitProcess

; val loss bucketed by position in the row, to see whether late positions learn
by_position:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48
    mov rcx, [mdl+MD_M]
    shl rcx, 2
    call mem_alloc
    mov rsi, rax
    mov rcx, rax
    mov rdx, [d_loss]
    mov r8, [mdl+MD_M]
    shl r8, 2
    call gpu_down
    lea rdi, [edges]
.bucket:
    mov r12, [rdi]              ; [r12, r13)
    mov r13, [rdi+8]
    cmp r12, [vctx]
    jae .done
    cmp r13, [vctx]
    cmova r13, [vctx]
    xorpd xmm0, xmm0
    xor ebx, ebx                ; positions summed
    xor ecx, ecx                ; row in the micro-batch
.r:
    cmp rcx, [vrows]
    jae .show
    mov rax, rcx
    imul rax, [vctx]
    mov rdx, r12
.p:
    cmp rdx, r13
    jae .nr
    lea r8, [rax+rdx]
    cvtss2sd xmm1, [rsi+r8*4]
    addsd xmm0, xmm1
    inc rbx
    inc rdx
    jmp .p
.nr:
    inc rcx
    jmp .r
.show:
    imul rbx, [valb]
    cvtsi2sd xmm1, rbx
    divsd xmm0, xmm1
    movsd [rsp+32], xmm0
    say "    positions "
    mov rcx, r12
    call print_dec
    say "-"
    lea rcx, [r13-1]
    call print_dec
    say ": "
    movsd xmm0, [rsp+32]
    mov edx, 4
    call print_fixed
    say 13, 10
    add rdi, 8
    jmp .bucket
.done:
    mov rcx, rsi
    call mem_free
    add rsp, 48
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; the val loss val_loss just left, then a sample
validate:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    lea rdi, [msg]
    emit "  ", 27, "[36mval ", 27, "[0m"
    mov rcx, rdi
    movsd xmm1, [stats+PS_VLOSS]
    mov r8d, 4
    call fmt_fixed
    mov rdi, rax
    emit " at step "
    mov rcx, rdi
    mov rdx, [step]
    call fmt_dec
    mov rdi, rax
    emit 13, 10
    lea rcx, [msg]
    mov rdx, rdi
    call note
    call sample
    lea rcx, [msg]
    mov rdx, rax
    call note
    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret

; a short continuation of the prompt, top-k sampling at temperature temp. the text
; goes to msg, rax = its end
sample:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    ; past the context the rope table runs out (tiny is 128)
    mov rax, [mdl+MD_T]
    cmp rax, SAMPT
    jbe .t
    mov eax, SAMPT
.t:
    mov [sampt], rax
    lea rdi, [seq]
    xor eax, eax
    mov ecx, SAMPT + 8
    rep stosw
    mov word [seq], TOK_BOS
    mov rsi, [prompt]
    mov rdx, rsi
.len:
    cmp byte [rdx], 0
    je .enc
    inc rdx
    jmp .len
.enc:
    sub rdx, rsi
    cmp rdx, SAMPT / 2
    jbe .encode
    mov edx, SAMPT / 2
.encode:
    mov r8, rdx
    mov rcx, [tctx]
    mov rdx, rsi
    cmp qword [ld_chat], 0
    jne .chat
    lea r9, [seq+2]
    call tok_encode
    lea r12, [rax+1]            ; tokens so far
    jmp .ready
.chat:
    ; a chat model gets it as a user turn: <|bos|><|user|> prompt <|end|><|assistant|>
    mov word [seq+2], TOK_USER
    lea r9, [seq+4]
    call tok_encode
    lea r12, [rax+2]
    lea rcx, [seq]
    mov word [rcx+r12*2], TOK_END
    mov word [rcx+r12*2+2], TOK_ASSIST
    add r12, 2
.ready:
    mov r13, r12                ; where the prompt ends
    xor ebx, ebx
.gen:
    cmp rbx, [slen]
    jae .show
    cmp r12, [sampt]
    jae .show
    mov rcx, [dsamp]
    lea rdx, [seq]
    mov r8d, (SAMPT + 1) * 2
    call gpu_up
    mov rax, [dsamp]
    mov [mb+MB_TOK], rax
    mov qword [mb+MB_B], 1
    mov rax, [sampt]
    mov [mb+MB_T], rax
    lea rcx, [mb]
    mov edx, FW_LOGITS
    call model_fwd
    mov rcx, [hlog]
    mov rdx, r12
    dec rdx
    imul rdx, [mdl+MD_V]
    shl rdx, 2
    add rdx, [d_logits]
    mov r8, [mdl+MD_V]
    shl r8, 2
    call gpu_down
    call pick
    cmp eax, SPECIAL0
    jae .show                   ; end of the document
    lea rcx, [seq]
    mov [rcx+r12*2], ax
    inc r12
    inc rbx
    jmp .gen
.show:
    ; "  prompt continuation", or for chat "  > prompt" and the reply on the next
    ; line. control characters come out as spaces
    lea rdi, [msg]
    emit "  ", 27, "[90m"
    mov ecx, 1                  ; where the prompt starts
    lea rdx, [r13-1]
    cmp qword [ld_chat], 0
    je .ps
    emit "> "
    mov ecx, 2
    lea rdx, [r13-4]
.ps:
    lea rax, [seq]
    lea rcx, [rax+rcx*2]
    mov r8, rdi
    call tok_decode
    add rdi, rax
    emit 27, "[0m"
    cmp qword [ld_chat], 0
    je .reply
    emit 13, 10, "  "
.reply:
    lea rcx, [seq]
    lea rcx, [rcx+r13*2]
    mov rdx, r12
    sub rdx, r13
    mov r8, rdi
    call tok_decode
    lea rcx, [rdi+rax]
.clean:
    cmp rdi, rcx                ; (only the reply: an esc in it would be a vt sequence)
    jae .end
    cmp byte [rdi], 32
    jae .ok
    mov byte [rdi], ' '
.ok:
    inc rdi
    jmp .clean
.end:
    emit 13, 10
    mov rax, rdi
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; logits in hlog. eax = the sampled token: keep the top_k, softmax them at
; temperature temp, draw one
pick:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 56
    mov rsi, [hlog]
    xor ebx, ebx                ; how many kept
    xor ecx, ecx
.v:
    cmp rcx, [mdl+MD_V]
    jae .kept
    cvtss2sd xmm0, [rsi+rcx*4]
    ; full and not better than the last one: skip
    cmp rbx, [topk]
    jb .ins
    lea rax, [topv]
    comisd xmm0, [rax+rbx*8-8]
    jbe .nv
    dec rbx
.ins:
    ; insertion from the end, descending
    mov rdx, rbx
.sh:
    test rdx, rdx
    jz .put
    lea rax, [topv]
    comisd xmm0, [rax+rdx*8-8]
    jbe .put
    movsd xmm1, [rax+rdx*8-8]
    movsd [rax+rdx*8], xmm1
    lea rax, [topi]
    mov r8, [rax+rdx*8-8]
    mov [rax+rdx*8], r8
    dec rdx
    jmp .sh
.put:
    lea rax, [topv]
    movsd [rax+rdx*8], xmm0
    lea rax, [topi]
    mov [rax+rdx*8], rcx
    inc rbx
.nv:
    inc rcx
    jmp .v
.kept:
    ; p_i = exp((v_i - v_0) / temp), in place. v_0 gets a copy first: the loop
    ; overwrites topv[0] on its first pass (that was a real bug, every sample so
    ; far avoided the model's top choice)
    xorpd xmm0, xmm0
    movsd [rsp+32], xmm0        ; sum
    movsd xmm0, [topv]
    movsd [rsp+40], xmm0        ; the max
    xor edi, edi
.p:
    cmp rdi, rbx
    jae .draw
    lea rax, [topv]
    movsd xmm0, [rax+rdi*8]
    subsd xmm0, [rsp+40]
    divsd xmm0, [temp]
    call math_exp
    lea rax, [topv]
    movsd [rax+rdi*8], xmm0
    addsd xmm0, [rsp+32]
    movsd [rsp+32], xmm0
    inc rdi
    jmp .p
.draw:
    lea rcx, [rng]
    call rng_float
    mulsd xmm0, [rsp+32]
    xor edi, edi
    lea rax, [topv]
.w:
    lea rcx, [rdi+1]
    cmp rcx, rbx
    jae .got                    ; last one takes whatever rounding left over
    subsd xmm0, [rax+rdi*8]
    xorpd xmm1, xmm1
    comisd xmm0, xmm1
    jb .got
    inc rdi
    jmp .w
.got:
    lea rax, [topi]
    mov rax, [rax+rdi*8]
    add rsp, 56
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; checkpoint of where we are now (step steps done, the loader at the next one)
save:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    mov ecx, 1                  ; one at a time
    call saved
    lea rdi, [hdr]
    xor eax, eax
    mov ecx, CK_SIZE / 8
    rep stosq
    mov rax, CK_MAGIC_V
    mov [hdr+CK_MAGIC], rax
    mov rax, [mdl+MD_L]
    mov [hdr+CK_L], rax
    mov rax, [mdl+MD_D]
    mov [hdr+CK_D], rax
    mov rax, [mdl+MD_H]
    mov [hdr+CK_H], rax
    mov rax, [mdl+MD_KVH]
    mov [hdr+CK_KVH], rax
    mov rax, [mdl+MD_F]
    mov [hdr+CK_F], rax
    mov rax, [mdl+MD_V]
    mov [hdr+CK_V], rax
    mov rax, [mdl+MD_T]
    mov [hdr+CK_T], rax
    mov rax, [mdl+MD_NP]
    mov [hdr+CK_NP], rax
    mov rax, [step]
    mov [hdr+CK_STEP], rax
    imul rax, [tps]
    mov [hdr+CK_SEEN], rax
    mov rax, [ld_file]
    mov [hdr+CK_FILE], rax
    mov rax, [ld_off]
    mov [hdr+CK_OFF], rax
    mov rcx, [stats+PS_T0]
    call time_since
    addsd xmm0, [stats+PS_ELAPSED0]
    movsd [hdr+CK_ELAPSED], xmm0
    mov rax, [stats+PS_VLOSS]
    mov [hdr+CK_VLOSS], rax
    movdqu xmm0, [rng]
    movdqu [hdr+CK_RNG], xmm0
    movdqu xmm0, [rng+16]
    movdqu [hdr+CK_RNG+16], xmm0
    mov rax, [total]
    mov [hdr+CK_TOTAL], rax
    mov eax, [mdl_muon]
    mov [hdr+CK_MUON], rax
    xor eax, eax
    cmp dword [mdl_muon], 0
    je .form
    mov eax, [mn_ema]
.form:
    mov [hdr+CK_MUONEMA], rax
    mov rax, [ld_hash]
    mov [hdr+CK_TOKHASH], rax
    mov rax, [mdl+MD_UNTIED]
    mov [hdr+CK_UNTIED], rax
    mov rax, [mdl+MD_ENORM]
    mov [hdr+CK_ENORM], rax
    ; checkpoints\run\step_00001234.ckpt
    lea rcx, [msg]
    lea rdx, [ckpath]
    call fmt_str
    mov rcx, rax
    lea rdx, [s_step]
    call fmt_str
    mov rcx, rax
    mov rdx, [step]
    mov r8d, 8
    call fmt_dec0
    mov rcx, rax
    lea rdx, [s_ckext]
    call fmt_str
    mov byte [rax], 0
    cmp qword [savebg], 0
    je .fg
    mov rax, [step]
    mov [bgstep], rax
    mov rax, [keep]
    mov [rsp+32], rax
    lea rcx, [hdr]
    lea rdx, [msg]
    lea r8, [cktmp]
    lea r9, [ckpat]
    call ck_start
    jmp .timed
.fg:
    call time_now
    mov rbx, rax
    lea rcx, [hdr]
    lea rdx, [msg]
    lea r8, [cktmp]
    call ck_save
    test eax, eax
    jnz .written
    lea rcx, [s_badw]
    mov rdx, [step]
    call diverged
.written:
    mov rax, [step]
    mov [good], rax
    mov rdx, [keep]
    test rdx, rdx               ; keep=0 keeps them all (prune would take the new one too)
    jz .kept
    lea rcx, [ckpat]
    call ck_prune
.kept:
    lea rdi, [msg+2048]
    emit "  ", 27, "[90msaved step "
    mov rcx, rdi
    mov rdx, [step]
    call fmt_dec
    mov rdi, rax
    emit " ("
    mov rcx, rbx
    call time_since
    movapd xmm1, xmm0
    mov rcx, rdi
    mov r8d, 1
    call fmt_fixed
    mov rdi, rax
    emit " s)", 27, "[0m", 13, 10
    lea rcx, [msg+2048]
    mov rdx, rdi
    call note
.timed:
    call time_now
    mov [lastsave], rax
    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = 1: wait for a background save, 0: only look. says so when one has landed
saved:
    push rsi
    push rdi
    sub rsp, 40
    cmp qword [savebg], 0
    je .out
    call ck_wait
    test eax, eax
    jz .out
    cmp eax, 2
    jne .landed
    lea rcx, [s_badw]           ; the writer found a nan, like ck_save
    mov rdx, [bgstep]
    call diverged
.landed:
    mov rax, [bgstep]
    mov [good], rax
    lea rdi, [msg+2048]
    emit "  ", 27, "[90msaved step "
    mov rcx, rdi
    mov rdx, [bgstep]
    call fmt_dec
    mov rdi, rax
    emit " ("
    mov rcx, rdi
    movsd xmm1, [ck_secs]
    mov r8d, 1
    call fmt_fixed
    mov rdi, rax
    emit " s, in the background)", 27, "[0m", 13, 10
    lea rcx, [msg+2048]
    mov rdx, rdi
    call note
.out:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; the checkpoint just saved (its path still in msg) -> <run>\before_long.ckpt, so
; there's a way back if the long ctx part goes wrong. copied through the temp name, so
; a kill halfway can't leave half a file under the real one
keep_short:
    push rsi
    push rdi
    sub rsp, 40
    lea rcx, [keeppath]
    lea rdx, [ckpath]
    call fmt_str
    mov rcx, rax
    lea rdx, [s_before]
    call fmt_str
    mov byte [rax], 0
    lea rcx, [msg]
    lea rdx, [cktmp]
    call file_copy
    test eax, eax
    jz .bad
    lea rcx, [cktmp]
    lea rdx, [keeppath]
    call file_replace
    test eax, eax
    jnz .out
.bad:
    lea rdi, [msg+2048]
    emit "  couldn't copy the checkpoint to before_long.ckpt", 13, 10
    lea rcx, [msg+2048]
    mov rdx, rdi
    call note                   ; above the bar and into the log
.out:
    add rsp, 40
    pop rdi
    pop rsi
    ret
