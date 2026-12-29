; chatpack out.tok in.tok [in.tok*3 ...] [+in.tok ...] [~in.tok ...] [^in.tok ...]
;          [ctx=1024] [seed=1] [maxreply=0] [noempty=0] [cut=0]
; chat .tok files -> one file for fine-tuning. the conversations (each input
; repeated *N times) get shuffled and packed into blocks of exactly ctx tokens:
; every block starts at a conversation and none crosses into the next block, the
; leftover room is <|bos|> padding that's never a target. the trainer reads rows
; of ctx+1 tokens with a stride of ctx, so each row is one block, and no row
; starts in the middle of a conversation. longer conversations keep as many whole
; turns as fit (so every reply the model learns from ends in <|end|>), and ones
; whose first reply alone doesn't fit are left out.
; +in.tok: its conversations only ever go first in a block, with nothing before
; them. for small sets repeated many times (the identity set): packed together,
; a conversation can see its twins earlier in the block and the model learns to
; copy the answer from there instead of knowing it
; ~in.tok: its conversations get joined, 1 to 8 in a row behind one <|bos|> (as
; many as fit), so chats run long and change subject. the ones with a system
; message stay on their own, it'd keep applying to whatever came after
; ^in.tok: like ~ but only ever first in a chat (greetings)
; maxreply=N: replies over N tokens aren't targets. if the conversation has
; other replies they stay in it as context, if not there's nothing left to learn
; from and the whole conversation is left out. the report counts both
; noempty=1: an empty reply goes, along with the user turn it answers
; cut=N: replies of N tokens or more that stop mid sentence (they come that way
; from the source) aren't targets, so the model doesn't learn to stop there. same
; rule as maxreply: context if something else in the conversation is a target,
; otherwise the conversation goes with it, which on single reply sets is most of
; them. see cutoff for what counts
; uses: tokenizer\tok tokenizer\pretok
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"

extern ExitProcess

MAXIN  equ 64
MAXCV  equ 16 << 20             ; conversations, repeats included (generated sets can be millions)
WINDOW equ 1024                  ; how far ahead to look for one that fits
CHUNK  equ 32 << 20             ; output buffer
TAIL   equ 4096                  ; a reply's last bytes, for cut=

; a conversation: pointer to its tokens, token count (bit 62: goes first in a block)
CV_PTR equ 0
CV_LEN equ 8
FIRST  equ 1 << 62
GREET  equ 1 << 61              ; pool entry that has to start its chat
JOIN   equ 8                    ; most conversations in one chat
LOOK   equ 256                  ; how far join looks for one that still fits

section .rdata
k_ctx    db "ctx", 0
k_known  db "ctx", 0, "seed", 0, "maxreply", 0, "noempty", 0, "cut", 0, 0
e_unknown db "error: unknown option: ", 0
k_seed   db "seed", 0
k_maxr   db "maxreply", 0
k_noemp  db "noempty", 0
k_cut    db "cut", 0
d_tok    db "datasets\tokenizer.bin", 0
e_tok    db "cut= needs datasets\tokenizer.bin, the one the inputs were made with", 0
s_open   db ",:([{-/&"
s_close  db '"', "')]*"
s_http   db "http:"
s_https  db "https:"
s_www    db "www."
e_usage  db "usage: chatpack out.tok in.tok [in.tok*N ...] [+in.tok ...] [~in.tok ...] [^in.tok ...] [ctx=1024] [seed=1] [maxreply=0] [noempty=0] [cut=0]", 0
e_open   db "can't map ", 0
e_chat   db "not a chat .tok file: ", 0
e_short  db "shorter than its header says: ", 0
e_hash   db "the inputs were made with different tokenizers", 0
e_many   db "too many conversations", 0
e_write  db "couldn't write the output", 0
align 8
c_100    dq 100.0

section .bss
alignb 8
cv       resq 1                 ; MAXCV entries of 16 bytes
used     resq 1
order    resq 1                 ; conversation indices, -1 ends a block
ncv      resq 1
nord     resq 1
nblk     resq 1
ncut     resq 1                 ; cut back to whole turns
ndrop    resq 1                 ; first reply alone too long
ctx      resq 1
hash     resq 1
content  resq 1                 ; real tokens (not padding)
targets  resq 1
outbuf   resq 1
outn     resq 1
outh     resq 1
rng      resb RNG_SIZE
hdr      resb TF_SIZE
files    resq MAXIN
reps     resq MAXIN
flags    resq MAXIN
nfiles   resq 1
outname  resq 1
padbuf   resq 1                 ; ctx tokens of padding
maxreply resq 1                 ; 0 = any length
nlong    resq 1                 ; replies kept as context only
nlonggone resq 1                ; ... and the ones that left with their conversation
nnone    resq 1                 ; conversations left with no target
noempty  resq 1
cutmin   resq 1                 ; 0 = off
ncutoff  resq 1                 ; replies kept as context only for stopping mid sentence
ncutgone resq 1                 ; ... and dropped with their conversation
nempty   resq 1                 ; empty replies taken out
rcut     resq 1                 ; cut off ones in the last replies call
changed  resq 1                 ; this conversation lost a reply
tail     resb TAIL
how      resb MAXIN             ; 1 = ~ input, 2 = ^
pool     resq 1                 ; MAXCV entries like cv, without the <|bos|>
npool    resq 1
nchat    resq 1                 ; chats made from the pool
ngreet   resq 1
njoin    resq JOIN + 1          ; chats by how many went in
garena   resb ARENA_SIZE        ; unmasked copies and the joined chats
curin    resq 1                 ; input being gathered
incv     resq MAXIN             ; per input: conversations, targets
intg     resq MAXIN

section .text

global start
start:
    sub rsp, 40
    call lib_init
    ; files first: cfg_args writes over the '=' of the options
    xor ebx, ebx
    mov esi, 1
.arg:
    cmp rsi, [argc]
    jae .args
    lea rax, [argv]
    mov rdi, [rax+rsi*8]
    mov rcx, rdi
.eq:
    mov al, [rcx]
    test al, al
    jz .file
    cmp al, '='
    je .nexta
    inc rcx
    jmp .eq
.file:
    cmp qword [outname], 0
    jne .input
    mov [outname], rdi
    jmp .nexta
.input:
    cmp ebx, MAXIN
    jae .nexta
    ; +path: first in a block. path*N: N copies
    lea rax, [flags]
    mov qword [rax+rbx*8], 0
    cmp byte [rdi], '+'
    jne .plain
    mov rcx, FIRST
    mov [rax+rbx*8], rcx
    inc rdi
.plain:
    lea rax, [how]
    cmp byte [rdi], '~'
    jne .nj
    mov byte [rax+rbx], 1
    inc rdi
.nj:
    cmp byte [rdi], '^'
    jne .whole
    mov byte [rax+rbx], 2
    inc rdi
.whole:
    lea rax, [reps]
    mov qword [rax+rbx*8], 1
    mov rcx, rdi
.star:
    mov al, [rcx]
    test al, al
    jz .keep
    cmp al, '*'
    je .n
    inc rcx
    jmp .star
.n:
    mov byte [rcx], 0
    inc rcx
    call parse_int
    lea rcx, [reps]
    mov [rcx+rbx*8], rax
.keep:
    lea rcx, [files]
    mov [rcx+rbx*8], rdi
    inc ebx
.nexta:
    inc esi
    jmp .arg
.args:
    mov [nfiles], rbx
    test rbx, rbx
    jnz .go
    lea rcx, [e_usage]
    call print_z
    say 13, 10
    mov ecx, 1
    call ExitProcess
.go:
    call cfg_args
    lea rcx, [k_known]
    call cfg_unknown
    test rax, rax
    jz .known
    lea rcx, [e_unknown]
    mov rdx, rax
    call cfg_refuse
.known:
    lea rcx, [k_ctx]
    mov edx, 1024
    call cfg_int
    mov [ctx], rax
    lea rcx, [k_seed]
    mov edx, 1
    call cfg_int
    lea rcx, [rng]
    mov rdx, rax
    call rng_seed
    lea rcx, [k_maxr]
    xor edx, edx
    call cfg_int
    mov [maxreply], rax
    lea rcx, [k_noemp]
    xor edx, edx
    call cfg_int
    mov [noempty], rax
    lea rcx, [k_cut]
    xor edx, edx
    call cfg_int
    mov [cutmin], rax
    test rax, rax
    jz .notok
    lea rcx, [d_tok]
    call tok_load
    test eax, eax
    jnz .notok
    lea rcx, [e_tok]
    call fatal
.notok:
    lea rcx, [garena]
    mov rdx, 1 << 33
    call arena_init
    mov ecx, MAXCV * 16
    call mem_alloc
    mov [cv], rax
    mov ecx, MAXCV
    call mem_alloc
    mov [used], rax
    mov ecx, MAXCV * 16
    call mem_alloc
    mov [order], rax
    mov ecx, MAXCV * 16
    call mem_alloc
    mov [pool], rax

    xor esi, esi
.in:
    cmp rsi, [nfiles]
    jae .gathered
    lea rax, [files]
    mov rcx, [rax+rsi*8]
    lea rax, [reps]
    mov rdx, [rax+rsi*8]
    mov [curin], rsi
    call gather
    inc rsi
    jmp .in
.gathered:
    call join
    mov rcx, [cv]
    mov rdx, [ncv]
    call shuffle
    call pack
    call write
    call report
    xor ecx, ecx
    call ExitProcess

; rcx = input path, rdx = copies. adds its conversations (split at <|bos|>) to cv
gather:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    mov rbx, rcx
    mov r12, rdx
    call file_map
    test rax, rax
    jnz .mapped
    lea rcx, [e_open]
    call print_z
    mov rcx, rbx
    call fatal
.mapped:
    mov rsi, rax
    cmp rdx, TF_SIZE
    jb .notchat
    mov rcx, TF_MAGIC_V
    cmp [rsi+TF_MAGIC], rcx
    jne .notchat
    test qword [rsi+TF_FLAGS], 1
    jz .notchat
    sub rdx, TF_SIZE
    shr rdx, 1
    cmp [rsi+TF_NTOK], rdx
    ja .short                   ; or the walk below runs off the mapping
    mov rax, [rsi+TF_HASH]
    cmp qword [hash], 0
    je .sethash
    cmp rax, [hash]
    je .hashok
    lea rcx, [e_hash]
    call fatal
.sethash:
    mov [hash], rax
.hashok:
    cmp qword [cutmin], 0
    je .tokok
    cmp rax, [tok_hash]
    je .tokok
    lea rcx, [e_tok]
    call fatal
.tokok:
    mov r13, [rsi+TF_NTOK]
    lea rdi, [rsi+TF_SIZE]      ; tokens
.copy:
    test r12, r12
    jz .done
    ; walk the tokens, a conversation from each <|bos|> to the next one
    xor ecx, ecx                ; index
    mov r14, -1                 ; start of the open conversation
.t:
    cmp rcx, r13
    jae .last
    movzx eax, word [rdi+rcx*2]
    and eax, MASKBIT - 1
    cmp eax, TOK_BOS
    jne .nt
    test r14, r14
    js .open
    call addcv
.open:
    mov r14, rcx
.nt:
    inc rcx
    jmp .t
.last:
    test r14, r14
    js .next
    call addcv
.next:
    dec r12
    jmp .copy
.done:
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.notchat:
    lea rcx, [e_chat]
    call print_z
    mov rcx, rbx
    call fatal
.short:
    lea rcx, [e_short]
    call print_z
    mov rcx, rbx
    call fatal

; gather's helper: tokens [r14, rcx) of rdi become one conversation, in cv or,
; if it can be joined, in pool. keeps rcx
addcv:
    push rbx
    push rsi
    push rdi
    push rcx
    sub rsp, 40
    lea rsi, [rdi+r14*2]        ; its tokens
    mov rbx, rcx
    sub rbx, r14                ; how many
    mov qword [changed], 0
    cmp qword [noempty], 0
    je .len
    call drop_empty
.len:
    cmp rbx, [ctx]
    jbe .fits
    ; too long: keep whole turns, up to the last assistant <|end|> that fits.
    ; cut mid-reply, the model would learn that replies can just stop without one
    mov rbx, [ctx]
.back:
    dec rbx
    js .drop
    cmp word [rsi+rbx*2], TOK_END | MASKBIT
    jne .back
    inc rbx
    inc qword [ncut]
    jmp .fits
.drop:
    inc qword [ndrop]           ; even the first reply doesn't fit
    jmp .ret
.fits:
    xor edi, edi                ; 1 = goes in the pool
    mov rax, [curin]
    lea rcx, [how]
    cmp byte [rcx+rax], 0
    je .count
    cmp rbx, 2
    jb .count
    cmp word [rsi+2], TOK_USER
    jne .count
    xor eax, eax
.sys:
    cmp word [rsi+rax*2], TOK_SYSTEM
    je .count
    inc rax
    cmp rax, rbx
    jb .sys
    mov edi, 1
    ; whatever follows it has to start on a user turn, so it ends on a reply
.trim:
    cmp word [rsi+rbx*2-2], TOK_END | MASKBIT
    je .count
    dec rbx
    jnz .trim
    inc qword [nnone]
    jmp .ret
.count:
    mov rdx, rbx
    xor ecx, ecx
    call replies
    mov rax, [maxreply]
    or rax, [cutmin]
    or rax, [changed]
    jz .keep
    mov rax, [rcut]
    test r8, r8
    jnz .some
    add [nlonggone], r9
    add [ncutgone], rax
    inc qword [nnone]
    jmp .ret
.some:
    add [nlong], r9
    add [ncutoff], rax
    add r9, rax
    jz .keep
    ; the input is mapped read only, unmask a copy
    lea rcx, [garena]
    lea rdx, [rbx*2]
    mov r8d, 2
    call arena_alloc
    push rdi
    mov rdi, rax
    mov rcx, rbx
    rep movsw
    pop rdi
    mov rsi, rax
    mov rdx, rbx
    mov ecx, 1
    call replies
.keep:
    mov rax, [curin]
    lea rcx, [intg]
    add [rcx+rax*8], r8
    lea rcx, [incv]
    inc qword [rcx+rax*8]
    test edi, edi
    jnz .pool
    lea rcx, [flags]
    or rbx, [rcx+rax*8]
    mov rcx, rsi
    mov rdx, rbx
    call newcv
    jmp .ret
.pool:
    mov rcx, [npool]
    cmp rcx, MAXCV
    jb .room
    lea rcx, [e_many]
    call fatal
.room:
    shl rcx, 4
    add rcx, [pool]
    add rsi, 2                  ; join writes the <|bos|>
    dec rbx
    lea rdx, [how]
    cmp byte [rdx+rax], 2
    jne .put
    bts rbx, 61
.put:
    mov [rcx+CV_PTR], rsi
    mov [rcx+CV_LEN], rbx
    inc qword [npool]
.ret:
    add rsp, 40
    pop rcx
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = tokens, rdx = CV_LEN. a new entry in cv
newcv:
    sub rsp, 40
    mov rax, [ncv]
    cmp rax, MAXCV
    jb .room
    lea rcx, [e_many]
    call fatal
.room:
    shl rax, 4
    add rax, [cv]
    mov [rax+CV_PTR], rcx
    mov [rax+CV_LEN], rdx
    inc qword [ncv]
    add rsp, 40
    ret

; takes the empty replies out of the conversation at rsi, rbx tokens, each with
; the user turn before it. the input is mapped read only, so that goes to a copy
drop_empty:
    xor ecx, ecx
.find:
    lea rax, [rcx+1]
    cmp rax, rbx
    jae .none
    movzx eax, word [rsi+rcx*2]
    and eax, MASKBIT - 1
    cmp eax, TOK_ASSIST
    jne .nf
    movzx eax, word [rsi+rcx*2+2]
    and eax, MASKBIT - 1
    cmp eax, TOK_END
    je .some
.nf:
    inc rcx
    jmp .find
.none:
    ret
.some:
    sub rsp, 40
    lea rcx, [garena]
    lea rdx, [rbx*2]
    mov r8d, 2
    call arena_alloc
    mov r9, rax
    xor ecx, ecx                ; in
    xor edx, edx                ; out
    mov r8, -1                  ; out position of an unanswered user turn
.t:
    cmp rcx, rbx
    jae .done
    movzx eax, word [rsi+rcx*2]
    mov r10d, eax
    and r10d, MASKBIT - 1
    cmp r10d, TOK_USER
    jne .nu
    mov r8, rdx
.nu:
    cmp r10d, TOK_ASSIST
    jne .put
    lea r11, [rcx+1]
    cmp r11, rbx
    jae .answer
    movzx r11d, word [rsi+rcx*2+2]
    and r11d, MASKBIT - 1
    cmp r11d, TOK_END
    jne .answer
    test r8, r8
    cmovns rdx, r8
    add rcx, 2
    inc qword [nempty]
    mov r8, -1
    jmp .t
.answer:
    mov r8, -1
.put:
    mov [r9+rdx*2], ax
    inc rcx
    inc rdx
    jmp .t
.done:
    mov rsi, r9
    mov rbx, rdx
    mov qword [changed], 1
    add rsp, 40
    ret

; the replies in the conversation at rsi, rdx tokens. r8 = targets in the ones
; that stay, r9 = how many are over maxreply, [rcut] = how many are cut off.
; ecx = 1 also unmasks both kinds
replies:
    mov qword [rcut], 0
    xor r8d, r8d
    xor r9d, r9d
    xor r10d, r10d              ; length of the reply we're in
    xor r11d, r11d
.t:
    cmp r11, rdx
    jae .done
    movzx eax, word [rsi+r11*2]
    inc r11
    test eax, MASKBIT
    jz .other
    inc r10
    cmp eax, TOK_END | MASKBIT
    jne .t
    cmp qword [maxreply], 0
    je .short
    cmp r10, [maxreply]
    jbe .short
    inc r9
    jmp .unmask
.short:
    cmp qword [cutmin], 0
    je .other
    cmp r10, [cutmin]
    jb .other
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    sub rsp, 40
    mov rax, r11
    sub rax, r10
    lea rcx, [rsi+rax*2]
    lea rdx, [r10-1]            ; all but the <|end|>
    call cutoff
    add rsp, 40
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    test eax, eax
    jz .other
    inc qword [rcut]
.unmask:
    test ecx, ecx
    jz .skip
    mov rax, r11
.un:
    dec rax
    and word [rsi+rax*2], MASKBIT - 1
    dec r10
    jnz .un
.skip:
    xor r10d, r10d
    jmp .t
.other:
    add r8, r10
    xor r10d, r10d
    jmp .t
.done:
    add r8, r10
    ret

; rcx = a reply's tokens, rdx = how many. eax = 1 if it stops mid sentence: it
; ends on a letter or on , : ( [ { - / & , its last line isn't a list item, heading,
; table row, hashtags, a link or maths, and either that's a comma on a line of 20
; bytes or more, or the line has 80 and it ends on a colon or there's a finished
; sentence shortly before. the lengths are what keeps sign-offs and lists out
cutoff:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    ; decode from the back until there's plenty
    mov r12, rcx
    mov r13, rdx
    mov ebx, TAIL               ; where the text starts in tail
.dec:
    test r13, r13
    jz .got
    cmp ebx, TAIL - 1024
    jbe .got
    dec r13
    movzx ecx, word [r12+r13*2]
    call tok_bytes
    cmp edx, ebx
    ja .got
    sub ebx, edx
    lea rdi, [tail]
    add rdi, rbx
    mov rsi, rax
    mov ecx, edx
    rep movsb
    jmp .dec
.got:
    mov eax, TAIL - 1024
    cmp ebx, eax
    cmovb ebx, eax
    lea rsi, [tail]
    add rsi, rbx                ; the text
    mov ecx, TAIL
    sub ecx, ebx                ; and its length
.trim:
    test ecx, ecx
    jz .no
    mov al, [rsi+rcx-1]
    cmp al, ' '
    je .t1
    cmp al, 9
    je .t1
    cmp al, 13
    je .t1
    cmp al, 10
    jne .last
.t1:
    dec ecx
    jmp .trim
.last:
    cmp al, 0x80
    jae .wide
    mov edx, eax
    or edx, 0x20
    sub edx, 'a'
    cmp dl, 26
    jb .open
    lea rdi, [s_open]
    xor edx, edx
.p:
    cmp al, [rdi+rdx]
    je .open
    inc edx
    cmp edx, 8
    jb .p
    jmp .no
.wide:
    ; the last character's code point: letters of the big scripts and the dashes
    mov edx, ecx
.lead:
    dec edx
    js .no
    movzx eax, byte [rsi+rdx]
    mov r8d, eax
    and r8d, 0xc0
    cmp r8d, 0x80
    je .lead
    mov r9d, ecx
    sub r9d, edx                ; bytes
    cmp r9d, 2
    jne .three
    and eax, 0x1f
    shl eax, 6
    movzx r8d, byte [rsi+rdx+1]
    and r8d, 0x3f
    or eax, r8d
    cmp eax, 0xd7
    je .no
    cmp eax, 0xf7
    je .no
    sub eax, 0xc0
    cmp eax, 0x530 - 0xc0       ; latin, greek, cyrillic
    jb .open
    jmp .no
.three:
    cmp r9d, 3
    jne .no
    and eax, 0x0f
    shl eax, 6
    movzx r8d, byte [rsi+rdx+1]
    and r8d, 0x3f
    or eax, r8d
    shl eax, 6
    movzx r8d, byte [rsi+rdx+2]
    and r8d, 0x3f
    or eax, r8d
    cmp eax, 0x2013
    je .open
    cmp eax, 0x2014
    je .open
    mov r8d, eax
    sub r8d, 0x3040             ; kana
    cmp r8d, 0x100 - 0x40
    jb .open
    mov r8d, eax
    sub r8d, 0x4e00             ; cjk
    cmp r8d, 0xa000 - 0x4e00
    jb .open
    sub eax, 0xac00             ; hangul
    cmp eax, 0xd7a4 - 0xac00
    jae .no
.open:
    ; the last line: [rdi, rsi+rcx)
    mov edx, ecx
.nl:
    test edx, edx
    jz .line
    cmp byte [rsi+rdx-1], 10
    je .line
    dec edx
    jmp .nl
.line:
    lea rdi, [rsi+rdx]
    lea r8, [rsi+rcx]           ; end
    mov r9, rdi
.ws:
    cmp r9, r8
    jae .no
    mov al, [r9]
    cmp al, ' '
    je .w1
    cmp al, 9
    je .w1
    cmp al, 13
    jne .mark
.w1:
    inc r9
    jmp .ws
.mark:
    cmp al, '-'
    je .no
    cmp al, '*'
    je .no
    cmp al, '+'
    je .no
    cmp al, '#'
    je .no
    cmp al, '|'
    je .no
    cmp al, '>'
    je .no
    cmp al, 0xe2                ; a bullet
    jne .num
    lea rax, [r9+2]
    cmp rax, r8
    jae .scan
    cmp word [r9+1], 0xa280
    je .no
    jmp .scan
.num:
    sub al, '0'
    cmp al, 9
    ja .scan
.digits:
    inc r9
    cmp r9, r8
    jae .scan
    mov al, [r9]
    cmp al, '.'
    je .no
    cmp al, ')'
    je .no
    sub al, '0'
    cmp al, 9
    jbe .digits
.scan:
    mov r9, rdi
.c:
    cmp r9, r8
    jae .clean
    mov al, [r9]
    cmp al, '#'
    je .no
    cmp al, '@'
    je .no
    cmp al, '='
    je .no
    mov r10, r8
    sub r10, r9                 ; bytes left
    cmp r10, 4
    jb .c1
    mov eax, [r9]
    cmp eax, [s_www]
    je .no
    cmp eax, [s_http]
    jne .c1
    cmp r10, 5
    jb .c1
    cmp byte [r9+4], ':'
    je .no
    cmp r10, 6
    jb .c1
    cmp word [r9+4], 's:'
    je .no
.c1:
    inc r9
    jmp .c
.clean:
    mov r9, r8
    sub r9, rdi                 ; line length
    cmp byte [r8-1], ','
    jne .long
    cmp r9, 20
    jae .yes
.long:
    cmp r9, 80
    jb .no
    cmp byte [r8-1], ':'
    je .yes
    ; a . ! ? then closing marks then a space, in the last 600 bytes
    mov r9, r8
    sub r9, 600
    cmp r9, rsi
    cmovb r9, rsi
.s:
    cmp r9, r8
    jae .no
    mov al, [r9]
    inc r9
    cmp al, '.'
    je .end
    cmp al, '!'
    je .end
    cmp al, '?'
    jne .s
.end:
    mov r10, r9
.q:
    cmp r10, r8
    jae .no
    mov al, [r10]
    inc r10
    cmp al, ' '
    je .yes
    cmp al, 10
    je .yes
    lea r11, [s_close]
    xor edx, edx
.q1:
    cmp al, [r11+rdx]
    je .q
    inc edx
    cmp edx, 5
    jb .q1
    jmp .s
.yes:
    mov eax, 1
    jmp .ret
.no:
    xor eax, eax
.ret:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; shuffles the pool and strings it into chats: 1 to JOIN conversations each,
; fewer if nothing within LOOK still fits. without the looking, chats come out
; big and awkward and blocks end up a sixth padding
join:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov rcx, [pool]
    mov rdx, [npool]
    call shuffle
    xor r13d, r13d              ; next one
.chat:
    cmp r13, [npool]
    jae .done
    lea rcx, [rng]
    call rng_next
    and eax, JOIN - 1
    lea r15, [rax+1]            ; how many we'd like
    mov rsi, r13
    shl rsi, 4
    add rsi, [pool]
    mov ebx, 1                  ; tokens, with the <|bos|>
    xor r14d, r14d              ; conversations
    mov rdi, rsi
.fit:
    mov rax, [rdi+CV_LEN]
    btr rax, 61
    jnc .nog
    test r14, r14
    jnz .look
.nog:
    add rax, rbx
    cmp rax, [ctx]
    ja .look                    ; never the first one, each fits alone
    mov rbx, rax
    inc r14
    inc r13
    add rdi, 16
    cmp r14, r15
    jae .full
    cmp r13, [npool]
    jb .fit
    jmp .full
.look:
    ; swap one that does fit up into this spot, this one gets another go later
    mov rdx, [npool]
    sub rdx, r13
    mov eax, LOOK
    cmp rdx, rax
    cmova rdx, rax
    mov rcx, rdi
.next:
    dec rdx
    jz .full
    add rcx, 16
    mov rax, [rcx+CV_LEN]
    bt rax, 61
    jc .next
    add rax, rbx
    cmp rax, [ctx]
    ja .next
    movdqu xmm0, [rcx]
    movdqu xmm1, [rdi]
    movdqu [rdi], xmm0
    movdqu [rcx], xmm1
    jmp .fit
.full:
    lea rax, [njoin]
    inc qword [rax+r14*8]
    inc qword [nchat]
    bt qword [rsi+CV_LEN], 61
    adc qword [ngreet], 0
    lea rcx, [garena]
    lea rdx, [rbx*2]
    mov r8d, 2
    call arena_alloc
    mov r12, rax
    mov word [rax], TOK_BOS
    lea rdi, [rax+2]
.cp:
    mov rcx, [rsi+CV_LEN]
    btr rcx, 61
    mov rdx, rsi
    mov rsi, [rsi+CV_PTR]
    rep movsw
    lea rsi, [rdx+16]
    dec r14
    jnz .cp
    mov rcx, r12
    mov rdx, rbx
    call newcv
    jmp .chat
.done:
    add rsp, 32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; fisher-yates over rdx entries at rcx
shuffle:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rcx
    mov rbx, rdx
.i:
    cmp rbx, 1
    jbe .done
    lea rcx, [rng]
    call rng_next
    xor edx, edx
    div rbx                     ; j in [0, i]
    dec rbx
    shl rdx, 4
    add rdx, rsi
    mov rax, rbx
    shl rax, 4
    add rax, rsi
    movdqu xmm0, [rax]
    movdqu xmm1, [rdx]
    movdqu [rax], xmm1
    movdqu [rdx], xmm0
    jmp .i
.done:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; fills blocks in order: the first unused conversation, then whatever else in the
; next WINDOW still fits. order gets the indices, -1 after each block
pack:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    mov rsi, [cv]
    mov rdi, [used]
    mov r8, [order]
    xor r9d, r9d                ; order length
    xor ebx, ebx                ; first unused
.blk:
    cmp rbx, [ncv]
    jae .done
    xor r12d, r12d              ; tokens in this block
    mov rcx, rbx                ; candidate
    xor r13d, r13d              ; looked at
.cand:
    cmp rcx, [ncv]
    jae .close
    cmp r13, WINDOW
    jae .close
    cmp byte [rdi+rcx], 0
    jne .skip
    mov rax, rcx
    shl rax, 4
    mov rdx, [rsi+rax+CV_LEN]
    btr rdx, 62                 ; a + conversation only goes into an empty block
    jnc .len
    test r12, r12
    jnz .skip
.len:
    lea r14, [r12+rdx]
    cmp r14, [ctx]
    ja .skip
    mov r12, r14
    mov byte [rdi+rcx], 1
    mov [r8+r9*8], rcx
    inc r9
    add [content], rdx
    cmp r12, [ctx]
    jae .close
.skip:
    inc rcx
    inc r13
    jmp .cand
.close:
    mov qword [r8+r9*8], -1
    inc r9
    inc qword [nblk]
.adv:
    cmp rbx, [ncv]
    jae .blk
    cmp byte [rdi+rbx], 0
    je .blk
    inc rbx
    jmp .adv
.done:
    mov [nord], r9
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = token pointer, rdx = count. into the output buffer, flushed when full
emitt:
    push rsi
    push rdi
    push rbx
    sub rsp, 32
    mov rsi, rcx
    mov rbx, rdx
.more:
    test rbx, rbx
    jz .done
    mov rax, CHUNK / 2
    sub rax, [outn]
    cmp rax, rbx
    cmova rax, rbx              ; this much fits now
    mov rdi, [outbuf]
    mov rcx, [outn]
    lea rdi, [rdi+rcx*2]
    add [outn], rax
    sub rbx, rax
    lea rcx, [rax*2]
    rep movsb
    cmp qword [outn], CHUNK / 2
    jb .more
    call flush
    jmp .more
.done:
    add rsp, 32
    pop rbx
    pop rdi
    pop rsi
    ret

flush:
    sub rsp, 40
    mov rcx, [outh]
    mov rdx, [outbuf]
    mov r8, [outn]
    shl r8, 1
    call file_write
    test eax, eax
    jnz .ok
    lea rcx, [e_write]
    call fatal
.ok:
    mov qword [outn], 0
    add rsp, 40
    ret

; header, the blocks, one more <|bos|> so the last row has its target
write:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov ecx, CHUNK
    call mem_alloc
    mov [outbuf], rax
    mov rcx, [ctx]
    shl rcx, 1
    call mem_alloc
    mov [padbuf], rax
    mov rdi, rax
    mov rcx, [ctx]
    mov ax, TOK_BOS
    rep stosw
    mov rcx, [outname]
    call file_create
    cmp rax, -1
    jne .made
    lea rcx, [e_write]
    call fatal
.made:
    mov [outh], rax
    mov rax, TF_MAGIC_V
    mov [hdr+TF_MAGIC], rax
    mov rax, [nblk]
    imul rax, [ctx]
    inc rax
    mov [hdr+TF_NTOK], rax
    mov rax, [nord]
    sub rax, [nblk]
    mov [hdr+TF_NDOCS], rax
    mov qword [hdr+TF_VOCAB], VOCAB
    mov rax, [hash]
    mov [hdr+TF_HASH], rax
    mov qword [hdr+TF_FLAGS], 1
    mov rax, [ctx]
    mov [hdr+TF_BLOCK], rax
    mov rcx, [outh]
    lea rdx, [hdr]
    mov r8d, TF_SIZE
    call file_write
    xor ebx, ebx                ; order index
    xor r12d, r12d              ; tokens in the block so far
.o:
    cmp rbx, [nord]
    jae .end
    mov rax, [order]
    mov rax, [rax+rbx*8]
    inc rbx
    cmp rax, -1
    je .pad
    shl rax, 4
    add rax, [cv]
    mov rcx, [rax+CV_PTR]
    mov rdx, [rax+CV_LEN]
    btr rdx, 62
    add r12, rdx
    ; count the targets on the way
    xor r8d, r8d
.tg:
    cmp r8, rdx
    jae .emit
    test word [rcx+r8*2], MASKBIT
    jz .ntg
    inc qword [targets]
.ntg:
    inc r8
    jmp .tg
.emit:
    call emitt
    jmp .o
.pad:
    mov rdx, [ctx]
    sub rdx, r12
    xor r12d, r12d
    mov rcx, [padbuf]
    call emitt
    jmp .o
.end:
    lea rcx, [padtok]
    mov edx, 1
    call emitt
    call flush
    mov rcx, [outh]
    call file_close
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

report:
    push rsi
    sub rsp, 32
    say "  "
    mov rcx, [ncv]
    call print_dec
    say " conversations (with repeats). longer than "
    mov rcx, [ctx]
    call print_dec
    say ": "
    mov rcx, [ncut]
    call print_dec
    say " cut back to whole turns, "
    mov rcx, [ndrop]
    call print_dec
    say " dropped", 13, 10
    cmp qword [maxreply], 0
    je .noml
    say "  replies over "
    mov rcx, [maxreply]
    call print_dec
    say " tokens: "
    mov rcx, [nlong]
    call print_dec
    say " kept as context only, "
    mov rcx, [nlonggone]
    call print_dec
    say " dropped with their conversation", 13, 10
.noml:
    cmp qword [cutmin], 0
    je .nocut
    say "  replies cut off mid sentence: "
    mov rcx, [ncutoff]
    call print_dec
    say " kept as context only, "
    mov rcx, [ncutgone]
    call print_dec
    say " dropped with their conversation", 13, 10
.nocut:
    cmp qword [noempty], 0
    je .noemp
    say "  empty replies taken out, with their questions: "
    mov rcx, [nempty]
    call print_dec
    say 13, 10
.noemp:
    cmp qword [nnone], 0
    je .nonone
    say "  "
    mov rcx, [nnone]
    call print_dec
    say " conversations with nothing to learn from, dropped", 13, 10
.nonone:
    cmp qword [nchat], 0
    je .noglue
    say "  joined "
    mov rcx, [npool]
    call print_dec
    say " conversations into "
    mov rcx, [nchat]
    call print_dec
    say " chats, "
    mov rcx, [ngreet]
    call print_dec
    say " start with a ^ one. by conversations in a chat:", 13, 10, "   "
    mov esi, 1
.hist:
    say " "
    mov rcx, rsi
    call print_dec
    say ": "
    lea rax, [njoin]
    mov rcx, [rax+rsi*8]
    call print_dec
    inc esi
    cmp esi, JOIN
    jbe .hist
    say 13, 10
.noglue:
    say "  "
    mov rcx, [nblk]
    call print_dec
    say " blocks of "
    mov rcx, [ctx]
    call print_dec
    say ", "
    cvtsi2sd xmm0, qword [content]
    mov rax, [nblk]
    imul rax, [ctx]
    cvtsi2sd xmm1, rax
    divsd xmm0, xmm1
    mulsd xmm0, [c_100]
    mov edx, 1
    call print_fixed
    say "% filled, "
    mov rcx, [targets]
    call print_dec
    say " target tokens -> "
    mov rcx, [outname]
    call print_z
    say 13, 10
    ; what each input put in
    xor esi, esi
.in:
    cmp rsi, [nfiles]
    jae .done
    say "    "
    lea rax, [incv]
    mov rcx, [rax+rsi*8]
    call print_dec
    say " conversations, "
    lea rax, [intg]
    mov rcx, [rax+rsi*8]
    call print_dec
    say " targets ("
    lea rax, [intg]
    cvtsi2sd xmm0, qword [rax+rsi*8]
    cvtsi2sd xmm1, qword [targets]
    divsd xmm0, xmm1
    mulsd xmm0, [c_100]
    mov edx, 1
    call print_fixed
    say "%)  "
    lea rax, [how]
    cmp byte [rax+rsi], 1
    jne .nt
    say "~"
.nt:
    lea rax, [how]
    cmp byte [rax+rsi], 2
    jne .name
    say "^"
.name:
    lea rax, [files]
    mov rcx, [rax+rsi*8]
    call print_z
    lea rax, [reps]
    cmp qword [rax+rsi*8], 1
    je .nl
    say "*"
    lea rax, [reps]
    mov rcx, [rax+rsi*8]
    call print_dec
.nl:
    say 13, 10
    inc esi
    jmp .in
.done:
    add rsp, 32
    pop rsi
    ret

section .rdata
padtok dw TOK_BOS
