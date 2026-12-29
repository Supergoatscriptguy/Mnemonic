; rowpack <out prefix> <in.tok> [...] [ctx=2048] [seed=1] [look=1000] [max=0] [crop=short] [val=]
; pretraining rows that all start on a document. every row is exactly ctx+1 tokens
; (ctx targets, the row's own last token is the last one). it takes the longest
; document in the look-ahead window that still fits, whole, until none does, then
; crops the shortest one in the window into what's left and throws the rest of it
; away (what nanochat does). the output is <prefix>_000.tok, _001, ... with ctx as
; the block size and TF_DISJ in the header, so the trainer steps ctx+1 and no
; row's last target is the next row's <|bos|>.
; crop=next crops the oldest document in the window instead, which throws more
; away (42% against 39% at ctx 2048 on fineweb-edu).
; the seed only decides the order of the rows inside a file.
; an unfinished row at the very end is left out (padding would be trained on).
; max=: stop at that many tokens. inputs may be wildcards. they're plain .tok
; files (mixtok's output is fine).
; validation text must stay out, the trainer can't see inside packed files. a
; wildcard like datasets\fineweb\*.tok picks it up, so use one that doesn't
; (datasets\dedup\fw_*.tok, or datasets\fineweb\shard_00*.tok). val_clean.tok and
; shard_01822.tok are refused by name, val= names one more (* and ? work, only
; the file name counts, a folder is refused)
; pieces are written as .part with TF_PART in the header. once they're all there
; they get their real names, and only after the last rename is the flag taken
; out. renaming many files isn't atomic, the flag is what makes a run stopped in
; there show: the trainer checks every header at the start and refuses it. old
; <prefix>_N.part files are deleted
; uses: tokenizer\tok tokenizer\pretok
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"

extern ExitProcess, GetFileAttributesA

MAXF     equ 4096
NAMES    equ MAXF * 300
CHUNK    equ 1 << 28            ; most tokens per output file
MAXCTX   equ 1 << 20
MAXWIN   equ 1 << 28            ; look * ctx

section .rdata
usage    db "usage: rowpack <out prefix> <in.tok> [...] [ctx=2048] [seed=1] [look=1000] [max=0] [crop=short|next] [val=]", 13, 10, 0
k_ctx    db "ctx", 0
k_known  db "ctx", 0, "seed", 0, "look", 0, "max", 0, "crop", 0, "val", 0, 0
e_unknown db "error: unknown option: ", 0
k_seed   db "seed", 0
k_look   db "look", 0
k_max    db "max", 0
k_crop   db "crop", 0
k_val    db "val", 0
v_clean  db "val_clean.tok", 0
v_shard  db "shard_01822.tok", 0
e_val    db "that's validation text, leave it out: ", 0
d_next   db "next", 0
d_short  db "short", 0
e_crop   db "crop is next or short", 0
e_src    db "no files match ", 0
e_many   db "too many input files", 0
e_open   db "can't map ", 0
e_tok    db "not a .tok file for this vocab: ", 0
e_plain  db "chat or already packed, rowpack wants a plain stream: ", 0
e_hash   db "made with a different tokenizer than the files before it: ", 0
e_range  db "token id out of range in ", 0
e_args   db "ctx has to be 2 to 1m, look at least 1, and look x ctx under 256m", 0
e_write  db "couldn't write the output", 0
e_folder db "val= takes a file name or a pattern, not a folder", 0
e_there  db "there's already output under that prefix, delete it or pick another", 0
s_ext    db ".tok", 0
s_part   db ".part", 0
s_any    db "_*.tok", 0
s_parts  db "_*.part", 0
align 8
c_100    dq 100.0
c_1e6    dq 1.0e6

section .bss
alignb 8
files    resq MAXF              ; input paths
nfiles   resq 1
ctx      resq 1
rowlen   resq 1                 ; ctx + 1
look     resq 1
maxtok   resq 1
shortest resq 1                 ; crop=short
hash     resq 1

; the input being read
curf     resq 1                 ; next file to open
curname  resq 1
base     resq 1                 ; mapped, 0 = none
pos      resq 1
endp     resq 1

; the window, oldest first
wlen     resq 1                 ; u32 per doc, its real length without the <|bos|>
wslot    resq 1                 ; u32 per doc, where its tokens are. a permutation of 0..look-1
wbuf     resq 1                 ; look slots of ctx tokens (nothing past ctx is ever used)
nwin     resq 1

obuf     resq 1                 ; header + the piece's rows
rpp      resq 1                 ; rows per piece
nrow     resq 1                 ; rows in this one
pdocs    resq 1                 ; documents in it
piece    resq 1
named    resq 1                 ; pieces that have their real name
outh     resq 1                 ; the piece being written, 0 = none
valname  resq 1                 ; val=, 0 = none
rng      resb RNG_SIZE

; the open row, added to the totals only if it gets finished
p_whole  resq 1
p_crop   resq 1
p_in     resq 1                 ; tokens of the docs it used up, <|bos|> counted
p_cut    resq 1                 ; cropped away
p_pad    resq 1

t_rows   resq 1
t_whole  resq 1
t_crop   resq 1
t_in     resq 1
t_cut    resq 1
t_pad    resq 1
t_left   resq 1                 ; in the unfinished row
t_empty  resq 1
t_stray  resq 1                 ; tokens before a file's first <|bos|>
t0       resq 1
path     resb 1024
path2    resb 1024
header   resb TF_SIZE

section .text

global start
start:
    sub rsp, 40
    call lib_init
    call time_now
    mov [t0], rax
    cmp qword [argc], 2
    jb .first
    mov rcx, [argv+8]
    call backslash
.first:
    ; files first: cfg_args writes over the '=' of the options
    mov esi, 2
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
    mov rcx, rdi
    call backslash              ; file_find only splits on those
    mov rcx, rdi
    call add_files
.nexta:
    inc rsi
    jmp .arg
.args:
    cmp qword [nfiles], 0
    jne .go
    lea rcx, [usage]
    call print_z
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
    mov edx, 2048
    call cfg_int
    mov [ctx], rax
    lea rcx, [k_seed]
    mov edx, 1
    call cfg_int
    lea rcx, [rng]
    mov rdx, rax
    call rng_seed
    lea rcx, [k_look]
    mov edx, 1000
    call cfg_int
    mov [look], rax
    lea rcx, [k_max]
    xor edx, edx
    call cfg_int
    mov [maxtok], rax
    lea rcx, [k_crop]
    lea rdx, [d_short]
    call cfg_str
    cmp dword [rax], 'next'
    jne .notnext
    cmp byte [rax+4], 0
    je .cropok
.notnext:
    cmp dword [rax], 'shor'
    jne .badcrop
    cmp word [rax+4], 't'       ; and the 0
    jne .badcrop
    mov qword [shortest], 1
.cropok:
    lea rcx, [k_val]
    xor edx, edx
    call cfg_str
    test rax, rax
    jz .noval
    mov rbx, rax
    mov rcx, rax
    call backslash
    mov rcx, rbx
    call basename
    mov [valname], rax
    cmp byte [rax], 0
    je .folder
    mov rcx, rbx
    call GetFileAttributesA
    cmp eax, -1                 ; no such thing, patterns land here too
    je .noval
    test al, 0x10               ; FILE_ATTRIBUTE_DIRECTORY
    jnz .folder
.noval:

    mov rax, [ctx]
    lea rcx, [rax+1]
    mov [rowlen], rcx
    cmp rax, 2
    jl .badargs
    cmp rax, MAXCTX
    jg .badargs
    mov rcx, [look]
    cmp rcx, 1
    jl .badargs
    cmp rcx, MAXWIN
    jg .badargs
    imul rax, rcx
    cmp rax, MAXWIN
    jg .badargs

    ; every input gets looked at before anything is written
    xor ebx, ebx
.chk:
    cmp rbx, [nfiles]
    jae .checked
    lea rax, [files]
    mov rcx, [rax+rbx*8]
    call not_val
    lea rax, [files]
    mov rcx, [rax+rbx*8]
    call open_tok
    mov rcx, rax
    call file_unmap
    inc rbx
    jmp .chk
.checked:
    ; any old piece would get trained on along with the new ones
    lea rcx, [path]
    mov rdx, [argv+8]
    call fmt_str
    mov rcx, rax
    lea rdx, [s_any]
    call fmt_str
    mov byte [rax], 0
    mov ecx, NAMES
    call mem_alloc
    lea rcx, [path]
    mov rdx, rax
    mov r8d, NAMES
    call file_find
    test rax, rax
    jz .clear
    lea rcx, [e_there]
    call fatal
.clear:
    call old_parts
    lea rax, [cleanup]
    mov [fatal_fn], rax
    call alloc
    call pack
    call finish_piece
    call name_pieces
    call unmark
    call report
    xor ecx, ecx
    call ExitProcess
.badargs:
    lea rcx, [e_args]
    call fatal
.badcrop:
    lea rcx, [e_crop]
    call fatal
.folder:
    lea rcx, [e_folder]
    call fatal

; deletes <prefix>_<digits>.part left by a stopped run. only digits, so another
; prefix that starts the same keeps its files
old_parts:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    lea rcx, [path]
    mov rdx, [argv+8]
    call fmt_str
    lea r13, [path]
    neg r13
    add r13, rax                ; prefix length
    mov rcx, rax
    lea rdx, [s_parts]
    call fmt_str
    mov byte [rax], 0
    mov ecx, NAMES
    call mem_alloc
    lea rcx, [path]
    mov rdx, rax
    mov r8d, NAMES
    call file_find
    mov rbx, rax
    mov rsi, rdx
    xor edi, edi
.f:
    cmp rdi, rbx
    jae .done
    mov r12, [rsi+rdi*8]
    inc rdi
    lea rax, [r12+r13]
    cmp byte [rax], '_'
    jne .f
    inc rax
    mov rdx, rax
.d:
    mov cl, [rax]
    sub cl, '0'
    cmp cl, 9
    ja .ext
    inc rax
    jmp .d
.ext:
    cmp rax, rdx
    je .f                       ; no digits
    mov rcx, rax
    lea rdx, [s_part]
    call match
    test eax, eax
    jz .f
    mov rcx, r12
    call file_delete
    jmp .f
.done:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; all the pieces are in place, TF_PART comes out of their headers
unmark:
    push rbx
    sub rsp, 32
    xor ebx, ebx
.p:
    cmp rbx, [piece]
    jae .done
    lea rcx, [path]
    mov rdx, rbx
    lea r8, [s_ext]
    call piece_path
    lea rcx, [path]
    call file_map
    test rax, rax
    jz .bad
    xor ecx, ecx
    lea r8, [header]
.h:
    mov rdx, [rax+rcx*8]
    mov [r8+rcx*8], rdx
    inc ecx
    cmp ecx, TF_SIZE / 8
    jb .h
    mov rcx, rax
    call file_unmap
    and qword [header+TF_FLAGS], ~TF_PART
    lea rcx, [path]
    call file_edit
    cmp rax, -1
    je .bad
    mov [outh], rax
    mov rcx, rax
    lea rdx, [header]
    mov r8d, TF_SIZE
    call file_write
    test eax, eax
    jz .bad
    mov rcx, [outh]
    call file_close
    mov qword [outh], 0
    inc rbx
    jmp .p
.done:
    add rsp, 32
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call fatal

; rcx = a path. forward slashes become backslashes, in place
backslash:
    mov al, [rcx]
    test al, al
    jz .done
    cmp al, '/'
    jne .next
    mov byte [rcx], '\'
.next:
    inc rcx
    jmp backslash
.done:
    ret

; rcx = a path. rax = where its file name starts
basename:
    mov rax, rcx
.c:
    mov dl, [rcx]
    test dl, dl
    jz .done
    inc rcx
    cmp dl, '\'
    je .cut
    cmp dl, ':'
    jne .c
.cut:
    mov rax, rcx
    jmp .c
.done:
    ret

; rcx = name, rdx = pattern with * and ?. eax = 1 if they match, case ignored
match:
    xor r8d, r8d                ; the last *, and where its part of the name ends
    xor r9d, r9d
.m:
    mov al, [rcx]
    mov r10b, [rdx]
    cmp r10b, '*'
    jne .one
    inc rdx
    mov r8, rdx
    mov r9, rcx
    jmp .m
.one:
    test al, al
    jz .end
    cmp r10b, '?'
    je .step
    mov r11b, al
    cmp r11b, 'A'
    jb .l1
    cmp r11b, 'Z'
    ja .l1
    or r11b, 0x20
.l1:
    cmp r10b, 'A'
    jb .l2
    cmp r10b, 'Z'
    ja .l2
    or r10b, 0x20
.l2:
    cmp r11b, r10b
    jne .back
.step:
    inc rcx
    inc rdx
    jmp .m
.back:
    ; let the * take one more
    test r8, r8
    jz .no
    inc r9
    mov rcx, r9
    mov rdx, r8
    jmp .m
.end:
    test r10b, r10b
    jnz .no
    mov eax, 1
    ret
.no:
    xor eax, eax
    ret

; rcx = an input path. dies if it looks like validation text
not_val:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    call basename
    mov rsi, rax
    mov rcx, rax
    lea rdx, [v_clean]
    call match
    test eax, eax
    jnz .bad
    mov rcx, rsi
    lea rdx, [v_shard]
    call match
    test eax, eax
    jnz .bad
    mov rdx, [valname]
    test rdx, rdx
    jz .ok
    mov rcx, rsi
    call match
    test eax, eax
    jnz .bad
.ok:
    add rsp, 40
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_val]
    call print_z
    mov rcx, rbx
    call fatal

; rcx = dst, rdx = piece number, r8 = extension. <prefix>_NNN<ext>
piece_path:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov rsi, rdx
    mov rdi, r8
    mov rdx, [argv+8]
    call fmt_str
    mov byte [rax], '_'
    lea rcx, [rax+1]
    mov rdx, rsi
    mov r8d, 3
    call fmt_dec0
    mov rcx, rax
    mov rdx, rdi
    call fmt_str
    mov byte [rax], 0
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; every piece is complete, .part -> .tok
name_pieces:
    sub rsp, 40
.p:
    mov rax, [named]
    cmp rax, [piece]
    jae .done
    lea rcx, [path2]
    mov rdx, rax
    lea r8, [s_part]
    call piece_path
    lea rcx, [path]
    mov rdx, [named]
    lea r8, [s_ext]
    call piece_path
    lea rcx, [path2]
    lea rdx, [path]
    call file_replace
    test eax, eax
    jz .bad
    say "  wrote "
    lea rcx, [path]
    call print_z
    say 13, 10
    inc qword [named]
    jmp .p
.done:
    add rsp, 40
    ret
.bad:
    lea rcx, [e_write]
    call fatal

; fatal_fn once we've started writing: take back whatever this run made
cleanup:
    push rbx
    sub rsp, 32
    mov rcx, [outh]
    test rcx, rcx
    jz .closed
    call file_close
    mov qword [outh], 0
.closed:
    xor ebx, ebx
.p:
    lea rcx, [path]
    mov rdx, rbx
    lea r8, [s_part]
    call piece_path
    lea rcx, [path]
    call file_delete
    cmp rbx, [named]
    jae .n
    lea rcx, [path]
    mov rdx, rbx
    lea r8, [s_ext]
    call piece_path
    lea rcx, [path]
    call file_delete
.n:
    inc rbx
    cmp rbx, [piece]
    jbe .p
    add rsp, 32
    pop rbx
    ret

; rcx = a path or wildcard. adds what it matches to files
add_files:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov ecx, NAMES
    call mem_alloc
    mov rcx, rbx
    mov rdx, rax
    mov r8d, NAMES
    call file_find
    test rax, rax
    jz .none
    mov rcx, [nfiles]
    lea rsi, [rcx+rax]
    cmp rsi, MAXF
    ja .many
    lea rdi, [files]
    lea rdi, [rdi+rcx*8]
    mov [nfiles], rsi
    mov rsi, rdx
    mov rcx, rax
    rep movsq
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.none:
    lea rcx, [e_src]
    call print_z
    mov rcx, rbx
    call fatal
.many:
    lea rcx, [e_many]
    call fatal

; rcx = path. rax = it mapped, dies unless it's a plain stream like the ones before
open_tok:
    push rbx
    push rsi
    sub rsp, 40
    mov rbx, rcx
    call file_map
    lea rsi, [e_open]
    test rax, rax
    jz .bad
    lea rsi, [e_tok]
    cmp rdx, TF_SIZE
    jb .bad
    mov rcx, TF_MAGIC_V
    cmp [rax+TF_MAGIC], rcx
    jne .bad
    cmp qword [rax+TF_VOCAB], VOCAB
    jne .bad
    sub rdx, TF_SIZE
    shr rdx, 1
    cmp [rax+TF_NTOK], rdx
    ja .bad                     ; cut short
    lea rsi, [e_plain]
    cmp qword [rax+TF_BLOCK], 0
    jne .bad
    test qword [rax+TF_FLAGS], 1
    jnz .bad
    lea rsi, [e_hash]
    mov rcx, [rax+TF_HASH]
    cmp qword [hash], 0
    jne .have
    mov [hash], rcx
.have:
    cmp rcx, [hash]
    jne .bad
    add rsp, 40
    pop rsi
    pop rbx
    ret
.bad:
    mov rcx, rsi
    call print_z
    mov rcx, rbx
    call fatal

alloc:
    sub rsp, 40
    mov rcx, [look]
    shl rcx, 2
    call mem_alloc
    mov [wlen], rax
    mov rcx, [look]
    shl rcx, 2
    call mem_alloc
    mov [wslot], rax
    xor ecx, ecx
.s:
    mov [rax+rcx*4], ecx
    inc rcx
    cmp rcx, [look]
    jb .s
    mov rcx, [look]
    imul rcx, [ctx]
    add rcx, rcx
    call mem_alloc
    mov [wbuf], rax
    mov eax, CHUNK
    xor edx, edx
    div qword [rowlen]
    mov [rpp], rax
    imul rax, [rowlen]
    lea rcx, [rax*2+TF_SIZE]
    call mem_alloc
    mov [obuf], rax
    add rsp, 40
    ret

; the next document that has anything in it: r8 = its first token, r9 = its
; length without the <|bos|>. eax = 0 when the inputs are used up
next_doc:
    push rbx
    sub rsp, 32
.again:
    cmp qword [base], 0
    je .file
    mov rax, [pos]
    mov rdx, [endp]
.skip:
    cmp rax, rdx
    jae .file
    cmp word [rax], TOK_BOS
    je .at
    cmp word [rax], VOCAB
    jae .range
    inc qword [t_stray]
    add rax, 2
    jmp .skip
.at:
    add rax, 2
    mov r8, rax
.len:
    cmp rax, rdx
    jae .end
    movzx ecx, word [rax]
    cmp ecx, TOK_BOS
    je .end
    cmp ecx, VOCAB
    jae .range
    add rax, 2
    jmp .len
.end:
    mov [pos], rax
    mov r9, rax
    sub r9, r8
    shr r9, 1
    jnz .got
    inc qword [t_empty]
    jmp .again
.got:
    mov eax, 1
    add rsp, 32
    pop rbx
    ret
.file:
    mov rcx, [base]
    test rcx, rcx
    jz .open
    call file_unmap
    mov qword [base], 0
.open:
    mov rax, [curf]
    cmp rax, [nfiles]
    jae .none
    lea rcx, [files]
    mov rcx, [rcx+rax*8]
    mov [curname], rcx
    inc qword [curf]
    call open_tok
    mov [base], rax
    lea rcx, [rax+TF_SIZE]
    mov [pos], rcx
    mov rdx, [rax+TF_NTOK]
    lea rcx, [rcx+rdx*2]
    mov [endp], rcx
    jmp .again
.none:
    xor eax, eax
    add rsp, 32
    pop rbx
    ret
.range:
    lea rcx, [e_range]
    call print_z
    mov rcx, [curname]
    call fatal

; tops the window back up to look documents
refill:
    push rsi
    push rdi
    sub rsp, 40
.more:
    mov rax, [nwin]
    cmp rax, [look]
    jae .done
    call next_doc
    test eax, eax
    jz .done
    mov rax, [nwin]
    mov rcx, [wlen]
    mov [rcx+rax*4], r9d
    mov rcx, [wslot]
    mov edi, [rcx+rax*4]
    imul rdi, [ctx]
    add rdi, rdi
    add rdi, [wbuf]
    mov rsi, r8
    mov rcx, r9
    cmp rcx, [ctx]
    cmova rcx, [ctx]
    rep movsw
    inc qword [nwin]
    jmp .more
.done:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; rcx = window index, rdx = tokens of it to take, rdi = where in the row. writes
; <|bos|> and those, then closes the gap in the window. leaves rdi after them
take:
    push rsi
    mov word [rdi], TOK_BOS
    add rdi, 2
    mov r8, [wslot]
    mov r9d, [r8+rcx*4]         ; its slot, free again after this
    mov eax, r9d
    imul rax, [ctx]
    mov rsi, [wbuf]
    lea rsi, [rsi+rax*2]
    mov r10, rcx
    mov rcx, rdx
    rep movsw
    mov r11, rdi
    ; shift the younger ones down, the freed slot goes to the back
    mov rcx, [look]
    sub rcx, r10
    dec rcx
    lea rdi, [r8+r10*4]
    lea rsi, [rdi+4]
    rep movsd
    mov [rdi], r9d
    mov rcx, [nwin]
    sub rcx, r10
    dec rcx
    mov rdi, [wlen]
    lea rdi, [rdi+r10*4]
    lea rsi, [rdi+4]
    rep movsd
    dec qword [nwin]
    mov rdi, r11
    pop rsi
    ret

; rdi = the next token of the row, rbx = room left in it
pack:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
.row:
    cmp qword [maxtok], 0
    je .start
    mov rax, [t_rows]
    inc rax
    imul rax, [rowlen]
    cmp rax, [maxtok]
    jg .done
.start:
    xor eax, eax
    mov [p_whole], rax
    mov [p_crop], rax
    mov [p_in], rax
    mov [p_cut], rax
    mov [p_pad], rax
    mov rax, [nrow]
    imul rax, [rowlen]
    mov rdi, [obuf]
    lea rdi, [rdi+rax*2+TF_SIZE]
    mov rbx, [rowlen]
.pick:
    test rbx, rbx
    jz .full
    call refill
    cmp qword [nwin], 0
    je .short
    cmp rbx, 1
    je .pad
    ; longest that fits, the oldest of those
    mov rsi, [wlen]
    mov r8, [nwin]
    xor ecx, ecx
    xor r9d, r9d                ; best length + 1, 0 = none
.scan:
    mov eax, [rsi+rcx*4]
    inc eax
    cmp rax, rbx
    ja .no
    cmp eax, r9d
    jbe .no
    mov r9d, eax
    mov r10, rcx
.no:
    inc rcx
    cmp rcx, r8
    jb .scan
    test r9d, r9d
    jz .crop
    sub rbx, r9
    add [p_in], r9
    inc qword [p_whole]
    mov rcx, r10
    lea rdx, [r9-1]
    call take
    jmp .pick
.crop:
    xor ecx, ecx                ; which one: the oldest
    cmp qword [shortest], 0
    je .cut
    mov edx, 1
.min:
    cmp rdx, r8
    jae .cut
    mov eax, [rsi+rdx*4]
    cmp eax, [rsi+rcx*4]
    cmovb rcx, rdx
    inc rdx
    jmp .min
.cut:
    mov eax, [rsi+rcx*4]
    inc rax
    add [p_in], rax
    sub rax, rbx
    add [p_cut], rax
    inc qword [p_crop]
    lea rdx, [rbx-1]
    call take
    jmp .full
.pad:
    ; room for a <|bos|> and nothing after it, not worth a document
    mov word [rdi], TOK_BOS
    inc qword [p_pad]
.full:
    mov rax, [p_whole]
    add [t_whole], rax
    add [pdocs], rax
    mov rax, [p_crop]
    add [t_crop], rax
    add [pdocs], rax
    mov rax, [p_in]
    add [t_in], rax
    mov rax, [p_cut]
    add [t_cut], rax
    mov rax, [p_pad]
    add [t_pad], rax
    inc qword [t_rows]
    inc qword [nrow]
    mov rax, [nrow]
    cmp rax, [rpp]
    jb .row
    call finish_piece
    jmp .row
.short:
    mov rax, [p_in]
    add [t_in], rax
    mov [t_left], rax
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; fisher-yates over the piece's rows
shuffle:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, [nrow]
.i:
    cmp rbx, 1
    jbe .done
    lea rcx, [rng]
    call rng_next
    xor edx, edx
    div rbx                     ; j in [0, i]
    dec rbx
    cmp rdx, rbx
    je .i
    mov rsi, rbx
    imul rsi, [rowlen]
    imul rdx, [rowlen]
    mov rax, [obuf]
    lea rsi, [rax+rsi*2+TF_SIZE]
    lea rdi, [rax+rdx*2+TF_SIZE]
    mov rcx, [rowlen]
.swap:
    mov ax, [rsi]
    mov dx, [rdi]
    mov [rsi], dx
    mov [rdi], ax
    add rsi, 2
    add rdi, 2
    dec rcx
    jnz .swap
    jmp .i
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; writes the piece as <prefix>_NNN.part, name_pieces renames it
finish_piece:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    cmp qword [nrow], 0
    je .done
    call shuffle
    mov rbx, [obuf]
    mov rdi, rbx
    mov ecx, TF_SIZE / 8
    xor eax, eax
    rep stosq
    mov rax, TF_MAGIC_V
    mov [rbx+TF_MAGIC], rax
    mov rax, [nrow]
    imul rax, [rowlen]
    mov [rbx+TF_NTOK], rax
    mov qword [rbx+TF_FLAGS], TF_DISJ | TF_PART
    mov rax, [pdocs]
    mov [rbx+TF_NDOCS], rax
    mov qword [rbx+TF_VOCAB], VOCAB
    mov rax, [hash]
    mov [rbx+TF_HASH], rax
    mov rax, [ctx]
    mov [rbx+TF_BLOCK], rax
    lea rcx, [path]
    mov rdx, [piece]
    lea r8, [s_part]
    call piece_path
    lea rcx, [path]
    call file_create
    cmp rax, -1
    je .bad
    mov [outh], rax
    mov rcx, rax
    mov rdx, rbx
    mov r8, [rbx+TF_NTOK]
    lea r8, [r8*2+TF_SIZE]
    call file_write
    test eax, eax
    jz .bad
    mov rcx, [outh]
    call file_close
    mov qword [outh], 0
    inc qword [piece]
    mov qword [nrow], 0
    mov qword [pdocs], 0
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call fatal

report:
    push rbx
    sub rsp, 32
    say "  "
    mov rcx, [t_rows]
    call print_dec
    say " rows of "
    mov rcx, [rowlen]
    call print_dec
    say " tokens in "
    mov rcx, [piece]
    call print_dec
    say " files", 13, 10, "  documents: "
    mov rcx, [t_whole]
    call print_dec
    say " whole, "
    mov rcx, [t_crop]
    call print_dec
    say " cropped, "
    mov rcx, [t_empty]
    call print_dec
    say " empty ones skipped", 13, 10, "  tokens in "
    mov rcx, [t_in]
    call print_dec
    say ", kept "
    mov rbx, [t_in]
    sub rbx, [t_cut]
    sub rbx, [t_left]
    mov rcx, rbx
    call print_dec
    say ", cropped away "
    mov rcx, [t_cut]
    call print_dec
    say " ("
    cvtsi2sd xmm0, qword [t_cut]
    mov eax, 1
    cmp qword [t_in], 0
    cmovne rax, [t_in]
    cvtsi2sd xmm1, rax
    divsd xmm0, xmm1
    mulsd xmm0, [c_100]
    mov edx, 2
    call print_fixed
    say "%)", 13, 10, "  unfinished last row "
    mov rcx, [t_left]
    call print_dec
    say " tokens, lone <|bos|> filling "
    mov rcx, [t_pad]
    call print_dec
    cmp qword [t_stray], 0
    je .time
    say ", before a first <|bos|> "
    mov rcx, [t_stray]
    call print_dec
.time:
    say 13, 10, "  "
    mov rcx, [t0]
    call time_since
    movq rbx, xmm0
    mov edx, 1
    call print_fixed
    say " s, "
    cvtsi2sd xmm0, qword [t_in]
    movq xmm1, rbx
    divsd xmm0, xmm1
    divsd xmm0, [c_1e6]
    mov edx, 1
    call print_fixed
    say "M tokens/s in", 13, 10
    add rsp, 32
    pop rbx
    ret
