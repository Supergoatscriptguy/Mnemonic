; cleanval [val.tok out.tok pattern]
; the val shard without the documents that also sit, token for token, in the training
; files (the pattern, minus the val file itself). fineweb-edu repeats pages across
; shards, so without this part of the val loss is measured on text the model trained on.
; defaults: datasets\fineweb\shard_01822.tok datasets\fineweb\val_clean.tok
;           datasets\fineweb\shard_*.tok
; uses: tokenizer\tok tokenizer\pretok
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"

extern ExitProcess

SLOTS  equ 1 << 18              ; val has ~53K docs
MAXDOC equ 1 << 17
MAXF   equ 4096
ROWTOK equ 160 * 2048 + 1       ; what large's val reads, to report on it

FNV_BASIS equ 0xcbf29ce484222325
FNV_PRIME equ 0x100000001b3

section .rdata
d_val   db "datasets\fineweb\shard_01822.tok", 0
d_out   db "datasets\fineweb\val_clean.tok", 0
d_pat   db "datasets\fineweb\shard_*.tok", 0
e_open  db "can't read the val file", 0
e_docs  db "too many val documents", 0
e_train db "not a .tok file in the training set", 0
e_short db "shorter than its header says: ", 0
e_write db "couldn't write the clean val file", 0
c_100   dq 100.0

section .bss
alignb 8
p_val    resq 1
p_out    resq 1
p_pat    resq 1
vbase    resq 1
vn       resq 1                 ; val tokens
ndocs    resq 1
dstart   resq MAXDOC            ; first token after each doc's BOS
dlen     resq MAXDOC
dhash    resq MAXDOC
tkey     resq SLOTS             ; the set of val hashes, 0 = empty
tfound   resb SLOTS             ; 1 = it's in the training files
names    resq 1
nfiles   resq 1
trdocs   resq 1
outbuf   resq 1
hdr      resb TF_SIZE

section .text

global start
start:
    sub rsp, 40
    call lib_init
    lea rax, [d_val]
    mov [p_val], rax
    lea rax, [d_out]
    mov [p_out], rax
    lea rax, [d_pat]
    mov [p_pat], rax
    cmp qword [argc], 2
    jb .args
    mov rax, [argv+8]
    mov [p_val], rax
    cmp qword [argc], 3
    jb .args
    mov rax, [argv+16]
    mov [p_out], rax
    cmp qword [argc], 4
    jb .args
    mov rax, [argv+24]
    mov [p_pat], rax
.args:
    xor ecx, ecx
    call pool_init
    call load_val
    call find_train
    lea rcx, [scan_files]
    xor edx, edx
    mov r8, [nfiles]
    mov r9d, 1
    call par_for
    call report
    call write_out
    xor ecx, ecx
    call ExitProcess

; hashes [rsi, rsi + rcx*2) -> rax. never 0
hash_toks:
    mov rax, FNV_BASIS
    mov r8, FNV_PRIME
    xor edx, edx
    test rcx, rcx
    jz .fin
.l:
    movzx r9d, word [rsi+rdx*2]
    xor rax, r9
    imul rax, r8
    inc rdx
    cmp rdx, rcx
    jb .l
.fin:
    ; spread the bits, the table index is the low ones
    mov rdx, rax
    shr rdx, 32
    xor rax, rdx
    mov rdx, 0xd6e8feb86659fd93
    imul rax, rdx
    mov rdx, rax
    shr rdx, 32
    xor rax, rdx
    jnz .ok
    inc eax
.ok:
    ret

load_val:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rcx, [p_val]
    call file_map
    test rax, rax
    jz .bad
    mov [vbase], rax
    cmp rdx, TF_SIZE
    jb .bad
    mov rcx, TF_MAGIC_V
    cmp [rax+TF_MAGIC], rcx
    jne .bad
    sub rdx, TF_SIZE
    shr rdx, 1
    cmp [rax+TF_NTOK], rdx
    ja .short                   ; or the walk below runs off the mapping
    mov rcx, [rax+TF_NTOK]
    mov [vn], rcx
    ; docs: each BOS starts one
    lea rbx, [rax+TF_SIZE]      ; tokens
    xor edi, edi                ; docs
    xor ecx, ecx                ; token
.d:
    cmp rcx, [vn]
    jae .hash
    cmp word [rbx+rcx*2], TOK_BOS
    jne .n
    cmp rdi, MAXDOC
    jae .many
    lea rax, [dstart]
    lea rdx, [rcx+1]
    mov [rax+rdi*8], rdx
    test rdi, rdi
    jz .first
    ; the doc before ends here
    lea rax, [dstart]
    mov rdx, rcx
    sub rdx, [rax+rdi*8-8]
    lea rax, [dlen]
    mov [rax+rdi*8-8], rdx
.first:
    inc rdi
.n:
    inc rcx
    jmp .d
.hash:
    mov [ndocs], rdi
    test rdi, rdi
    jz .bad
    lea rax, [dstart]
    mov rdx, [vn]
    sub rdx, [rax+rdi*8-8]
    lea rax, [dlen]
    mov [rax+rdi*8-8], rdx
    xor edi, edi
.h:
    cmp rdi, [ndocs]
    jae .done
    lea rax, [dstart]
    mov rax, [rax+rdi*8]
    lea rsi, [rbx+rax*2]
    lea rax, [dlen]
    mov rcx, [rax+rdi*8]
    call hash_toks
    lea rcx, [dhash]
    mov [rcx+rdi*8], rax
    ; into the set, linear probing
    mov rcx, rax
    and ecx, SLOTS - 1
    lea rdx, [tkey]
.probe:
    cmp qword [rdx+rcx*8], 0
    je .put
    cmp [rdx+rcx*8], rax
    je .next
    inc ecx
    and ecx, SLOTS - 1
    jmp .probe
.put:
    mov [rdx+rcx*8], rax
.next:
    inc rdi
    jmp .h
.done:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_open]
    call fatal
.many:
    lea rcx, [e_docs]
    call fatal
.short:
    lea rcx, [e_short]
    call print_z
    mov rcx, [p_val]
    call fatal

; the training files, without the val file
find_train:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ecx, MAXF * 300
    call mem_alloc
    mov rbx, rax
    mov rcx, [p_pat]
    mov rdx, rbx
    mov r8d, MAXF * 300
    call file_find
    mov [names], rdx
    ; drop the val file from the list
    xor esi, esi                ; kept
    xor ecx, ecx
    mov rdi, rax                ; matches
.f:
    cmp rcx, rdi
    jae .done
    mov r8, [rdx+rcx*8]
    mov r9, [p_val]
    xor r10d, r10d
.c:
    mov r11b, [r8+r10]
    cmp r11b, [r9+r10]
    jne .keep
    test r11b, r11b
    jz .skip
    inc r10
    jmp .c
.keep:
    mov [rdx+rsi*8], r8
    inc rsi
.skip:
    inc rcx
    jmp .f
.done:
    mov [nfiles], rsi
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; par_for worker over files [rdx, r8): mark every val doc found in them
scan_files:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r12, rdx                ; file
    mov r13, r8                 ; end
.file:
    cmp r12, r13
    jae .out
    mov rax, [names]
    mov rcx, [rax+r12*8]
    call file_map
    test rax, rax
    jz .bad
    mov r14, rax
    cmp rdx, TF_SIZE
    jb .bad
    mov rcx, TF_MAGIC_V
    cmp [rax+TF_MAGIC], rcx
    jne .bad
    sub rdx, TF_SIZE
    shr rdx, 1
    cmp [rax+TF_NTOK], rdx
    ja .short
    lea rbx, [rax+TF_SIZE]      ; tokens
    mov r15, [rax+TF_NTOK]
    lea r15, [rbx+r15*2]        ; end
    xor edi, edi                ; docs in this file
    ; to the first BOS
.skip:
    cmp rbx, r15
    jae .close
    movzx eax, word [rbx]
    add rbx, 2
    cmp eax, TOK_BOS
    jne .skip
.doc:
    ; hash up to the next BOS
    mov rax, FNV_BASIS
    mov r8, FNV_PRIME
.t:
    cmp rbx, r15
    jae .end
    movzx edx, word [rbx]
    add rbx, 2
    cmp edx, TOK_BOS
    je .end
    xor rax, rdx
    imul rax, r8
    jmp .t
.end:
    mov rdx, rax
    shr rdx, 32
    xor rax, rdx
    mov rdx, 0xd6e8feb86659fd93
    imul rax, rdx
    mov rdx, rax
    shr rdx, 32
    xor rax, rdx
    jnz .nz
    inc eax
.nz:
    inc rdi
    mov rcx, rax
    and ecx, SLOTS - 1
    lea r9, [tkey]
    lea r10, [tfound]
.probe:
    mov rdx, [r9+rcx*8]
    test rdx, rdx
    jz .next
    cmp rdx, rax
    je .hit
    inc ecx
    and ecx, SLOTS - 1
    jmp .probe
.hit:
    mov byte [r10+rcx], 1       ; several threads may, they all write 1
.next:
    cmp rbx, r15
    jb .doc
.close:
    lock add [trdocs], rdi
    mov rcx, r14
    call file_unmap
    inc r12
    jmp .file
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
.bad:
    lea rcx, [e_train]
    call fatal
.short:
    lea rcx, [e_short]
    call print_z
    mov rax, [names]
    mov rcx, [rax+r12*8]
    call fatal

; ecx = doc. eax = 1 if its hash was found
found:
    lea rax, [dhash]
    mov rax, [rax+rcx*8]
    mov rcx, rax
    and ecx, SLOTS - 1
    lea rdx, [tkey]
.probe:
    cmp [rdx+rcx*8], rax
    je .at
    inc ecx
    and ecx, SLOTS - 1
    jmp .probe
.at:
    lea rdx, [tfound]
    movzx eax, byte [rdx+rcx]
    ret

report:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    xor ebx, ebx                ; doc
    xor esi, esi                ; found docs
    xor edi, edi                ; found tokens
    xor r12d, r12d              ; found tokens within the first ROWTOK
.d:
    cmp rbx, [ndocs]
    jae .out
    mov rcx, rbx
    call found
    test eax, eax
    jz .n
    inc rsi
    lea rax, [dlen]
    mov rax, [rax+rbx*8]
    inc rax                     ; with its BOS
    add rdi, rax
    lea rcx, [dstart]
    mov rcx, [rcx+rbx*8]
    dec rcx                     ; where its BOS is
    mov rdx, ROWTOK
    sub rdx, rcx
    jle .n
    cmp rax, rdx
    cmova rax, rdx
    add r12, rax
.n:
    inc rbx
    jmp .d
.out:
    say "  training: "
    mov rcx, [nfiles]
    call print_dec
    say " files, "
    mov rcx, [trdocs]
    call print_dec
    say " documents", 13, 10, "  val: "
    mov rcx, [ndocs]
    call print_dec
    say " documents, "
    mov rcx, rsi
    call print_dec
    say " of them in training ("
    cvtsi2sd xmm0, rsi
    mulsd xmm0, [c_100]
    cvtsi2sd xmm1, qword [ndocs]
    divsd xmm0, xmm1
    mov edx, 2
    call print_fixed
    say "% of docs, "
    cvtsi2sd xmm0, rdi
    mulsd xmm0, [c_100]
    cvtsi2sd xmm1, qword [vn]
    divsd xmm0, xmm1
    mov edx, 2
    call print_fixed
    say "% of tokens)", 13, 10, "  in the first 160 x 2048 tokens: "
    cvtsi2sd xmm0, r12
    mulsd xmm0, [c_100]
    mov rax, ROWTOK
    cvtsi2sd xmm1, rax
    divsd xmm0, xmm1
    mov edx, 2
    call print_fixed
    say "% of tokens are repeats", 13, 10
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; the val header, then BOS + tokens of every doc not found
write_out:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rcx, [vn]
    lea rcx, [rcx*2+TF_SIZE]
    call mem_alloc
    mov [outbuf], rax
    mov r12, rax
    mov rsi, [vbase]
    mov rdi, rax
    mov ecx, TF_SIZE
    rep movsb
    mov qword [r12+TF_FLAGS], 0
    mov qword [r12+TF_BLOCK], 0
    xor ebx, ebx                ; doc
    xor r13d, r13d              ; kept
.d:
    cmp rbx, [ndocs]
    jae .w
    mov rcx, rbx
    call found
    test eax, eax
    jnz .n
    inc r13
    mov word [rdi], TOK_BOS
    add rdi, 2
    lea rax, [dstart]
    mov rax, [rax+rbx*8]
    mov rsi, [vbase]
    lea rsi, [rsi+rax*2+TF_SIZE]
    lea rax, [dlen]
    mov rcx, [rax+rbx*8]
    rep movsw
.n:
    inc rbx
    jmp .d
.w:
    mov rax, rdi
    sub rax, r12
    sub rax, TF_SIZE
    shr rax, 1
    mov [r12+TF_NTOK], rax
    mov [r12+TF_NDOCS], r13
    mov rbx, rdi
    sub rbx, r12                ; bytes
    mov rcx, [p_out]
    call file_create
    cmp rax, -1
    je .bad
    mov rsi, rax
    mov rcx, rax
    mov rdx, r12
    mov r8, rbx
    call file_write
    test eax, eax
    jz .bad
    mov rcx, rsi
    call file_close
    say "  wrote "
    mov rcx, [p_out]
    call print_z
    say ": "
    mov rcx, r13
    call print_dec
    say " documents, "
    mov rcx, [r12+TF_NTOK]
    call print_dec
    say " tokens", 13, 10
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call fatal
