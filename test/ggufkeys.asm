; reads scratch\restest\tiny.gguf, which test.bat has bin\gguf write from the
; trainer tests' checkpoint: the special token ids llama.cpp stops on and the size
; of the vocab. without eom a drawn <|bos|> wouldn't end a reply and nothing else
; here would notice.
; then the two tables. `ggufkeys make` turns the same checkpoint into an untied=1
; embed_norm=1 one (U = -E, so the two can't be mistaken for each other), test.bat
; exports that and the plain one, and the tensors get compared here
; uses: chat\quant
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "train/train.inc"
%include "test/check.inc"
%include "chat/model.inc"

NKEYS equ 5
TY_F32  equ 0
TY_Q8_0 equ 8
; an open gguf
GG_BASE equ 0
GG_N    equ 8                   ; tensors
GG_INFO equ 16
GG_DATA equ 24
GG_SIZE equ 32

section .rdata
path     db "scratch\restest\tiny.gguf", 0
k_bos    db "tokenizer.ggml.bos_token_id", 0
k_eos    db "tokenizer.ggml.eos_token_id", 0
k_eot    db "tokenizer.ggml.eot_token_id", 0
k_eom    db "tokenizer.ggml.eom_token_id", 0
k_toks   db "tokenizer.ggml.tokens", 0
m_bos    db "bos_token_id is <|bos|>", 0
m_eos    db "eos_token_id is <|end|>", 0
m_eot    db "eot_token_id is <|end|>", 0
m_eom    db "eom_token_id is <|bos|>", 0
m_toks   db "a token text for every id", 0
m_open   db "the exported file is there and is gguf", 0
ck_path  db "checkpoints\restest_a\step_00000040.ckpt", 0
ck_untie db "scratch\restest\untied.ckpt", 0
ck_norm  db "scratch\restest\normonly.ckpt", 0
p_tied   db "scratch\restest\tied32.gguf", 0
p_unt    db "scratch\restest\untied32.gguf", 0
p_unt4   db "scratch\restest\untied4.gguf", 0
n_embd   db "token_embd.weight", 0
n_out    db "output.weight", 0
m_make   db "a tied checkpoint to make the untied one from", 0
m_gg     db "the tied and untied exports are there", 0
m_noout  db "tied: no output.weight", 0
m_asis   db "tied: token_embd is E as it was", 0
m_u      db "untied: output.weight is U, d x vocab", 0
m_rows   db "untied: every token_embd row is E_i / sqrt(mean(E_i^2) + 1e-5)", 0
m_rest   db "untied: the same other tensors as the tied export", 0
m_q4     db "untied q4_0: both tables q8_0, d x vocab", 0
c_eps    dq 1e-5
c_rtol   dq 2.0e-6              ; the trainer's f32 sum is off by some ulps
m_bits   db "untied: and they're enorm_row's bits, the trainer kernel's arithmetic", 0
align 8
keys     dq k_bos, k_eos, k_eot, k_eom, k_toks
names    dq m_bos, m_eos, m_eot, m_eom, m_toks
want     dq TOK_BOS, TOK_END, TOK_END, TOK_BOS, VOCAB
; bytes per value by gguf type, 0 = string or array
sizes    db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8

section .bss
alignb 8
got      resq NKEYS             ; a u32 key's value, or the array's length
hdr      resb CK_SIZE
ggt      resb GG_SIZE
ggu      resb GG_SIZE
gg4      resb GG_SIZE
ck       resq 1
E        resq 1                 ; in the mapped checkpoint
V        resq 1
D        resq 1
NE       resq 1                 ; V * D

section .text

global start
start:
    sub rsp, 40
    call lib_init
    lea rcx, [ck_path]
    call file_map
    test rax, rax
    jz .nock
    mov [ck], rax
    cmp qword [rax+CK_UNTIED], 0
    jne .nock
    cmp qword [rax+CK_ENORM], 0
    jne .nock
    mov rcx, [rax+CK_V]
    mov [V], rcx
    mov rdx, [rax+CK_D]
    mov [D], rdx
    imul rcx, rdx
    mov [NE], rcx
    add rax, CK_SIZE
    mov [E], rax
    cmp qword [argc], 2
    jae make
    lea rdi, [got]
    mov ecx, NKEYS
    mov rax, -1
    rep stosq
    lea rcx, [path]
    call file_map
    test rax, rax
    jz .nofile
    mov rsi, rax
    lea r12, [rax+rdx]          ; end of the file
    cmp dword [rsi], 'GGUF'
    jne .nofile
    mov [ggt+GG_BASE], rax
    call walk
.report:
    xor ebx, ebx
.r:
    lea rax, [got]
    mov rcx, [rax+rbx*8]
    lea rax, [want]
    cmp rcx, [rax+rbx*8]
    sete cl
    movzx ecx, cl
    lea rax, [names]
    mov rdx, [rax+rbx*8]
    call t_ok
    inc ebx
    cmp ebx, NKEYS
    jb .r
    jmp tables
.nofile:
    xor ecx, ecx
    lea rdx, [m_open]
    call t_ok
    jmp t_done
.nock:
    xor ecx, ecx
    lea rdx, [m_make]
    call t_ok
    jmp t_done

; jumped to with rsp = 40 short of the entry's, so calls are aligned
make:
    mov rsi, [ck]
    lea rdi, [hdr]
    mov ecx, CK_SIZE
    rep movsb
    mov qword [hdr+CK_ENORM], 1
    ; the norm without a second table, which gguf has to refuse
    lea rcx, [ck_norm]
    xor edx, edx
    call writeck
    mov rcx, [NE]
    shl rcx, 2
    call mem_alloc
    mov r8, rax
    mov rdx, [E]
    xor ecx, ecx
.neg:
    mov eax, [rdx+rcx*4]
    xor eax, 0x80000000
    mov [r8+rcx*4], eax
    inc rcx
    cmp rcx, [NE]
    jb .neg
    mov qword [hdr+CK_UNTIED], 1
    mov rax, [NE]
    add [hdr+CK_NP], rax
    lea rcx, [ck_untie]
    mov rdx, r8
    call writeck
    xor ecx, ecx
    call ExitProcess

; rcx = path, rdx = U or 0. hdr, E, U, then the rest of the params (no adam, gguf
; doesn't read it)
writeck:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rdx
    call file_create
    mov rbx, rax
    mov rcx, rax
    lea rdx, [hdr]
    mov r8d, CK_SIZE
    call file_write
    mov rcx, rbx
    mov rdx, [E]
    mov r8, [NE]
    shl r8, 2
    call file_write
    test rsi, rsi
    jz .rest
    mov rcx, rbx
    mov rdx, rsi
    mov r8, [NE]
    shl r8, 2
    call file_write
.rest:
    mov rax, [ck]
    mov r8, [rax+CK_NP]
    sub r8, [NE]
    shl r8, 2
    mov rdx, [NE]
    mov rax, [E]
    lea rdx, [rax+rdx*4]
    mov rcx, rbx
    call file_write
    mov rcx, rbx
    call file_close
    add rsp, 40
    pop rsi
    pop rbx
    ret

; jumped to, like make
tables:
    lea rcx, [p_tied]
    lea rdx, [ggt]
    call gg_open
    mov ebx, eax
    lea rcx, [p_unt]
    lea rdx, [ggu]
    call gg_open
    and ebx, eax
    lea rcx, [p_unt4]
    lea rdx, [gg4]
    call gg_open
    and ebx, eax
    mov ecx, ebx
    lea rdx, [m_gg]
    call t_ok
    test ebx, ebx
    jz t_done

    lea rcx, [ggt]
    lea rdx, [n_out]
    call gg_get
    test rax, rax
    sete cl
    movzx ecx, cl
    lea rdx, [m_noout]
    call t_ok

    lea rcx, [ggt]
    lea rdx, [n_embd]
    call gg_get
    xor ebx, ebx
    test rax, rax
    jz .asis
    mov rsi, rax
    mov rdi, [E]
    mov rcx, [NE]
    repe cmpsd
    sete bl
.asis:
    mov ecx, ebx
    lea rdx, [m_asis]
    call t_ok

    lea rcx, [ggu]
    lea rdx, [n_out]
    call gg_get
    xor ebx, ebx
    test rax, rax
    jz .u
    cmp edx, TY_F32
    jne .u
    cmp r8, [D]
    jne .u
    cmp r9, [V]
    jne .u
    mov rdi, rax
    mov rsi, [E]
    xor ecx, ecx
.neg:
    mov eax, [rsi+rcx*4]
    xor eax, 0x80000000
    cmp eax, [rdi+rcx*4]
    jne .u
    inc rcx
    cmp rcx, [NE]
    jb .neg
    mov ebx, 1
.u:
    mov ecx, ebx
    lea rdx, [m_u]
    call t_ok

    ; y_i * sqrt(mean(x_i^2) + eps) has to give x_i back
    lea rcx, [ggu]
    lea rdx, [n_embd]
    call gg_get
    xor ebx, ebx
    test rax, rax
    jz .rows
    cmp edx, TY_F32
    jne .rows
    cmp r8, [D]
    jne .rows
    cmp r9, [V]
    jne .rows
    mov rdi, rax                ; y
    mov rsi, [E]                ; x
    mov r12, [V]
    mov r8, [D]
    vcvtsi2sd xmm5, xmm5, r8
.row:
    vxorpd xmm0, xmm0, xmm0
    xor ecx, ecx
.sq:
    vcvtss2sd xmm1, xmm1, [rsi+rcx*4]
    vfmadd231sd xmm0, xmm1, xmm1
    inc rcx
    cmp rcx, r8
    jb .sq
    vdivsd xmm0, xmm0, xmm5
    vaddsd xmm0, xmm0, [c_eps]
    vsqrtsd xmm0, xmm0, xmm0
    xor ecx, ecx
.back:
    vcvtss2sd xmm1, xmm1, [rsi+rcx*4]
    vcvtss2sd xmm2, xmm2, [rdi+rcx*4]
    vmulsd xmm2, xmm2, xmm0
    vsubsd xmm2, xmm2, xmm1
    vmovq rax, xmm2             ; |y s - x| <= tol |x|
    btr rax, 63
    vmovq xmm2, rax
    vmovq rax, xmm1
    btr rax, 63
    vmovq xmm1, rax
    vmulsd xmm1, xmm1, [c_rtol]
    vucomisd xmm1, xmm2
    jb .rows
    inc rcx
    cmp rcx, r8
    jb .back
    lea rsi, [rsi+r8*4]
    lea rdi, [rdi+r8*4]
    dec r12
    jnz .row
    mov ebx, 1
.rows:
    mov ecx, ebx
    lea rdx, [m_rows]
    call t_ok

    xor ebx, ebx
    lea rcx, [ggu]
    lea rdx, [n_embd]
    call gg_get
    test rax, rax
    jz .bits
    mov rdi, rax
    mov rsi, [E]
    mov rcx, [D]
    shl rcx, 2
    call mem_alloc
    mov r13, rax
    mov r12, [V]
.bit:
    mov rcx, rsi
    mov rdx, [D]
    mov r8, r13
    call enorm_row
    mov rcx, [D]
    push rsi
    mov rsi, r13
    repe cmpsd                  ; rdi ends up on the next row
    pop rsi
    jne .bits
    mov rax, [D]
    lea rsi, [rsi+rax*4]
    dec r12
    jnz .bit
    mov ebx, 1
.bits:
    mov ecx, ebx
    lea rdx, [m_bits]
    call t_ok

    ; every tensor of the tied file but the table, byte for byte, and one extra
    xor ebx, ebx
    mov rax, [ggt+GG_N]
    inc rax
    cmp rax, [ggu+GG_N]
    jne .rest
    mov r12, [ggt+GG_INFO]
    mov r13, [ggt+GG_N]
.t:
    mov rsi, r12
    call gg_info
    mov r12, rsi
    cmp rdi, 17                 ; token_embd.weight
    jne .cmp
    cmp dword [r14], 'toke'
    je .next
.cmp:
    mov r15, [ggt+GG_DATA]
    add r15, rdx                ; its data
    imul r8, r9                 ; (r9 = 1 for a vector)
    mov [rsp+32], r8
    lea rcx, [ggu]
    mov rdx, r14
    mov r8, rdi
    call gg_find
    test rax, rax
    jz .rest
    mov rsi, r15
    mov rdi, rax
    mov rcx, [rsp+32]
    repe cmpsd
    jne .rest
.next:
    dec r13
    jnz .t
    mov ebx, 1
.rest:
    mov ecx, ebx
    lea rdx, [m_rest]
    call t_ok

    xor ebx, ebx
    lea rcx, [gg4]
    lea rdx, [n_embd]
    call gg_get
    test rax, rax
    jz .q4
    cmp edx, TY_Q8_0
    jne .q4
    cmp r8, [D]
    jne .q4
    cmp r9, [V]
    jne .q4
    lea rcx, [gg4]
    lea rdx, [n_out]
    call gg_get
    test rax, rax
    jz .q4
    cmp edx, TY_Q8_0
    jne .q4
    cmp r8, [D]
    jne .q4
    cmp r9, [V]
    sete bl
.q4:
    mov ecx, ebx
    lea rdx, [m_q4]
    call t_ok
    jmp t_done

; rsi = a gguf file. walks the header and keys, filling got. rsi = the tensor infos
walk:
    mov r13, [rsi+16]           ; keys
    add rsi, 24
.kv:
    test r13, r13
    jz .end
    cmp rsi, r12
    jae .end
    mov rbx, [rsi]              ; key length
    add rsi, 8
    ; one of ours?
    xor r14d, r14d
.which:
    lea rax, [keys]
    mov rdi, [rax+r14*8]
    xor ecx, ecx
.ch:
    cmp rcx, rbx
    je .endk
    mov al, [rsi+rcx]
    cmp al, [rdi+rcx]
    jne .next
    inc rcx
    jmp .ch
.endk:
    cmp byte [rdi+rcx], 0
    je .found
.next:
    inc r14d
    cmp r14d, NKEYS
    jb .which
.found:
    add rsi, rbx
    mov eax, [rsi]              ; type
    add rsi, 4
    cmp r14d, NKEYS
    jae .skip
    lea rdx, [got]
    cmp eax, 4                  ; u32
    jne .arr
    mov ecx, [rsi]
    mov [rdx+r14*8], rcx
    jmp .skip
.arr:
    cmp eax, 9
    jne .skip
    mov rcx, [rsi+4]
    mov [rdx+r14*8], rcx
.skip:
    cmp eax, 8
    je .str
    cmp eax, 9
    je .array
    lea rcx, [sizes]
    movzx eax, byte [rcx+rax]
    add rsi, rax
    jmp .done
.str:
    mov rax, [rsi]
    lea rsi, [rsi+rax+8]
    jmp .done
.array:
    mov eax, [rsi]              ; element type
    mov rcx, [rsi+4]
    add rsi, 12
    cmp eax, 8
    je .strs
    lea rdx, [sizes]
    movzx eax, byte [rdx+rax]
    imul rax, rcx
    add rsi, rax
    jmp .done
.strs:
    test rcx, rcx
    jz .done
    cmp rsi, r12
    jae .done
    mov rax, [rsi]
    lea rsi, [rsi+rax+8]
    dec rcx
    jmp .strs
.done:
    dec r13
    jmp .kv
.end:
    ret

; rcx = path, rdx = GG_SIZE bytes to fill. eax = 1 if it's a gguf
gg_open:
    push rbx
    push rsi
    push r12
    push r13
    push r14
    push rdi
    push r15
    sub rsp, 32
    mov r15, rdx            ; walk takes rbx
    call file_map
    test rax, rax
    jz .bad
    cmp dword [rax], 'GGUF'
    jne .bad
    mov [r15+GG_BASE], rax
    lea r12, [rax+rdx]
    mov rsi, rax
    mov rax, [rsi+8]
    mov [r15+GG_N], rax
    call walk
    mov [r15+GG_INFO], rsi
    mov r13, [r15+GG_N]
.t:
    test r13, r13
    jz .data
    call gg_info
    dec r13
    jmp .t
.data:
    ; the data starts at the next multiple of 32
    sub rsi, [r15+GG_BASE]
    add rsi, 31
    and rsi, -32
    add rsi, [r15+GG_BASE]
    mov [r15+GG_DATA], rsi
    mov eax, 1
    jmp .out
.bad:
    xor eax, eax
.out:
    add rsp, 32
    pop r15
    pop rdi
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rbx
    ret

; rsi = a tensor info, moved past it. r14 = name, rdi = its length, r8 = columns,
; r9 = rows (1 for a vector), eax = type, rdx = offset
gg_info:
    mov rdi, [rsi]
    lea r14, [rsi+8]
    lea rsi, [rsi+rdi+8]
    mov eax, [rsi]              ; dims
    mov r8, [rsi+4]
    mov r9d, 1
    cmp eax, 2
    jne .one
    mov r9, [rsi+12]
.one:
    lea rsi, [rsi+rax*8+4]
    mov eax, [rsi]
    mov rdx, [rsi+4]
    add rsi, 12
    ret

; rcx = gguf, rdx = name, r8 = its length. rax = the data or 0, edx = type,
; r8 = columns, r9 = rows
gg_find:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    mov rbx, rcx
    mov r10, rdx
    mov r11, r8
    mov r12, [rbx+GG_N]
    mov rsi, [rbx+GG_INFO]
.t:
    test r12, r12
    jz .no
    call gg_info
    dec r12
    cmp rdi, r11
    jne .t
    xor ecx, ecx
.c:
    mov r13b, [r14+rcx]
    cmp r13b, [r10+rcx]
    jne .t
    inc rcx
    cmp rcx, r11
    jb .c
    add rdx, [rbx+GG_DATA]
    xchg rax, rdx
    jmp .out
.no:
    xor eax, eax
.out:
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; gg_find with rdx zero-terminated
gg_get:
    xor r8d, r8d
.len:
    cmp byte [rdx+r8], 0
    je gg_find
    inc r8
    jmp .len
