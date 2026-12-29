; (not called chatpack: it would link over the tool it runs)
; runs bin\chatpack on a few conversations of its own: noempty=, cut=, neither, and an
; input that's been cut short. tokens under 256 are bytes, so the inputs are written
; straight out, with datasets\tokenizer.bin's hash on them (cut= wants it to match)
; uses: tokenizer\tok tokenizer\pretok
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "test/check.inc"

extern CreateProcessA, WaitForSingleObject, GetExitCodeProcess, CloseHandle

CTX    equ 200
ROOM   equ 4096                 ; tokens, more than either side gets to
GOLDEN equ 0x8e310aa2d2e2b5f6   ; tokens of what chatpack wrote before it had noempty= and cut=

; a conversation as bytes
B  equ 1                        ; <|bos|>
U  equ 2
A  equ 3
E  equ 4                        ; <|end|>
ON equ 5                        ; targets from here
OF equ 6

section .rdata
d_tok    db "datasets\tokenizer.bin", 0
s_scr    db "scratch", 0
s_dir    db "scratch\packtest", 0
p_in     db "scratch\packtest\in.tok", 0
p_out    db "scratch\packtest\out.tok", 0
p_short  db "scratch\packtest\short.tok", 0
run_def  db "bin\chatpack.exe scratch\packtest\out.tok scratch\packtest\in.tok ctx=200", 0
run_off  db "bin\chatpack.exe scratch\packtest\out.tok scratch\packtest\in.tok ctx=200 noempty=0 cut=0", 0
run_noe  db "bin\chatpack.exe scratch\packtest\out.tok scratch\packtest\in.tok ctx=200 noempty=1", 0
run_cut  db "bin\chatpack.exe scratch\packtest\out.tok scratch\packtest\in.tok ctx=200 cut=40", 0
run_both db "bin\chatpack.exe scratch\packtest\out.tok scratch\packtest\in.tok ctx=200 noempty=1 cut=40", 0
run_shrt db "bin\chatpack.exe scratch\packtest\out.tok scratch\packtest\short.tok ctx=200", 0
e_tok    db "needs datasets\tokenizer.bin", 0
e_spawn  db "couldn't run bin\chatpack.exe, build it first", 0

; an empty reply between two good ones
c_a      db B, U, "hi", E, A, ON, "Hello there.", E, OF, U, "why", E, A, ON, E, OF
         db U, "bye", E, A, ON, "Bye now.", E, OF, 0
c_a1     db B, U, "hi", E, A, ON, "Hello there.", E, OF, U, "bye", E, A, ON, "Bye now.", E, OF, 0
; nothing but an empty reply
c_b      db B, U, "well", E, A, ON, E, OF, 0
; a reply that stops mid sentence, then a whole one
c_c      db B, U, "rain?", E, A
         db ON, "Rain forms when vapor cools. The drops then gather into heavy clouds that drift over the", E, OF
         db U, "really?", E, A, ON, "Yes.", E, OF, 0
c_c1     db B, U, "rain?", E, A
         db "Rain forms when vapor cools. The drops then gather into heavy clouds that drift over the", E
         db U, "really?", E, A, ON, "Yes.", E, OF, 0
; only a reply that stops mid sentence
c_d      db B, U, "snow?", E, A
         db ON, "Snow forms high up where it is cold. The crystals then grow and stick together until they", E, OF, 0

align 8
in_set   dq c_a, c_b, c_c, c_d, 0
noe_set  dq c_a1, c_c, c_d, 0
cut_set  dq c_a, c_b, c_c1, 0
both_set dq c_a1, c_c1, 0

section .bss
alignb 8
si_      resb 104
pi_      resb 24
cmd      resb 256
code     resd 1
got      resq 1                 ; the file chatpack wrote
gotsz    resq 1
keep     resq 1                 ; the default run's
keepsz   resq 1
intok    resb TF_SIZE + ROOM * 2
want     resw ROOM

section .text

global start
start:
    sub rsp, 40
    call lib_init
    lea rcx, [s_scr]
    call make_dir
    lea rcx, [s_dir]
    call make_dir
    lea rcx, [d_tok]
    call tok_load
    test eax, eax
    jnz .tok
    lea rcx, [e_tok]
    call fatal
.tok:
    call make_input

    lea rcx, [run_def]
    call run
    test eax, eax
    check z, "defaults: runs"
    call load_out
    mov rax, [got]
    mov [keep], rax
    mov rax, [gotsz]
    mov [keepsz], rax
    lea rcx, [in_set]
    call same
    test eax, eax
    check nz, "defaults: every conversation as it went in"
    call hash_out
    mov rcx, GOLDEN
    cmp rax, rcx
    check e, "defaults: the tokens from before there were options"

    lea rcx, [run_off]
    call fresh
    test eax, eax
    check z, "noempty=0 cut=0: runs"
    call load_out
    mov rax, [gotsz]
    xor ecx, ecx
    cmp rax, [keepsz]
    jne .differ
    mov rsi, [got]
    mov rdi, [keep]
    mov rcx, rax
    repe cmpsb
    sete cl
    movzx ecx, cl
.differ:
    cmp ecx, 1
    check e, "noempty=0 cut=0: byte for byte the default"

    lea rcx, [run_noe]
    call fresh
    call load_out
    lea rcx, [noe_set]
    call same
    test eax, eax
    check nz, "noempty=1: empty replies and their questions gone, nothing left = dropped"

    lea rcx, [run_cut]
    call fresh
    call load_out
    lea rcx, [cut_set]
    call same
    test eax, eax
    check nz, "cut=40: cut off reply is context, alone = dropped"

    lea rcx, [run_both]
    call fresh
    call load_out
    lea rcx, [both_set]
    call same
    test eax, eax
    check nz, "noempty=1 cut=40: both"

    ; the header promises everything, the file stops at half
    lea rcx, [p_short]
    mov rdx, [intok + TF_NTOK]
    add rdx, TF_SIZE            ; = half the token bytes plus the header
    call write_in
    lea rcx, [p_out]
    call file_delete
    lea rcx, [run_shrt]
    call run
    cmp eax, 1                  ; fatal, not a crash
    check e, "cut short input: refused"
    lea rcx, [p_out]
    call file_exists
    test eax, eax
    check z, "cut short input: nothing written"
    jmp t_done

; rcx = script, rdx = dst. rax = end
expand:
    xor r8d, r8d                ; MASKBIT while on
.c:
    movzx eax, byte [rcx]
    inc rcx
    test eax, eax
    jz .done
    cmp eax, ON
    je .on
    cmp eax, OF
    je .off
    cmp eax, E
    ja .put
    add eax, TOK_BOS - B        ; B U A are in the specials' order
    cmp eax, TOK_BOS - B + E
    jne .put
    mov eax, TOK_END
.put:
    or eax, r8d
    mov [rdx], ax
    add rdx, 2
    jmp .c
.on:
    mov r8d, MASKBIT
    jmp .c
.off:
    xor r8d, r8d
    jmp .c
.done:
    mov rax, rdx
    ret

make_input:
    push rbx
    push rsi
    sub rsp, 40
    lea rdx, [intok + TF_SIZE]
    lea rsi, [in_set]
.c:
    mov rcx, [rsi]
    test rcx, rcx
    jz .done
    call expand
    mov rdx, rax
    add rsi, 8
    jmp .c
.done:
    lea rax, [intok + TF_SIZE]
    sub rdx, rax
    shr rdx, 1
    mov rax, TF_MAGIC_V
    mov [intok + TF_MAGIC], rax
    mov [intok + TF_NTOK], rdx
    mov qword [intok + TF_NDOCS], 4
    mov qword [intok + TF_VOCAB], VOCAB
    mov rax, [tok_hash]
    mov [intok + TF_HASH], rax
    mov qword [intok + TF_FLAGS], 1
    lea rdx, [rdx*2 + TF_SIZE]
    lea rcx, [p_in]
    call write_in
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = path, rdx = bytes of intok to put there
write_in:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rdx
    call file_create
    mov rbx, rax
    mov rcx, rax
    lea rdx, [intok]
    mov r8, rsi
    call file_write
    mov rcx, rbx
    call file_close
    add rsp, 40
    pop rsi
    pop rbx
    ret

; run, with the last output out of the way first: a run that dies mustn't pass on the file
; the one before it left. eax = exit code
fresh:
    push rbx
    sub rsp, 32
    mov rbx, rcx
    lea rcx, [p_out]
    call file_delete
    mov rcx, rbx
    call run
    add rsp, 32
    pop rbx
    ret

; rcx = command line. eax = its exit code
run:
    push rbx
    sub rsp, 80
    mov rdx, rcx
    lea rcx, [cmd]
    call fmt_str                ; CreateProcess wants a writable copy
    mov byte [rax], 0
    mov dword [si_], 104
    xor ecx, ecx
    lea rdx, [cmd]
    xor r8d, r8d
    xor r9d, r9d
    mov qword [rsp+32], 0
    mov qword [rsp+40], 0x08000000  ; CREATE_NO_WINDOW
    mov qword [rsp+48], 0
    mov qword [rsp+56], 0
    lea rax, [si_]
    mov [rsp+64], rax
    lea rax, [pi_]
    mov [rsp+72], rax
    call CreateProcessA
    test eax, eax
    jnz .up
    lea rcx, [e_spawn]
    call fatal
.up:
    mov rcx, [pi_+8]
    call CloseHandle
    mov rbx, [pi_]
    mov rcx, rbx
    mov edx, 60000
    call WaitForSingleObject
    mov rcx, rbx
    lea rdx, [code]
    call GetExitCodeProcess
    mov rcx, rbx
    call CloseHandle
    mov eax, [code]
    add rsp, 80
    pop rbx
    ret

load_out:
    sub rsp, 40
    lea rcx, [p_out]
    call file_read_all
    mov [got], rax
    mov [gotsz], rdx
    add rsp, 40
    ret

; fnv-1a over the output's tokens. rax = it
hash_out:
    mov rax, 0xcbf29ce484222325
    mov r8, 0x100000001b3
    mov rcx, [got]
    mov rdx, [gotsz]
    add rdx, rcx
    add rcx, TF_SIZE
.b:
    cmp rcx, rdx
    jae .done
    movzx r9d, byte [rcx]
    xor rax, r9
    imul rax, r8
    inc rcx
    jmp .b
.done:
    ret

; rcx = list of scripts. eax = 1 if the output holds exactly these conversations
; (whatever their order), each inside one block, the rest <|bos|> padding
same:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r12, rcx
    mov rbx, [got]
    test rbx, rbx
    jz .no
    mov r13, [rbx + TF_NTOK]
    lea rax, [r13*2 + TF_SIZE]
    cmp rax, [gotsz]
    jne .no
    lea rax, [r13 - 1]
    xor edx, edx
    mov ecx, CTX
    div rcx
    test rdx, rdx
    jnz .no
    add rbx, TF_SIZE
    dec r13                     ; the last one is just the final target
    cmp word [rbx + r13*2], TOK_BOS
    jne .no
    xor r14d, r14d              ; conversations seen
    xor r15d, r15d              ; which expected ones, a bit each
    xor esi, esi                ; token
.t:
    cmp rsi, r13
    jae .all
    ; a block starts with one
    mov rax, rsi
    xor edx, edx
    mov ecx, CTX
    div rcx
    test rdx, rdx
    jnz .mid
    cmp word [rbx + rsi*2], TOK_BOS
    jne .no
.mid:
    cmp word [rbx + rsi*2], TOK_BOS
    jne .no                     ; a token that belongs to nothing
    lea rax, [rsi + 1]
    cmp rax, r13
    jae .pad
    cmp word [rbx + rax*2], TOK_BOS
    je .pad
    ; [rsi, rdi) is a conversation
    mov rdi, rax
.end:
    inc rdi
    cmp rdi, r13
    jae .got
    mov rax, rdi
    xor edx, edx
    mov ecx, CTX
    div rcx
    test rdx, rdx
    jz .edge
    cmp word [rbx + rdi*2], TOK_BOS
    jne .end
    jmp .got
.edge:
    cmp word [rbx + rdi*2], TOK_BOS
    jne .no                     ; ran over into the next block
.got:
    inc r14
    mov rax, rdi
    sub rax, rsi                ; its length
    mov [rsp], rax
    push rdi
    push rsi
    xor edi, edi                ; expected one
.w:
    mov rcx, [r12 + rdi*8]
    test rcx, rcx
    jz .none
    lea rdx, [want]
    push rdi
    sub rsp, 8
    call expand
    add rsp, 8
    pop rdi
    lea rcx, [want]
    sub rax, rcx
    shr rax, 1
    cmp rax, [rsp + 16]         ; under the two pushes
    jne .nw
    bt r15, rdi
    jc .nw
    mov rcx, rax
    mov rsi, [rsp]
    lea rsi, [rbx + rsi*2]
    push rdi
    lea rdi, [want]
    repe cmpsw
    pop rdi
    jne .nw
    bts r15, rdi
    pop rsi
    pop rdi
    mov rsi, rdi
    jmp .t
.nw:
    inc edi
    jmp .w
.none:
    pop rsi
    pop rdi
    jmp .no
.pad:
    inc rsi
    jmp .t
.all:
    xor ecx, ecx
.n:
    cmp qword [r12 + rcx*8], 0
    je .count
    inc rcx
    jmp .n
.count:
    cmp rcx, r14
    jne .no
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
