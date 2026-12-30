; pick gen with gpu=1: the replies on the card, many at a time (chat\gbatch.asm). the
; questions, the seeds and the file are the ones lockstep=1 makes on the cpu, so with the same
; model and seed= the two files say the same, as far as bf16 goes (gprec=f32: everywhere).
; what's in a file doesn't depend on batch= either
; needs chat\pick's own routines, chat\live, chat\gbatch
default rel
bits 64
%include "lib.inc"
%include "tokenizer/tok.inc"
%include "chat/model.inc"
%include "chat/live.inc"
%include "chat/pick.inc"
%include "chat/geng.inc"
%include "chat/gbatch.inc"
%include "data/docs.inc"

extern nitems, perm, nconv, ntoks, nmsg, count, pos, done, skipped
extern prepare, record, entry, add_record

RING    equ 4096                ; questions under way at most, a power of 2. the finished ones
                                ; wait in there for the ones before them
MOST    equ 1024

; a question
G_CONV  equ 0
G_POS   equ 8                   ; its place in the shuffled order
G_NMSG  equ 16
G_LEFT  equ 24                  ; replies not finished
G_CV    equ 32                  ; [9] -> the conversation that's writing it, or 0
G_TEXT  equ 104                 ; [9]
G_LEN   equ 176                 ; [9]
G_CUT   equ 248                 ; [9]
G_SIZE  equ 320

section .rdata
k_batch  db "batch", 0
k_feed   db "feed", 0
e_batch  db "batch= is 1 to 1024, feed= at least 1", 0
align 8
c_tick   dq 0.5
c_minute dq 60.0

section .bss
alignb 8
ring     resb G_SIZE * RING
gnext    resq 1                 ; questions started
gdone    resq 1                 ; and written
cur      resq 1                 ; the one whose replies are still going in, or 0
curn     resq 1                 ; how many of them are
crng     resb RNG_SIZE          ; the generator prepare left for it
srng     resb RNG_SIZE
batch    resq 1
t0       resq 1
last     resq 1
buf      resb 256

section .text

; a set the card wrote doesn't get carried on by the cpu or the other way round, nor in
; another precision: their replies part here and there. rax = the model's hash, and back
global gen_salt
gen_salt:
    mov rcx, 0x9e3779b97f4a7c15
    xor rax, rcx
    mov ecx, [gc_f32]
    add rax, rcx
    ret

; fills out= up to count. eax = 0 done, 1 = stopped, 2 = no more conversations
global gen_card
gen_card:
    push rbx
    sub rsp, 32
    mov rax, [count]
    mov ecx, MAXITEM
    cmp rax, rcx
    cmova rax, rcx
    mov [count], rax
    lea rcx, [k_batch]
    mov edx, 64
    call cfg_int
    mov [batch], rax
    dec rax
    cmp rax, MOST
    jae .bad
    lea rcx, [k_feed]
    mov edx, 256
    call cfg_int
    dec rax
    cmp rax, 1 << 16
    jae .bad
    lea edx, [rax+1]
    mov ecx, [batch]
    xor r8d, r8d
    call gb_open
    lea rax, [finished]
    mov [gb_done], rax
    say "  the card takes "
    mov rcx, [batch]
    call print_dec
    say " replies at once, room for "
    mov rcx, [gc_npg]
    shl rcx, 6
    call print_dec
    say " tokens, "
    mov rcx, [gc_bytes]
    shr rcx, 20
    call print_dec
    say " MB", 13, 10
    call time_now
    mov [t0], rax
    mov [last], rax
.loop:
    mov ebx, 1
    cmp dword [stop_flag], 0
    jne .out
    call fill
    call gb_run
    test eax, eax
    jz .over
    call status
    jmp .loop
.over:
    xor ebx, ebx
    mov rax, [done]
    cmp rax, [count]
    jae .out
    mov ebx, 2
.out:
    cmp dword [con_tty], 0
    je .sum
    say 13, 27, "[K"
.sum:
    say "  "
    mov rcx, [gb_wrote]
    call print_dec
    say " tokens written, "
    mov rcx, [gb_read]
    call print_dec
    say " read, "
    mov rcx, [t0]
    call time_since
    cvtsi2sd xmm1, qword [gb_wrote]
    divsd xmm1, xmm0
    movapd xmm0, xmm1
    xor edx, edx
    call print_fixed
    say " tok/s, "
    mov rcx, [gb_runs]
    call print_dec
    say " runs", 13, 10
    mov eax, ebx
    add rsp, 32
    pop rbx
    ret
.bad:
    lea rcx, [e_batch]
    call fatal

; starts replies for as long as there's room, in the shuffled order
fill:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
.look:
    mov rbx, [cur]
    test rbx, rbx
    jnz .reply
    mov rax, [gnext]
    sub rax, [gdone]
    cmp rax, RING
    jae .out                    ; they all wait for one that is a lot slower
    add rax, [done]
    cmp rax, [count]
    jae .out
    mov rax, [pos]
    cmp rax, [nconv]
    jae .out
    inc qword [pos]
    mov rdx, [perm]
    mov r12d, [rdx+rax*4]
    mov ecx, r12d
    call prepare
    test eax, eax
    jnz .use
    inc qword [skipped]
    jmp .look
.use:
    mov rax, [gnext]
    inc qword [gnext]
    call slot
    mov rbx, rax
    mov [rbx+G_CONV], r12
    mov rax, [pos]
    dec rax
    mov [rbx+G_POS], rax
    mov rax, [nmsg]
    mov [rbx+G_NMSG], rax
    mov rax, [ncand]
    mov [rbx+G_LEFT], rax
    lea rdi, [rbx+G_CV]
    xor eax, eax
    mov ecx, 9
    rep stosq
    lea rsi, [rng]
    lea rdi, [crng]
    mov ecx, RNG_SIZE
    rep movsb
    mov [cur], rbx
    mov qword [curn], 0
.reply:
    ; the generators the cpu gives its lanes: the first reply goes on with the question's
    mov r12, [curn]
    lea rcx, [srng]
    mov rdx, [crng]
    add rdx, r12
    call rng_seed
    test r12, r12
    jnz .seeded
    lea rsi, [crng]
    lea rdi, [srng]
    mov ecx, RNG_SIZE
    rep movsb
.seeded:
    ; one of the others still at it? then the prompt is in the cache, or will be
    xor ecx, ecx
.sib:
    cmp rcx, r12
    jae .alone
    mov rax, [rbx+G_CV+rcx*8]
    inc rcx
    test rax, rax
    jz .sib
    mov rcx, rax
    lea rdx, [srng]
    call gb_share
    jmp .added
.alone:
    mov rcx, [toks]
    mov rdx, [ntoks]
    mov r8, [maxgen]
    lea r9, [srng]
    mov qword [rsp+32], 0
    call gb_add
.added:
    test rax, rax
    jz .out                     ; full, it goes on here next time
    mov [rbx+G_CV+r12*8], rax
    mov rcx, rbx                ; which question and which reply
    shl rcx, 4
    or rcx, r12
    mov [rax+CV_TAG], rcx
    inc r12
    mov [curn], r12
    cmp r12, [ncand]
    jb .look
    mov qword [cur], 0
    jmp .look
.out:
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rax = a question's number in this session. rax = its place in the ring
slot:
    and eax, RING - 1
    imul rax, rax, G_SIZE
    lea rdx, [ring]
    add rax, rdx
    ret

; gb_run is through with a reply, rcx. its tokens become text, and whatever is complete by
; now gets written
finished:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov r12, rcx
    mov rbx, [rcx+CV_TAG]
    mov r13d, ebx
    and r13d, 15
    shr rbx, 4
    mov qword [rbx+G_CV+r13*8], 0
    mov r14, [r12+CV_TOKS]
    mov rax, [r12+CV_START]
    lea r14, [r14+rax*2]
    ; how long is it?
    xor esi, esi
    xor edi, edi
.size:
    cmp rsi, [r12+CV_LEN]
    jae .sized
    lea rax, [rdi+4096]         ; the cpu's check, same place
    cmp rax, REPMAX
    ja .huge
    movzx ecx, word [r14+rsi*2]
    call tok_bytes
    add rdi, rdx
    inc rsi
    jmp .size
.huge:
    mov dword [r12+CV_CUT], 1
.sized:
    mov r15, rsi                ; tokens that go in
    lea rcx, [rdi+1]
    call mem_alloc
    mov [rbx+G_TEXT+r13*8], rax
    mov rdi, rax
.text:
    test r15, r15
    jz .done
    movzx ecx, word [r14]
    call tok_bytes
    mov rsi, rax
    mov rcx, rdx
    rep movsb
    add r14, 2
    dec r15
    jmp .text
.done:
    mov eax, [r12+CV_CUT]
    mov [rbx+G_CUT+r13*8], rax
    test eax, eax
    jz .len
    mov rcx, [rbx+G_TEXT+r13*8]
    mov rdx, rdi
    call whole
    mov rdi, rax
.len:
    sub rdi, [rbx+G_TEXT+r13*8]
    mov [rbx+G_LEN+r13*8], rdi
    dec qword [rbx+G_LEFT]

    ; the questions in out= are in the shuffled order, carrying on goes by the last one
.next:
    mov rax, [gdone]
    cmp rax, [gnext]
    je .out
    call slot
    mov rbx, rax
    cmp qword [rbx+G_LEFT], 0
    jne .out
    mov rcx, [rbx+G_CONV]
    mov rdx, [rbx+G_POS]
    mov r8, [rbx+G_NMSG]
    call record
    xor esi, esi
.reply:
    mov ecx, [rbx+G_CUT+rsi*8]
    mov rdx, [rbx+G_TEXT+rsi*8]
    mov r8, [rbx+G_LEN+rsi*8]
    call entry
    mov rcx, [rbx+G_TEXT+rsi*8]
    call mem_free
    inc esi
    cmp rsi, [ncand]
    jb .reply
    call add_record
    inc qword [done]
    inc qword [gdone]
    jmp .next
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

%macro putn 1
    mov rcx, rdi
    mov rdx, %1
    call fmt_dec
    mov rdi, rax
%endmacro
; how far it is, twice a second on a console, once a minute in a log
status:
    push rsi
    push rdi
    sub rsp, 40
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
    lea rdi, [buf]
    cmp dword [con_tty], 0
    je .line
    mov byte [rdi], 13
    inc rdi
.line:
    emit "  "
    putn [done]
    emit " / "
    putn [count]
    emit " questions   "
    putn [gb_live]
    emit " replies on the way   "
    mov rcx, [t0]
    call time_since
    cvtsi2sd xmm1, qword [gb_wrote]
    divsd xmm1, xmm0
    mov rcx, rdi
    xor r8d, r8d
    call fmt_fixed
    mov rdi, rax
    emit " tok/s"
    cmp dword [con_tty], 0
    je .nl
    emit 27, "[K"
    jmp .print
.nl:
    emit 13, 10
.print:
    lea rcx, [buf]
    mov rdx, rdi
    sub rdx, rcx
    call print
.done:
    add rsp, 40
    pop rdi
    pop rsi
    ret
