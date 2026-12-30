; the learning rate schedule, on its own so a cpu test can call it
default rel
bits 64
%include "lib.inc"

global lrat, lrmul, sched_cfg, sched_down, lr, minlr, warmup, total, linear

section .rdata
align 8
c_one  dq 1.0
c_half dq 0.5
c_pi   dq 3.141592653589793
k_sched  db "sched", 0
k_wdown  db "warmdown", 0
d_cosine db "cosine", 0
d_linear db "linear", 0
e_sched  db "sched is cosine or linear, and warmdown is 0 to 1", 0

section .bss
alignb 8
lr       resq 1
minlr    resq 1
warmup   resq 1
total    resq 1                 ; steps
linear   resq 1                 ; sched=linear
warmdown resq 1                 ; f64, the share of the run it falls over

section .text

; sched= and warmdown=, from the config file or the command line
sched_cfg:
    push rbx
    sub rsp, 32
    lea rcx, [k_wdown]
    movsd xmm1, [c_half]
    call cfg_float
    movsd [warmdown], xmm0
    xorpd xmm1, xmm1
    comisd xmm0, xmm1
    jb .bad
    comisd xmm0, [c_one]
    ja .bad
    lea rcx, [k_sched]
    lea rdx, [d_cosine]
    call cfg_str
    ; the words differ from the first letter, so compare against the one it starts like
    xor ebx, ebx
    lea rdx, [d_cosine]
    cmp byte [rax], 'l'
    jne .word
    lea rdx, [d_linear]
    mov ebx, 1
.word:
    mov cl, [rax]
    cmp cl, [rdx]
    jne .bad
    inc rax
    inc rdx
    test cl, cl
    jnz .word
    mov [linear], rbx
    add rsp, 32
    pop rbx
    ret
.bad:
    lea rcx, [e_sched]
    call fatal

; rcx = step index. xmm0 = its learning rate
lrat:
    sub rsp, 40
    call lrmul
    mulsd xmm0, [lr]
    add rsp, 40
    ret

; rcx = step index. xmm0 = the schedule's multiplier there, for rates other than
; lr (matrix_lr). linear warmup first, then either a cosine down to min_lr at the
; last step, or (linear) flat and then a straight line down to it over the last
; warmdown of the run.
; it only depends on k and the settings, so there's nothing to checkpoint
lrmul:
    sub rsp, 40
    cmp rcx, [warmup]
    jae .after
    lea rax, [rcx+1]
    cvtsi2sd xmm0, rax
    cvtsi2sd xmm1, qword [warmup]
    divsd xmm0, xmm1
    add rsp, 40
    ret
.after:
    cmp qword [linear], 0
    jne .lin
    sub rcx, [warmup]
    cvtsi2sd xmm0, rcx
    mov rax, [total]
    sub rax, [warmup]
    mov ecx, 1
    cmp rax, rcx
    cmovb rax, rcx
    cvtsi2sd xmm1, rax
    divsd xmm0, xmm1
    minsd xmm0, [c_one]
    mulsd xmm0, [c_pi]
    call math_cos
    addsd xmm0, [c_one]
    mulsd xmm0, [c_half]        ; 1 -> 0
    jmp .scale
.lin:
    ; (total - k) / W over the last W steps, 1 before them. like nanochat the
    ; last step is 1/W of the way, not 0, so no step is wasted
    mov r8, rcx
    call sched_down
    movsd xmm0, [c_one]
    test rax, rax
    jle .scale
    mov rdx, [total]
    sub rdx, r8
    cmp rdx, rax
    jge .scale
    cvtsi2sd xmm0, rdx
    cvtsi2sd xmm1, rax
    divsd xmm0, xmm1
    xorpd xmm1, xmm1
    maxsd xmm0, xmm1
.scale:
    movsd xmm1, [c_one]
    subsd xmm1, [minlr]
    mulsd xmm0, xmm1
    addsd xmm0, [minlr]
    add rsp, 40
    ret

; rax = W, the steps the linear schedule falls over. leaves rcx and r8 alone
sched_down:
    cvtsi2sd xmm0, qword [total]
    mulsd xmm0, [warmdown]
    cvtsd2si rax, xmm0
    ret
