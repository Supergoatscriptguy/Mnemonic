; checkpoints: a header (train/train.inc), then the f32 weights, adam's m and v.
; written to a temp file, flushed, then renamed over the real name, so a crash
; mid-save leaves the previous checkpoint alone. the bf16 copy isn't saved, it
; gets rebuilt from the weights on load. m and v are f32 in the file even when
; adam16 keeps them in bf16, so a run can switch either way
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "train/train.inc"

LISTSZ equ 1 << 20

section .rdata
e_write db "couldn't write the checkpoint (disk full?)", 0
e_read  db "couldn't read the checkpoint", 0
e_shape db "that checkpoint is for a different model shape", 0

section .bss
alignb 8
global ck_anyctx
ck_anyctx resd 1                ; 1 = take a checkpoint trained at another ctx
stage   resq 1                  ; host copy of one parameter-sized array

section .text

; rax = the staging buffer, allocated the first time
staging:
    mov rax, [stage]
    test rax, rax
    jnz .have
    sub rsp, 40
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_alloc
    mov [stage], rax
    add rsp, 40
.have:
    ret

; rcx = header (CK_SIZE bytes), rdx = path, r8 = temp path. eax = 1. or 0, with
; nothing written under path, if something in there is nan or inf
global ck_save
ck_save:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rsi, rcx
    mov r12, rdx
    mov r13, r8
    call staging
    mov rdi, rax
    mov rcx, r13
    call file_create
    cmp rax, -1
    je .bad
    mov rbx, rax
    mov rcx, rbx
    mov rdx, rsi
    mov r8d, CK_SIZE
    call file_write
    test eax, eax
    jz .bad
    lea rsi, [d_params]
    call .arr
    lea rsi, [d_adm]
    call .mom
    cmp dword [mdl_muon], 0
    jne .muon_v
    lea rsi, [d_adv]
    call .mom
    jmp .flush
.muon_v:
    call .vmuon
.flush:
    mov rcx, rbx
    call file_flush
    mov rcx, rbx
    call file_close
    mov rcx, r13
    mov rdx, r12
    call file_replace
    test eax, eax
    jz .bad
    mov eax, 1
.out:
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.arr:                           ; one array: rsi -> its device pointer
    sub rsp, 40
    mov rcx, rdi
    mov rdx, [rsi]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    jmp .put
.mom:                           ; a moment: bf16 ones get widened, back to front
    cmp dword [mdl_adam16], 0
    je .arr
    sub rsp, 40
    mov rcx, rdi
    mov rdx, [rsi]
    mov r8, [mdl+MD_NP]
    add r8, r8
    call gpu_down
    mov rcx, [mdl+MD_NP]
.w:
    dec rcx
    js .wd
    movzx eax, word [rdi+rcx*2]
    shl eax, 16
    mov [rdi+rcx*4], eax
    jmp .w
.wd:
    jmp .put
.vmuon:                         ; muon's v (E then the norms) spread out to all the
    sub rsp, 40                 ; params, zeros for the matrices it doesn't have
    mov rcx, rdi
    mov rdx, [d_adv]
    mov r8, [mdl_nv]
    shl r8, 1
    cmp dword [mdl_adam16], 0
    jne .vd
    shl r8, 1
.vd:
    call gpu_down
    mov r9, [mdl+MD_V]
    imul r9, [mdl+MD_D]         ; E's count
    mov rcx, [mdl+MD_NP]
    sub rcx, [mdl+MD_NDEC]      ; norms: compact [E, nv) to [NDEC, NP)
.vn:
    dec rcx
    js .ve
    lea rax, [r9+rcx]
    call .vget
    mov rdx, [mdl+MD_NDEC]
    add rdx, rcx
    mov [rdi+rdx*4], eax
    jmp .vn
.ve:                            ; E widens in place, back to front
    mov rcx, r9
.vel:
    dec rcx
    js .vz
    mov rax, rcx
    call .vget
    mov [rdi+rcx*4], eax
    jmp .vel
.vz:
    mov r10, rdi
    lea rdi, [rdi+r9*4]
    mov rcx, [mdl+MD_NDEC]
    sub rcx, r9
    xor eax, eax
    rep stosd
    mov rdi, r10
    jmp .put
.put:                           ; NP floats from staging to the file, if they're all finite
    mov rcx, rdi
    mov rdx, [mdl+MD_NP]
    call finite
    test eax, eax
    jz .nan
    mov rcx, rbx
    mov rdx, rdi
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call file_write
    add rsp, 40
    test eax, eax
    jz .bad
    ret
.nan:                           ; from inside one of the helpers: drop its frame too
    add rsp, 48
    mov rcx, rbx
    call file_close
    mov rcx, r13
    call file_delete
    xor eax, eax
    jmp .out
.vget:                          ; rax = compact index -> eax = that v as f32 bits
    cmp dword [mdl_adam16], 0
    je .vg32
    movzx eax, word [rdi+rax*2]
    shl eax, 16
    ret
.vg32:
    mov eax, [rdi+rax*4]
    ret
.bad:
    lea rcx, [e_write]
    call fatal

; rcx = floats, rdx = how many. eax = 0 if one of them is nan or inf
finite:
    mov eax, 0x7f800000         ; all exponent bits set
    vmovd xmm1, eax
    vpbroadcastd ymm1, xmm1
    xor r8d, r8d
    mov r9, rdx
    and r9, -8
.v:
    cmp r8, r9
    jae .tail
    vpand ymm0, ymm1, [rcx+r8*4]
    vpcmpeqd ymm0, ymm0, ymm1
    vptest ymm0, ymm0
    jnz .no
    add r8, 8
    jmp .v
.tail:
    cmp r8, rdx
    jae .yes
    mov eax, [rcx+r8*4]
    and eax, 0x7f800000
    cmp eax, 0x7f800000
    je .no
    inc r8
    jmp .tail
.yes:
    vzeroupper
    mov eax, 1
    ret
.no:
    vzeroupper
    xor eax, eax
    ret

; rcx = path, rdx = header buffer (CK_SIZE). checks the shape, loads everything
global ck_load
ck_load:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov r12, rdx
    call file_open
    cmp rax, -1
    je .bad
    mov rbx, rax
    mov rcx, rbx
    mov rdx, r12
    mov r8d, CK_SIZE
    call file_read
    cmp rax, CK_SIZE
    jne .bad
    mov rax, CK_MAGIC_V
    cmp [r12+CK_MAGIC], rax
    jne .bad
    ; same shape?
    lea rsi, [shape]
.s:
    mov rax, [rsi]
    cmp rax, -1
    je .shaped
    mov rcx, [rsi+8]
    lea rdx, [mdl]
    mov rcx, [rdx+rcx]
    cmp [r12+rax], rcx
    jne .wrong
    add rsi, 16
    jmp .s
.shaped:
    ; no weight depends on ctx, only the buffers and the rope table
    cmp dword [ck_anyctx], 0
    jne .anyctx
    mov rcx, [mdl+MD_T]
    cmp [r12+CK_T], rcx
    jne .wrong
.anyctx:
    call staging
    mov rdi, rax
    lea rsi, [d_params]
    call .arr
    lea rsi, [d_adm]
    call .mom
    cmp dword [mdl_muon], 0
    jne .muon_v
    lea rsi, [d_adv]
    call .mom
    jmp .closed
.muon_v:
    call .vmuon
.closed:
    mov rcx, rbx
    call file_close
    call model_cast
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.arr:
    sub rsp, 40
    mov rcx, rbx
    mov rdx, rdi
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call file_read
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    cmp rax, rcx
    jne .bad
    mov rcx, [rsi]
    mov rdx, rdi
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_up
    add rsp, 40
    ret
.mom:                           ; a moment: rounded to bf16 for adam16, front to back
    cmp dword [mdl_adam16], 0
    je .arr
    sub rsp, 40
    mov rcx, rbx
    mov rdx, rdi
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call file_read
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    cmp rax, rcx
    jne .bad
    xor ecx, ecx
.n:
    cmp rcx, [mdl+MD_NP]
    jae .nd
    mov eax, [rdi+rcx*4]
    mov edx, eax
    shr edx, 16
    and edx, 1
    lea eax, [rax+rdx+0x7fff]
    shr eax, 16
    mov [rdi+rcx*2], ax
    inc rcx
    jmp .n
.nd:
    mov rcx, [rsi]
    mov rdx, rdi
    mov r8, [mdl+MD_NP]
    add r8, r8
    call gpu_up
    add rsp, 40
    ret
.vmuon:                         ; the file's v for all params, squeezed down to E and
    sub rsp, 40                 ; the norms. E first, front to back, then the norms
    mov rcx, rbx
    mov rdx, rdi
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call file_read
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    cmp rax, rcx
    jne .bad
    mov r9, [mdl+MD_V]
    imul r9, [mdl+MD_D]
    xor ecx, ecx
.ve:
    cmp rcx, r9
    jae .vn0
    mov eax, [rdi+rcx*4]
    mov r8, rcx
    call .vput
    inc rcx
    jmp .ve
.vn0:
    xor ecx, ecx
.vn:
    mov rax, [mdl+MD_NDEC]
    add rax, rcx
    cmp rax, [mdl+MD_NP]
    jae .vup
    mov eax, [rdi+rax*4]
    lea r8, [r9+rcx]
    call .vput
    inc rcx
    jmp .vn
.vup:
    mov rcx, [d_adv]
    mov rdx, rdi
    mov r8, [mdl_nv]
    shl r8, 1
    cmp dword [mdl_adam16], 0
    jne .vu
    shl r8, 1
.vu:
    call gpu_up
    add rsp, 40
    ret
.vput:                          ; eax = f32 bits, r8 = compact index
    cmp dword [mdl_adam16], 0
    je .vp32
    mov edx, eax
    shr edx, 16
    and edx, 1
    lea eax, [rax+rdx+0x7fff]
    shr eax, 16
    mov [rdi+r8*2], ax
    ret
.vp32:
    mov [rdi+r8*4], eax
    ret
.bad:
    lea rcx, [e_read]
    call fatal
.wrong:
    lea rcx, [e_shape]
    call fatal

section .rdata
align 8
shape   dq CK_L, MD_L, CK_D, MD_D, CK_H, MD_H, CK_KVH, MD_KVH, CK_F, MD_F
        dq CK_V, MD_V, CK_NP, MD_NP, -1
section .text

; rcx = pattern (checkpoints\run\step_*.ckpt), rdx = where the newest one's path
; goes. eax = 1 if there is one. zero padded step numbers sort by name
global ck_latest
ck_latest:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov rdi, rdx
    mov ecx, LISTSZ
    call mem_alloc
    mov rbx, rax
    mov rcx, rsi
    mov rdx, rbx
    mov r8d, LISTSZ
    call file_find
    xor esi, esi
    test rax, rax
    jz .done
    mov rsi, [rdx+rax*8-8]
.cp:
    mov al, [rsi]
    mov [rdi], al
    inc rsi
    inc rdi
    test al, al
    jnz .cp
    mov esi, 1
.done:
    mov rcx, rbx
    call mem_free
    mov eax, esi
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = pattern, rdx = how many to keep. deletes the older ones
global ck_prune
ck_prune:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 40
    mov rsi, rcx
    mov r12, rdx
    mov ecx, LISTSZ
    call mem_alloc
    mov rbx, rax
    mov rcx, rsi
    mov rdx, rbx
    mov r8d, LISTSZ
    call file_find
    mov rsi, rdx
    sub rax, r12
    jbe .done
    mov rdi, rax                ; this many go
.del:
    mov rcx, [rsi]
    call file_delete
    add rsi, 8
    dec rdi
    jnz .del
.done:
    mov rcx, rbx
    call mem_free
    add rsp, 40
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
