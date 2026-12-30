; checkpoints: a header (train/train.inc), then the f32 weights, adam's m and v.
; written to a temp file, flushed, then renamed over the real name, so a crash
; mid-save leaves the previous checkpoint alone. the bf16 copy isn't saved, it
; gets rebuilt from the weights on load. m and v are f32 in the file even when
; adam16 keeps them in bf16, so a run can switch either way
; save_bg=1 does the same in two halves: the main thread only copies the three
; arrays off the card, a second thread widens, writes, renames and prunes. it
; must not touch the gpu or the console
default rel
bits 64
%include "lib.inc"
%include "gpu/cuda.inc"
%include "model/model.inc"
%include "train/train.inc"

LISTSZ equ 1 << 20
CHUNKN equ 1 << 22              ; elements the writer widens at a time

extern CreateThread, WaitForSingleObject, GetExitCodeThread, CloseHandle
extern GetLastError, SetLastError

section .rdata
e_write db "couldn't write the checkpoint (disk full?)", 0
e_read  db "couldn't read the checkpoint", 0
e_shape db "that checkpoint is for a different model shape", 0
e_untied db "that checkpoint was written with another untied= setting, go on with its own (init= can also go from a tied one into untied=1)", 0
e_enorm db "that checkpoint was written with another embed_norm= setting, go on with its own", 0
e_snap  db "save_bg=1 keeps a second copy of the weights and adam's state in memory and there isn't room. free some, or leave save_bg off", 0

section .bss
alignb 8
global ck_anyctx
ck_anyctx resd 1                ; 1 = take a checkpoint trained at another ctx
global ck_init
ck_init   resd 1                ; 1 = only the weights are wanted (init=)
tiedin    resq 1                ; E's size while a tied checkpoint goes into an untied model
stage   resq 1                  ; host copy of one parameter-sized array
; the background save. all of it belongs to the writer while bg_thread is set
bg_thread resq 1
global ck_secs
ck_secs   resq 1                ; f64, how long the last background save took
bg_t0     resq 1
bg_keep   resq 1
bg_err    resd 1                ; the writer's GetLastError, it's per thread
snap_p    resq 1                ; host copies, params and both moments as the card has them
snap_m    resq 1
snap_v    resq 1
chunk     resq 1
bg_hdr    resb CK_SIZE
bg_path   resb 512
bg_tmp    resb 512
bg_pat    resb 512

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
    test eax, eax
    jz .bad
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
    mov r9, [mdl+MD_LOFF]       ; the tables' count
    mov rcx, [mdl+MD_NP]
    sub rcx, [mdl+MD_NDEC]      ; norms: compact [loff, nv) to [NDEC, NP)
.vn:
    dec rcx
    js .ve
    lea rax, [r9+rcx]
    call .vget
    mov rdx, [mdl+MD_NDEC]
    add rdx, rcx
    mov [rdi+rdx*4], eax
    jmp .vn
.ve:                            ; the tables widen in place, back to front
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

; the writer's copies, taken before the first step: a shortage of memory shouldn't
; turn up at the first save, hours in
global ck_reserve
ck_reserve:
    sub rsp, 40
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    call mem_try
    test rax, rax
    jz .no
    mov [snap_p], rax
    call mbytes
    call mem_try
    test rax, rax
    jz .no
    mov [snap_m], rax
    call vbytes
    call mem_try
    test rax, rax
    jz .no
    mov [snap_v], rax
    mov ecx, CHUNKN * 4
    call mem_try
    test rax, rax
    jz .no
    mov [chunk], rax
    add rsp, 40
    ret
.no:
    lea rcx, [e_snap]
    call fatal

; rcx = header, rdx = path, r8 = temp path, r9 = pattern to prune, 5th = keep
; (0 = all). snapshots the weights and adam's state and starts the writer. the
; one before has to be finished (ck_wait)
global ck_start
ck_start:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 48
    mov rbx, rdx
    mov r12, r8
    mov r13, r9
    lea rdi, [bg_hdr]
    mov rsi, rcx
    mov ecx, CK_SIZE / 8
    rep movsq
    lea rcx, [bg_path]
    mov rdx, rbx
    call .str
    lea rcx, [bg_tmp]
    mov rdx, r12
    call .str
    lea rcx, [bg_pat]
    mov rdx, r13
    call .str
    mov rax, [rsp+128]
    mov [bg_keep], rax
    call time_now
    mov [bg_t0], rax
    mov rcx, [snap_p]
    mov rdx, [d_params]
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call gpu_down
    call mbytes
    mov r8, rcx
    mov rcx, [snap_m]
    mov rdx, [d_adm]
    call gpu_down
    call vbytes
    mov r8, rcx
    mov rcx, [snap_v]
    mov rdx, [d_adv]
    call gpu_down
    xor ecx, ecx
    xor edx, edx
    lea r8, [writer]
    xor r9d, r9d
    mov qword [rsp+32], 0
    mov qword [rsp+40], 0
    call CreateThread
    test rax, rax
    jz .bad
    mov [bg_thread], rax
    add rsp, 48
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
.bad:
    lea rcx, [e_write]
    call fatal
.str:                           ; rdx -> rcx
    mov al, [rdx]
    mov [rcx], al
    inc rdx
    inc rcx
    test al, al
    jnz .str
    ret

; rcx = bytes of adam's m, or of v, as the card has them
mbytes:
    mov rcx, [mdl+MD_NP]
    jmp esize
vbytes:
    mov rcx, [mdl_nv]
esize:
    add rcx, rcx
    cmp dword [mdl_adam16], 0
    jne .d
    add rcx, rcx
.d:
    ret

; ecx = 1: wait for the writer, 0: only look. eax = 1 if a save has just
; finished, 2 if it was refused for a nan or inf (like ck_save's 0). a failed
; write ends the run, like the foreground save
global ck_wait
ck_wait:
    sub rsp, 40
    xor eax, eax
    cmp qword [bg_thread], 0
    je .out
    xor edx, edx
    test ecx, ecx
    jz .w
    mov edx, -1
.w:
    mov rcx, [bg_thread]
    call WaitForSingleObject
    test eax, eax
    mov eax, 0
    jnz .out                    ; still writing
    mov rcx, [bg_thread]
    lea rdx, [rsp+32]
    call GetExitCodeThread
    mov rcx, [bg_thread]
    call CloseHandle
    mov qword [bg_thread], 0
    mov eax, [rsp+32]
    test eax, eax
    jz .bad
.out:
    add rsp, 40
    ret
.bad:
    mov ecx, [bg_err]
    call SetLastError           ; so fatal prints the writer's
    lea rcx, [e_write]
    call fatal

; the second thread. eax = 1 if the checkpoint is in place, 0 if it couldn't be
; written, 2 if something in it isn't a number
writer:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    lea rcx, [bg_tmp]
    call file_create
    cmp rax, -1
    je .fail
    mov rbx, rax
    mov rcx, rbx
    lea rdx, [bg_hdr]
    mov r8d, CK_SIZE
    call file_write
    test eax, eax
    jz .shut
    mov rcx, [snap_p]
    mov rdx, [mdl+MD_NP]
    xor r8d, r8d
    call wseg
    cmp eax, 1                  ; 2 (not a number) has to stop it too
    jne .shut
    mov rcx, [snap_m]
    mov rdx, [mdl+MD_NP]
    mov r8d, [mdl_adam16]
    call wseg
    cmp eax, 1
    jne .shut
    cmp dword [mdl_muon], 0
    jne .muon
    mov rcx, [snap_v]
    mov rdx, [mdl+MD_NP]
    mov r8d, [mdl_adam16]
    call wseg
    cmp eax, 1
    jne .shut
    jmp .flush
.muon:                          ; the tables' v, zeros for the matrices, then the norms'
    mov rsi, [mdl+MD_LOFF]
    mov rcx, [snap_v]
    mov rdx, rsi
    mov r8d, [mdl_adam16]
    call wseg
    cmp eax, 1
    jne .shut
    xor ecx, ecx
    mov rdx, [mdl+MD_NDEC]
    sub rdx, rsi
    xor r8d, r8d
    call wseg
    cmp eax, 1
    jne .shut
    lea rcx, [rsi+rsi]
    cmp dword [mdl_adam16], 0
    jne .n
    add rcx, rcx
.n:
    add rcx, [snap_v]
    mov rdx, [mdl+MD_NP]
    sub rdx, [mdl+MD_NDEC]
    mov r8d, [mdl_adam16]
    call wseg
    cmp eax, 1
    jne .shut
.flush:
    mov rcx, rbx
    call file_flush
    test eax, eax
    jz .shut
    mov rcx, rbx
    call file_close
    lea rcx, [bg_tmp]
    lea rdx, [bg_path]
    call file_replace
    test eax, eax
    jz .fail
    mov rdx, [bg_keep]
    test rdx, rdx
    jz .done
    lea rcx, [bg_pat]
    call ck_prune
.done:
    mov rcx, [bg_t0]
    call time_since
    movsd [ck_secs], xmm0
    mov eax, 1
    jmp .out
.shut:                          ; eax = 0 or 2 from wseg
    mov esi, eax
    call GetLastError
    mov [bg_err], eax
    mov rcx, rbx
    call file_close
    cmp esi, 2
    jne .lost
    lea rcx, [bg_tmp]
    call file_delete
    mov eax, 2
    jmp .out
.fail:
    call GetLastError
    mov [bg_err], eax
.lost:
    xor eax, eax
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rbx = the file. rcx = source (0 = zeros), rdx = elements, r8d = 1 if they're
; bf16 and go out as f32. eax = 1 if it all got written, 0 if not, 2 if there's a
; nan or inf in it
wseg:
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 40
    mov rsi, rcx
    mov r12, rdx
    mov r13d, r8d
.next:
    mov eax, 1
    test r12, r12
    jz .out
    mov rax, CHUNKN
    cmp r12, rax
    cmovb rax, r12
    sub r12, rax
    lea r8, [rax*4]
    mov rdi, [chunk]
    test rsi, rsi
    jz .zero
    test r13d, r13d
    jnz .widen
    mov rdx, rsi
    add rsi, r8
    jmp .put
.widen:
    xor ecx, ecx
.w:
    movzx edx, word [rsi+rcx*2]
    shl edx, 16
    mov [rdi+rcx*4], edx
    inc rcx
    cmp rcx, rax
    jb .w
    lea rsi, [rsi+rax*2]
    mov rdx, rdi
    jmp .put
.zero:
    mov rcx, rax
    xor eax, eax
    rep stosd
    mov rdx, [chunk]
.put:
    mov rdi, rdx                ; finite leaves rdi alone
    mov rcx, rdx
    mov rdx, r8
    shr rdx, 2
    push r8
    call finite
    pop r8
    test eax, eax
    mov eax, 2
    jz .out
    mov rcx, rbx
    mov rdx, rdi
    call file_write
    test eax, eax
    jnz .next
.out:
    add rsp, 40
    pop r13
    pop r12
    pop rdi
    pop rsi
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
    mov rax, [r12+CK_ENORM]
    cmp rax, [mdl+MD_ENORM]
    jne .wrongnorm
    mov qword [tiedin], 0
    mov rax, [r12+CK_UNTIED]
    cmp rax, [mdl+MD_UNTIED]
    je .tables
    ; only init= from tied into untied: the file is one table short, and the
    ; shape check below should see the model it fills
    test rax, rax
    jnz .wrongtab
    cmp dword [ck_init], 0
    je .wrongtab
    mov rax, [mdl+MD_V]
    imul rax, [mdl+MD_D]
    mov [tiedin], rax
    add [r12+CK_NP], rax
.tables:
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
    cmp qword [tiedin], 0
    je .full
    call .tied                  ; no moments: init= starts adam over
    jmp .closed
.full:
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
.tied:                          ; E, then everything after it moved up past U = E
    sub rsp, 40
    mov rcx, rbx
    mov rdx, rdi
    mov r8, [tiedin]
    shl r8, 2
    call file_read
    mov rcx, [tiedin]
    shl rcx, 2
    cmp rax, rcx
    jne .bad
    mov rcx, rbx
    mov rdx, [tiedin]
    lea rdx, [rdi+rdx*8]
    mov r8, [mdl+MD_NP]
    sub r8, [tiedin]
    sub r8, [tiedin]
    shl r8, 2
    call file_read
    mov rcx, [mdl+MD_NP]
    sub rcx, [tiedin]
    sub rcx, [tiedin]
    shl rcx, 2
    cmp rax, rcx
    jne .bad
    mov rdx, [tiedin]
    xor ecx, ecx
    lea r8, [rdi+rdx*4]
.u:
    mov eax, [rdi+rcx*4]
    mov [r8+rcx*4], eax
    inc rcx
    cmp rcx, rdx
    jb .u
    mov rcx, [d_params]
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
.vmuon:                         ; the file's v for all params, squeezed down to the
    sub rsp, 40                 ; tables and the norms. tables first, then the norms
    mov rcx, rbx
    mov rdx, rdi
    mov r8, [mdl+MD_NP]
    shl r8, 2
    call file_read
    mov rcx, [mdl+MD_NP]
    shl rcx, 2
    cmp rax, rcx
    jne .bad
    mov r9, [mdl+MD_LOFF]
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
.wrongtab:
    lea rcx, [e_untied]
    call fatal
.wrongnorm:
    lea rcx, [e_enorm]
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
