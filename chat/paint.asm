; drawing for pickgui. everything goes in a memory bitmap that gets copied to the
; window in one go (or saved to a file), so nothing flickers. boxes with round
; corners are done by hand, gdi's come out jagged. gdi does the text.
; colors are 0xrrggbb
default rel
bits 64
%include "lib.inc"
%include "chat/paint.inc"

extern CreateCompatibleDC, CreateDIBSection, SelectObject, DeleteObject, GdiFlush
extern CreateFontW, SetBkMode, SetTextColor, GetTextMetricsW
extern TextOutW, DrawTextW, GetTextExtentExPointW, GetTextExtentPoint32W

section .rdata
n_ui     dw __utf16__("Segoe UI"), 0
n_semi   dw __utf16__("Segoe UI Semibold"), 0
n_icon   dw __utf16__("Segoe MDL2 Assets"), 0
align 8
f_name   dq n_ui, n_ui, n_semi, n_semi, n_icon
f_size   dd 15, 13, 15, 24, 14
f_weight dd 400, 400, 600, 600, 400
f_line   dd 22, 18, 22, 34, 16
half     dd 0.5
c128     dd 128.0

section .bss
alignb 8
cv_dc    resq 1
cv_bits  resq 1                 ; u32 per pixel, rows from the top
cv_bmp   resq 1
cv_w     resd 1
cv_h     resd 1
dpi      resd 1
scale    resd 1                 ; dpi / 96 in 16.16
clip_t   resd 1                 ; draw_lines leaves out what's outside of these
clip_b   resd 1
cur      resd 1
drawn    resd 1                 ; gdi might still be holding on to some text
alignb 8
fonts    resq NFONT
lineh    resd NFONT             ; line height we use
texth    resd NFONT             ; and the font's own
bmi      resb 40
fhdr     resb 16
tm       resb 64
global cv_dc, cv_bits, cv_w, cv_h, dpi, scale, clip_t, clip_b, fonts, lineh, texth

section .text

global cv_init
cv_init:
    sub rsp, 40
    xor ecx, ecx
    call CreateCompatibleDC
    mov [cv_dc], rax
    mov rcx, rax
    mov edx, 1                  ; TRANSPARENT
    call SetBkMode
    add rsp, 40
    ret

; ecx, edx = width, height
global cv_size
cv_size:
    push rbx
    push rsi
    sub rsp, 56
    mov eax, 1
    cmp ecx, eax
    cmovl ecx, eax
    cmp edx, eax
    cmovl edx, eax
    cmp ecx, [cv_w]
    jne .new
    cmp edx, [cv_h]
    je .done
.new:
    mov [cv_w], ecx
    mov [cv_h], edx
    lea rbx, [bmi]
    mov dword [rbx], 40
    mov [rbx+4], ecx
    neg edx                     ; top row first
    mov [rbx+8], edx
    mov dword [rbx+12], 1 | 32 << 16
    mov rcx, [cv_dc]
    mov rdx, rbx
    xor r8d, r8d
    lea r9, [cv_bits]
    mov qword [rsp+32], 0
    mov qword [rsp+40], 0
    call CreateDIBSection
    mov rsi, rax
    mov rcx, [cv_dc]
    mov rdx, rax
    call SelectObject
    mov rcx, [cv_bmp]
    mov [cv_bmp], rsi
    test rcx, rcx
    jz .done
    call DeleteObject
.done:
    add rsp, 56
    pop rsi
    pop rbx
    ret

; ecx = dpi. sizes and fonts for it
global cv_dpi
cv_dpi:
    push rbx
    push rsi
    push rdi
    sub rsp, 112
    mov [dpi], ecx
    mov eax, ecx
    shl eax, 16
    xor edx, edx
    mov ecx, 96
    div ecx
    mov [scale], eax
    xor ebx, ebx
.f:
    lea rax, [f_line]
    mov eax, [rax+rbx*4]
    imul eax, [scale]
    add eax, 0x8000
    shr eax, 16
    lea rcx, [lineh]
    mov [rcx+rbx*4], eax
    lea rax, [f_size]
    mov ecx, [rax+rbx*4]
    imul ecx, [scale]
    add ecx, 0x8000
    shr ecx, 16
    neg ecx                     ; the size of the letters, not of the line
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
    lea rax, [f_weight]
    mov eax, [rax+rbx*4]
    mov [rsp+32], rax
    xor eax, eax
    mov [rsp+40], rax
    mov [rsp+48], rax
    mov [rsp+56], rax
    mov qword [rsp+64], 1       ; DEFAULT_CHARSET
    mov [rsp+72], rax
    mov [rsp+80], rax
    mov qword [rsp+88], 5       ; CLEARTYPE_QUALITY
    mov [rsp+96], rax
    lea rax, [f_name]
    mov rax, [rax+rbx*8]
    mov [rsp+104], rax
    call CreateFontW
    mov rsi, rax
    mov rcx, [cv_dc]
    mov rdx, rax
    call SelectObject
    lea rdi, [fonts]
    mov rcx, [rdi+rbx*8]
    mov [rdi+rbx*8], rsi
    test rcx, rcx
    jz .metrics
    call DeleteObject
.metrics:
    mov rcx, [cv_dc]
    lea rdx, [tm]
    call GetTextMetricsW
    mov eax, [tm]
    lea rcx, [texth]
    mov [rcx+rbx*4], eax
    inc ebx
    cmp ebx, NFONT
    jb .f
    xor ecx, ecx
    call font
    add rsp, 112
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = F_*, for the text that follows
global font
font:
    sub rsp, 40
    mov [cur], ecx
    lea rax, [fonts]
    mov rdx, [rax+rcx*8]
    mov rcx, [cv_dc]
    call SelectObject
    add rsp, 40
    ret

; a filled box. ecx, edx = x, y, r8d, r9d = w, h, r10d = corner radius, eax = color.
; parts outside the bitmap are left out
global box
box:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 64
    movaps [rsp+32], xmm6
    movaps [rsp+48], xmm7
    movsxd rsi, ecx
    movsxd rdi, edx
    movsxd r12, r8d
    movsxd r13, r9d
    mov r15d, eax
    test r12, r12
    jle .out
    test r13, r13
    jle .out
    mov rax, r12
    cmp rax, r13
    cmovg rax, r13
    shr eax, 1
    cmp r10d, eax
    cmova r10d, eax
    mov r14, r10
    call flush_text
    movd xmm7, r15d
    pxor xmm6, xmm6
    punpcklbw xmm7, xmm6
    cvtsi2ss xmm5, r14d
    addss xmm5, [half]          ; radius + 0.5
    xor ebx, ebx                ; row
.row:
    lea rax, [rdi+rbx]
    test rax, rax
    js .next
    mov ecx, [cv_h]
    cmp rax, rcx
    jge .out
    mov ecx, [cv_w]
    imul rax, rcx
    mov r11, [cv_bits]
    lea r11, [r11+rax*4]        ; where the row starts
    ; how far this row is into a corner
    mov rax, r14
    sub rax, rbx                ; from the top: radius - row
    jg .corner
    mov rax, rbx
    sub rax, r13
    add rax, r14
    inc rax                     ; from the bottom: row - (h - radius) + 1
    jg .corner
    xor r10d, r10d
    jmp .solid
.corner:
    cvtsi2ss xmm4, rax
    subss xmm4, [half]
    mulss xmm4, xmm4            ; dy^2
    xor r10d, r10d              ; column
.c:
    cmp r10, r14
    jae .solid
    mov rax, r14
    sub rax, r10
    cvtsi2ss xmm0, rax
    subss xmm0, [half]
    mulss xmm0, xmm0
    addss xmm0, xmm4
    sqrtss xmm0, xmm0           ; from the middle of the corner's circle
    movaps xmm1, xmm5
    subss xmm1, xmm0            ; how much of the pixel is inside
    pxor xmm0, xmm0
    comiss xmm1, xmm0
    jbe .cn
    mulss xmm1, [c128]
    minss xmm1, [c128]
    cvtss2si edx, xmm1
    movd xmm3, edx
    pshuflw xmm3, xmm3, 0
    lea rax, [rsi+r10]
    call .blend
    lea rax, [rsi+r12]
    sub rax, r10
    dec rax
    call .blend
.cn:
    inc r10
    jmp .c
.solid:
    ; from x + r10 to x + w - r10
    lea rax, [rsi+r10]
    lea rcx, [rsi+r12]
    sub rcx, r10
    xor edx, edx
    test rax, rax
    cmovs rax, rdx
    mov edx, [cv_w]
    cmp rcx, rdx
    cmovg rcx, rdx
    sub rcx, rax
    jle .next
    push rdi
    lea rdi, [r11+rax*4]
    mov eax, r15d
    rep stosd
    pop rdi
.next:
    inc rbx
    cmp rbx, r13
    jb .row
.out:
    movaps xmm6, [rsp+32]
    movaps xmm7, [rsp+48]
    add rsp, 64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; rax = pixel in the row, xmm3 = how much of the color, of 128
.blend:
    test rax, rax
    js .no
    mov edx, [cv_w]
    cmp rax, rdx
    jge .no
    movd xmm0, [r11+rax*4]
    punpcklbw xmm0, xmm6
    movdqa xmm1, xmm7
    psubw xmm1, xmm0
    pmullw xmm1, xmm3
    psraw xmm1, 7
    paddw xmm0, xmm1
    packuswb xmm0, xmm0
    movd [r11+rax*4], xmm0
.no:
    ret

; gdi can be behind with its text, it has to be done before anyone else touches the
; bitmap
global flush_text
flush_text:
    cmp dword [drawn], 0
    je .done
    mov dword [drawn], 0
    jmp GdiFlush
.done:
    ret

; box, with an outline of r11d
global frame
frame:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    sub rsp, 40
    mov ebx, ecx
    mov esi, edx
    mov edi, r8d
    mov r12d, r9d
    mov r13d, r10d
    mov r14d, eax
    mov eax, r11d
    call box
    px eax, 1
    lea ecx, [rbx+rax]
    lea edx, [rsi+rax]
    mov r8d, edi
    sub r8d, eax
    sub r8d, eax
    mov r9d, r12d
    sub r9d, eax
    sub r9d, eax
    mov r10d, r13d
    sub r10d, eax
    mov eax, r14d
    call box
    add rsp, 40
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; a stretch of rows going over into a color. ecx = first row, edx = how many, eax = color
global fade
fade:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ebx, ecx
    mov esi, edx
    mov edi, eax
    call flush_text
    movd xmm4, edi
    pxor xmm5, xmm5
    punpcklbw xmm4, xmm5
    punpcklqdq xmm4, xmm4       ; two pixels at a time
    xor r11d, r11d
.row:
    cmp r11d, esi
    jae .out
    mov eax, r11d               ; 0 to 128 over all of it
    shl eax, 7
    xor edx, edx
    div esi
    movd xmm3, eax
    pshuflw xmm3, xmm3, 0
    punpcklqdq xmm3, xmm3
    lea ecx, [rbx+r11]
    cmp ecx, [cv_h]
    jae .next
    mov eax, [cv_w]
    imul ecx, eax
    mov rdx, [cv_bits]
    lea rdx, [rdx+rcx*4]
.p:
    movd xmm0, [rdx]
    cmp eax, 1
    je .one
    movq xmm0, [rdx]
.one:
    punpcklbw xmm0, xmm5
    movdqa xmm1, xmm4
    psubw xmm1, xmm0
    pmullw xmm1, xmm3
    psraw xmm1, 7
    paddw xmm0, xmm1
    packuswb xmm0, xmm0
    cmp eax, 1
    je .last
    movq [rdx], xmm0
    add rdx, 8
    sub eax, 2
    jg .p
    jmp .next
.last:
    movd [rdx], xmm0
.next:
    inc r11d
    jmp .row
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; eax = color, for text
ink:
    bswap eax
    shr eax, 8                  ; gdi has it as 0xbbggrr
    mov edx, eax
    mov rcx, [cv_dc]
    mov dword [drawn], 1
    jmp SetTextColor

; one line of text in the middle of a box, with ... if it's too long. ecx, edx = x, y,
; r8d, r9d = w, h, r10 = text, r11d = DT_LEFT/CENTER/RIGHT, eax = color
global label
label:
    push rbx
    push rsi
    sub rsp, 72
    mov [rsp+48], ecx
    mov [rsp+52], edx
    add ecx, r8d
    add edx, r9d
    mov [rsp+56], ecx
    mov [rsp+60], edx
    mov rbx, r10
    mov esi, r11d
    call ink
    mov rcx, [cv_dc]
    mov rdx, rbx
    mov r8d, -1
    lea r9, [rsp+48]
    or esi, 0x8824              ; SINGLELINE | VCENTER | NOPREFIX | END_ELLIPSIS
    mov [rsp+32], rsi
    call DrawTextW
    add rsp, 72
    pop rsi
    pop rbx
    ret

; rcx = zero terminated text. eax = how wide it is in the current font
global text_w
text_w:
    sub rsp, 56
    xor r8d, r8d
.n:
    cmp word [rcx+r8*2], 0
    je .got
    inc r8d
    jmp .n
.got:
    mov rdx, rcx
    mov rcx, [cv_dc]
    lea r9, [rsp+40]
    call GetTextExtentPoint32W
    mov eax, [rsp+40]
    add rsp, 56
    ret

; breaks text into lines. rcx = utf-16, rdx = units, r8d = width to fit, r9 = where
; the lines go (u32 start, u32 length), r10d = room for so many.
; eax = lines, edx = the widest
global wrap_text
wrap_text:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 96
    mov rsi, rcx
    mov r12, rdx
    mov [rsp+64], r8d
    mov rdi, r9
    mov [rsp+68], r10d
    mov dword [rsp+72], 0       ; widest
    xor ebx, ebx                ; where we are
    xor r15d, r15d              ; lines
.para:
    cmp rbx, r12
    jae .done
    mov r13, rbx                ; end of the paragraph
.e:
    cmp r13, r12
    jae .line
    cmp word [rsi+r13*2], 10
    je .line
    inc r13
    jmp .e
.line:
    cmp r15d, [rsp+68]
    jae .done
    mov r14, r13
    sub r14, rbx
    jz .emit                    ; an empty one
    mov r8d, 1024               ; more never fits in a line
    cmp r14, r8
    cmova r14, r8
    mov rcx, [cv_dc]
    lea rdx, [rsi+rbx*2]
    mov r8d, r14d
    mov r9d, [rsp+64]
    lea rax, [rsp+56]
    mov [rsp+32], rax           ; how many fit
    mov qword [rsp+40], 0
    lea rax, [rsp+80]
    mov [rsp+48], rax
    mov dword [rsp+56], 0
    call GetTextExtentExPointW
    mov eax, [rsp+56]
    cmp rax, r14
    jae .emit                   ; all of it
    ; back to the last space. a word that's too long just gets broken
    lea rdx, [rsi+rbx*2]
    mov rcx, rax
.sp:
    cmp word [rdx+rcx*2], ' '
    je .trim
    dec rcx
    jns .sp
    jmp .hard
.trim:
    test rcx, rcx
    jz .hard
    cmp word [rdx+rcx*2-2], ' '
    jne .soft
    dec rcx
    jmp .trim
.hard:
    mov rcx, rax
    test rcx, rcx
    jnz .pair
    inc ecx                     ; not even one, take it anyway
.pair:
    movzx eax, word [rdx+rcx*2]
    and eax, 0xfc00
    cmp eax, 0xdc00             ; not between the halves of a surrogate pair
    jne .soft
    dec rcx
    jnz .soft
    mov ecx, 2
.soft:
    mov r14, rcx
.emit:
    lea rax, [rdi+r15*8]
    mov [rax], ebx
    mov [rax+4], r14d
    inc r15d
    test r14d, r14d
    jz .adv
    mov rcx, [cv_dc]
    lea rdx, [rsi+rbx*2]
    mov r8d, r14d
    lea r9, [rsp+80]
    call GetTextExtentPoint32W
    mov eax, [rsp+80]
    cmp eax, [rsp+72]
    jle .adv
    mov [rsp+72], eax
.adv:
    add rbx, r14
.skip:
    cmp rbx, r13
    jae .over
    cmp word [rsi+rbx*2], ' '
    jne .line
    inc rbx
    jmp .skip
.over:
    lea rbx, [r13+1]
    jmp .para
.done:
    mov eax, r15d
    mov edx, [rsp+72]
    add rsp, 96
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; draws wrapped lines in the font they were wrapped with (it has to be the current one).
; rcx = the text, rdx = the lines, r8d = how many, r9d, r10d = x, y, eax = color
global draw_lines
draw_lines:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov rsi, rcx
    mov rdi, rdx
    mov r12d, r8d
    mov r13d, r9d
    mov r14d, r10d
    call ink
    mov ecx, [cur]
    lea rax, [lineh]
    mov r15d, [rax+rcx*4]
    lea rax, [texth]
    mov eax, [rax+rcx*4]
    sub eax, r15d
    neg eax
    sar eax, 1
    mov [rsp+40], eax           ; from the line's top to the text's
    xor ebx, ebx
.l:
    cmp ebx, r12d
    jae .done
    cmp r14d, [clip_b]
    jge .done
    lea eax, [r14+r15]
    cmp eax, [clip_t]
    jle .next
    mov eax, [rdi+rbx*8+4]
    test eax, eax
    jz .next
    mov [rsp+32], rax
    mov ecx, [rdi+rbx*8]
    lea r9, [rsi+rcx*2]
    mov rcx, [cv_dc]
    mov edx, r13d
    mov r8d, r14d
    add r8d, [rsp+40]
    call TextOutW
.next:
    add r14d, r15d
    inc ebx
    jmp .l
.done:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = path. the bitmap as a .bmp
global cv_save
cv_save:
    push rbx
    push rsi
    sub rsp, 40
    call file_create
    cmp rax, -1
    je .out
    mov rbx, rax
    call flush_text
    mov esi, [cv_w]
    imul esi, [cv_h]
    shl esi, 2
    lea rdx, [fhdr]
    mov word [rdx], 'BM'
    lea eax, [rsi+54]
    mov [rdx+2], eax
    mov dword [rdx+6], 0
    mov dword [rdx+10], 54
    mov rcx, rbx
    mov r8d, 14
    call file_write
    mov rcx, rbx
    lea rdx, [bmi]
    mov r8d, 40
    call file_write
    mov rcx, rbx
    mov rdx, [cv_bits]
    mov r8, rsi
    call file_write
    mov rcx, rbx
    call file_close
.out:
    add rsp, 40
    pop rsi
    pop rbx
    ret
