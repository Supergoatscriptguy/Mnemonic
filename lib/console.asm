; console output. everything goes through WriteFile so it still works redirected to a file
default rel
bits 64
%include "lib.inc"

extern GetStdHandle, WriteFile, GetConsoleMode, SetConsoleMode
extern GetConsoleOutputCP, SetConsoleOutputCP, GetLastError, ExitProcess
extern AddVectoredExceptionHandler, GetModuleHandleA
extern ReadConsoleW, WideCharToMultiByte, ReadFile
extern ReadConsoleInputW, FlushConsoleInputBuffer, WaitForSingleObject

WLINE  equ 16384                ; utf-16 units of a console line (chat's buffer is 16K)

section .bss
con_out  resq 1
con_tty  resd 1                 ; 1 if stdout is a real console, not a file or pipe
oldmode  resd 1
oldcp    resd 1
written  resd 1
global con_intty
con_intty resd 1                ; stdin is a console
global con_cut
con_cut  resd 1                 ; the last line didn't fit and lost its end
con_in   resq 1
global fatal_fn
fatal_fn resq 1                 ; fn(message, error), for a program that has no console
crashmsg resb 32
wline    resw WLINE
wdrop    resw 256               ; where the rest of a too long line goes

section .text

; what most programs want at startup
global lib_init
lib_init:
    sub rsp, 40
    call con_init
    call time_init
    call cpu_detect
    call args_init
    mov ecx, 1
    lea rdx, [crashed]
    call AddVectoredExceptionHandler
    add rsp, 40
    ret

; last stop for faults (access violation, divide by zero, ...): print where it
; happened as an offset into the exe (find it in bin\name.map), plus the registers
crashed:
    push rbx
    push rsi
    push rdi
    sub rsp, 48
    mov rsi, [rcx]              ; EXCEPTION_RECORD
    mov rdi, [rcx+8]            ; CONTEXT
    mov eax, [rsi]
    and eax, 0xf0000000
    cmp eax, 0xc0000000
    jne .pass                   ; only errors, not debugger/breakpoint chatter
    ; and only in our own code. system dlls sometimes fault on purpose and
    ; catch it themselves, that's none of our business
    xor ecx, ecx
    call GetModuleHandleA
    mov rbx, [rsi+16]
    sub rbx, rax                ; offset into the exe
    mov edx, [rax+0x3c]         ; PE header
    mov edx, [rax+rdx+0x50]     ; SizeOfImage
    cmp rbx, rdx
    jae .pass
    mov [rsp+32], rbx
    call con_restore
    say 13, 10, "crash: code 0x"
    mov ecx, [rsi]
    mov edx, 8
    call print_hex
    say " at exe+0x"
    mov rcx, rbx
    mov edx, 8
    call print_hex
    cmp dword [rsi], 0xc0000005
    jne .regs
    say ", touching 0x"
    mov rcx, [rsi+40]
    mov edx, 16
    call print_hex
.regs:
    say 13, 10
    lea rbx, [regnames]
    mov esi, 0x78               ; CONTEXT.Rax, the 16 gprs follow in order
.reg:
    mov rcx, rbx
    mov edx, 5
    call print
    mov rcx, [rdi+rsi]
    mov edx, 16
    call print_hex
    add rbx, 5
    add esi, 8
    lea eax, [esi-0x78]
    test eax, 31
    jnz .reg
    say 13, 10
    cmp esi, 0xf8
    jb .reg
    cmp qword [fatal_fn], 0
    je .quit
    lea rcx, [crashmsg]
    lea rdx, [s_crash]
    call fmt_str
    mov rcx, rax
    mov rdx, [rsp+32]
    mov r8d, 8
    call fmt_hex
    lea rcx, [crashmsg]
    xor edx, edx
    call [fatal_fn]
.quit:
    mov ecx, 3
    call ExitProcess
.pass:
    xor eax, eax                ; EXCEPTION_CONTINUE_SEARCH
    add rsp, 48
    pop rdi
    pop rsi
    pop rbx
    ret

section .rdata
s_crash  db "crash at exe+0x", 0
regnames db " rax ", " rcx ", " rdx ", " rbx ", " rsp ", " rbp ", " rsi ", " rdi "
         db "  r8 ", "  r9 ", " r10 ", " r11 ", " r12 ", " r13 ", " r14 ", " r15 "
section .text

global con_init
con_init:
    sub rsp, 40
    mov ecx, -11                ; STD_OUTPUT_HANDLE
    call GetStdHandle
    mov [con_out], rax
    mov rcx, rax
    lea rdx, [oldmode]
    call GetConsoleMode
    test eax, eax
    jz .done                    ; redirected, leave it alone
    mov dword [con_tty], 1
    mov rcx, [con_out]
    mov edx, [oldmode]
    or edx, 5                   ; PROCESSED_OUTPUT | VIRTUAL_TERMINAL_PROCESSING
    call SetConsoleMode
    call GetConsoleOutputCP
    mov [oldcp], eax
    mov ecx, 65001              ; utf-8, for the bar characters
    call SetConsoleOutputCP
.done:
    add rsp, 40
    ret

; put the console back how we found it, the shell shares it with us
global con_restore
con_restore:
    sub rsp, 40
    cmp dword [con_tty], 0
    je .done
    say 27, "[0m", 27, "[?25h"  ; plain colors, cursor back on
    mov rcx, [con_out]
    mov edx, [oldmode]
    call SetConsoleMode
    mov ecx, [oldcp]
    call SetConsoleOutputCP
.done:
    add rsp, 40
    ret

; rcx = ptr, rdx = len
global print
print:
    sub rsp, 40
    mov r8, rdx
    mov rdx, rcx
    mov rcx, [con_out]
    lea r9, [written]
    mov qword [rsp+32], 0
    call WriteFile
    add rsp, 40
    ret

; rcx = zero terminated string
global print_z
print_z:
    mov rdx, rcx
.len:
    cmp byte [rdx], 0
    je .go
    inc rdx
    jmp .len
.go:
    sub rdx, rcx
    jmp print                   ; tail call, print returns straight to our caller

; print_x(a, b) = fmt_x(buf, a, b) then print. every arg slides over one slot
%macro printer 2
global %1
%1:
    sub rsp, 120                ; 40 for calls + 80 byte buffer
    mov r8, rdx
    mov rdx, rcx
    movapd xmm1, xmm0
    lea rcx, [rsp+40]
    call %2
    lea rcx, [rsp+40]
    mov rdx, rax
    sub rdx, rcx
    call print
    add rsp, 120
    ret
%endmacro

printer print_dec, fmt_dec      ; rcx = unsigned
printer print_int, fmt_int      ; rcx = signed
printer print_hex, fmt_hex      ; rcx = value, edx = digits
printer print_fixed, fmt_fixed  ; xmm0 = value, edx = decimals
printer print_sci, fmt_sci      ; xmm0 = value, edx = decimals

; rcx = buffer, rdx = its size. reads a line from stdin as utf-8, without the
; line break. rax = bytes, or -1 at the end of input (ctrl+z on a console).
; a console gets ReadConsoleW + a utf-16 -> utf-8 conversion, so non-ascii input
; works; redirected input is read as bytes
global con_readline
con_readline:
    push rbx
    push rsi
    push rdi
    push r12
    sub rsp, 72
    mov dword [con_cut], 0
    mov rsi, rcx
    mov r12, rdx
    call con_stdin
    cmp dword [con_intty], 0
    je .bytes
    mov rcx, [con_in]
    lea rdx, [wline]
    mov r8, r12                 ; units: no more than the caller has bytes
    cmp r8, WLINE
    jbe .rd
    mov r8d, WLINE
.rd:
    lea r9, [rsp+64]
    mov qword [rsp+32], 0
    call ReadConsoleW
    test eax, eax
    jz .eof
    mov edi, [rsp+64]           ; utf-16 units read
    test edi, edi
    jz .eof
    lea rax, [wline]
    cmp word [rax], 26          ; ctrl+z
    je .eof
    cmp word [rax+rdi*2-2], 10
    je .conv
    ; longer than that: the console keeps the rest, and the next read would get it
    ; as a line of its own. read it and drop it
.drain:
    mov rcx, [con_in]
    lea rdx, [wdrop]
    mov r8d, 256
    lea r9, [rsp+64]
    mov qword [rsp+32], 0
    call ReadConsoleW
    test eax, eax
    jz .half
    mov eax, [rsp+64]
    test eax, eax
    jz .half
    cmp word [wdrop], 13        ; only the line break left over is no loss
    je .crlf
    cmp word [wdrop], 10
    je .crlf
    mov dword [con_cut], 1
.crlf:
    lea rcx, [wdrop]
    cmp word [rcx+rax*2-2], 10
    jne .drain
.half:
    ; a cut can land between the halves of a surrogate pair
    test edi, edi
    jz .conv
    lea rax, [wline]
    movzx ecx, word [rax+rdi*2-2]
    and ecx, 0xfc00
    cmp ecx, 0xd800
    jne .conv
    dec edi
.conv:
    ; how many units fit the caller's buffer as utf-8. a surrogate pair is 4 bytes and
    ; stays together
    lea r9, [wline]
    xor ecx, ecx                ; units
    xor eax, eax                ; bytes
.fit:
    cmp ecx, edi
    jae .fitted
    movzx edx, word [r9+rcx*2]
    mov r8d, 1
    mov r10d, 1                 ; units in this character
    cmp edx, 0x80
    jb .add
    inc r8d
    cmp edx, 0x800
    jb .add
    inc r8d
    and edx, 0xfc00
    cmp edx, 0xd800
    jne .add
    lea edx, [rcx+1]
    cmp edx, edi
    jae .add
    movzx edx, word [r9+rdx*2]
    and edx, 0xfc00
    cmp edx, 0xdc00
    jne .add                    ; half a pair turns into U+FFFD, 3 bytes
    inc r8d
    inc r10d
.add:
    add rax, r8
    cmp rax, r12
    ja .over
    add ecx, r10d
    jmp .fit
.over:
    cmp word [r9+rcx*2], 13     ; only the line break didn't fit
    je .short
    cmp word [r9+rcx*2], 10     ; the CR just fit, only the LF is left
    je .short
    mov dword [con_cut], 1
.short:
    mov edi, ecx
.fitted:
    mov ecx, 65001              ; CP_UTF8
    xor edx, edx
    lea r8, [wline]
    mov r9d, edi
    mov [rsp+32], rsi
    mov [rsp+40], r12
    mov qword [rsp+48], 0
    mov qword [rsp+56], 0
    call WideCharToMultiByte
    mov ebx, eax                ; an int: the top half of rax isn't promised
    jmp .trim
.bytes:
    ; a byte at a time until the newline (it's only for piped input)
    xor ebx, ebx
.b:
    cmp rbx, r12
    jae .long
    mov rcx, [con_in]
    lea rdx, [rsi+rbx]
    mov r8d, 1
    lea r9, [rsp+64]
    mov qword [rsp+32], 0
    call ReadFile
    test eax, eax
    jz .end
    cmp dword [rsp+64], 0
    je .end
    cmp byte [rsi+rbx], 10
    je .nl
    inc rbx
    jmp .b
.long:
    ; the same for a pipe: the rest of the line isn't a line of its own
    mov rcx, [con_in]
    lea rdx, [wdrop]
    mov r8d, 1
    lea r9, [rsp+64]
    mov qword [rsp+32], 0
    call ReadFile
    test eax, eax
    jz .bom
    cmp dword [rsp+64], 0
    je .bom
    cmp byte [wdrop], 10
    je .bom
    cmp byte [wdrop], 13
    je .long
    mov dword [con_cut], 1
    jmp .long
.end:
    test rbx, rbx
    jz .eof
    jmp .trim
.nl:
    inc rbx
.bom:
    ; powershell puts a byte order mark in front of what it pipes
    cmp rbx, 3
    jb .trim
    mov eax, [rsi]
    and eax, 0xffffff
    cmp eax, 0xbfbbef
    jne .trim
    sub rbx, 3
    mov rcx, rbx
    mov rdi, rsi
    push rsi
    add rsi, 3
    rep movsb
    pop rsi
.trim:
    test rbx, rbx
    jz .done
    mov al, [rsi+rbx-1]
    cmp al, 10
    je .cut
    cmp al, 13
    jne .done
.cut:
    dec rbx
    jmp .trim
.done:
    mov rax, rbx
    jmp .out
.eof:
    mov rax, -1
.out:
    add rsp, 72
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; opens stdin the first time, and notes whether it's a console
con_stdin:
    sub rsp, 40
    cmp qword [con_in], 0
    jne .done
    mov ecx, -10                ; STD_INPUT_HANDLE
    call GetStdHandle
    mov [con_in], rax
    mov rcx, rax
    lea rdx, [rsp+32]
    call GetConsoleMode
    mov [con_intty], eax
.done:
    add rsp, 40
    ret

; one key press, no enter needed. rax = the character, or -1 at the end of input.
; on a console only keys pressed from now on count, so a held or doubled key
; can't answer the next question too. piped input skips spaces and newlines.
; also -1 once ctrl+c is pressed, if the program catches that
global con_key
con_key:
    sub rsp, 72
    call con_stdin
    cmp dword [con_intty], 0
    je .pipe
    mov rcx, [con_in]
    call FlushConsoleInputBuffer
.ev:
    cmp dword [stop_flag], 0    ; ctrl+c doesn't wake a console read, so poll
    jne .eof
    mov rcx, [con_in]
    mov edx, 100
    call WaitForSingleObject
    cmp eax, 0x102              ; WAIT_TIMEOUT
    je .ev
    mov rcx, [con_in]
    lea rdx, [rsp+40]           ; INPUT_RECORD, 20 bytes
    mov r8d, 1
    lea r9, [rsp+64]
    call ReadConsoleInputW
    test eax, eax
    jz .eof
    cmp word [rsp+40], 1        ; KEY_EVENT
    jne .ev
    cmp dword [rsp+44], 0       ; going down
    je .ev
    movzx eax, word [rsp+54]
    test eax, eax               ; shift, arrows and the like
    jz .ev
    jmp .done
.pipe:
    mov rcx, [con_in]
    lea rdx, [rsp+40]
    mov r8d, 1
    lea r9, [rsp+64]
    mov qword [rsp+32], 0
    call ReadFile
    test eax, eax
    jz .eof
    cmp dword [rsp+64], 0
    je .eof
    movzx eax, byte [rsp+40]
    cmp eax, ' '
    jbe .pipe
    cmp eax, 0x80               ; a byte order mark
    jae .pipe
    jmp .done
.eof:
    mov rax, -1
.done:
    add rsp, 72
    ret

; rcx = message. prints it with GetLastError and exits. never returns, so it can
; realign the stack and not care how it was reached
global fatal
fatal:
    and rsp, -16
    sub rsp, 48
    mov [rsp+32], rcx
    call GetLastError
    mov [rsp+40], rax
    cmp qword [fatal_fn], 0
    je .print
    mov rcx, [rsp+32]
    mov edx, eax
    call [fatal_fn]
.print:
    say 13, 10, "error: "
    mov rcx, [rsp+32]
    call print_z
    say " (last error "
    mov rcx, [rsp+40]
    call print_dec
    say ")", 13, 10
    call con_restore
    mov ecx, 1
    call ExitProcess
