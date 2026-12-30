; console output. everything goes through WriteFile so it still works redirected to a file
default rel
bits 64
%include "lib.inc"

extern GetStdHandle, WriteFile, GetConsoleMode, SetConsoleMode
extern GetConsoleOutputCP, SetConsoleOutputCP, GetLastError, ExitProcess
extern AddVectoredExceptionHandler, GetModuleHandleA
extern ReadConsoleW, WideCharToMultiByte, ReadFile
extern ReadConsoleInputW, FlushConsoleInputBuffer, WaitForSingleObject, PeekConsoleInputW

WLINE  equ 16384                ; utf-16 units of a console line (chat's buffer is 16K)
NPEEK  equ 256                  ; input records looked through for a waiting character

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
con_brk  resd 1                 ; the console read came back with nothing: ctrl+c
con_in   resq 1
global fatal_fn
fatal_fn resq 1                 ; fn(message, error), for a program that has no console
crashmsg resb 32
wline    resw WLINE
wdrop    resw 256               ; where the rest of a too long line goes
alignb 4
peek     resb NPEEK * 20        ; INPUT_RECORDs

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
    mov dword [con_brk], 0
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
    jz .brk
    mov edi, [rsp+64]           ; utf-16 units read
    test edi, edi
    jz .brk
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
.brk:
    mov dword [con_brk], 1
.eof:
    mov rax, -1
.out:
    add rsp, 72
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = buffer, rdx = its size. a message: a line, and on a console every line that is
; already waiting behind it, joined with line breaks. that's what a paste is (or
; typing ahead). piped input stays a line a message. rax as con_readline, con_cut = 1
; if a line lost its end, 2 if that was a message of several
global con_readmsg
con_readmsg:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 64
    mov rsi, rcx
    mov rdi, rdx
    call con_readline
    cmp rax, -1
    je .out
    cmp dword [con_intty], 0
    je .out
    mov rbx, rax
    mov r12d, [con_cut]
    xor r13d, r13d              ; more than one line
.more:
    call con_waiting
    test eax, eax
    jz .done
    mov r13d, 1
    mov rdx, rdi
    sub rdx, rbx
    dec rdx                     ; room after the line break
    cmp rdx, 4
    jl .full
    lea rcx, [rsi+rbx+1]
    test rbx, rbx
    jnz .read
    mov rcx, rsi                ; empty lines in front don't count
    mov rdx, rdi
.read:
    call con_readline
    cmp rax, -1
    je .end
    or r12d, [con_cut]
    test rbx, rbx
    jz .first
    mov byte [rsi+rbx], 10
    inc rbx
.first:
    add rbx, rax
    jmp .more
.full:                          ; the rest still gets read, or it'd be messages of its own
    lea rcx, [rsp+32]
    mov edx, 16
    call con_readline
    cmp rax, -1
    je .end
    test rax, rax
    setnz al
    movzx eax, al
    or eax, [con_cut]
    or r12d, eax
    jmp .more
.end:                           ; ctrl+z sends what there is, ctrl+c leaves like at the prompt
    cmp dword [con_brk], 0      ; (stop_flag isn't set yet, that's another thread's job)
    je .done
    mov rax, -1
    jmp .out
.done:
    test rbx, rbx
    jz .cut
    cmp byte [rsi+rbx-1], 10    ; empty lines at the end don't count either
    jne .cut
    dec rbx
    jmp .done
.cut:
    test r12d, r12d
    jz .set
    lea r12d, [r13+1]
.set:
    mov [con_cut], r12d
    mov rax, rbx
.out:
    add rsp, 64
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; eax = 1 if the console's input has something of a line nobody has read. key releases
; (the enter that ended the last line), shift and the mouse don't count, and a ctrl+z
; waits for its own read. a left over line feed is nothing, and esc takes back what was
; typed before it: a read for either would sit there until another enter
global con_waiting
con_waiting:
    sub rsp, 40
    mov rcx, [con_in]
    lea rdx, [peek]
    mov r8d, NPEEK
    lea r9, [rsp+32]
    call PeekConsoleInputW
    test eax, eax
    jz .no
    mov ecx, [rsp+32]
    lea rdx, [peek]
    xor r8d, r8d                ; characters of an unfinished line
.ev:
    sub ecx, 1
    jb .end
    cmp word [rdx], 1           ; KEY_EVENT
    jne .next
    cmp dword [rdx+4], 0        ; going down
    jne .ch
    cmp word [rdx+10], 0x12     ; an alt+numpad character comes as alt goes up
    jne .next
.ch:
    movzx eax, word [rdx+14]
    test eax, eax
    jz .next
    cmp eax, 10
    je .next
    cmp eax, 13
    je .yes
    cmp eax, 26
    je .end
    cmp eax, 27
    setne r8b
.next:
    add rdx, 20
    jmp .ev
.yes:
    mov r8d, 1
.end:
    mov eax, r8d
    jmp .out
.no:
    xor eax, eax
.out:
    add rsp, 40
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
