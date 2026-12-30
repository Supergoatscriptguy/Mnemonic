; lib test: con_readline on a real console. it types into its own console input
; (WriteConsoleInputW), so nobody has to: a line longer than one 4096-unit read comes
; back whole, and the line after it is the next line, not the rest of the long one.
; then con_readmsg: lines that are waiting together are one message, also with symbols
; that come as alt+numpad codes, CR LF line ends and a stray escape
default rel
bits 64
%include "lib.inc"
%include "test/check.inc"
extern con_cut, con_waiting

extern AllocConsole, CreateFileA, SetStdHandle, WriteConsoleInputW, GetConsoleMode
extern SetConsoleMode, FlushConsoleInputBuffer, CloseHandle

LEN equ 6000
NALT equ 150                    ; more records than con_waiting looks through

; rcx = what gets typed (\r is enter), edx = buffer size: con_readmsg has to give rest, and cut
%macro msg 4                    ; typed, size, want, cut
    section .rdata
    %%t db %1
    %%tn equ $ - %%t
    %%w db %3
    %%wn equ $ - %%w
    section .text
    lea rcx, [%%t]
    mov edx, %%tn
    call typestr
    mov ecx, %2
    lea rdx, [%%w]
    mov r8d, %%wn
    mov r9d, %4
    call readmsg
%endmacro

section .rdata
conin   db "CONIN$", 0
s_next  db "next"
s_crlf  db "one", 13, 10
s_esc   db "one", 13, "tw", 27

section .bss
alignb 8
hin     resq 1
mode    resd 1
nw      resd 1
recs    resb 20 * 2 * (LEN + 8)
buf     resb 16384
msgok   resd 1
want    resb 8 + NALT * 3

section .text

; edx = a utf-16 unit, rdi = where the records go (a key down, then up). rdi moves on
key:
    mov ecx, edx
    and ecx, 0xdf               ; its key: the letter's capital, or 13 for enter
                                ; (no good for digits, 2 comes out as alt)
    mov eax, 1                  ; KEY_EVENT
    mov dword [rdi], eax
    mov dword [rdi+4], 1        ; down
    mov word [rdi+8], 1         ; repeat
    mov [rdi+10], cx
    mov word [rdi+12], 0
    mov [rdi+14], dx
    mov dword [rdi+16], 0
    mov dword [rdi+20], eax
    mov dword [rdi+24], 0       ; up
    mov word [rdi+28], 1
    mov [rdi+30], cx
    mov word [rdi+32], 0
    mov [rdi+34], dx
    mov dword [rdi+36], 0
    add rdi, 40
    ret

; LEN a's and enter, then next and enter, into the console's input
typeit:
    push rbx
    push rdi
    sub rsp, 40
    lea rdi, [recs]
    xor ebx, ebx
.k:
    mov edx, 'a'
    call key
    inc ebx
    cmp ebx, LEN
    jb .k
    mov edx, 13
    call key
    mov edx, 'n'
    call key
    mov edx, 'e'
    call key
    mov edx, 'x'
    call key
    mov edx, 't'
    call key
    mov edx, 13
    call key
    mov rcx, [hin]
    lea rdx, [recs]
    mov r8d, 2 * (LEN + 6)     ; two records a key
    lea r9, [nw]
    call WriteConsoleInputW
    add rsp, 40
    pop rdi
    pop rbx
    ret

; rcx = bytes of ascii, edx = how many (up to 100): into the console's input
typestr:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rcx
    mov ebx, edx
    lea rdi, [recs]
    test ebx, ebx
    jz .none
.k:
    movzx edx, byte [rsi]
    inc rsi
    call key
    dec ebx
    jnz .k
    lea r8, [recs]
    mov rax, rdi
    sub rax, r8
    xor edx, edx
    mov ecx, 20
    div rcx
    mov r8, rax
    mov rcx, [hin]
    lea rdx, [recs]
    lea r9, [nw]
    call WriteConsoleInputW
.none:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; one, enter, then NALT box drawing lines the way a paste delivers what isn't on the
; keyboard (alt down, the character as alt goes up), and enter
typealt:
    push rbx
    push rdi
    sub rsp, 40
    lea rdi, [recs]
    mov edx, 'o'
    call key
    mov edx, 'n'
    call key
    mov edx, 'e'
    call key
    mov edx, 13
    call key
    mov ebx, NALT
.a:
    mov dword [rdi], 1          ; KEY_EVENT
    mov dword [rdi+4], 1
    mov word [rdi+8], 1
    mov dword [rdi+10], 0x12    ; VK_MENU, scan 0
    mov word [rdi+14], 0
    mov dword [rdi+16], 2       ; left alt is down
    mov dword [rdi+20], 1
    mov dword [rdi+24], 0       ; up
    mov word [rdi+28], 1
    mov dword [rdi+30], 0x12
    mov word [rdi+34], 0x2500
    mov dword [rdi+36], 0
    add rdi, 40
    dec ebx
    jnz .a
    mov edx, 13
    call key
    mov rcx, [hin]
    lea rdx, [recs]
    mov r8d, 2 * (NALT + 5)
    lea r9, [nw]
    call WriteConsoleInputW
    add rsp, 40
    pop rdi
    pop rbx
    ret

; a line into buf, then eax = what con_waiting says about the rest
linewait:
    sub rsp, 40
    lea rcx, [buf]
    mov edx, 16384
    call con_readline
    call con_waiting
    add rsp, 40
    ret

; rcx = buffer size, rdx = what to expect, r8 = its bytes, r9d = con_cut. msgok = 1 if so
readmsg:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rdx
    mov rbx, r8
    mov edi, r9d
    mov rdx, rcx
    lea rcx, [buf]
    call con_readmsg
    mov dword [msgok], 0
    cmp rax, rbx
    jne .out
    cmp [con_cut], edi
    jne .out
    mov rcx, rbx
    lea rdi, [buf]
    test ecx, ecx
    jz .yes
    repe cmpsb
    jne .out
.yes:
    mov dword [msgok], 1
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

global start
start:
    sub rsp, 56
    call lib_init
    call AllocConsole           ; fails if there's one already, that's fine
    lea rcx, [conin]
    mov edx, 0xc0000000         ; read and write
    mov r8d, 3
    xor r9d, r9d
    mov qword [rsp+32], 3       ; OPEN_EXISTING
    mov qword [rsp+40], 0
    mov qword [rsp+48], 0
    call CreateFileA
    cmp rax, -1
    jne .have
    say "  (no console to type into, skipping)", 13, 10
    jmp t_done
.have:
    mov [hin], rax
    mov ecx, -10                ; con_readline asks for stdin, give it this
    mov rdx, rax
    call SetStdHandle
    mov rcx, [hin]
    lea rdx, [mode]
    call GetConsoleMode
    mov edx, [mode]
    or edx, 3                   ; line input, processed
    and edx, ~4                 ; and no echo, 6000 a's on the screen help nobody
    mov rcx, [hin]
    call SetConsoleMode
    mov rcx, [hin]
    call FlushConsoleInputBuffer

    call typeit

    lea rcx, [buf]
    mov edx, 16384
    call con_readline
    mov rbx, rax
    cmp rbx, LEN
    jne .nl
    lea rdi, [buf]
    mov al, 'a'
    mov ecx, LEN
    repe scasb
.nl:
    check e, "a 6000 character line comes back whole"
    lea rcx, [buf]
    mov edx, 16384
    call con_readline
    cmp rax, 4
    jne .nx
    lea rsi, [buf]
    lea rdi, [s_next]
    mov ecx, 4
    repe cmpsb
.nx:
    check e, "and the next line is the next line"

    ; the same into a buffer of 1000: its first 1000, and the rest of it gets dropped
    call typeit
    lea rcx, [buf]
    mov edx, 1000
    call con_readline
    cmp rax, 1000
    check e, "into 1000 bytes: the first 1000 of it"
    lea rcx, [buf]
    mov edx, 16384
    call con_readline
    cmp rax, 4
    jne .nx2
    lea rsi, [buf]
    lea rdi, [s_next]
    mov ecx, 4
    repe cmpsb
.nx2:
    check e, "and the next line is still the next line"

    msg {"one", 13, "two", 13, "three", 13}, 16384, {"one", 10, "two", 10, "three"}, 0
    cmp dword [msgok], 1
    check e, "three lines at once are one message"
    msg {13, "a", 13, 13, "c", 13, 13}, 16384, {"a", 10, 10, "c"}, 0
    cmp dword [msgok], 1
    check e, "empty lines stay inside it, not at its ends"
    msg {"hello", 13}, 16384, "hello", 0
    cmp dword [msgok], 1
    check e, "one typed line is a message as before"
    msg {"abcdefgh", 13, "ijklmnop", 13, "qrs", 13}, 14, {"abcdefgh", 10, "ijklm"}, 2
    cmp dword [msgok], 1
    check e, "a paste longer than the buffer loses its end"
    msg {"next", 13}, 16384, "next", 0
    cmp dword [msgok], 1
    check e, "and none of it is left for the next one"
    msg {"abcdefgh", 13}, 6, "abcdef", 1
    cmp dword [msgok], 1
    check e, "a single long line says so as before"
    msg {"/quit", 13, "more", 13}, 16384, {"/quit", 10, "more"}, 0
    cmp dword [msgok], 1
    check e, "a command in a paste is a line like the others"
    msg {13, "/reset", 13, "why?", 13}, 16384, {"/reset", 10, "why?"}, 0
    cmp dword [msgok], 1
    check e, "nor does an empty line in front of it lose the rest"
    msg {13, "/reset", 13, 13}, 16384, "/reset", 0
    cmp dword [msgok], 1
    check e, "a command and empty lines is the command"

    call typealt
    lea rdi, [want]
    mov dword [rdi], 'one' | 10 << 24
    add rdi, 4
    mov ecx, NALT
.w:
    mov word [rdi], 0x94e2      ; U+2500
    mov byte [rdi+2], 0x80
    add rdi, 3
    dec ecx
    jnz .w
    mov ecx, 16384
    lea rdx, [want]
    mov r8d, 4 + NALT * 3
    xor r9d, r9d
    call readmsg
    cmp dword [msgok], 1
    check e, "a line of alt+numpad characters is waiting too"

    ; CR LF, the line feed stays behind the line
    lea rcx, [s_crlf]
    mov edx, 5
    call typestr
    call linewait
    test eax, eax
    check z, "a left over line feed isn't a line that's waiting"
    msg {"/quit", 13}, 16384, "/quit", 0
    cmp dword [msgok], 1
    check e, "and the line after it is its own message"
    msg {"a", 13, 10, 13, 10, "b", 13}, 16384, {"a", 10, 10, "b"}, 0
    cmp dword [msgok], 1
    check e, "a paste with CR LF line ends comes out the same"
    lea rcx, [s_esc]
    mov edx, 7
    call typestr
    call linewait
    test eax, eax
    check z, "nor is something typed and taken back with esc"
    msg {"/quit", 13}, 16384, "/quit", 0
    cmp dword [msgok], 1
    check e, "and the next one is by itself"

    mov rcx, [hin]
    mov edx, [mode]
    call SetConsoleMode
    jmp t_done
