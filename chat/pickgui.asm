; pickgui: pick chat in a window. the model answers what you type a few times over, a
; key or a click keeps the best one, and what you keep goes in out= right away.
;   bin\pickgui [model=models\mnemonic-755m-q8.mnm] [out=datasets\chat\picks.txt]
;       [n=3] [max=300] [temp=0.8] [top_p=0.9] [seed=] [threads=]
;       [lockstep=0] (the replies come one after another. without it they all grow at once and
;       are there a lot sooner together, if there's memory for that)
;       [helper=huihui_ai/gemma-4-abliterated:12b] [helper_port=11434] [helper_gpu=1]
;       [questions=datasets\chat\questions.docs]
;   bin\pickgui script=x.txt ...       nothing on the screen, see "script=" at the end
; enter sends, shift+enter is a new line, 1..n keeps a reply, 0 = none of them, esc
; stops, ctrl+n is a new chat. /reset and /quit work too
; ctrl+r asks a random question, one that somebody else opened a chat with (see quest.asm).
; it gets a new chat too. a message that still has its replies on the screen is dropped then
; when none is good twice, a better model in ollama (the helper) writes the replies, with
; data\pick\helper.txt for instructions. h asks it right away, helper=none does without,
; helper_gpu=0 keeps it on the cpu. w is for writing the reply yourself. who wrote what
; goes in a log next to out=, see live.asm
; the model runs on a thread of its own. it has the session (live.asm) while state is
; S_LOAD, S_GEN or S_SAVE, the window only touches it in the other ones, and in S_GEN when
; it's the helper that's writing. that has its own threads, see help.asm
; uses: chat\live chat\help chat\quest chat\paint chat\quant chat\kernels chat\engine chat\tokpick tokenizer\tok tokenizer\pretok data\ollama data\json
; libs: user32.lib gdi32.lib dwmapi.lib winhttp.lib
; subsystem: windows
default rel
bits 64
%include "lib.inc"
%include "chat/model.inc"
%include "chat/live.inc"
%include "chat/help.inc"
%include "chat/quest.inc"
%include "chat/paint.inc"
%include "data/ollama.inc"

extern ExitProcess, CreateThread, CreateEventW, SetEvent, WaitForSingleObject, Sleep
extern GetModuleHandleW, GetModuleFileNameW, SetCurrentDirectoryW, GetCurrentThreadId
extern MultiByteToWideChar, WideCharToMultiByte, SetLastError, GetTickCount64
extern RegisterClassExW, CreateWindowExW, DefWindowProcW, CallWindowProcW, SetWindowLongPtrW
extern GetMessageW, TranslateMessage, DispatchMessageW, PostMessageW, SendMessageW
extern PostQuitMessage, DestroyWindow, ShowWindow, SetWindowPos
extern GetClientRect, InvalidateRect
extern BeginPaint, EndPaint, GetDC, ReleaseDC, HideCaret, ShowCaret
extern SetTimer, KillTimer, SetFocus, GetFocus, GetKeyState, SetKeyboardState
extern SetCapture, ReleaseCapture, TrackMouseEvent, LoadCursorW, SetCursor
extern SetWindowTextW, GetWindowTextW, GetWindowTextLengthW, MessageBoxW
extern SetProcessDpiAwarenessContext, GetDpiForSystem, GetDpiForWindow
extern MonitorFromWindow, GetMonitorInfoW, CreateIconIndirect
extern BitBlt, CreateSolidBrush, CreateBitmap, SelectObject, DeleteObject, SetBkMode, SetBkColor
extern SetTextColor, SetTextAlign, TextOutW, GetTextExtentPoint32W
extern SetViewportOrgEx, SaveDC, RestoreDC
extern DwmSetWindowAttribute

; the site's dark colors
BG      equ 0x1a1916
CARD    equ 0x23211d
CARDH   equ 0x2b2924            ; with the mouse on it
LINE    equ 0x37332d
LINEH   equ 0x575147
TEXT    equ 0xe7e1d6
DIM     equ 0xa0988b
FAINT   equ 0x938a7d
ACC     equ 0x9ab6dc
MINE    equ 0x2b3645            ; my own messages
BTN     equ 0x2f2c27
BTNH    equ 0x3d3932
WARN    equ 0xeb9a7c
WARNBG  equ 0x45291f
HELP    equ 0xa9c4a4            ; the helper's
HELPBG  equ 0x2b3a2c
HELPLN  equ 0x415341
OWNLN   equ 0x43566f            ; around a reply I wrote

%define BGR(c) ((c & 255) << 16 | (c & 0xff00) | c >> 16)

S_LOAD  equ 0                   ; the model isn't there yet
S_IDLE  equ 1                   ; my turn to type
S_GEN   equ 2                   ; it's writing
S_PICK  equ 3                   ; replies are done, which one?
S_SAVE  equ 4                   ; keeping one, only takes a moment
S_OWN   equ 5                   ; I'm writing the reply myself

C_SAY   equ 1                   ; what the model thread gets told
C_AGAIN equ 2
C_KEEP  equ 3

M_READY equ 0x8001              ; and what it says back
M_SAID  equ 0x8002
M_DONE  equ 0x8003
M_KEPT  equ 0x8004
M_FATAL equ 0x8005
M_STEP  equ 0x8006              ; next line of the script

; things the mouse can hit. 1..9 are the replies
H_NONE  equ 10
H_STOP  equ 11
H_NEW   equ 12
H_SEND  equ 13
H_BAR   equ 14
H_HELP  equ 15
H_WRITE equ 16
H_BACK  equ 17
H_RAND  equ 18

; a message on the screen
IT_KIND  equ 0                  ; u32
IT_EXCH  equ 4                  ; u32, which exchange of the chat it's from
IT_TEXT  equ 8                  ; utf-16
IT_LEN   equ 16                 ; u32
IT_NL    equ 20                 ; u32, lines
IT_LINES equ 24
IT_X     equ 32                 ; u32 each. y is from the top of the chat
IT_Y     equ 36
IT_W     equ 40
IT_H     equ 44
IT_SIZE  equ 48
I_NOTE   equ 0
I_TEMP   equ 1                  ; a note that goes away with the next message
I_ME     equ 2
I_MODEL  equ 3                  ; from here on they're replies
I_HELP   equ 4
I_OWN    equ 5

MAXIT   equ 4096
MAXHIT  equ 24
CARDTXT equ 1 << 18             ; utf-16 units of a reply we show, and lines
CARDLN  equ 1 << 14
EDITMAX equ MAXLINE - 1
NWHEN   equ 16
MOMENT  equ 400                 ; ms, see early
TOASTLN equ 8                   ; lines of it

; utf-16 text at rdi, like put
%macro wput 1
    section .rdata
    align 2, db 0
    %%s dw __utf16__(%1)
    %%n equ ($ - %%s) / 2
    section .text
    push rsi
    lea rsi, [%%s]
    mov ecx, %%n
    rep movsw
    pop rsi
%endmacro

; a zero terminated utf-16 literal's address
%macro wstr 2
    section .rdata
    align 2, db 0
    %%s dw __utf16__(%2), 0
    section .text
    lea %1, [%%s]
%endmacro

section .rdata
k_model  db "model", 0
k_out    db "out", 0
k_script db "script", 0
d_model  db "models\mnemonic-755m-q8.mnm", 0
d_out    db "datasets\chat\picks.txt", 0
d_help   db "huihui_ai/gemma-4-abliterated:12b", 0
s_nohelp db "none", 0
f_tok    db "datasets\tokenizer.bin", 0
e_nomod  db "can't find the model", 0
e_notmod db "that's not a model file, it has to be a .mnm from bin\quantize", 0
e_script db "can't read the script", 0
e_window db "can't make the window", 0
; windows takes utf-16 text on even addresses only. on an odd one RegisterClassExW just
; fails (998), and a longer name up there once moved these by a byte
align 2, db 0
w_class  dw __utf16__("mnemonic-pick"), 0
w_title  dw __utf16__("Mnemonic"), 0
w_edit   dw __utf16__("EDIT"), 0
w_none   dw 0
w_cut    dw __utf16__("It hit the length limit. You can keep it, but it won't be saved to the file.")
n_cut    equ ($ - w_cut) / 2
w_cue    dw __utf16__("Write a message")
n_cue    equ ($ - w_cue) / 2
w_cueown dw __utf16__("Write the reply you wanted, Enter saves it")
n_cueown equ ($ - w_cueown) / 2

section .data
follow   dd 1                   ; the view goes along with what's new. 2 = and stays at
                                ; the very bottom, that's where I scrolled to

section .bss
alignb 8
hwnd     resq 1
edit     resq 1
editold  resq 1                 ; its own window procedure
thread   resq 1
wake     resq 1
uithread resd 1
hidden   resd 1                 ; running a script, never show anything
state    resd 1
cmd      resd 1
quit     resd 1
ready    resd 1                 ; out= is open
closing  resd 1
dying    resd 1
stopping resd 1
wantnew  resd 1                 ; a new chat as soon as the model thread lets go
sendwait resd 1                 ; enter was pressed too early. 2 = or a random question comes next
eatkey   resd 1
wcur     resd 1                 ; the reply being written
reading  resd 1                 ; still on the prompt
tries    resd 1
pick     resd 1                 ; the slot of the one being kept
base     resd 1                 ; the slot of the first one on the screen, 0 or n or 2n (the helper's)
ncards   resd 1                 ; and how many. less than n if the helper didn't get them all done
; the helper
helping  resd 1                 ; it's the one writing, in S_GEN
auto     resd 1                 ; because none was good twice, not with the button
asked    resd 1                 ; that was so for this message already, the next 0 drops it
hadbase  resd 1                 ; what was on the screen before
hadcards resd 1
hadscr   resd 1
hadfoll  resd 1
jobid    resd 1                 ; the round we're waiting for, 0 = none
alignb 8
job      resq 1
whelp    resw 300               ; its name
; the random question that's next
quest    resq 1
questn   resq 1
draft    resw EDITMAX + 8       ; what I was typing before it, that goes back in the box later
; a line or two above the message box when something didn't work, until the next thing happens
toastln  resq TOASTLN
toastnl  resd 1
toastn   resd 1                 ; units, 0 = nothing
toast    resw 1024
cutnote  resw 128
t_round  resq 1                 ; when the first reply of this round started
t_spot   resq 1                 ; when the button next to the message box changed
spot     resd 1                 ; S_GEN or S_PICK have their own, 0 = the arrow
alignb 8
speed    resq 1                 ; f64 tok/s
model    resq 1
outp     resq 1
wmodel   resw 300
wout     resw 300
fmsg     resq 1
ferr     resq 1
brush    resq 1
arrow    resq 1
hand     resq 1
; the chat
items    resb MAXIT * IT_SIZE
nitems   resd 1
nexch    resd 1
gone     resd 1                 ; exchanges the model doesn't have in context any more
alignb 8
texts    resb ARENA_SIZE
wraps    resb ARENA_SIZE
wrapped  resd 1                 ; items that have their lines
wrapcol  resd 1                 ; for this column width
; the replies to choose from
alignb 8
rtext    resq 9
rlines   resq 9
runits   resd 9
rnl      resd 9
rseen    resq 9                 ; bytes it was made from, and for which width
rwide    resd 9
rx       resd 9
ry       resd 9
rh       resd 9
rw       resd 9
cutln    resq 16
cutnl    resd 1
; where everything is, in pixels
laid     resd 1
stale    resd 1                 ; the picture isn't up to date
colx     resd 1                 ; the column it all sits in
colw     resd 1
viewt    resd 1                 ; the chat's part of the window
viewb    resd 1
toasty   resd 1
boxy     resd 1
backw    resd 1                 ; room for a button in the box, back or the random question's
boxh     resd 1
staty    resd 1
rows     resd 1                 ; of buttons when there are replies, 2 if it's really narrow
alignb 8
bnames   resq 1                 ; what's on them, b_long or b_short
rname    resq 1                 ; and on the one in the message box
cardsy   resd 1
total    resd 1                 ; the chat's height
scroll   resd 1
maxscr   resd 1
ex       resd 1
ey       resd 1
ew       resd 1
eh       resd 1
efocus   resd 1
hits     resd MAXHIT * 5        ; id, x, y, w, h
nhits    resd 1
nlaid    resd 1                 ; hits from layout, the buttons add theirs when they're drawn
hot      resd 1                 ; under the mouse
down     resd 1                 ; and pressed
mx       resd 1
my       resd 1
inside   resd 1
grab     resd 1                 ; where on the scroll bar
; buffers
alignb 8
msg      resb 48
ps       resb 72
wc       resb 80
mon      resb 40
track    resb 24
icon     resb 32
nbuf     resb 64
wbuf     resw EDITMAX * 2 + 1024
wbuf2    resw EDITMAX * 2 + 1024
u8buf    resb EDITMAX * 3 + 64
; script=
script   resq 1                 ; what's left of it
stepping resd 1                 ; there's one on its way
nwhen    resd 1
alignb 8
when_n   resq NWHEN             ; tokens
when_do  resq NWHEN             ; command, 0 once it's done

section .text

global start
start:
    sub rsp, 40
    call lib_init
    lea rax, [show_fatal]
    mov [fatal_fn], rax
    call GetCurrentThreadId
    mov [uithread], eax
    mov rcx, -4                 ; per monitor, v2
    call SetProcessDpiAwarenessContext
    call home
    call cfg_args
    lea rcx, [k_model]
    lea rdx, [d_model]
    call cfg_str
    mov [model], rax
    lea rcx, [k_out]
    lea rdx, [d_out]
    call cfg_str
    mov [outp], rax
    mov dword [srclog], 1
    lea rcx, [k_script]
    xor edx, edx
    call cfg_str
    mov rbx, rax
    lea rcx, [d_help]
    lea rdx, [s_nohelp]         ; a script only gets one if it asks for it, 0 0 has to do
    test rax, rax               ; what it does in pick chat
    cmovnz rcx, rdx
    call help_init
    mov rax, [help_name]
    test rax, rax
    jz .names
    mov [helper], rax
.names:
    call names
    test rbx, rbx
    jz .args
    mov dword [hidden], 1
    mov rcx, rbx
    call file_read_all
    mov [script], rax
    test rax, rax
    jnz .args
    lea rcx, [e_script]
    call fatal
.args:
    xor ecx, ecx                ; so a wrong n= doesn't come with some old error number
    call SetLastError
    call live_args
    call check_model
    lea rcx, [texts]
    mov edx, 1 << 30
    call arena_init
    lea rcx, [wraps]
    mov edx, 1 << 30
    call arena_init
    mov rbx, [ncand]
.room:
    mov ecx, CARDTXT * 2
    call mem_alloc
    lea rcx, [rtext]
    mov [rcx+rbx*8-8], rax
    mov ecx, CARDLN * 8
    call mem_alloc
    lea rcx, [rlines]
    mov [rcx+rbx*8-8], rax
    dec rbx
    jnz .room
    call make_window

    xor ecx, ecx
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
    call CreateEventW
    mov [wake], rax
    sub rsp, 16
    xor ecx, ecx
    xor edx, edx
    lea r8, [work]
    xor r9d, r9d
    mov [rsp+32], r9
    mov [rsp+40], r9
    call CreateThread
    add rsp, 16
    mov [thread], rax
.loop:
    lea rcx, [msg]
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
    call GetMessageW
    cmp eax, 0
    jle .bye
    lea rcx, [msg]
    call TranslateMessage
    lea rcx, [msg]
    call DispatchMessageW
    jmp .loop
.bye:
    xor ecx, ecx
    call ExitProcess

; the paths are all from the root of the repo. started from somewhere else, go there:
; it's the folder above the one the exe is in
home:
    push rbx
    sub rsp, 32
    lea rcx, [f_tok]
    call file_exists
    test eax, eax
    jnz .done
    xor ecx, ecx
    lea rdx, [wbuf]
    mov r8d, 1024
    call GetModuleFileNameW
    lea rbx, [wbuf]
    mov ecx, 2
.up:
    test eax, eax
    jz .done
    dec eax
    cmp word [rbx+rax*2], '\'
    jne .up
    dec ecx
    jnz .up
    mov word [rbx+rax*2], 0
    mov rcx, rbx
    call SetCurrentDirectoryW
.done:
    add rsp, 32
    pop rbx
    ret

; the model's and the file's name, for the screen
names:
    sub rsp, 40
    ; just the name, no folder and no .mnm
    mov rcx, [model]
    mov rdx, rcx
.f:
    mov al, [rcx]
    inc rcx
    cmp al, '\'
    je .at
    cmp al, '/'
    jne .n
.at:
    mov rdx, rcx
.n:
    test al, al
    jnz .f
    mov rcx, rdx
    lea rdx, [wmodel]
    call widen
    lea rcx, [wmodel]
    cmp eax, 6
    jb .out
    mov rdx, __utf16__(".mnm")
    cmp [rcx+rax*2-10], rdx     ; (eax counts the 0)
    jne .out
    mov word [rcx+rax*2-10], 0
.out:
    mov rcx, [outp]
    lea rdx, [wout]
    call widen
    mov rcx, [help_name]
    test rcx, rcx
    jz .done
    lea rdx, [whelp]
    call widen
.done:
    add rsp, 40
    ret

; rcx = zero terminated text from the command line, rdx = 300 units for it
widen:
    sub rsp, 56
    mov r8, rcx
    mov [rsp+32], rdx
    mov qword [rsp+40], 300
    xor ecx, ecx                ; the ansi code page
    xor edx, edx
    mov r9d, -1
    call MultiByteToWideChar
    add rsp, 56
    ret

; a wrong model is the likeliest mistake, say so before there's a window
check_model:
    push rbx
    sub rsp, 48
    mov rcx, [model]
    call file_open
    lea rcx, [e_nomod]
    cmp rax, -1
    je .bad
    mov rbx, rax
    mov rcx, rax
    lea rdx, [rsp+32]
    mov r8d, 8
    mov qword [rsp+32], 0
    call file_read
    mov rcx, rbx
    call file_close
    mov rdx, MF_MAGIC_V
    lea rcx, [e_notmod]
    cmp [rsp+32], rdx
    je .ok
    mov rdx, MF_MAGIC2_V        ; eng_load checks the rest
    cmp [rsp+32], rdx
    jne .bad
.ok:
    add rsp, 48
    pop rbx
    ret
.bad:
    call fatal

; fatal comes here first, there's no console to read it on. rcx = message, rdx = last
; error. can be any thread, but only the window's own shows it
show_fatal:
    sub rsp, 40
    cmp dword [hidden], 0
    jne .print
    mov [fmsg], rcx
    mov [ferr], rdx
    call GetCurrentThreadId
    cmp eax, [uithread]
    je .here
    mov rcx, [hwnd]
    mov edx, M_FATAL
    xor r8d, r8d
    xor r9d, r9d
    call PostMessageW
.wait:
    mov ecx, -1
    call Sleep
    jmp .wait
.here:
    call fatal_box
.print:
    add rsp, 40
    ret

fatal_box:
    push rdi
    sub rsp, 32
    mov dword [dying], 1
    lea rdi, [wbuf]
    mov rdx, [fmsg]
    call wascii
    cmp qword [ferr], 0
    je .files
    wput " (error "
    mov rdx, [ferr]
    call wdec
    wput ")"
.files:
    mov dword [rdi], 10 | 10 << 16
    add rdi, 4
    wput "model: "
    mov rdx, [model]
    call wascii
    mov word [rdi], 10
    add rdi, 2
    wput "picks: "
    mov rdx, [outp]
    call wascii
    mov word [rdi], 0
    xor ecx, ecx
    lea rdx, [wbuf]
    lea r8, [w_title]
    mov r9d, 0x10010            ; an error, in front
    call MessageBoxW
    mov ecx, 1
    call ExitProcess

; ---- bits of text

; appends rdx, zero terminated, to the utf-16 at rdi
wascii:
    test rdx, rdx
    jz .done
.n:
    movzx eax, byte [rdx]
    test al, al
    jz .done
    stosw
    inc rdx
    jmp .n
.done:
    ret

wwide:
    mov ax, [rdx]
    test ax, ax
    jz .done
    stosw
    add rdx, 2
    jmp wwide
.done:
    ret

; rdx = number
wdec:
    sub rsp, 40
    lea rcx, [nbuf]
    call fmt_dec
    mov byte [rax], 0
    lea rdx, [nbuf]
    call wascii
    add rsp, 40
    ret

; rcx = utf-8, rdx = bytes, r8 = where to, r9d = room. eax = units. for the screen:
; no control characters, a tab is one wide space
to_wide:
    push rsi
    push rdi
    sub rsp, 56
    xor eax, eax
    test rdx, rdx
    jz .out
    mov rsi, r8
    mov [rsp+32], r8
    mov [rsp+40], r9
    mov r8, rcx
    mov r9d, edx
    mov ecx, 65001
    xor edx, edx
    call MultiByteToWideChar
    mov ecx, eax
    mov rdi, rsi
    mov rdx, rsi
    test ecx, ecx
    jz .done
.n:
    lodsw
    cmp ax, 9
    jne .nt
    mov ax, 0x2003
.nt:
    cmp ax, 10
    je .keep
    cmp ax, 32
    jb .drop
    cmp ax, 0x7f
    jb .keep
    cmp ax, 0xa0
    jb .drop
.keep:
    stosw
.drop:
    dec ecx
    jnz .n
.done:
    mov rax, rdi
    sub rax, rdx
    shr eax, 1
.out:
    add rsp, 56
    pop rdi
    pop rsi
    ret

; ---- the model's thread

work:
    push rbx
    sub rsp, 32
    mov rcx, [model]
    mov rdx, [outp]
    call live_open
    mov dword [ready], 1
    mov ecx, M_READY
    xor edx, edx
    call tell
.next:
    xor eax, eax
    xchg eax, [cmd]
    cmp eax, C_SAY
    je .say
    cmp eax, C_AGAIN
    je .round
    cmp eax, C_KEEP
    je .keep
    cmp dword [quit], 0         ; only with nothing left to do, a reply just picked
    jne .bye                    ; still gets saved
    mov rcx, [wake]
    mov edx, -1
    call WaitForSingleObject
    jmp .next
.say:
    call live_say
    mov edx, eax
    mov ecx, M_SAID
    call tell
    call live_feed
    test eax, eax
    jz .stopped
.round:
    call time_now
    mov [t_round], rax
    mov dword [reading], 0
    cmp dword [lockstep], 0
    jne .all
    xor ebx, ebx
.r:
    mov [wcur], ebx
    mov ecx, ebx
    call live_reply
    test eax, eax
    jz .stopped
    inc ebx
    cmp rbx, [ncand]
    jb .r
.good:
    mov edx, 1
    jmp .done
.all:
    call live_all
    test eax, eax
    jnz .good
.stopped:
    xor edx, edx
.done:
    mov ecx, M_DONE
    call tell
    jmp .next
.keep:
    mov ecx, [pick]
    call live_keep
    mov edx, eax
    mov ecx, M_KEPT
    call tell
    jmp .next
.bye:
    xor eax, eax
    add rsp, 32
    pop rbx
    ret

; ecx = M_*, edx = its number
tell:
    mov r8d, edx
    mov edx, ecx
    mov rcx, [hwnd]
    xor r9d, r9d
    jmp PostMessageW

; ecx = C_*
order:
    mov [cmd], ecx
    mov rcx, [wake]
    jmp SetEvent

; ---- the window

make_window:
    push rbx
    push rsi
    push rdi
    sub rsp, 112
    call cv_init
    call GetDpiForSystem
    mov ecx, eax
    call cv_dpi
    xor ecx, ecx
    call GetModuleHandleW
    mov rbx, rax
    xor ecx, ecx
    mov edx, 32512              ; IDC_ARROW
    call LoadCursorW
    mov [arrow], rax
    xor ecx, ecx
    mov edx, 32649              ; IDC_HAND
    call LoadCursorW
    mov [hand], rax
    mov ecx, BGR(CARD)
    call CreateSolidBrush
    mov [brush], rax
    lea rcx, [wc]
    mov dword [rcx], 80
    lea rax, [wndproc]
    mov [rcx+8], rax
    mov [rcx+24], rbx
    mov rax, [arrow]
    mov [rcx+40], rax
    lea rax, [w_class]
    mov [rcx+64], rax
    call RegisterClassExW
    test ax, ax
    jz .none
    xor ecx, ecx
    lea rdx, [w_class]
    lea r8, [w_title]
    mov r9d, 0x02cf0000         ; OVERLAPPEDWINDOW | CLIPCHILDREN
    mov dword [rsp+32], 0x80000000
    mov dword [rsp+40], 0x80000000
    mov dword [rsp+48], 0x80000000
    mov dword [rsp+56], 0x80000000
    mov qword [rsp+64], 0
    mov qword [rsp+72], 0
    mov [rsp+80], rbx
    mov qword [rsp+88], 0
    call CreateWindowExW
    mov [hwnd], rax
    test rax, rax
    jnz .made
.none:
    ; without this it sat there with no window, waiting for messages that never come
    lea rcx, [e_window]
    call fatal
.made:
    ; the message box is a plain edit control, all the looks are painted around it
    xor ecx, ecx
    lea rdx, [w_edit]
    xor r8d, r8d
    mov r9d, 0x50001044         ; CHILD | VISIBLE | MULTILINE | AUTOVSCROLL | WANTRETURN
    xor eax, eax
    mov [rsp+32], rax
    mov [rsp+40], rax
    mov dword [rsp+48], 100
    mov dword [rsp+56], 20
    mov rax, [hwnd]
    mov [rsp+64], rax
    mov qword [rsp+72], 0
    mov [rsp+80], rbx
    mov qword [rsp+88], 0
    call CreateWindowExW
    mov [edit], rax
    mov rcx, rax
    mov edx, -4                 ; GWLP_WNDPROC
    lea r8, [editproc]
    call SetWindowLongPtrW
    mov [editold], rax
    mov rcx, [edit]
    mov edx, 0xc5               ; EM_LIMITTEXT
    mov r8d, EDITMAX
    xor r9d, r9d
    call SendMessageW
    call icons
    mov rcx, [hwnd]
    call GetDpiForWindow
    mov ecx, eax
    call new_dpi
    ; a title bar that goes with the rest. older windows just says no
    mov dword [rsp+96], 1
    mov rcx, [hwnd]
    mov edx, 20                 ; USE_IMMERSIVE_DARK_MODE
    lea r8, [rsp+96]
    mov r9d, 4
    call DwmSetWindowAttribute
    mov dword [rsp+96], BGR(BG)
    mov rcx, [hwnd]
    mov edx, 35                 ; CAPTION_COLOR
    lea r8, [rsp+96]
    mov r9d, 4
    call DwmSetWindowAttribute
    cmp dword [hidden], 0
    je .place
    px ecx, 1120
    px edx, 800
    call resized
    call stepped
    jmp .out
.place:
    ; in the middle of the screen, no bigger than that
    mov rcx, [hwnd]
    mov edx, 2                  ; nearest
    call MonitorFromWindow
    lea rdx, [mon]
    mov dword [rdx], 40
    mov rcx, rax
    call GetMonitorInfoW
    mov esi, [mon+28]           ; the work area
    sub esi, [mon+20]
    mov edi, [mon+32]
    sub edi, [mon+24]
    px eax, 1120
    cmp eax, esi
    cmovg eax, esi
    px ecx, 860
    cmp ecx, edi
    cmovg ecx, edi
    mov [rsp+32], eax
    mov [rsp+40], ecx
    mov r8d, esi
    sub r8d, eax
    sar r8d, 1
    add r8d, [mon+20]
    mov r9d, edi
    sub r9d, ecx
    sar r9d, 1
    add r9d, [mon+24]
    mov rcx, [hwnd]
    xor edx, edx
    mov dword [rsp+48], 0x14    ; NOZORDER | NOACTIVATE
    call SetWindowPos
    mov rcx, [hwnd]             ; (the icons used the bitmap too)
    lea rdx, [mon]
    call GetClientRect
    mov ecx, [mon+8]
    mov edx, [mon+12]
    call resized
    mov rcx, [hwnd]
    mov edx, 1
    call ShowWindow
.out:
    add rsp, 112
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = dpi
new_dpi:
    sub rsp, 40
    call cv_dpi
    mov rcx, [edit]
    mov edx, 0x30               ; WM_SETFONT
    mov r8, [fonts]
    xor r9d, r9d
    call SendMessageW
    mov rcx, [edit]
    mov edx, 0xd3               ; EM_SETMARGINS, none
    mov r8d, 3
    xor r9d, r9d
    call SendMessageW
    xor eax, eax                ; every line breaks somewhere else now
    mov [wrapcol], eax
    mov [ew], eax
    mov [eh], eax
    lea rdx, [rwide]
    mov ecx, 9
.r:
    mov [rdx+rcx*4-4], eax
    dec ecx
    jnz .r
    call redo
    add rsp, 40
    ret

; the window's icon, big and small: a rounded square with an M
icons:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov esi, 1                  ; ICON_BIG
.i:
    px ebx, 32
    test esi, esi
    jnz .big
    px ebx, 16
.big:
    mov edi, [dpi]
    imul ecx, ebx, 96           ; fonts that fill it
    xor edx, edx
    mov eax, ecx
    mov ecx, 21
    div ecx
    mov ecx, eax
    call cv_dpi
    mov ecx, ebx
    mov edx, ebx
    call cv_size
    ; first the shape in white, that's the alpha
    xor ecx, ecx
    xor edx, edx
    mov r8d, ebx
    mov r9d, ebx
    xor r10d, r10d
    xor eax, eax
    call box
    xor ecx, ecx
    xor edx, edx
    mov r8d, ebx
    mov r9d, ebx
    lea r10d, [rbx+rbx*8]
    shr r10d, 5
    mov eax, 0xffffff
    call box
    mov ecx, ebx
    imul ecx, ebx
    mov rdx, [cv_bits]
    lea r8, [wbuf]
.a:
    mov al, [rdx+rcx*4-4]
    mov [r8+rcx-1], al
    dec ecx
    jnz .a
    xor ecx, ecx
    xor edx, edx
    mov r8d, ebx
    mov r9d, ebx
    xor r10d, r10d
    mov eax, ACC
    call box
    mov ecx, F_BOLD
    call font
    xor ecx, ecx
    xor edx, edx
    mov r8d, ebx
    mov r9d, ebx
    wstr r10, "M"
    mov r11d, DT_CENTER
    mov eax, BG
    call label
    call flush_text
    mov ecx, ebx
    imul ecx, ebx
    mov rdx, [cv_bits]
    lea r8, [wbuf]
.b:
    mov al, [r8+rcx-1]
    mov [rdx+rcx*4-1], al
    dec ecx
    jnz .b
    mov ecx, ebx
    mov edx, ebx
    mov r8d, 1
    mov r9d, 32
    mov rax, [cv_bits]
    call .bitmap
    mov [icon+24], rax
    ; the mask isn't used with an alpha channel, but there has to be one
    mov ecx, ebx
    mov edx, ebx
    mov r8d, 1
    mov r9d, 1
    lea rax, [wbuf2]
    call .bitmap
    mov [icon+16], rax
    mov dword [icon], 1
    lea rcx, [icon]
    call CreateIconIndirect
    mov rcx, [hwnd]
    mov edx, 0x80               ; WM_SETICON
    mov r8d, esi
    mov r9, rax
    call SendMessageW
    mov rcx, [icon+16]          ; it made its own copies
    call DeleteObject
    mov rcx, [icon+24]
    call DeleteObject
    mov ecx, edi
    call cv_dpi
    dec esi
    jns .i
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.bitmap:
    sub rsp, 40
    mov [rsp+32], rax
    call CreateBitmap
    add rsp, 40
    ret

; something moved or changed size: lay it out again, then paint
redo:
    mov dword [laid], 0
; just paint it again
redraw:
    mov rcx, [hwnd]
    xor edx, edx
    xor r8d, r8d
    mov dword [stale], 1
    jmp InvalidateRect

; ecx, edx = the size of the inside
resized:
    sub rsp, 40
    call cv_size
    call redo
    add rsp, 40
    ret

; rcx = window, edx = message, r8 = wparam (r12 here), r9 = lparam (r13)
wndproc:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 80
    mov rbx, rcx
    mov esi, edx
    mov r12, r8
    mov r13, r9
    mov [hwnd], rcx             ; the first ones come before CreateWindow is back
    cmp dword [dying], 0
    jne .def
    cmp edx, 0x0f
    je .paint
    cmp edx, 0x14
    je .erase
    cmp edx, 0x113
    je .timer
    cmp edx, 0x200
    je .move
    cmp edx, 0x2a3
    je .leave
    cmp edx, 0x201
    je .press
    cmp edx, 0x203
    je .press                   ; (the second of a double click)
    cmp edx, 0x202
    je .release
    cmp edx, 0x215
    je .lost
    cmp edx, 0x20a
    je .wheel
    cmp edx, 0x20
    je .cursor
    cmp edx, 0x100
    je .key
    cmp edx, 0x102
    je .char
    cmp edx, 7
    je .focus
    cmp edx, 5
    je .size
    cmp edx, 0x111
    je .command
    cmp edx, 0x133
    je .editcol
    cmp edx, 0x24
    je .minmax
    cmp edx, 0x2e0
    je .dpi
    cmp edx, 0x10
    je .close
    cmp edx, 0x16
    je .endses
    cmp edx, 2
    je .destroy
    cmp edx, M_READY
    je .ready
    cmp edx, M_SAID
    je .said
    cmp edx, M_DONE
    je .done
    cmp edx, M_KEPT
    je .kept
    cmp edx, M_HELP
    je .helped
    cmp edx, M_FATAL
    je .fatal
    cmp edx, M_STEP
    je .step
.def:
    mov rcx, rbx
    mov edx, esi
    mov r8, r12
    mov r9, r13
    call DefWindowProcW
    jmp .ret
.zero:
    xor eax, eax
.ret:
    add rsp, 80
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

.paint:
    mov rcx, rbx
    lea rdx, [ps]
    call BeginPaint
    mov rdi, rax
    cmp dword [stale], 0
    je .blit
    call render
.blit:
    mov rcx, rdi
    mov edx, [ps+12]            ; rcPaint
    mov r8d, [ps+16]
    mov r9d, [ps+20]
    sub r9d, edx
    mov eax, [ps+24]
    sub eax, r8d
    mov [rsp+32], eax
    mov rax, [cv_dc]
    mov [rsp+40], rax
    mov [rsp+48], edx
    mov [rsp+56], r8d
    mov dword [rsp+64], 0xcc0020
    call BitBlt
    mov rcx, rbx
    lea rdx, [ps]
    call EndPaint
    jmp .zero
.erase:
    mov eax, 1
    jmp .ret
.size:
    cmp r12d, 1                 ; minimized
    je .zero
    cmp dword [hidden], 0
    jne .zero
    movzx ecx, r13w
    mov edx, r13d
    shr edx, 16
    call resized
    jmp .zero
.minmax:
    px eax, 440
    mov [r13+24], eax
    px eax, 420
    mov [r13+28], eax
    jmp .zero
.dpi:
    movzx ecx, r12w
    call new_dpi
    mov rcx, rbx
    xor edx, edx
    mov r8d, [r13]
    mov r9d, [r13+4]
    mov eax, [r13+8]
    sub eax, r8d
    mov [rsp+32], eax
    mov eax, [r13+12]
    sub eax, r9d
    mov [rsp+40], eax
    mov dword [rsp+48], 0x14
    call SetWindowPos
    jmp .zero

.timer:
    call tick
    jmp .zero

; the mouse
.move:
    movsx eax, r13w
    mov [mx], eax
    mov eax, r13d
    sar eax, 16
    mov [my], eax
    cmp dword [inside], 0
    jne .in
    mov dword [inside], 1
    cmp dword [hidden], 0
    jne .in
    lea rcx, [track]
    mov dword [rcx], 24
    mov dword [rcx+4], 2        ; tell me when it leaves
    mov [rcx+8], rbx
    call TrackMouseEvent
.in:
    cmp dword [down], H_BAR
    je .drag
    call hover
    jmp .zero
.drag:
    ; the thumb's top to a scroll position
    mov ecx, [my]
    sub ecx, [grab]
    sub ecx, [viewt]
    call bar_size               ; eax = its height, edx = the way it can go
    mov eax, ecx
    test edx, edx
    jle .zero
    mov ecx, edx
    imul dword [maxscr]
    idiv ecx
    call scroll_to
    jmp .zero
.leave:
    mov dword [inside], 0
    call hover
    jmp .zero
.press:
    movsx eax, r13w
    mov [mx], eax
    mov eax, r13d
    sar eax, 16
    mov [my], eax
    mov dword [inside], 1
    call hover
    cmp dword [hidden], 0
    jne .pressed
    mov rcx, rbx
    call SetCapture
    mov rcx, rbx
    call SetFocus
.pressed:
    mov ecx, [hot]
    call early
    test eax, eax
    jnz .zero
    mov eax, [hot]
    mov [down], eax
    cmp eax, H_BAR
    jne .show
    call bar_top
    mov ecx, [my]
    sub ecx, eax
    mov [grab], ecx
.show:
    call redraw
    jmp .zero
.release:
    xor r14d, r14d
    xchg r14d, [down]
    call ReleaseCapture
    call hover
    mov ecx, [hot]
    cmp ecx, r14d
    jne .miss
    call press
.miss:
    call redraw
    jmp .zero
.lost:
    mov dword [down], 0         ; alt+tab in the middle of a drag, say
    jmp .zero
.wheel:
    mov eax, r12d
    sar eax, 16
    call wheel
    jmp .zero
.cursor:
    cmp r13w, 1                 ; only on the inside
    jne .def
    cmp r12, rbx
    jne .def
    mov rcx, [arrow]
    mov eax, [hot]
    test eax, eax
    jz .cset
    cmp eax, H_BAR
    je .cset
    mov rcx, [hand]
.cset:
    call SetCursor
    mov eax, 1
    jmp .ret

; the keyboard
.key:
    mov ecx, r12d
    mov edx, r13d
    call hotkey
    jmp .zero
.char:
    mov eax, [state]
    cmp eax, S_PICK
    jne .type
    bt r13d, 30                 ; a key that's still held from before doesn't count
    jc .zero
    mov eax, r12d
    or eax, 0x20
    mov ecx, H_HELP
    cmp eax, 'h'
    je .letter
    mov ecx, H_WRITE
    cmp eax, 'w'
    je .letter
    lea ecx, [r12-'0']
    cmp ecx, [ncards]
    ja .zero
.letter:
    mov dword [eatkey], 1
    test ecx, ecx
    jnz .reply
    mov ecx, H_NONE
    call early
    test eax, eax
    jnz .zero
    mov ecx, H_NONE
.reply:
    call press
    jmp .zero
.type:
    ; typing goes to the message box, wherever the focus got to
    cmp eax, S_GEN
    je .zero
    cmp r12, 32
    jb .zero
    mov rcx, [edit]
    call SetFocus
    mov rcx, [edit]
    mov edx, esi
    mov r8, r12
    mov r9, r13
    call SendMessageW
    jmp .zero
.focus:
    call box_shown
    test eax, eax
    jz .zero
    mov rcx, [edit]
    call SetFocus
    jmp .zero

; from the message box
.command:
    cmp r13, [edit]
    jne .def
    mov eax, r12d
    shr eax, 16
    cmp eax, 0x300              ; EN_CHANGE
    je .changed
    cmp eax, 0x100              ; EN_SETFOCUS
    jne .nofoc
    mov dword [efocus], 1
    call redraw
    jmp .zero
.nofoc:
    cmp eax, 0x200
    jne .zero
    mov dword [efocus], 0
    call redraw
    jmp .zero
.changed:
    mov dword [toastn], 0
    call redo
    jmp .zero
.editcol:
    mov rcx, r12
    mov edx, BGR(TEXT)
    call SetTextColor
    mov rcx, r12
    mov edx, BGR(CARD)
    call SetBkColor
    mov rax, [brush]
    jmp .ret

.close:
    call shut
    jmp .zero
.endses:
    test r12, r12               ; logging off, this is all the time we get
    jz .zero
    call shut
    jmp .zero
.destroy:
    xor ecx, ecx
    call PostQuitMessage
    jmp .zero
.fatal:
    call fatal_box

; the model's thread says
.ready:
    mov dword [state], S_IDLE
    call idle
    jmp .zero
.said:
    mov ecx, r12d
    call said
    jmp .zero
.done:
    mov ecx, r12d
    call finished
    jmp .zero
.kept:
    mov ecx, r12d
    call was_kept
    jmp .zero
.helped:
    mov ecx, r12d
    mov edx, r13d
    call helped
    jmp .zero
.step:
    call step
    jmp .zero

; the message box's own: enter sends, and the wheel and a few keys are for the chat
editproc:
    push rbx
    push rsi
    push r12
    push r13
    sub rsp, 56
    mov rbx, rcx
    mov esi, edx
    mov r12, r8
    mov r13, r9
    cmp edx, 0x100
    je .key
    cmp edx, 0x102
    je .char
    cmp edx, 0x20a
    je .wheel
    cmp edx, 0x0f
    je .paint
.def:
    mov rcx, [editold]
    mov rdx, rbx
    mov r8d, esi
    mov r9, r12
    mov [rsp+32], r13
    call CallWindowProcW
    jmp .ret
.zero:
    xor eax, eax
.ret:
    add rsp, 56
    pop r13
    pop r12
    pop rsi
    pop rbx
    ret
.key:
    cmp r12d, 13
    jne .other
    call shifted
    js .def
    call send
    jmp .zero
.other:
    mov ecx, r12d
    mov edx, r13d
    call hotkey
    test eax, eax
    jnz .zero
    jmp .def
.char:
    bt r13d, 30
    jc .held
    mov dword [eatkey], 0
.held:
    cmp dword [eatkey], 0       ; the 1 that picked a reply, still down
    jne .zero
    cmp r12d, 13
    jne .ctl
    call shifted
    js .def
    jmp .zero
.ctl:
    cmp r12d, 1                 ; ctrl+a
    je .all
    cmp r12d, 10                ; ctrl+enter, ctrl+n, ctrl+r and esc have done their thing
    je .zero
    cmp r12d, 14
    je .zero
    cmp r12d, 18
    je .zero
    cmp r12d, 27
    je .zero
    jmp .def
.all:
    mov rcx, rbx
    mov edx, 0xb1               ; EM_SETSEL
    xor r8d, r8d
    mov r9, -1
    call SendMessageW
    jmp .zero
.wheel:
    ; its own text if that's longer than the box, or else the chat
    mov rcx, rbx
    mov edx, 0xba               ; EM_GETLINECOUNT
    xor r8d, r8d
    xor r9d, r9d
    call SendMessageW
    imul eax, [texth]
    cmp eax, [eh]
    jg .own
    mov eax, r12d
    sar eax, 16
    call wheel
    jmp .zero
.own:
    mov eax, r12d
    sar eax, 16
    imul eax, eax, -3
    cdq
    mov ecx, 120
    idiv ecx
    movsxd r9, eax
    mov rcx, rbx
    mov edx, 0xb6               ; EM_LINESCROLL
    xor r8d, r8d
    call SendMessageW
    jmp .zero
.paint:
    mov rcx, [editold]
    mov rdx, rbx
    mov r8d, esi
    mov r9, r12
    mov [rsp+32], r13
    call CallWindowProcW
    mov rcx, rbx
    call HideCaret
    mov rcx, rbx
    call GetDC
    mov rsi, rax
    mov rcx, rax
    call cue
    mov rcx, rbx
    mov rdx, rsi
    call ReleaseDC
    mov rcx, rbx
    call ShowCaret
    jmp .zero

; js = shift is down. a script types without it, whatever I'm holding down in the meantime
shifted:
    sub rsp, 40
    xor eax, eax
    cmp dword [hidden], 0
    jne .got
    mov ecx, 0x10
    call GetKeyState
.got:
    test ax, ax
    lea rsp, [rsp+40]
    ret

; rcx = the message box's dc. what it says when it's empty
cue:
    push rbx
    sub rsp, 48
    mov rbx, rcx
    mov rcx, [edit]
    call GetWindowTextLengthW
    test eax, eax
    jnz .out
    mov rcx, rbx
    mov rdx, [fonts]
    call SelectObject
    mov rcx, rbx
    mov edx, 1
    call SetBkMode
    mov rcx, rbx
    mov edx, BGR(FAINT)
    call SetTextColor
    mov rcx, rbx
    xor edx, edx
    xor r8d, r8d
    lea r9, [w_cue]
    mov eax, n_cue
    cmp dword [state], S_OWN
    jne .say
    lea r9, [w_cueown]
    mov eax, n_cueown
.say:
    mov [rsp+32], rax
    call TextOutW
.out:
    add rsp, 48
    pop rbx
    ret

; ecx = key going down, one that works everywhere, edx = its lparam. eax = 1 if it was one
hotkey:
    push rbx
    sub rsp, 32
    mov ebx, edx
    cmp ecx, 27
    je .esc
    cmp ecx, 0x21               ; page up, down
    je .up
    cmp ecx, 0x22
    je .down
    cmp ecx, 'R'
    je .rand
    cmp ecx, 'N'
    jne .no
    mov ecx, 0x11               ; ctrl
    call GetKeyState
    test ax, ax
    jns .no
    call new_chat
    jmp .yes
.rand:
    mov ecx, 0x11
    call GetKeyState
    test ax, ax
    jns .no
    bt ebx, 30                  ; still held, that would skip one after the other
    jc .yes
    call random
    jmp .yes
.esc:
    cmp dword [state], S_OWN
    jne .stop
    call back
    jmp .yes
.stop:
    mov ecx, H_STOP
    call early
    test eax, eax
    jnz .yes
    call stop
    jmp .yes
.up:
    mov eax, [scroll]
    sub eax, [viewb]
    add eax, [viewt]
    px ecx, 60
    add eax, ecx
    jmp .go
.down:
    mov eax, [scroll]
    add eax, [viewb]
    sub eax, [viewt]
    px ecx, 60
    sub eax, ecx
.go:
    call scroll_to
.yes:
    mov eax, 1
    jmp .out
.no:
    xor eax, eax
.out:
    add rsp, 32
    pop rbx
    ret

; eax = the new scroll position, any number
scroll_to:
    xor ecx, ecx
    cmp eax, [maxscr]
    cmovg eax, [maxscr]
    test eax, eax
    cmovs eax, ecx
    cmp eax, [scroll]
    je .same
    mov [scroll], eax
    mov edx, 2
    cmp eax, [maxscr]
    cmove ecx, edx
    mov [follow], ecx
    sub rsp, 40
    call redraw
    call hover
    add rsp, 40
.same:
    ret

; eax = wheel movement, 120 a notch
wheel:
    px ecx, 100
    imul ecx
    mov ecx, 120
    idiv ecx
    mov ecx, [scroll]
    sub ecx, eax
    mov eax, ecx
    jmp scroll_to

; eax = the scroll bar's height, edx = how far it can move. ecx stays
bar_size:
    push rcx
    mov r8d, [viewb]
    sub r8d, [viewt]
    mov eax, r8d
    imul r8d
    mov ecx, [total]
    test ecx, ecx
    jz .none
    idiv ecx
    px ecx, 40
    cmp eax, ecx
    cmovl eax, ecx
    mov edx, r8d
    sub edx, eax
    pop rcx
    ret
.none:
    xor edx, edx
    pop rcx
    ret

; eax = where it starts, edx = its height
bar_top:
    sub rsp, 8
    call bar_size
    mov r8d, eax
    mov eax, edx
    imul dword [scroll]
    mov ecx, [maxscr]
    test ecx, ecx
    jz .top
    idiv ecx
.top:
    add eax, [viewt]
    mov edx, r8d
    add rsp, 8
    ret

; what's under the mouse?
hover:
    sub rsp, 40
    cmp dword [laid], 0
    jne .laid
    call render
.laid:
    xor eax, eax
    cmp dword [inside], 0
    je .got
    mov ecx, [nhits]
.h:
    dec ecx
    js .got
    imul edx, ecx, 20
    lea r8, [hits]
    add r8, rdx
    mov r9d, [mx]
    sub r9d, [r8+4]
    cmp r9d, [r8+12]
    jae .h
    mov r9d, [my]
    sub r9d, [r8+8]
    cmp r9d, [r8+16]
    jae .h
    mov eax, [r8]
    cmp eax, 9
    ja .got
    ; a reply can be partly out of sight
    mov r9d, [my]
    cmp r9d, [viewt]
    jl .none
    cmp r9d, [viewb]
    jl .got
.none:
    xor eax, eax
.got:
    cmp eax, [hot]
    je .out
    mov [hot], eax
    call redraw
.out:
    add rsp, 40
    ret

; ---- what the buttons and keys do

; ecx = H_* or a reply
press:
    cmp ecx, H_NONE
    je none
    cmp ecx, H_STOP
    je stop
    cmp ecx, H_NEW
    je new_chat
    cmp ecx, H_SEND
    je send
    cmp ecx, H_WRITE
    je write
    cmp ecx, H_BACK
    je back
    cmp ecx, H_RAND
    je random
    cmp ecx, H_HELP
    jne .reply
    xor ecx, ecx
    jmp ask
.reply:
    dec ecx
    cmp ecx, 9
    jb keep
    ret

; the buttons at the bottom are all in the same spot. right after one turned into
; another, a click or a key was still meant for the one before, or it's the second half
; of a double click. ecx = H_*, eax = 1 if it's too early for that one
early:
    sub rsp, 40
    xor eax, eax
    cmp ecx, H_NONE
    jb .out
    cmp ecx, H_NEW
    je .out
    cmp ecx, H_BAR
    je .out
    call GetTickCount64
    sub rax, [t_spot]
    cmp rax, MOMENT
    setb al
    movzx eax, al
.out:
    add rsp, 40
    ret

; is the message box there? in the other states its place has something else
box_shown:
    mov ecx, [state]
    xor eax, eax
    cmp ecx, S_GEN
    je .no
    cmp ecx, S_PICK
    je .no
    inc eax
.no:
    ret

; shows or hides it, and moves the focus along if we have it
show_box:
    push rbx
    sub rsp, 32
    call box_shown
    mov ebx, eax
    xor ecx, ecx
    mov [toastn], ecx
    test eax, eax
    cmovz ecx, [state]
    cmp ecx, [spot]
    je .same
    mov [spot], ecx
    call GetTickCount64
    mov [t_spot], rax
.same:
    test ebx, ebx
    jnz .show
    call GetFocus
    cmp rax, [edit]
    jne .hide
    mov rcx, [hwnd]
    call SetFocus
.hide:
    mov rcx, [edit]
    xor edx, edx
    call ShowWindow
    jmp .out
.show:
    mov rcx, [edit]
    mov edx, 8                  ; SW_SHOWNA
    call ShowWindow
    call GetFocus
    cmp rax, [hwnd]
    jne .out
    mov rcx, [edit]
    call SetFocus
.out:
    call redo
    add rsp, 32
    pop rbx
    ret

; are there replies on the screen? eax = 1 then
cards_shown:
    mov ecx, [state]
    mov eax, 1
    cmp ecx, S_GEN
    je .yes
    cmp ecx, S_PICK
    je .yes
    cmp ecx, S_OWN
    je .yes
    xor eax, eax
.yes:
    ret

; empties the message box. what I was typing before a random question comes back
clear_box:
    sub rsp, 40
    lea rdx, [draft]
    call fill_box
    mov word [draft], 0
    add rsp, 40
    ret

; rdx = utf-16 for the message box, the cursor goes after it
fill_box:
    sub rsp, 40
    mov rcx, [edit]
    call SetWindowTextW
    mov rcx, [edit]
    mov edx, 0xb1               ; EM_SETSEL
    mov r8d, EDITMAX * 2
    mov r9d, EDITMAX * 2
    call SendMessageW
    add rsp, 40
    ret

; what's in the message box: utf-16 in wbuf2 without empty lines after it, utf-8 in u8buf.
; edx = units, eax = bytes, 0 if it's nothing but spaces
box_text:
    push rbx
    push rsi
    push rdi
    sub rsp, 64
    mov rcx, [edit]
    lea rdx, [wbuf]
    mov r8d, EDITMAX + 1
    call GetWindowTextW
    ; its line breaks are \r\n
    mov ecx, eax
    lea rsi, [wbuf]
    lea rdi, [wbuf2]
    mov rbx, rdi                ; end
    test ecx, ecx
    jz .none
.c:
    lodsw
    cmp ax, 13
    je .cn
    stosw
    cmp ax, 10
    je .cn
    mov rbx, rdi
.cn:
    dec ecx
    jnz .c
    lea rsi, [wbuf2]
    sub rbx, rsi
    shr ebx, 1                  ; units
    ; just spaces is nothing
    xor ecx, ecx
.blank:
    cmp ecx, ebx
    jae .none
    mov ax, [rsi+rcx*2]
    inc ecx
    cmp ax, ' '
    jbe .blank
    mov ecx, 65001
    xor edx, edx
    mov r8, rsi
    mov r9d, ebx
    lea rax, [u8buf]
    mov [rsp+32], rax
    mov qword [rsp+40], EDITMAX * 3
    mov qword [rsp+48], 0
    mov qword [rsp+56], 0
    call WideCharToMultiByte
    mov eax, eax
    mov edx, ebx
.out:
    add rsp, 64
    pop rdi
    pop rsi
    pop rbx
    ret
.none:
    xor eax, eax
    xor edx, edx
    jmp .out

; the message box to the model
send:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov eax, [state]
    cmp eax, S_IDLE
    je .now
    cmp eax, S_GEN
    je .out
    cmp eax, S_PICK
    je .out
    cmp eax, S_OWN
    je .own
    mov dword [sendwait], 1     ; loading or saving, right after that
    jmp .out
.own:
    call own
    jmp .out
.now:
    call box_text
    test eax, eax
    jz .out
    mov ebx, edx
    lea rcx, [u8buf]
    mov edx, MAXLINE - 1        ; the same limit as in the console
    cmp eax, edx
    cmovb edx, eax
    add rdx, rcx
    call whole
    lea rsi, [u8buf]
    sub rax, rsi
    mov [linelen], rax
    mov rcx, rax
    lea rdi, [line]
    rep movsb
    call clear_box
    cmp qword [linelen], 4
    jb .say
    cmp dword [line], '/qui'
    je .quit
    cmp dword [line], '/res'
    je .new
.say:
    mov ecx, ebx
    call post
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.new:
    call new_chat
    jmp .out
.quit:
    mov rcx, [hwnd]
    mov edx, 0x10
    xor r8d, r8d
    xor r9d, r9d
    call PostMessageW
    jmp .out

; what's in line goes to the model, ecx units of wbuf2 are the same for the screen
post:
    push rbx
    sub rsp, 32
    mov ebx, ecx
    call drop_temp
    mov ecx, I_ME
    lea rdx, [wbuf2]
    mov r8d, ebx
    call add_item
    mov dword [reading], 1
    mov dword [tries], 0
    mov dword [asked], 0
    mov dword [stopping], 0
    mov dword [stop_flag], 0
    mov ecx, C_SAY
    call round
    add rsp, 32
    pop rbx
    ret

; asks a question I didn't have to think of. a message that has its replies on the screen,
; or is getting them, makes room for it
random:
    push rbx
    sub rsp, 32
    cmp dword [sendwait], 2     ; there's one on its way
    je .out
    cmp dword [state], S_OWN
    jne .get
    mov rcx, [edit]
    call GetWindowTextLengthW
    test eax, eax
    jnz .busy
.get:
    call quest_next
    test rax, rax
    jz .none
    mov [quest], rax
    mov [questn], rdx
    mov ebx, [ncards]
    mov eax, [state]
    cmp eax, S_IDLE
    je .now
    cmp eax, S_PICK
    je .skip
    cmp eax, S_OWN
    je .skip
    cmp eax, S_GEN
    jne .wait
    cmp dword [helping], 0
    je .stop
    call let_go
    mov ebx, [hadcards]
    cmp dword [auto], 0         ; those count already
    je .skip
    xor ebx, ebx
.skip:
    add [rejected], rbx
    call live_drop
    call clear_box
    dec dword [nitems]
    mov dword [wrapcol], 0
.now:
    call pose
.out:
    add rsp, 32
    pop rbx
    ret
.stop:
    call stop
.wait:                          ; as soon as the model's thread is done with what it's at
    mov dword [sendwait], 2
    jmp .out
.busy:
    push rdi
    sub rsp, 40
    lea rdi, [toast]
    wput "Finish your reply first, or press Esc to go back to the others."
    call toasted
    add rsp, 40
    pop rdi
    jmp .out
.none:
    mov ecx, edx
    call no_quest
    jmp .out

; the random question that's waiting goes to the model. it has nothing to do with what we
; talked about so far, so that's a new chat. (after a reply that was cut off it wouldn't get
; saved in the old one either)
pose:
    push rsi
    push rdi
    sub rsp, 40
    cmp dword [nexch], 0
    je .ask
    mov dword [state], S_IDLE   ; the message with the replies is gone already
    call new_chat
.ask:
    mov rcx, [edit]
    lea rdx, [draft]
    mov r8d, EDITMAX + 1
    call GetWindowTextW
    mov rcx, [edit]
    lea rdx, [w_none]
    call SetWindowTextW
    mov rsi, [quest]
    mov rcx, [questn]
    mov [linelen], rcx
    lea rdi, [line]
    rep movsb
    lea rcx, [line]
    mov rdx, [linelen]
    lea r8, [wbuf2]
    mov r9d, EDITMAX
    call to_wide
    mov ecx, eax
    call post
    add rsp, 40
    pop rdi
    pop rsi
    ret

; ecx = QE_, why there's no question
no_quest:
    push rbx
    push rdi
    sub rsp, 40
    mov ebx, ecx
    lea rdi, [toast]
    cmp ebx, QE_FILE
    je .file
    cmp ebx, QE_MEM
    je .mem
    cmp ebx, QE_DOCS
    je .docs
    wput "There's no question left that works for a chat in "
    call .path
    wput "."
    jmp .say
.file:
    wput "Can't read "
    call .path
    wput ", that's where the random questions come from. chat\quest.asm says how to make it."
    jmp .say
.mem:
    wput "There isn't enough memory for the list of questions."
    jmp .say
.docs:
    wput "There are no chats in "
    call .path
    wput ", it has to be a .docs file from bin\extract or bin\chatdocs."
.say:
    call toasted
    add rsp, 40
    pop rdi
    pop rbx
    ret
.path:
    sub rsp, 40
    mov rcx, [quest_path]
    mov rdx, rdi
    call widen
    lea rdi, [rdi+rax*2-2]      ; (it counts the 0)
    add rsp, 40
    ret

; ecx = C_SAY or C_AGAIN. new replies start coming
round:
    push rbx
    push rdi
    sub rsp, 40
    mov ebx, ecx
    xor eax, eax
    lea rdi, [clen]
    mov ecx, 9
    rep stosq
    lea rdi, [cntok]
    mov ecx, 9
    rep stosq
    lea rdi, [ccut]
    mov ecx, 9
    rep stosd
    lea rdi, [rdone]
    mov ecx, 9
    rep stosd
    mov [speed], rax
    mov [wcur], eax
    mov [base], eax
    mov eax, [ncand]
    mov [ncards], eax
    call fresh
    mov dword [state], S_GEN
    mov dword [follow], 1
    mov dword [hot], 0
    mov ecx, ebx
    call order
    mov rcx, [hwnd]
    mov edx, 1
    mov r8d, 33                 ; ms
    xor r9d, r9d
    call SetTimer
    call show_box
    add rsp, 40
    pop rdi
    pop rbx
    ret

; the cards get their text again. the same length doesn't mean it's the same reply
fresh:
    push rdi
    lea rdi, [rseen]
    mov ecx, 9
    mov rax, -1
    rep stosq
    pop rdi
    ret

; while it's writing: show the new words
tick:
    sub rsp, 40
    cmp dword [state], S_GEN
    jne .out
    cmp dword [helping], 0
    je .count
    mov rcx, [t_round]
    call time_since
    cvttsd2si eax, xmm0
    cmp eax, PATIENCE
    jb .show                    ; only the seconds
    mov rax, [job]
    mov dword [rax+J_ERR], OE_TIME
    call failed
    jmp .out
.count:
    call count
.show:
    call redo
    call whens
.out:
    add rsp, 40
    ret

; the speed so far. eax = tokens in this round
count:
    push rbx
    sub rsp, 32
    xor ebx, ebx
    lea rdx, [cntok]
    mov rcx, [ncand]
.s:
    add rbx, [rdx+rcx*8-8]
    dec ecx
    jnz .s
    cmp dword [reading], 0
    jne .out
    test ebx, ebx
    jz .out
    mov rcx, [t_round]
    call time_since
    cvtsi2sd xmm1, rbx
    divsd xmm1, xmm0
    movsd [speed], xmm1
.out:
    mov eax, ebx
    add rsp, 32
    pop rbx
    ret

stop:
    cmp dword [state], S_GEN
    jne .no
    cmp dword [helping], 0
    jne unhelp
    mov dword [stopping], 1
    mov dword [stop_flag], 1
    jmp redraw
.no:
    ret

; ---- the helper

; ecx = 1 if it's because none was good. it writes n replies to what's on the screen
ask:
    push rbx
    push rdi
    sub rsp, 40
    mov ebx, ecx
    cmp dword [state], S_PICK
    jne .out
    cmp qword [help_name], 0
    je .out
    or [asked], ebx
    mov rcx, [hwnd]
    call help_ask
    test rax, rax
    jz .nomem
    mov [job], rax
    mov eax, [rax+J_ID]
    mov [jobid], eax
    mov [auto], ebx
    test ebx, ebx
    jz .had
    mov eax, [ncards]
    add [rejected], rax
.had:
    mov eax, [base]
    mov [hadbase], eax
    mov eax, [ncards]
    mov [hadcards], eax
    mov eax, [scroll]
    mov [hadscr], eax
    mov eax, [follow]
    mov [hadfoll], eax
    ; it has two sets of slots, so its replies from the last time are still there if
    ; nothing comes of this one
    mov eax, [ncand]
    mov [ncards], eax
    cmp [base], eax
    jne .set
    add eax, eax
.set:
    mov [base], eax
    mov dword [helping], 1
    xor eax, eax
    mov [wcur], eax
    mov [speed], rax
    mov [hot], eax
    call fresh
    call time_now
    mov [t_round], rax
    mov dword [state], S_GEN
    mov dword [follow], 1
    mov rcx, [hwnd]
    mov edx, 1
    mov r8d, 250
    xor r9d, r9d
    call SetTimer
    call show_box
.out:
    add rsp, 40
    pop rdi
    pop rbx
    ret
.nomem:
    lea rdi, [toast]
    wput "There isn't enough memory to ask "
    lea rdx, [whelp]
    call wwide
    wput "."
    call toasted
    jmp .out

; it's done, or we're not waiting for it any more
let_go:
    sub rsp, 40
    xor eax, eax
    mov [helping], eax
    mov [jobid], eax
    mov [nwhen], eax
    mov rcx, [job]
    call help_drop
    mov rcx, [hwnd]
    mov edx, 1
    call KillTimer
    call fresh
    add rsp, 40
    ret

; I stopped the helper
unhelp:
    sub rsp, 40
    call let_go
    call as_before
    call choose
    add rsp, 40
    ret

; back to what was there before the helper got asked
as_before:
    mov eax, [hadbase]
    mov [base], eax
    mov eax, [hadscr]
    mov [scroll], eax
    mov eax, [hadfoll]
    mov [follow], eax
    mov eax, [hadcards]
    mov [ncards], eax
    cmp dword [auto], 0
    je .shown
    sub [rejected], rax         ; they're up for picking again
.shown:
    ret

; the replies are all there, which one?
choose:
    sub rsp, 40
    mov dword [state], S_PICK
    call show_box
    call hover
    call stepped
    add rsp, 40
    ret

; the helper says something. ecx = the round, edx = the reply that's done or -1
helped:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    cmp ecx, [jobid]            ; an old one?
    jne .out
    mov rsi, [job]
    mov ebx, edx
    test edx, edx
    js .failed
    imul rdx, rbx, REPMAX
    add rdx, [rsi+J_OUT]
    mov r8, [rsi+J_LEN+rbx*8]
    mov edi, [base]
    add edi, ebx                ; its slot
    mov ecx, edi
    call live_put
    cmp dword [rsi+J_CUT+rbx*4], 0
    je .whole
    lea rax, [ccut]
    mov dword [rax+rdi*4], 1
.whole:
    lea rax, [rseen]
    mov qword [rax+rbx*8], -1
    inc ebx
    mov [wcur], ebx
    call time_now
    mov [t_round], rax
    call redo
    mov edi, [jobid]
    call whens
    cmp edi, [jobid]            ; a script's command can be done with it already
    jne .out
    cmp rbx, [ncand]
    jb .out
    call let_go
    call choose
    jmp .out
.failed:
    call failed
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; the helper won't get this one done, J_ERR is why. the replies that it did get done are
; good, unless it was asked again: then the ones from before come back, all of them
failed:
    push rsi
    push rdi
    sub rsp, 40
    mov rsi, [job]
    lea rdi, [toast]
    call why
    call let_go
    mov eax, [wcur]
    cmp dword [hadbase], 0
    jne .again
    test eax, eax
    jz .none
    mov [ncards], eax
    wput " This is as far as it got."
    jmp .pick
.again:
    wput " These are the ones from before."
    jmp .back
.none:
    cmp dword [auto], 0
    je .back
    wput " You can still keep one of these, or write it yourself."
.back:
    call as_before
.pick:
    call choose
    call toasted
    add rsp, 40
    pop rdi
    pop rsi
    ret

; rsi = a round that failed. what went wrong, at rdi
why:
    sub rsp, 40
    mov eax, [rsi+J_ERR]
    cmp eax, OE_HTTP
    je .no
    cmp eax, OE_TIME
    je .slow
    cmp eax, OE_BAD
    je .bad
    cmp eax, HE_FILE
    je .file
    cmp eax, HE_EMPTY
    je .empty
    cmp eax, HE_MEM
    je .mem
    wput "Can't reach "
    lea rdx, [whelp]
    call wwide
    wput ", Ollama isn't answering on port "
    mov rdx, [help_port]
    call wdec
    wput "."
    jmp .out
.file:
    wput "Can't read data\pick\helper.txt, that's where the helper's instructions are."
    jmp .out
.slow:
    lea rdx, [whelp]
    call wwide
    wput " took more than "
    mov edx, PATIENCE
    call wdec
    wput " seconds."
    jmp .out
.empty:
    lea rdx, [whelp]
    call wwide
    wput " sent an empty reply."
    jmp .out
.mem:
    wput "There isn't enough memory to ask "
    lea rdx, [whelp]
    call wwide
    wput "."
    jmp .out
.bad:
    wput "Can't make sense of what Ollama sent back."
    jmp .out
.no:
    wput "Ollama says: "
    lea rcx, [rsi+J_WHY]
    xor edx, edx
.len:
    inc edx
    cmp byte [rcx+rdx-1], 0
    jne .len
    dec edx
    mov r8, rdi
    mov r9d, WHYMAX
    call to_wide
    lea rdi, [rdi+rax*2]
    wput "."
.out:
    add rsp, 40
    ret

; shows what's in toast up to rdi
toasted:
    lea rax, [toast]
    sub rdi, rax
    shr edi, 1
    mov [toastn], edi
    jmp redo

; ---- writing the reply myself

write:
    sub rsp, 40
    cmp dword [state], S_PICK
    jne .out
    mov dword [state], S_OWN
    mov dword [hot], 0
    call show_box
    call hover
.out:
    add rsp, 40
    ret

; back to the replies. what I had so far stays in the box for the next time
back:
    cmp dword [state], S_OWN
    je choose
    ret

; what's in the box is the reply
own:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    call box_text
    test eax, eax
    jz .out
    lea rcx, [u8buf]
    mov edx, eax
    call strip
    mov rsi, rax
    mov rdi, rdx
    mov rcx, rax
    call blank                  ; (rcx and rdx are strip's)
    test eax, eax
    jnz .out
    imul ebx, [ncand], 3        ; its slot
    mov ecx, ebx
    mov rdx, rsi
    mov r8, rdi
    call live_put
    test eax, eax
    jz .long
    call clear_box
    mov rcx, rsi
    mov rdx, rdi
    lea r8, [wbuf]
    mov r9d, EDITMAX * 2
    call to_wide
    mov r9d, eax
    lea r8, [wbuf]
    mov edx, I_OWN
    mov ecx, ebx
    call keep_slot
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
.long:
    lea rdi, [toast]
    wput "That's "
    lea rax, [cntok]
    mov rdx, [rax+rbx*8]
    call wdec
    wput " tokens and there's only room for "
    mov rdx, [eng+EN_T]
    sub rdx, [nhist]
    dec rdx
    call wdec
    wput " more in the context. Make it shorter, or start a new chat."
    call toasted
    jmp .out

; ecx = what live_say said. the notes go above the message
said:
    push rbx
    push rdi
    sub rsp, 40
    mov ebx, ecx
    test ebx, SAY_FULL
    jz .long
    mov eax, [nexch]
    sub eax, [nx]
    mov [gone], eax
    wstr rdx, "The context is full. The model doesn't see the greyed out messages any more, and what you keep now is saved as a new conversation."
    call .note
.long:
    test ebx, SAY_LONG
    jz .out
    lea rdi, [cutnote]
    wput "That message is too long, "
    mov rdx, [cutby]
    call wdec
    wput " tokens were dropped from its middle. It won't be saved."
    mov word [rdi], 0
    lea rdx, [cutnote]
    call .note
.out:
    add rsp, 40
    pop rdi
    pop rbx
    ret
.note:
    sub rsp, 40
    mov ecx, I_NOTE
    call add_note
    ; swap it with the message
    mov eax, [nitems]
    imul eax, eax, IT_SIZE
    lea rdx, [items]
    lea rdx, [rdx+rax-2*IT_SIZE]
    mov ecx, IT_SIZE / 8
.sw:
    mov rax, [rdx+rcx*8-8]
    mov r8, [rdx+rcx*8+IT_SIZE-8]
    mov [rdx+rcx*8-8], r8
    mov [rdx+rcx*8+IT_SIZE-8], rax
    dec ecx
    jnz .sw
    mov dword [wrapcol], 0
    call redo
    add rsp, 40
    ret

; ecx = 1 if all the replies are there, 0 if it got stopped
finished:
    push rbx
    push rsi
    sub rsp, 40
    mov ebx, ecx
    mov rcx, [hwnd]
    mov edx, 1
    call KillTimer
    call count
    call whens
    mov dword [nwhen], 0
    cmp dword [closing], 0
    jne .out
    mov eax, [stopping]
    xor eax, 1
    test ebx, eax
    jz .stopped
    call choose
    jmp .out
.stopped:
    call live_undo
    call clear_box              ; maybe there's a reply I didn't finish
    mov dword [stopping], 0
    mov dword [state], S_IDLE
    cmp dword [wantnew], 0
    jne .idle
    cmp dword [sendwait], 2
    je .gone
    call put_back
.gone:
    dec dword [nitems]
    mov dword [wrapcol], 0
    cmp dword [sendwait], 2
    je .idle
    wstr rdx, "Stopped. Your message is back in the box."
    test eax, eax
    jnz .note
    wstr rdx, "Stopped, that message is left out."
.note:
    mov ecx, I_TEMP
    call add_note
.idle:
    call idle
.out:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; the message that got stopped back in the box, if there's nothing in there. eax = 0
; if there was
put_back:
    push rsi
    push rdi
    sub rsp, 40
    mov rcx, [edit]
    call GetWindowTextLengthW
    test eax, eax
    jnz .full
    mov eax, [nitems]
    imul eax, eax, IT_SIZE
    lea rdx, [items]
    add rdx, rax
    mov rsi, [rdx-IT_SIZE+IT_TEXT]
    mov ecx, [rdx-IT_SIZE+IT_LEN]
    lea rdi, [wbuf]
.c:
    lodsw
    cmp ax, 10
    jne .p
    mov word [rdi], 13
    add rdi, 2
.p:
    stosw
    dec ecx
    jnz .c
    mov word [rdi], 0
    lea rdx, [wbuf]
    call fill_box
    mov eax, 1
    jmp .out
.full:
    xor eax, eax
.out:
    add rsp, 40
    pop rdi
    pop rsi
    ret

; my turn again, unless there's something waiting
idle:
    sub rsp, 40
    cmp dword [wantnew], 0
    je .show
    mov dword [wantnew], 0
    call new_chat
.show:
    call show_box
    call hover
    xor eax, eax
    xchg eax, [sendwait]
    cmp eax, 1
    jb .step
    je .send
    call pose
    jmp .out
.send:
    call send
    cmp dword [state], S_IDLE
    jne .out
.step:
    call stepped
.out:
    add rsp, 40
    ret

; ecx = which reply on the screen, from 0
keep:
    push rbx
    sub rsp, 32
    cmp dword [state], S_PICK
    jne .out
    cmp ecx, [ncards]
    jae .out
    mov ebx, ecx
    add ecx, [base]
    call live_empty
    test eax, eax
    jnz .empty
    call clear_box
    mov ecx, [base]
    mov edx, I_MODEL
    mov eax, I_HELP
    test ecx, ecx
    cmovnz edx, eax
    add ecx, ebx
    lea rax, [rtext]
    mov r8, [rax+rbx*8]
    lea rax, [runits]
    mov r9d, [rax+rbx*4]
    call keep_slot
.out:
    add rsp, 32
    pop rbx
    ret
.empty:
    push rdi
    sub rsp, 40
    lea rdi, [toast]
    wput "Reply "
    lea edx, [rbx+1]
    call wdec
    wput " is empty, there's nothing to keep."
    call toasted
    add rsp, 40
    pop rdi
    jmp .out

; ecx = its slot, edx = I_*, r8 = the text for the screen, r9d = units
keep_slot:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ebx, edx
    mov rsi, r8
    mov edi, r9d
    mov [pick], ecx
    mov dword [state], S_SAVE
    mov ecx, C_KEEP
    call order
    mov ecx, ebx
    mov rdx, rsi
    mov r8d, edi
    call add_item
    mov dword [follow], 1
    mov dword [hot], 0
    call show_box
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = K_*
was_kept:
    sub rsp, 40
    inc dword [nexch]
    cmp dword [closing], 0
    jne .out
    cmp ecx, K_SAVED
    je .idle
    wstr rdx, "Cut off, so this one isn't saved and the file's copy of this chat ends before it. Ctrl+N starts a new chat."
    cmp ecx, K_CUT
    je .cut
    wstr rdx, "Not saved, this chat ended in the file at the reply that was cut off. Ctrl+N starts a new one."
    jmp .note
.cut:
    mov ecx, [pick]             ; or it was the message that didn't fit
    lea rax, [ccut]
    cmp dword [rax+rcx*4], 0
    jne .note
    wstr rdx, "Not saved, since the model didn't see all of that message. The file's copy of this chat ends before it, Ctrl+N starts a new one."
.note:
    mov ecx, I_NOTE
    call add_note
.idle:
    mov dword [state], S_IDLE
    call idle
.out:
    add rsp, 40
    ret

; what 0 does. eax = 0 another try, 1 the helper gets asked, 2 the message is dropped
zero:
    mov eax, 2
    cmp dword [base], 0
    jne .got
    cmp dword [tries], 0
    je .again
    cmp dword [asked], 0
    jne .got
    cmp qword [help_name], 0
    je .got
    dec eax
.got:
    ret
.again:
    xor eax, eax
    ret

none:
    sub rsp, 40
    cmp dword [state], S_PICK
    jne .out
    call zero
    test eax, eax
    jz .again
    mov ecx, 1
    cmp eax, ecx
    jne .drop
    call ask
    jmp .out
.again:
    call live_none
    inc dword [tries]
    mov ecx, C_AGAIN
    call round
    jmp .out
.drop:
    mov ecx, [ncards]
    add [rejected], rcx
    wstr rdx, "None of them twice, so that message is dropped. Say something else."
    cmp dword [base], 0
    je .say
    wstr rdx, "None of the helper's either, so that message is dropped. Say something else."
.say:
    call drop_it
.out:
    add rsp, 40
    ret

; no reply for this one. rdx = the note about it
drop_it:
    push rbx
    sub rsp, 32
    mov rbx, rdx
    call live_drop
    call clear_box
    dec dword [nitems]
    mov dword [wrapcol], 0
    mov rdx, rbx
    mov ecx, I_TEMP
    call add_note
    mov dword [state], S_IDLE
    mov dword [follow], 1
    call idle
    add rsp, 32
    pop rbx
    ret

new_chat:
    sub rsp, 40
    mov eax, [state]
    cmp eax, S_IDLE
    je .now
    cmp eax, S_PICK
    je .undo
    cmp eax, S_OWN
    je .undo
    cmp eax, S_LOAD
    je .out
    cmp dword [helping], 0
    je .wait
    call let_go
    jmp .undo
.wait:
    mov dword [wantnew], 1
    call stop
    jmp .out
.undo:
    call live_undo
    call clear_box
.now:
    call live_new
    xor eax, eax
    mov [nitems], eax
    mov [nexch], eax
    mov [gone], eax
    mov [wrapped], eax
    mov [scroll], eax
    mov dword [follow], 1
    lea rcx, [texts]
    call arena_reset
    mov dword [wrapcol], 0
    cmp dword [state], S_IDLE
    je .fresh
    mov dword [state], S_IDLE
    call show_box
    call stepped
.fresh:
    call redo
.out:
    add rsp, 40
    ret

; closing. the replies that were kept are in the file already, except maybe the very
; last one, so the model's thread gets to finish what it's at
shut:
    push rbx
    sub rsp, 32
    cmp dword [closing], 0
    jne .out
    mov dword [closing], 1
    cmp dword [helping], 0
    je .hide
    call let_go
.hide:
    mov rcx, [hwnd]
    xor edx, edx
    call ShowWindow
    mov dword [stop_flag], 1
    mov dword [quit], 1
    mov rcx, [wake]
    call SetEvent
    mov ebx, 600                ; a minute, if the disk is really slow
.w:
    mov rcx, [thread]
    mov edx, 100
    call WaitForSingleObject
    test eax, eax
    jz .ended
    cmp qword [fmsg], 0
    je .on
    call fatal_box
.on:
    dec ebx
    jnz .w
    jmp .gone
.ended:
    cmp dword [ready], 0
    je .gone
    call live_close
.gone:
    mov rcx, [hwnd]
    call DestroyWindow
.out:
    add rsp, 32
    pop rbx
    ret

; ---- the chat

; ecx = kind, rdx = zero terminated text
add_note:
    xor r8d, r8d
.n:
    cmp word [rdx+r8*2], 0
    je add_item
    inc r8d
    jmp .n

; ecx = kind, rdx = text, r8d = units
add_item:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rsi, rdx
    mov edi, r8d
    mov ebx, ecx
    cmp dword [nitems], MAXIT
    jb .room
    call forget_half
.room:
    lea rcx, [texts]
    lea edx, [rdi*2]
    mov r8d, 8
    call arena_alloc
    mov edx, [nitems]
    inc dword [nitems]
    imul edx, edx, IT_SIZE
    lea r8, [items]
    add r8, rdx
    mov [r8+IT_KIND], ebx
    mov edx, [nexch]
    mov [r8+IT_EXCH], edx
    mov [r8+IT_TEXT], rax
    mov [r8+IT_LEN], edi
    mov ecx, edi
    mov rdi, rax
    rep movsw
    call redo
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; thousands of messages in one chat: the older half goes off the screen
forget_half:
    push rsi
    push rdi
    lea rdi, [items]
    lea rsi, [items+MAXIT/2*IT_SIZE]
    mov ecx, MAXIT/2 * IT_SIZE / 8
    rep movsq
    mov dword [nitems], MAXIT/2
    mov dword [wrapcol], 0
    pop rdi
    pop rsi
    ret

; the last note, if it was a passing one
drop_temp:
    mov eax, [nitems]
    test eax, eax
    jz .out
    dec eax
    imul ecx, eax, IT_SIZE
    lea rdx, [items]
    cmp dword [rdx+rcx+IT_KIND], I_TEMP
    jne .out
    mov [nitems], eax
    mov dword [wrapcol], 0
.out:
    ret

; ---- where everything goes

; ecx = H_*, edx, r8d = x, y, r9d, r10d = w, h
hit:
    mov eax, [nhits]
    cmp eax, MAXHIT
    jae .full
    inc dword [nhits]
    imul eax, eax, 20
    lea r11, [hits]
    add r11, rax
    mov [r11], ecx
    mov [r11+4], edx
    mov [r11+8], r8d
    mov [r11+12], r9d
    mov [r11+16], r10d
.full:
    ret

layout:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov dword [laid], 1
    mov dword [nhits], 0
    px eax, 28
    px ecx, 640
    cmp [cv_w], ecx
    jge .side
    px eax, 14
.side:
    mov ecx, [cv_w]
    sub ecx, eax
    sub ecx, eax
    px edx, 1160
    cmp ecx, edx
    cmovg ecx, edx
    mov [colw], ecx
    mov eax, [cv_w]
    sub eax, ecx
    sar eax, 1
    mov [colx], eax
    ; bottom up: the status line, the message box, and the chat gets the rest
    px eax, 32
    mov ecx, [cv_h]
    sub ecx, eax
    mov [staty], ecx
    call lay_box
    px ecx, 58
    mov [viewt], ecx
    mov eax, [boxy]
    px edx, 14
    sub eax, edx
    cmp dword [toastn], 0
    je .view
    mov ecx, F_SMALL
    call font
    lea rcx, [toast]
    mov edx, [toastn]
    mov r8d, [colw]
    lea r9, [toastln]
    mov r10d, TOASTLN
    call wrap_text
    mov [toastnl], eax
    imul eax, [lineh+F_SMALL*4]
    px ecx, 8
    add eax, ecx
    neg eax
    add eax, [boxy]
    mov [toasty], eax
    sub eax, ecx
.view:
    mov ecx, [viewt]
    cmp eax, ecx
    cmovl eax, ecx
    mov [viewb], eax

    ; the lines of messages that don't have any yet, all of them if the width changed
    mov eax, [colw]
    cmp eax, [wrapcol]
    je .items
    mov [wrapcol], eax
    mov dword [wrapped], 0
    lea rcx, [wraps]
    call arena_reset
.items:
    px r12d, 24                 ; y
    lea rsi, [items]
    xor ebx, ebx
    mov r13d, r12d              ; y of the last message of mine
.it:
    cmp ebx, [nitems]
    jae .cards
    cmp ebx, [wrapped]
    jb .has
    mov rcx, rsi
    call wrap_item
    inc dword [wrapped]
.has:
    mov eax, [rsi+IT_KIND]
    px ecx, 14
    cmp eax, I_ME
    jne .gap
    px ecx, 26
.gap:
    test ebx, ebx
    jz .first
    add r12d, ecx
.first:
    mov [rsi+IT_Y], r12d
    cmp eax, I_ME
    jne .nme
    mov r13d, r12d
.nme:
    mov ecx, [colx]
    cmp eax, I_MODEL
    jae .x
    mov edx, [colw]
    sub edx, [rsi+IT_W]
    cmp eax, I_ME
    je .right
    sar edx, 1                  ; notes in the middle
.right:
    add ecx, edx
.x:
    mov [rsi+IT_X], ecx
    add r12d, [rsi+IT_H]
    add rsi, IT_SIZE
    inc ebx
    jmp .it
.cards:
    mov [cardsy], r12d
    call cards_shown
    test eax, eax
    jz .sum
    px eax, 20
    add r12d, eax
    mov [cardsy], r12d
    mov ecx, r12d
    call lay_cards
    mov r12d, eax
.sum:
    px eax, 24
    add r12d, eax
    mov [total], r12d
    mov ecx, [viewb]
    sub ecx, [viewt]            ; the view's height
    sub r12d, ecx
    xor eax, eax
    test r12d, r12d
    cmovs r12d, eax
    mov [maxscr], r12d
    ; follow the end of the chat, but keep the question and the tops of its replies
    ; in view
    cmp dword [follow], 0
    je .clamp
    mov [scroll], r12d
    cmp dword [follow], 2
    je .clamp
    mov ebx, ecx
    call cards_shown
    test eax, eax
    jz .clamp
    px eax, 20
    sub r13d, eax
    mov eax, ebx
    cdq
    mov ecx, 3
    idiv ecx
    mov ecx, [cardsy]
    sub ecx, eax
    cmp r13d, ecx
    cmovl r13d, ecx
    cmp r13d, [scroll]
    jge .clamp
    mov [scroll], r13d
.clamp:
    mov eax, [scroll]
    cmp eax, [maxscr]
    cmovg eax, [maxscr]
    xor ecx, ecx
    test eax, eax
    cmovs eax, ecx
    mov [scroll], eax
    cmp eax, [maxscr]
    jne .clicks
    cmp dword [follow], 0
    jne .clicks
    mov dword [follow], 2       ; a bigger window can get there too

.clicks:
    ; what can be clicked
    cmp dword [state], S_PICK
    jne .bar
    xor ebx, ebx
.ch:
    mov ecx, [base]
    add ecx, ebx
    call live_empty
    test eax, eax
    jnz .nohit
    lea ecx, [rbx+1]
    lea rax, [rx]
    mov edx, [rax+rbx*4]
    lea rax, [ry]
    mov r8d, [rax+rbx*4]
    sub r8d, [scroll]
    add r8d, [viewt]
    lea rax, [rw]
    mov r9d, [rax+rbx*4]
    lea rax, [rh]
    mov r10d, [rax+rbx*4]
    call hit
.nohit:
    inc ebx
    cmp ebx, [ncards]
    jb .ch
.bar:
    cmp dword [maxscr], 0
    je .out
    call bar_top
    mov ecx, H_BAR
    mov r8d, eax
    mov r10d, edx
    px r9d, 16
    mov edx, [cv_w]
    sub edx, r9d
    call hit
.out:
    mov eax, [nhits]
    mov [nlaid], eax
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = item. its lines and size
wrap_item:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov rbx, rcx
    mov ecx, F_TEXT
    px r12d, 17                 ; around the text, sideways
    px r13d, 12                 ; and above and below
    px edi, 700
    cmp dword [rbx+IT_KIND], I_ME
    jae .w
    mov ecx, F_SMALL
    xor r12d, r12d
    xor r13d, r13d
    px edi, 620
.w:
    mov esi, ecx
    call font
    ; bubbles don't go all the way across
    mov eax, [colw]
    test r12d, r12d
    jz .full
    imul eax, eax, 82
    xor edx, edx
    mov ecx, 100
    div ecx
.full:
    cmp edi, eax
    cmovg edi, eax
    sub edi, r12d
    sub edi, r12d
    ; at worst a line per unit
    lea rcx, [wraps]
    mov edx, [rbx+IT_LEN]
    lea rdx, [rdx*8+8]
    mov r8d, 8
    call arena_alloc
    mov [rbx+IT_LINES], rax
    mov rcx, [rbx+IT_TEXT]
    mov edx, [rbx+IT_LEN]
    mov r8d, edi
    mov r9, rax
    lea r10d, [rdx+1]
    call wrap_text
    mov [rbx+IT_NL], eax
    lea rcx, [lineh]
    imul eax, [rcx+rsi*4]
    lea eax, [rax+r13*2]
    mov [rbx+IT_H], eax
    lea eax, [rdx+r12*2]
    mov [rbx+IT_W], eax
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; the message box, as high as its text. in the other states its place is a bar with
; buttons, the same height as one line if they fit
lay_box:
    push rbx
    push rsi
    push rdi
    sub rsp, 64
    px eax, 54
    mov [boxh], eax
    mov dword [backw], 0
    call box_shown
    test eax, eax
    jz .bar
    cmp dword [state], S_OWN
    jne .rand
    lea rcx, [s_back]
    lea rdx, [s_esc]
    jmp .in
.rand:
    ; the random question's makes room when I type
    mov rcx, [edit]
    call GetWindowTextLengthW
    test eax, eax
    jnz .edit
    lea rcx, [s_rand]
    lea rax, [s_rand2]
    px edx, 560
    cmp [colw], edx
    cmovl rcx, rax
    mov [rname], rcx
    lea rdx, [s_ctrlr]
.in:
    call button_w
    px ecx, 8
    add eax, ecx
    mov [backw], eax
.edit:
    px eax, 20
    add eax, [colx]
    mov ebx, eax                ; x
    px eax, 80
    mov esi, [colw]
    sub esi, eax                ; width
    sub esi, [backw]
    cmp esi, [ew]
    je .count
    mov [ew], esi
    mov ecx, [eh]
    mov [rsp+40], ecx
    mov [rsp+32], esi
    mov rcx, [edit]
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
    mov dword [rsp+48], 0x16    ; NOMOVE | NOZORDER | NOACTIVATE
    call SetWindowPos
.count:
    mov rcx, [edit]
    mov edx, 0xba               ; EM_GETLINECOUNT
    xor r8d, r8d
    xor r9d, r9d
    call SendMessageW
    mov ecx, 9
    cmp eax, ecx
    cmovg eax, ecx
    ; no more than a third of the window either
    mov edi, eax
    mov eax, [cv_h]
    xor edx, edx
    mov ecx, [texth]
    lea ecx, [rcx+rcx*2]
    div ecx
    mov ecx, 1
    cmp edi, eax
    cmovg edi, eax
    cmp edi, ecx
    cmovl edi, ecx
    imul edi, [texth]
    px eax, 34
    add eax, edi
    cmp eax, [boxh]
    jle .place2
    mov [boxh], eax
.place2:
    call .y
    mov eax, [boxh]
    sub eax, edi
    sar eax, 1
    add eax, [boxy]
    cmp ebx, [ex]
    jne .move
    cmp eax, [ey]
    jne .move
    cmp edi, [eh]
    je .done
.move:
    mov [ex], ebx
    mov [ey], eax
    mov [eh], edi
    mov [rsp+32], esi
    mov [rsp+40], edi
    mov dword [rsp+48], 0x14
    mov rcx, [edit]
    xor edx, edx
    mov r8d, ebx
    mov r9d, eax
    call SetWindowPos
    ; it scrolled to the new line before there was room for it. from the top, then
    ; back to where the cursor is
    mov rcx, [edit]
    mov edx, 0xb6
    xor r8d, r8d
    mov r9, -100000
    call SendMessageW
    mov rcx, [edit]
    mov edx, 0xb7               ; EM_SCROLLCARET
    xor r8d, r8d
    xor r9d, r9d
    call SendMessageW
    jmp .done
.bar:
    ; long names on the buttons, short ones, or two rows of them
    mov dword [rows], 1
    cmp dword [state], S_PICK
    jne .place
    lea rsi, [b_long]
    px edi, 230                 ; for what it says next to them
    call .fits
    jle .names
    lea rsi, [b_short]
    px edi, 130
    call .fits
    jle .names
    inc dword [rows]
    px eax, 42
    add [boxh], eax
.names:
    mov [bnames], rsi
.place:
    call .y
.done:
    add rsp, 64
    pop rdi
    pop rsi
    pop rbx
    ret
.y:
    mov eax, [staty]
    sub eax, [boxh]
    mov [boxy], eax
    ret
.fits:
    sub rsp, 40
    call names_w
    add eax, edi
    cmp eax, [colw]
    lea rsp, [rsp+40]
    ret

; the replies, next to each other if there's room. ecx = y, eax = where they end
lay_cards:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov r12d, ecx
    px r13d, 14                 ; between them
    mov eax, [colw]
    add eax, r13d
    px ecx, 304
    xor edx, edx
    div ecx
    mov esi, eax                ; columns
    mov eax, 1
    cmp esi, eax
    cmovb esi, eax
    cmp rsi, [ncand]
    cmova esi, [ncand]
    lea ecx, [rsi-1]
    imul ecx, r13d
    mov eax, [colw]
    sub eax, ecx
    xor edx, edx
    div esi
    mov [rsp+32], eax           ; each
    px ecx, 36
    sub eax, ecx
    mov r14d, eax               ; for the text
    ; what a cut off one says at the bottom
    mov ecx, F_SMALL
    call font
    lea rcx, [w_cut]
    mov edx, n_cut
    mov r8d, r14d
    lea r9, [cutln]
    mov r10d, 16
    call wrap_text
    mov [cutnl], eax
    mov ecx, F_TEXT
    call font
    xor ebx, ebx
.row:
    mov r15d, ebx               ; first of this row
    xor edi, edi                ; its height
.c:
    mov ecx, ebx
    mov edx, r14d
    call reply_text
    mov r9d, edx                ; is it cut off?
    mov ecx, 3                  ; not a sliver while it's empty
    cmp eax, ecx
    cmovl eax, ecx
    imul eax, [lineh]
    px ecx, 70                  ; the number, and around it all
    add eax, ecx
    test r9d, r9d
    jz .h
    mov ecx, [cutnl]
    imul ecx, [lineh+F_SMALL*4]
    add eax, ecx
    px ecx, 12
    add eax, ecx
.h:
    cmp edi, eax
    cmovl edi, eax
    lea rax, [ry]
    mov [rax+rbx*4], r12d
    mov edx, ebx
    sub edx, r15d
    mov ecx, [rsp+32]
    lea eax, [rcx+r13]
    imul eax, edx
    lea r8, [rx]
    mov r9d, [colx]
    add r9d, eax
    mov [r8+rbx*4], r9d
    inc edx
    cmp edx, esi                ; the last column gets what the division left
    jb .w
    mov ecx, [colw]
    sub ecx, eax
.w:
    lea r8, [rw]
    mov [r8+rbx*4], ecx
    inc ebx
    cmp ebx, [ncards]
    jae .rowend
    mov eax, ebx
    sub eax, r15d
    cmp eax, esi
    jb .c
.rowend:
    lea rax, [rh]
.rh:
    mov [rax+r15*4], edi
    inc r15d
    cmp r15d, ebx
    jb .rh
    add r12d, edi
    cmp ebx, [ncards]
    jae .out
    add r12d, r13d
    jmp .row
.out:
    mov eax, r12d
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ebx = a card. eax = the slot it shows, edx = 1 if that's cut off, -1 if the helper still
; has to write it. what's in there then is from some other time
card_slot:
    mov eax, [base]
    add eax, ebx
    mov edx, -1
    cmp dword [helping], 0
    je .there
    cmp ebx, [wcur]
    jae .got
.there:
    lea rdx, [ccut]
    mov edx, [rdx+rax*4]
.got:
    ret

; ecx = which reply, edx = width. gets its text up to date, eax = lines, edx = is it cut
; off? what's there can end in half a character while it's still being written
reply_text:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 32
    mov ebx, ecx
    mov edi, edx
    call card_slot
    mov r12d, eax
    mov r13d, edx
    test edx, edx
    jns .there
    xor r13d, r13d
    lea rax, [rnl]
    mov [rax+rbx*4], r13d
    lea rax, [rseen]
    mov qword [rax+rbx*8], -1
    jmp .done
.there:
    lea rax, [clen]
    mov rsi, [rax+r12*8]
    lea rax, [rseen]
    cmp [rax+rbx*8], rsi
    jne .new
    lea rax, [rwide]
    cmp [rax+rbx*4], edx
    je .done
.new:
    lea rax, [rseen]
    mov [rax+rbx*8], rsi
    lea rax, [rwide]
    mov [rax+rbx*4], edi
    imul rcx, r12, REPMAX
    add rcx, [cbuf]
    mov edx, CARDTXT
    cmp rsi, rdx
    cmovb rdx, rsi
    add rdx, rcx
    push rcx
    sub rsp, 40
    call whole
    add rsp, 40
    pop rcx
    mov rdx, rax
    sub rdx, rcx
    lea rax, [rtext]
    mov r8, [rax+rbx*8]
    mov rsi, r8
    mov r9d, CARDTXT
    call to_wide
    lea rcx, [runits]
    mov [rcx+rbx*4], eax
    mov rcx, rsi
    mov edx, eax
    mov r8d, edi
    lea rax, [rlines]
    mov r9, [rax+rbx*8]
    mov r10d, CARDLN
    call wrap_text
    lea rcx, [rnl]
    mov [rcx+rbx*4], eax
.done:
    lea rcx, [rnl]
    mov eax, [rcx+rbx*4]
    mov edx, r13d
    add rsp, 32
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- painting it

render:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov dword [stale], 0
    cmp dword [laid], 0
    jne .laid
    call layout
.laid:
    mov eax, [nlaid]
    mov [nhits], eax
    xor ecx, ecx
    xor edx, edx
    mov r8d, [cv_w]
    mov r9d, [cv_h]
    xor r10d, r10d
    mov eax, BG
    call box
    mov eax, [viewt]
    mov [clip_t], eax
    mov eax, [viewb]
    mov [clip_b], eax
    cmp dword [nitems], 0
    jne .items
    call draw_start
    jmp .around
.items:
    lea rsi, [items]
    mov ebx, [nitems]
.it:
    mov rcx, rsi
    call draw_item
    add rsi, IT_SIZE
    dec ebx
    jnz .it
    call cards_shown
    test eax, eax
    jz .around
    xor ebx, ebx
.c:
    mov ecx, ebx
    call draw_card
    inc ebx
    cmp ebx, [ncards]
    jb .c
.around:
    ; there's more below: it fades out instead of just stopping. the top doesn't need
    ; it, that has a line
    px edx, 28
    mov eax, [maxscr]
    sub eax, [scroll]
    cmp edx, eax
    cmovg edx, eax
    test edx, edx
    jz .over
    mov ecx, [viewb]
    sub ecx, edx
    mov eax, BG
    call fade
.over:
    ; these cover whatever of the chat sticks out
    call draw_top
    call draw_bar
    call draw_box
    call draw_status
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; an empty chat
draw_start:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    ; the title
    lea rdi, [wbuf]
    cmp dword [state], S_LOAD
    je .loading
    wput "Say something to Mnemonic"
    jmp .title
.loading:
    wput "Loading "
    lea rdx, [wmodel]
    call wwide
.title:
    mov word [rdi], 0
    mov ecx, F_BIG
    call font
    mov ebx, [viewt]
    add ebx, [viewb]
    sar ebx, 1
    px eax, 70
    sub ebx, eax                ; y
    mov ecx, [colx]
    mov edx, ebx
    mov r8d, [colw]
    mov r9d, [lineh+F_BIG*4]
    lea r10, [wbuf]
    mov r11d, DT_CENTER
    mov eax, TEXT
    call label
    px eax, 48
    add ebx, eax
    lea rdi, [wbuf]
    cmp qword [ncand], 1
    je .one
    wput "Every message gets "
    mov rdx, [ncand]
    call wdec
    wput " replies. Keep the best one with 1-"
    mov rdx, [ncand]
    call wdec
    wput " or a click, or press 0 if none of them is any good. "
    jmp .where
.one:
    wput "Keep the reply with 1 or a click, or press 0 if it's no good. "
.where:
    cmp qword [help_name], 0
    je .self
    wput "H has "
    lea rdx, [whelp]
    call wwide
    wput " write some, W is for writing it yourself. "
    jmp .saved
.self:
    wput "W is for writing it yourself. "
.saved:
    wput "Ctrl+R starts a new chat with a random question. What you keep is saved to "
    lea rdx, [wout]
    call wwide
    wput " right away."
    mov ecx, F_TEXT
    call font
    lea rcx, [wbuf]
    mov rdx, rdi
    sub rdx, rcx
    shr edx, 1
    mov r8d, [colw]
    px eax, 520
    cmp r8d, eax
    cmovg r8d, eax
    lea r9, [wbuf2]
    mov r10d, 64
    call wrap_text
    mov esi, eax
    mov rcx, [cv_dc]
    mov edx, 6                  ; TA_CENTER
    call SetTextAlign
    lea rcx, [wbuf]
    lea rdx, [wbuf2]
    mov r8d, esi
    mov r9d, [cv_w]
    shr r9d, 1
    mov r10d, ebx
    mov eax, DIM
    call draw_lines
    mov rcx, [cv_dc]
    xor edx, edx
    call SetTextAlign
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; rcx = item
draw_item:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov esi, [rbx+IT_Y]
    sub esi, [scroll]
    add esi, [viewt]
    cmp esi, [viewb]
    jge .out
    mov eax, esi
    add eax, [rbx+IT_H]
    cmp eax, [viewt]
    jle .out
    mov edi, TEXT
    mov eax, [rbx+IT_EXCH]
    cmp eax, [gone]
    jae .seen
    mov edi, FAINT
.seen:
    mov eax, [rbx+IT_KIND]
    cmp eax, I_ME
    je .me
    ja .model
    ; a note, no bubble
    mov ecx, F_SMALL
    call font
    mov rcx, [cv_dc]
    mov edx, 6
    call SetTextAlign
    mov rcx, [rbx+IT_TEXT]
    mov rdx, [rbx+IT_LINES]
    mov r8d, [rbx+IT_NL]
    mov r9d, [cv_w]
    shr r9d, 1
    mov r10d, esi
    mov eax, DIM
    call draw_lines
    mov rcx, [cv_dc]
    xor edx, edx
    call SetTextAlign
    jmp .out
.me:
    mov eax, MINE
    cmp edi, TEXT
    je .bubble
.model:
    mov r11d, CARD
    cmp dword [rbx+IT_KIND], I_HELP
    jb .plain
    mov r11d, HELPLN            ; not the small model's
    je .plain
    mov r11d, OWNLN
.plain:
    mov eax, CARD
    jmp .framed
.bubble:
    mov r11d, eax
.framed:
    mov ecx, [rbx+IT_X]
    mov edx, esi
    mov r8d, [rbx+IT_W]
    mov r9d, [rbx+IT_H]
    px r10d, 14
    call frame
    mov ecx, F_TEXT
    call font
    mov rcx, [rbx+IT_TEXT]
    mov rdx, [rbx+IT_LINES]
    mov r8d, [rbx+IT_NL]
    px r9d, 17
    add r9d, [rbx+IT_X]
    px r10d, 12
    add r10d, esi
    mov eax, edi
    call draw_lines
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ecx = which reply
draw_card:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 48
    mov ebx, ecx
    lea rax, [ry]
    mov edi, [rax+rbx*4]
    sub edi, [scroll]
    add edi, [viewt]            ; y
    cmp edi, [viewb]
    jge .out
    lea rax, [rh]
    mov eax, [rax+rbx*4]
    add eax, edi
    cmp eax, [viewt]
    jle .out
    lea rax, [rx]
    mov esi, [rax+rbx*4]        ; x
    mov eax, ACC
    mov ecx, HELP
    cmp dword [base], 0
    cmovne eax, ecx
    mov [rsp+40], eax           ; what stands out in it
    ; r12 = 0 still to come, 1 being written, 2 done, 3 done and under the mouse. an empty
    ; one never gets to 3, there's nothing to click
    mov r12d, 2
    cmp dword [state], S_GEN
    jne .hot
    cmp dword [lockstep], 0
    je .turns
    cmp dword [helping], 0
    jne .turns
    mov r12d, [reading]         ; all at once
    xor r12d, 1
    lea rax, [rdone]
    add r12d, [rax+rbx*4]
    jmp .st
.turns:
    cmp ebx, [wcur]
    jb .st
    mov r12d, 0
    ja .st
    cmp dword [reading], 0
    jne .st
    inc r12d
    jmp .st
.hot:
    lea eax, [rbx+1]
    cmp eax, [hot]
    jne .st
    inc r12d
.st:
    mov ecx, esi
    mov edx, edi
    lea rax, [rw]
    mov r8d, [rax+rbx*4]
    mov r15d, r8d
    lea rax, [rh]
    mov r9d, [rax+rbx*4]
    px r10d, 14
    mov eax, CARD
    mov r11d, LINE
    mov ecx, HELPLN
    cmp dword [base], 0
    cmovne r11d, ecx
    mov ecx, esi
    cmp r12d, 3
    jne .frame
    mov eax, CARDH
    mov r11d, [rsp+40]
.frame:
    call frame
    px r13d, 18                 ; inside it
    add esi, r13d
    px eax, 16
    add edi, eax
    ; the number
    mov eax, BTN
    mov r14d, TEXT
    cmp dword [base], 0
    je .num
    mov eax, HELPBG
    mov r14d, HELP
.num:
    cmp r12d, 2
    jb .faint
    je .badge
    mov eax, [rsp+40]
    mov r14d, BG
    jmp .badge
.faint:
    cmp r12d, 1
    je .badge
    mov r14d, FAINT
.badge:
    mov ecx, esi
    mov edx, edi
    px r8d, 26
    mov r9d, r8d
    px r10d, 8
    call box
    mov ecx, F_BOLD
    call font
    lea eax, [rbx+'1']
    mov [rsp+32], eax
    mov ecx, esi
    mov edx, edi
    px r8d, 26
    mov r9d, r8d
    lea r10, [rsp+32]
    mov r11d, DT_CENTER
    mov eax, r14d
    call label
    mov ecx, F_SMALL
    call font
    sub r15d, r13d
    sub r15d, r13d              ; width of the inside
    cmp dword [base], 0
    je .right
    ; the helper's name
    px ecx, 36
    px eax, 80                  ; for what's on the right
    mov r8d, r15d
    sub r8d, ecx
    sub r8d, eax
    add ecx, esi
    mov edx, edi
    px r9d, 26
    lea r10, [whelp]
    mov r11d, DT_LEFT
    mov eax, HELP
    call label
.right:
    ; and on the other side, how it's going
    call card_slot
    test edx, edx
    jg .cut
    push rdi
    lea rdi, [wbuf]
    mov eax, r12d
    cmp eax, 1
    ja .toks
    je .writing
    wput "waiting"
    jmp .say
.writing:
    wput "writing"
    jmp .say
.toks:
    call card_slot
    lea rdx, [cntok]
    mov rdx, [rdx+rax*8]
    push rdx
    sub rsp, 32
    call wdec
    add rsp, 32
    pop rdx
    wput " token"
    cmp rdx, 1
    je .say
    wput "s"
.say:
    mov word [rdi], 0
    pop rdi
    mov ecx, esi
    mov edx, edi
    mov r8d, r15d
    px r9d, 26
    lea r10, [wbuf]
    mov r11d, DT_RIGHT
    mov eax, FAINT
    cmp r12d, 1
    cmove eax, [rsp+40]
    call label
    jmp .text
.cut:
    wstr rcx, "cut off"
    call text_w
    px ecx, 20
    add eax, ecx
    mov r14d, eax
    mov ecx, esi
    add ecx, r15d
    sub ecx, r14d
    px edx, 1
    add edx, edi
    mov r8d, r14d
    px r9d, 24
    px r10d, 12
    mov eax, WARNBG
    call box
    mov ecx, esi
    add ecx, r15d
    sub ecx, r14d
    px edx, 1
    add edx, edi
    mov r8d, r14d
    px r9d, 24
    wstr r10, "cut off"
    mov r11d, DT_CENTER
    mov eax, WARN
    call label
.text:
    px eax, 37
    add edi, eax
    mov ecx, F_TEXT
    call font
    test r12d, r12d
    jz .out
    lea rax, [rnl]
    mov r14d, [rax+rbx*4]
    cmp r12d, 1
    je .some
    mov ecx, [base]
    add ecx, ebx
    call live_empty
    test eax, eax
    jz .some
    xor r14d, r14d
.some:
    lea rax, [rtext]
    mov rcx, [rax+rbx*8]
    lea rax, [rlines]
    mov rdx, [rax+rbx*8]
    test r14d, r14d
    jnz .lines
    cmp r12d, 1
    je .caret
    wstr r10, "(empty)"
    mov ecx, esi
    mov edx, edi
    mov r8d, r15d
    mov r9d, [lineh]
    mov r11d, DT_LEFT
    mov eax, FAINT
    call label
    jmp .note
.lines:
    mov r8d, r14d
    mov r9d, esi
    mov r10d, edi
    mov eax, TEXT
    call draw_lines
.caret:
    cmp r12d, 1
    jne .note
    call .cursor
    jmp .out
.note:
    call card_slot
    test edx, edx
    jle .out
    mov ecx, F_SMALL
    call font
    lea rcx, [w_cut]
    lea rdx, [cutln]
    mov r8d, [cutnl]
    mov r9d, esi
    mov eax, r14d
    imul eax, [lineh]
    px r10d, 12
    add r10d, eax
    add r10d, edi
    mov eax, WARN
    call draw_lines
.out:
    add rsp, 48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret
; a bar after the last word
.cursor:
    mov eax, [rsp+48]
    sub rsp, 56
    mov [rsp+48], eax
    xor r9d, r9d
    mov dword [rsp+40], 0
    test r14d, r14d
    jz .at
    lea rax, [rlines]
    mov rax, [rax+rbx*8]
    lea rax, [rax+r14*8-8]
    mov r8d, [rax+4]
    test r8d, r8d
    jz .at
    mov edx, [rax]
    lea rax, [rtext]
    mov rax, [rax+rbx*8]
    lea rdx, [rax+rdx*2]
    mov rcx, [cv_dc]
    lea r9, [rsp+40]
    call GetTextExtentPoint32W
.at:
    px ecx, 3
    add ecx, esi
    add ecx, [rsp+40]
    lea eax, [r14-1]
    test r14d, r14d
    jnz .l
    xor eax, eax
.l:
    imul eax, [lineh]
    px edx, 3
    add edx, eax
    add edx, edi
    ; not over the edge of the view
    px r9d, 16
    mov eax, edx
    add eax, r9d
    cmp eax, [viewb]
    jg .skip
    cmp edx, [viewt]
    jl .skip
    px r8d, 2
    xor r10d, r10d
    mov eax, [rsp+48]
    call box
.skip:
    add rsp, 56
    ret

; ecx = H_*, edx, r8d = x, y, r9d, r10d = w, h, r11 = what it says, rax = the key for
; it, or 0
button:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    mov ebx, ecx
    mov esi, edx
    mov edi, r8d
    mov r12d, r9d
    mov r13d, r10d
    mov r14, r11
    mov r15, rax
    call hit
    mov ecx, esi
    mov edx, edi
    mov r8d, r12d
    mov r9d, r13d
    px r10d, 9
    mov eax, BTN
    mov r11d, LINE
    cmp ebx, [hot]
    jne .b
    mov eax, BTNH
    mov r11d, LINEH
    cmp ebx, [down]
    jne .b
    mov eax, BTN
.b:
    call frame
    mov ecx, F_SMALL
    call font
    px ebx, 14
    lea ecx, [rsi+rbx]
    mov edx, edi
    lea r8d, [r12+4]
    sub r8d, ebx
    sub r8d, ebx
    mov r9d, r13d
    mov r10, r14
    mov r11d, DT_LEFT
    mov eax, TEXT
    call label
    test r15, r15
    jz .out
    lea ecx, [rsi+rbx]
    mov edx, edi
    mov r8d, r12d
    sub r8d, ebx
    sub r8d, ebx
    mov r9d, r13d
    mov r10, r15
    mov r11d, DT_RIGHT
    mov eax, DIM
    call label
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

; how wide that has to be. rcx = what it says, rdx = the key
button_w:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    mov rsi, rdx
    mov ecx, F_SMALL
    call font
    mov rcx, rbx
    call text_w
    px edi, 28
    add edi, eax
    test rsi, rsi
    jz .out
    mov rcx, rsi
    call text_w
    px ecx, 12
    add edi, ecx
    add edi, eax
.out:
    mov eax, edi
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

draw_top:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    xor ecx, ecx
    xor edx, edx
    mov r8d, [cv_w]
    mov r9d, [viewt]
    xor r10d, r10d
    mov eax, BG
    call box
    xor ecx, ecx
    px r9d, 1
    mov edx, [viewt]
    sub edx, r9d
    mov r8d, [cv_w]
    xor r10d, r10d
    mov eax, LINE
    call box
    mov ecx, F_BOLD
    call font
    mov ecx, [colx]
    xor edx, edx
    mov r8d, [colw]
    shr r8d, 1
    mov r9d, [viewt]
    wstr r10, "Pick the best reply"
    mov r11d, DT_LEFT
    mov eax, TEXT
    call label
    wstr rcx, "New chat"
    wstr rdx, "Ctrl+N"
    call button_w
    mov r9d, eax
    mov ecx, H_NEW
    mov edx, [colx]
    add edx, [colw]
    sub edx, eax
    px r10d, 34
    mov r8d, [viewt]
    sub r8d, r10d
    sar r8d, 1
    wstr r11, "New chat"
    wstr rax, "Ctrl+N"
    call button
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

draw_bar:
    sub rsp, 40
    cmp dword [maxscr], 0
    je .out
    call bar_top
    mov r9d, edx
    mov edx, eax
    px r8d, 6
    px eax, 4
    mov ecx, [cv_w]
    sub ecx, r8d
    sub ecx, eax
    px r10d, 3
    mov eax, LINE
    cmp dword [hot], H_BAR
    je .lit
    cmp dword [down], H_BAR
    jne .b
.lit:
    mov eax, LINEH
.b:
    call box
.out:
    add rsp, 40
    ret

; the bottom: the message box, or what to do instead of typing
draw_box:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 32
    xor ecx, ecx
    mov edx, [viewb]
    mov r8d, [cv_w]
    mov r9d, [cv_h]
    sub r9d, edx
    xor r10d, r10d
    mov eax, BG
    call box
    cmp dword [toastn], 0
    je .frame
    mov ecx, F_SMALL
    call font
    mov rcx, [cv_dc]
    mov edx, 6
    call SetTextAlign
    mov eax, [cv_h]             ; it's below the chat
    mov [clip_b], eax
    lea rcx, [toast]
    lea rdx, [toastln]
    mov r8d, [toastnl]
    mov r9d, [cv_w]
    shr r9d, 1
    mov r10d, [toasty]
    mov eax, WARN
    call draw_lines
    mov rcx, [cv_dc]
    xor edx, edx
    call SetTextAlign
.frame:
    mov ecx, [colx]
    mov edx, [boxy]
    mov r8d, [colw]
    mov r9d, [boxh]
    px r10d, 14
    mov eax, CARD
    mov r11d, ACC
    cmp dword [state], S_OWN
    je .f
    mov r11d, LINE
    cmp dword [efocus], 0
    je .f
    mov r11d, LINEH
.f:
    call frame
    call box_shown
    test eax, eax
    jz .bar
    ; an arrow to send it with the mouse
    px r9d, 34
    mov esi, r9d
    px eax, 10
    mov ebx, [colx]
    add ebx, [colw]
    sub ebx, eax
    sub ebx, esi                ; x
    mov edi, [boxy]
    add edi, [boxh]
    sub edi, eax
    sub edi, esi                ; y
    mov ecx, H_SEND
    mov edx, ebx
    mov r8d, edi
    mov r10d, esi
    call hit
    mov rcx, [edit]
    call GetWindowTextLengthW
    mov r12d, BTN
    mov r13d, FAINT
    test eax, eax
    jz .arrow
    mov r12d, ACC
    mov r13d, BG
.arrow:
    mov ecx, ebx
    mov edx, edi
    mov r8d, esi
    mov r9d, esi
    px r10d, 10
    mov eax, r12d
    call box
    mov ecx, F_ICON
    call font
    mov ecx, ebx
    mov edx, edi
    mov r8d, esi
    mov r9d, esi
    lea r10, [i_send]
    lea rax, [i_save]
    cmp dword [state], S_OWN
    cmove r10, rax
    mov r11d, DT_CENTER
    mov eax, r13d
    call label
    mov r9d, [backw]
    test r9d, r9d
    jz .out
    px eax, 8
    sub r9d, eax
    mov edx, ebx
    sub edx, [backw]
    mov r8d, edi
    mov r10d, esi
    mov ecx, H_BACK
    lea r11, [s_back]
    lea rax, [s_esc]
    cmp dword [state], S_OWN
    je .inbox
    mov ecx, H_RAND
    mov r11, [rname]
    lea rax, [s_ctrlr]
.inbox:
    call button
    jmp .out
.bar:
    px eax, 54
    mov r14d, [boxy]
    add r14d, [boxh]
    sub r14d, eax               ; the lowest row
    call .right
    cmp dword [state], S_PICK
    je .choose
    mov ecx, H_STOP
    wstr r11, "Stop"
    lea rax, [s_esc]
    call .button
    lea rdi, [wbuf]
    cmp dword [helping], 0
    jne .helper
    cmp dword [stopping], 0
    jne .stopping
    cmp dword [reading], 0
    jne .reading
    cmp dword [lockstep], 0
    je .inturn
    wput "Writing all "
    mov rdx, [ncand]
    call wdec
    wput " replies"
    jmp .tries
.inturn:
    wput "Writing reply "
    mov edx, [wcur]
    inc edx
    call wdec
    wput " of "
    mov rdx, [ncand]
    call wdec
.tries:
    cmp dword [tries], 0
    je .say
    wput ", second try"
    jmp .say
.stopping:
    wput "Stopping"
    jmp .say
.reading:
    wput "Reading your message"
    jmp .say
.helper:
    lea rdx, [whelp]
    call wwide
    wput " is writing reply "
    call .which
    call .there
    jle .say
    lea rdi, [wbuf]
    wput "Reply "
    call .which
    jmp .say
.choose:
    mov rsi, [bnames]
    mov r13d, [ncards]
    mov r11, [rsi]
    cmp r13d, 1
    cmove r11, [rsi+24]
    mov ecx, H_NONE
    wstr rax, "0"
    call .button
    cmp qword [help_name], 0
    je .mine
    mov ecx, H_HELP
    mov r11, [rsi+8]
    wstr rax, "H"
    call .button
.mine:
    mov ecx, H_WRITE
    mov r11, [rsi+16]
    wstr rax, "W"
    call .button
    cmp dword [rows], 1
    je .last
    mov r14d, [boxy]
    call .right
.last:
    mov ecx, H_RAND
    mov r11, [rsi+32]
    lea rax, [s_ctrlr]
    call .button
    call zero
    mov r12d, eax
    ; is there anything to keep?
    xor r15d, r15d
.any:
    mov ecx, [base]
    add ecx, r15d
    call live_empty
    test eax, eax
    jz .some
    inc r15d
    cmp r15d, r13d
    jb .any
.some:
    xor esi, esi                ; how short, 0 to 2
.words:
    lea rdi, [wbuf]
    cmp r15d, r13d
    jb .press
    wput "Nothing to keep"
    cmp esi, 1
    jb .zero
    je .shorter
    jmp .fits
.press:
    wput "Press 1"
    cmp r13d, 1
    je .click
    wput "-"
    mov edx, r13d
    call wdec
.click:
    cmp esi, 2
    je .fits
    wput " or click"
    test esi, esi
    jnz .shorter
    cmp r13d, 1
    je .one
    wput " to keep the best one"
    jmp .zero
.one:
    wput " to keep it"
.zero:
    cmp r12d, 1
    jb .fits
    je .asks
    wput ". 0 drops the message"
    jmp .fits
.asks:
    wput ". 0 asks the helper now"
    jmp .fits
.shorter:
    cmp r12d, 1
    jb .fits
    je .asks2
    wput ". 0 drops it"
    jmp .fits
.asks2:
    wput ". 0 asks the helper"
.fits:
    call .there
    jle .say
    inc esi
    cmp esi, 2
    jbe .words
.say:
    mov word [rdi], 0
    mov ecx, F_TEXT
    call font
    px ecx, 20
    add ecx, [colx]
    mov edx, [boxy]
    mov r8d, ebx                ; up to the buttons
    sub r8d, ecx
    px eax, 12
    sub r8d, eax
    px r9d, 54
    lea r10, [wbuf]
    mov r11d, DT_LEFT
    mov eax, DIM
    call label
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
; ebx = where the buttons of a row start, they go to the left from there
.right:
    mov ebx, [colx]
    add ebx, [colw]
    px eax, 10
    sub ebx, eax
    ret
; which reply the helper is at, at rdi
.which:
    sub rsp, 40
    mov edx, [wcur]
    inc edx
    call wdec
    wput " of "
    mov rdx, [ncand]
    call wdec
    wput ", "
    mov rcx, [t_round]
    call time_since
    cvttsd2si rdx, xmm0
    call wdec
    wput " of "
    mov edx, PATIENCE
    call wdec
    wput " s"
    add rsp, 40
    ret
; does what's in wbuf up to rdi go next to the buttons? jle = yes
.there:
    sub rsp, 40
    mov word [rdi], 0
    mov ecx, F_TEXT
    call font
    lea rcx, [wbuf]
    call text_w
    px ecx, 32
    add eax, ecx
    add eax, [colx]
    cmp eax, ebx
    lea rsp, [rsp+40]
    ret
; ecx = H_*, r11 = what it says, rax = the key. ends at ebx, in the row at r14d, and moves
; ebx along
.button:
    push rsi
    push rdi
    push r12
    sub rsp, 32
    mov esi, ecx
    mov rdi, r11
    mov r12, rax
    mov rcx, r11
    mov rdx, rax
    call button_w
    sub ebx, eax
    mov r9d, eax
    mov ecx, esi
    mov edx, ebx
    px r10d, 34
    px r8d, 54
    sub r8d, r10d
    sar r8d, 1
    add r8d, r14d
    mov r11, rdi
    mov rax, r12
    call button
    px eax, 8
    sub ebx, eax
    add rsp, 32
    pop r12
    pop rdi
    pop rsi
    ret

; rsi = b_long or b_short. eax = how much room the buttons take, all in a row
names_w:
    push rdi
    sub rsp, 32
    mov rcx, [rsi]
    wstr rdx, "0"
    call button_w
    mov edi, eax
    mov rcx, [rsi+16]
    wstr rdx, "W"
    call button_w
    add edi, eax
    mov rcx, [rsi+32]
    lea rdx, [s_ctrlr]
    call button_w
    add edi, eax
    cmp qword [help_name], 0
    je .two
    mov rcx, [rsi+8]
    wstr rdx, "H"
    call button_w
    add edi, eax
.two:
    mov eax, edi
    add rsp, 32
    pop rdi
    ret

section .rdata
align 2, db 0
i_send   dw 0xe74a, 0           ; an arrow up
i_save   dw 0xe73e, 0           ; a check mark
s_none   dw __utf16__("None of these"), 0
s_not    dw __utf16__("Not this one"), 0
s_help   dw __utf16__("Ask the helper"), 0
s_write  dw __utf16__("Write it myself"), 0
s_none2  dw __utf16__("None"), 0
s_help2  dw __utf16__("Helper"), 0
s_write2 dw __utf16__("Write"), 0
s_no     dw __utf16__("No"), 0
s_rand   dw __utf16__("Random question"), 0
s_rand2  dw __utf16__("Random"), 0
s_back   dw __utf16__("Back"), 0
s_esc    dw __utf16__("Esc"), 0
s_ctrlr  dw __utf16__("Ctrl+R"), 0
align 8                         ; (the fourth one's instead of the first with only one reply)
b_long   dq s_none, s_help, s_write, s_not, s_rand
b_short  dq s_none2, s_help2, s_write2, s_no, s_rand2
section .text

; what's loaded, where it goes, and how it's going
draw_status:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov ecx, F_SMALL
    call font
    lea rdi, [wbuf]
    mov rdx, [kept]
    call wdec
    wput " kept"
    mov rax, [kept]
    cmp rax, [written]
    je .rej
    wput " ("
    mov rdx, [written]
    call wdec
    wput " saved)"
.rej:
    wput "  ·  "
    mov rdx, [rejected]
    call wdec
    wput " rejected"
    cmp dword [state], S_GEN
    jne .right
    cmp qword [speed], 0
    je .right
    wput "  ·  "
    lea rcx, [nbuf]
    movsd xmm1, [speed]
    mov r8d, 1
    call fmt_fixed
    mov byte [rax], 0
    lea rdx, [nbuf]
    call wascii
    wput " tok/s"
.right:
    mov word [rdi], 0
    lea rcx, [wbuf]
    call text_w
    mov ebx, eax
    mov ecx, [colx]
    add ecx, [colw]
    sub ecx, ebx
    px eax, 4                   ; the ends line up with the text above, not the boxes
    sub ecx, eax
    mov edx, [staty]
    lea r8d, [rbx+4]
    px r9d, 30
    lea r10, [wbuf]
    mov r11d, DT_LEFT
    mov eax, DIM
    call label
    lea rdi, [wbuf]
    lea rdx, [wmodel]
    call wwide
    wput "  ·  "
    lea rdx, [wout]
    call wwide
    mov word [rdi], 0
    px esi, 4
    mov ecx, [colx]
    add ecx, esi
    mov edx, [staty]
    mov r8d, [colw]
    sub r8d, ebx
    px eax, 32
    sub r8d, eax
    px r9d, 30
    lea r10, [wbuf]
    mov r11d, DT_LEFT
    mov eax, FAINT
    call label
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; ---- script=: the window stays hidden and a text file does the typing. a line is a
; message or, when there are replies, the key to press, so what's written for
; pick chat works here too. h and w are keys as well then, and after a w the next line is
; my own reply. lines with a ! are for looking at it:
;   !shot x.bmp       a picture of the window
;   !size w h, !dpi n
;   !type text        in the message box without sending it, \n is a new line
;   !hover n, !click n    the mouse on reply n, or on H_*
;   !wheel n          120 = a notch up
;   !key n, !ctrl n   a virtual key, the second one with ctrl
;   !enter            enter in the message box, for what !type put there
;   !wait ms          the button by the message box takes a moment before it works
;   !quit             closes the window
;   !when n !...      any of these once the next replies are n tokens along, or n of the
;                     helper's are done
; at the end it quits

; ready for the next line
stepped:
    cmp qword [script], 0
    je .no
    bts dword [stepping], 0
    jc .no
    mov ecx, M_STEP
    xor edx, edx
    jmp tell
.no:
    ret

step:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov dword [stepping], 0
    cmp dword [closing], 0
    jne .out
    cmp dword [state], S_GEN    ; not now, it gets here again when that's done
    je .out
    cmp dword [state], S_SAVE
    je .out
    mov rsi, [script]
    mov cl, 13                  ; a message can start with spaces, a key can't
    mov al, ' '
    cmp dword [state], S_PICK
    cmove ecx, eax
.skip:
    mov al, [rsi]
    test al, al
    jz .end
    inc rsi
    cmp al, cl
    jbe .skip
    dec rsi
    mov rbx, rsi                ; the line
    cmp dword [state], S_LOAD
    jne .eol
    cmp byte [rbx], '!'         ; there's no one to talk to yet
    jne .out
.eol:
    mov al, [rsi]
    test al, al
    jz .last
    inc rsi
    cmp al, 10
    jne .eol
    mov byte [rsi-1], 0
    cmp byte [rsi-2], 13
    jne .last
    mov byte [rsi-2], 0
.last:
    mov [script], rsi
    cmp byte [rbx], '!'
    je .cmd
    cmp dword [state], S_PICK
    je .key
    mov rcx, rbx
    call type
    mov rcx, [edit]
    mov edx, 0x100
    mov r8d, 13
    xor r9d, r9d
    call SendMessageW
    cmp dword [state], S_IDLE   ; nothing came of it (/reset)
    je .on
    cmp dword [state], S_OWN    ; or it was too long
    jne .out
.on:
    call stepped
    jmp .out
.key:
    cmp byte [rbx], '0'
    jne .press
    mov ecx, H_NONE
    call early
    test eax, eax
    jz .press
    mov ecx, MOMENT + 50        ; the clock it goes by is 16 ms coarse
    call Sleep
.press:
    movzx r8d, byte [rbx]
    mov rcx, [hwnd]
    mov edx, 0x102
    xor r9d, r9d
    call SendMessageW
    cmp dword [state], S_PICK
    je .on
    cmp dword [state], S_OWN
    je .on
    jmp .out
.cmd:
    lea rcx, [rbx+1]
    call command
    call stepped
    jmp .out
.end:
    mov rcx, [hwnd]
    mov edx, 0x10
    xor r8d, r8d
    xor r9d, r9d
    call PostMessageW
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret

; the ones that waited for this many tokens
whens:
    push rbx
    push rsi
    sub rsp, 40
    mov esi, [wcur]
    cmp dword [helping], 0
    jne .n
    call count
    mov esi, eax
.n:
    xor ebx, ebx
.w:
    cmp ebx, [nwhen]
    jae .out
    lea rax, [when_n]
    cmp [rax+rbx*8], rsi
    ja .next
    lea rax, [when_do]
    xor ecx, ecx
    xchg rcx, [rax+rbx*8]
    test rcx, rcx
    jz .next
    call command
.next:
    inc ebx
    jmp .w
.out:
    add rsp, 40
    pop rsi
    pop rbx
    ret

; rcx = utf-8 text for the message box
type:
    sub rsp, 56
    mov r8, rcx
    mov ecx, 65001
    xor edx, edx
    mov r9d, -1
    lea rax, [wbuf]
    mov [rsp+32], rax
    mov qword [rsp+40], EDITMAX * 2
    call MultiByteToWideChar
    mov rcx, [edit]
    lea rdx, [wbuf]
    call SetWindowTextW
    mov dword [toastn], 0       ; (a multiline box doesn't tell about this one)
    call redo
    add rsp, 56
    ret

; rcx = what comes after the !
command:
    push rbx
    push rsi
    push rdi
    sub rsp, 32
    mov rbx, rcx
    ; the argument
    mov rsi, rcx
.a:
    mov al, [rsi]
    test al, al
    jz .got
    inc rsi
    cmp al, ' '
    jne .a
.got:
    mov eax, [rbx]
    cmp eax, 'shot'
    je .shot
    cmp eax, 'size'
    je .size
    cmp eax, 'type'
    je .type
    cmp eax, 'when'
    je .when
    cmp eax, 'hove'
    je .hover
    cmp eax, 'clic'
    je .click
    cmp eax, 'whee'
    je .wheel
    cmp eax, 'wait'
    je .wait
    cmp eax, 'quit'
    je .quit
    cmp eax, 'ente'
    je .enter
    cmp eax, 'ctrl'
    je .ctrl
    and eax, 0xffffff
    cmp eax, 'dpi'
    je .dpi
    cmp eax, 'key'
    je .key
    say "what's this? !"
    mov rcx, rbx
    call print_z
    say 13, 10
    jmp .out
.shot:
    mov rcx, rsi
    call shot
    jmp .out
.quit:
    mov rcx, [hwnd]
    mov edx, 0x10
    xor r8d, r8d
    xor r9d, r9d
    call PostMessageW
    jmp .out
.size:
    mov rcx, rsi
    call parse_int
    mov rdi, rax
    lea rcx, [rdx+1]
    call parse_int
    mov ecx, edi
    mov edx, eax
    call resized
    jmp .out
.dpi:
    mov rcx, rsi
    call parse_int
    mov ecx, eax
    call new_dpi
    jmp .out
.type:
    mov rcx, rsi                ; \n -> \r\n, that's as long
.nl:
    mov al, [rsi]
    inc rsi
    test al, al
    jz .typed
    cmp word [rsi-1], '\n'
    jne .nl
    mov word [rsi-1], 13 | 10 << 8
    jmp .nl
.typed:
    call type
    jmp .out
.wait:
    mov rcx, rsi
    call parse_int
    mov ecx, eax
    call Sleep
    jmp .out
.key:
    mov rcx, rsi
    call parse_int
    mov rcx, [hwnd]
    mov edx, 0x100
    mov r8, rax
    xor r9d, r9d
    call SendMessageW
    jmp .out
.ctrl:
    mov rcx, rsi
    call parse_int
    mov rdi, rax
    mov ebx, 0x80
    call .keys
    call box_shown
    mov rcx, [hwnd]
    test eax, eax
    cmovnz rcx, [edit]
    mov edx, 0x100
    mov r8, rdi
    xor r9d, r9d
    call SendMessageW
    xor ebx, ebx
    call .keys
    jmp .out
.enter:
    mov rcx, [edit]
    mov edx, 0x100
    mov r8d, 13
    xor r9d, r9d
    call SendMessageW
    jmp .out
.wheel:
    mov rcx, rsi
    call parse_int
    mov r8d, eax
    shl r8d, 16
    mov rcx, [hwnd]
    mov edx, 0x20a
    xor r9d, r9d
    call SendMessageW
    jmp .out
.hover:
    call .find
    mov r9, rax
    mov rcx, [hwnd]
    mov edx, 0x200
    xor r8d, r8d
    call SendMessageW
    jmp .out
.click:
    call .find
    mov rdi, rax
    mov rcx, [hwnd]
    mov edx, 0x201
    xor r8d, r8d
    mov r9, rdi
    call SendMessageW
    mov rcx, [hwnd]
    mov edx, 0x202
    xor r8d, r8d
    mov r9, rdi
    call SendMessageW
    jmp .out
.when:
    mov rcx, rsi
    call parse_int
    mov ecx, [nwhen]
    cmp ecx, NWHEN
    jae .out
    inc dword [nwhen]
    lea r8, [when_n]
    mov [r8+rcx*8], rax
.bang:
    inc rdx
    cmp byte [rdx-1], '!'
    jne .bang
    lea r8, [when_do]
    mov [r8+rcx*8], rdx
.out:
    add rsp, 32
    pop rdi
    pop rsi
    pop rbx
    ret
; ctrl's down (0x80) or up in this thread, bl says which
.keys:
    push rdi
    sub rsp, 32
    lea rdi, [wbuf]
    xor eax, eax
    mov ecx, 256 / 8
    rep stosq
    mov [wbuf+0x11], bl
    lea rcx, [wbuf]
    call SetKeyboardState
    add rsp, 32
    pop rdi
    ret
; the middle of what's named at rsi, as in a mouse message
.find:
    sub rsp, 40
    call render
    mov rcx, rsi
    call parse_int
    mov ecx, [nhits]
.f:
    dec ecx
    js .nope
    imul edx, ecx, 20
    lea r8, [hits]
    add r8, rdx
    cmp [r8], eax
    jne .f
    mov eax, [r8+16]
    shr eax, 1
    add eax, [r8+8]
    ; the part of a reply that's in view
    mov edx, [viewb]
    dec edx
    cmp dword [r8], 9
    ja .y
    cmp eax, edx
    cmovg eax, edx
.y:
    shl eax, 16
    mov edx, [r8+12]
    shr edx, 1
    add edx, [r8+4]
    mov ax, dx
    add rsp, 40
    ret
.nope:
    xor eax, eax
    add rsp, 40
    ret

; rcx = path. the window the way it would look, message box and all
shot:
    push rbx
    push rsi
    sub rsp, 40
    mov rsi, rcx
    call render
    call box_shown
    test eax, eax
    jz .save
    mov rcx, [cv_dc]            ; it leaves its clipping behind
    call SaveDC
    mov rcx, [cv_dc]
    mov edx, [ex]
    mov r8d, [ey]
    xor r9d, r9d
    call SetViewportOrgEx
    mov rcx, [edit]
    mov edx, 0x318              ; WM_PRINTCLIENT
    mov r8, [cv_dc]
    mov r9d, 4
    call SendMessageW
    mov rcx, [cv_dc]
    call cue
    mov rcx, [cv_dc]
    mov edx, -1
    call RestoreDC
.save:
    mov rcx, rsi
    call cv_save
    mov dword [stale], 1
    add rsp, 40
    pop rsi
    pop rbx
    ret
