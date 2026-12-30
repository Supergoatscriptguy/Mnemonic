; a live picking session (live.asm), what pick chat and pickgui share.
; include after lib.inc

extern live_args, live_open, live_say, live_feed, live_reply, live_keep, live_none
extern live_drop, live_put, live_empty, live_undo, live_new, live_close
extern live_all, replies, lockstep, rdone
extern load_model, reply, whole, blank, message
extern rng, tctx, toks, maxgen, ncand, outpath, line, linelen
extern cbuf, clen, cntok, ccut, nx, hist, nhist
extern srclog, helper
extern kept, written, rejected, dropped, cutby

MAXTOK  equ 1 << 20
MAXLINE equ 16384               ; a typed message
REPMAX  equ 1 << 20             ; bytes of one reply
SLOTS   equ 9 + 9 + 9 + 1       ; room for replies: n of the model's, two times n of a helper's,
                                ; one I wrote myself. that's how live_keep tells them apart
; what live_say has to tell
SAY_LONG equ 1                   ; the message lost its middle, cutby tokens of it
SAY_FULL equ 2                   ; the oldest exchanges had to go
; and live_keep
K_SAVED equ 0
K_CUT   equ 1                   ; it's cut off, so not in the file
K_SHUT  equ 2                   ; something cut off came before it, same

; appends a literal at rdi. emit, but rsi stays
%macro put 1+
    push rsi
    emit %1
    pop rsi
%endmacro
