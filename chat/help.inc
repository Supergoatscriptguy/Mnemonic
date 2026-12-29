; the helper model, see help.asm. include after lib.inc

extern help_init, help_ask, help_drop, strip
extern help_name, help_port

M_HELP  equ 0x8007              ; to the window: wparam = J_ID, lparam = the reply that's done,
                                ; from 0, or -1 if something went wrong
; OE_ codes of our own
HE_FILE  equ 100                ; the instructions aren't there
HE_EMPTY equ 101                ; there was nothing in the reply
HE_MEM   equ 102
PATIENCE equ 90                 ; seconds a reply can take
WHYMAX  equ 256

; a round of n replies. the window reads what's done, everything else is the thread's
J_ID    equ 0                   ; u32
J_ERR   equ 4                   ; u32, OE_ code after a -1
J_REFS  equ 8                   ; u32, the window and the thread both let go of it
J_QUIT  equ 12                  ; u32, nobody's waiting any more
J_HWND  equ 16
J_OUT   equ 24                  ; the replies, REPMAX each
J_HOW   equ 32                  ; the instructions
J_NMSG  equ 40
J_SEED  equ 48
J_PREV  equ 56                  ; the thread of the round before this one, or 0
J_LEN   equ 64                  ; u64 each
J_CUT   equ J_LEN + 9*8         ; u32 each
J_WHY   equ J_CUT + 10*4        ; what the server said, zero terminated
J_REQ   equ J_WHY + WHYMAX
J_MSGS  equ J_REQ + 256
