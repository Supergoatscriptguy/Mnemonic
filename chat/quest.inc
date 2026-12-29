; random questions, see quest.asm. include after lib.inc

extern quest_open, quest_next, quest_fits, quest_path

; what quest_open says, and quest_next in edx when it has none
QE_FILE  equ 1                  ; can't read the file
QE_DOCS  equ 2                  ; it's not a chat .docs
QE_MEM   equ 3
QE_NONE  equ 4                  ; nothing left in there, or there never was

; and quest_fits, about one of them
QF_OK    equ 0
QF_ROLE  equ 1                  ; there's a system message, or it's not the user who starts
QF_LINES equ 2                  ; more than one line
QF_LEN   equ 3
QF_ODD   equ 4                  ; code, a formula, or not english
QF_DIG   equ 5                  ; mostly numbers
QF_WORDS equ 6                  ; needs a text to go with it, it's about code, or wants a role played
QF_ASK   equ 7                  ; doesn't ask for anything
