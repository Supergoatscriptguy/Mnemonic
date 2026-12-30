; the files pick makes. for pick.asm and judge.asm, include after lib.inc

; a .cand file: this header, then one record per question, each written whole
CH_MAGIC   equ 0
CH_SEED    equ 8
CH_N       equ 16
CH_MAX     equ 24
CH_TEMP    equ 32               ; f64
CH_TOPP    equ 40               ; f64
CH_NDOCS   equ 48               ; of the prompts file, to notice a different one
CH_BYTES   equ 56
CH_MODEL   equ 64               ; model file size, same idea. with via= it's ctx=
CH_HASH    equ 72               ; and a hash of all of it. with via= of the name
CH_ID      equ 80               ; made up when the set is, the .picks has to match
CH_LOCK    equ 88               ; 0 = a question's replies one after another (cpu only), 1 = side
                                ; by side, 2 = side by side on the card in bf16 with gfast=0
CH_SIZE    equ 96
; a record: this, then nmsg messages and ncand replies, each u32 kind, u32 len,
; bytes. kind is the role for a message, 1 for a reply that got cut off
CR_SIZE    equ 0                ; u32, all of it
CR_MAGIC   equ 4                ; u32
CR_POS     equ 8                ; where in the shuffled order it came from
CR_CONV    equ 16
CR_NMSG    equ 24               ; u32
CR_NCAND   equ 28               ; u32
CR_HDR     equ 32
ITEM_MAGIC equ 'ITEM'

; a .picks file: magic, which set it's for, then a byte per question:
; '-' not answered, '0' none good, '1'.. the reply
PK_HDR     equ 16

MAXITEM equ 100000
